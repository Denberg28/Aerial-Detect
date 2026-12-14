"""Acceptance tests AC-1..AC-3: profile matching, wind rejection, and hover persistence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from aerial_detect.acoustic.detector import AcousticDetector
from aerial_detect.acoustic.profiles import SoundProfileStore
from aerial_detect.config import AcousticConfig
from aerial_detect.models import AudioEnvironmentStatus
from aerial_detect.simulation import (
    encode_wav_bytes,
    synthesize_ambient_noise,
    synthesize_drone_audio,
    synthesize_wind_noise,
)


def test_ac1_profile_upload_resample_and_rpm_shifted_match(tmp_path: Path) -> None:
    """AC-1: Upload 44.1 kHz WAV profile and match nominal + +10% RPM-shifted audio."""
    cfg = AcousticConfig()
    store = SoundProfileStore(tmp_path / "profiles", cfg)

    # Record profile at 44.1 kHz (common Windows mic/WAV export rate) to test resampling
    ref_audio_44k = synthesize_drone_audio(
        duration_s=2.0,
        sample_rate_hz=44100,
        fundamental_hz=180.0,
        amplitude=0.30,
        noise_level=0.008,
        seed=1,
    )
    prof = store.ingest_wav_bytes(
        encode_wav_bytes(ref_audio_44k, 44100),
        name="FPV 5in Reference",
        drone_class="fpv-quad",
        source_filename="fpv5in.wav",
    )
    assert abs(prof.fundamental_hz - 180.0) < 25.0
    assert len(prof.log_band_envelope) == cfg.n_log_bands

    # Reload from disk to verify offline JSON persistence
    store_reloaded = SoundProfileStore(tmp_path / "profiles", cfg)
    profiles = store_reloaded.list_profiles(enabled_only=True)
    assert len(profiles) == 1

    detector = AcousticDetector(cfg)
    ambient = synthesize_ambient_noise(1.5, cfg.sample_rate_hz, amplitude=0.008)
    detector.calibrate_noise(ambient)

    # Test +10% RPM shifted live audio (198 Hz instead of 180 Hz)
    live_shifted = synthesize_drone_audio(
        duration_s=1.2,
        sample_rate_hz=cfg.sample_rate_hz,
        fundamental_hz=198.0,
        amplitude=0.25,
        noise_level=0.015,
        seed=2,
    )
    results = detector.process_chunk(live_shifted, profiles)
    assert len(results) > 10

    detected_frames = [r for r in results[4:] if r.detected]
    assert len(detected_frames) >= int(len(results[4:]) * 0.8)
    best_prof_score = max(r.profile_score for r in detected_frames)
    assert best_prof_score >= cfg.profile_match_threshold
    assert any(r.matched_profile_id == prof.profile_id for r in detected_frames)


def test_ac2_wind_broadband_and_clipping_rejection(tmp_path: Path) -> None:
    """AC-2: Strong wind rumble and broadband noise stay below 5% false positive rate."""
    cfg = AcousticConfig()
    store = SoundProfileStore(tmp_path / "profiles", cfg)
    ref = synthesize_drone_audio(1.5, cfg.sample_rate_hz, fundamental_hz=190.0)
    store.ingest_wav_bytes(encode_wav_bytes(ref, cfg.sample_rate_hz), name="Quad 190Hz")
    profiles = store.list_profiles(enabled_only=True)

    detector = AcousticDetector(cfg)
    detector.calibrate_noise(synthesize_ambient_noise(1.0, cfg.sample_rate_hz, amplitude=0.01))

    wind = synthesize_wind_noise(3.0, cfg.sample_rate_hz, amplitude=0.28, seed=19)
    wind_results = detector.process_chunk(wind, profiles)
    fp_rate = sum(1 for r in wind_results if r.detected) / max(1, len(wind_results))
    assert fp_rate <= 0.05
    assert any(r.env_status == AudioEnvironmentStatus.WINDY_DEGRADED for r in wind_results)

    # Clipped impulse spike must be flagged and never trigger a detection
    clipped = np.full(cfg.fft_size * 2, 0.99, dtype=np.float32)
    clip_results = detector.process_chunk(clipped, profiles)
    assert any(r.clipped for r in clip_results)
    assert not any(r.detected for r in clip_results)


def test_ac3_hovering_drone_does_not_fade_out_over_10_seconds() -> None:
    """AC-3: Dual-tier hover comb keeps detecting a steadily hovering drone past 10 seconds."""
    cfg = AcousticConfig()
    detector = AcousticDetector(cfg)
    detector.calibrate_noise(synthesize_ambient_noise(1.0, cfg.sample_rate_hz, amplitude=0.008))

    hover_audio = synthesize_drone_audio(
        duration_s=11.0,
        sample_rate_hz=cfg.sample_rate_hz,
        fundamental_hz=175.0,
        amplitude=0.22,
        noise_level=0.012,
        rpm_mod_depth=0.004,
        seed=5,
    )
    results = detector.process_chunk(hover_audio, profiles=[])
    assert len(results) > 250

    # Inspect the final 3 seconds (seconds 8..11) to prove adaptive floor did not swallow hover
    tail = results[-90:]
    tail_detect_ratio = sum(1 for r in tail if r.detected) / len(tail)
    assert tail_detect_ratio >= 0.90
    assert any(r.hover_comb_score >= cfg.comb_threshold for r in tail)


def test_profile_store_validation_and_crud(tmp_path: Path) -> None:
    cfg = AcousticConfig()
    store = SoundProfileStore(tmp_path / "profiles", cfg)

    with pytest.raises(ValueError):
        store.ingest_wav_bytes(b"not a wav file", name="Broken")

    silent = np.zeros(cfg.sample_rate_hz, dtype=np.float32)
    with pytest.raises(ValueError, match="silent"):
        store.ingest_wav_bytes(encode_wav_bytes(silent, cfg.sample_rate_hz), name="Silence")

    good = synthesize_drone_audio(1.0, cfg.sample_rate_hz, fundamental_hz=210.0)
    p = store.ingest_wav_bytes(encode_wav_bytes(good, cfg.sample_rate_hz), name="Micro Quad")
    store.set_enabled(p.profile_id, False)
    assert store.list_profiles(enabled_only=True) == []
    assert store.delete(p.profile_id) is True
    assert store.list_profiles() == []
