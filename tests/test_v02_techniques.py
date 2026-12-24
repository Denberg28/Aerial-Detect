"""Automated tests for v0.2 techniques: mains-hum guard, cepstrum/Doppler, ignore profiles,
horizon prior, kinematic bird-vs-drone classifier, CoT XML UDP, and incident snapshots.
"""

from __future__ import annotations

import math
import socket
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from aerial_detect.acoustic.detector import AcousticDetector
from aerial_detect.acoustic.profiles import SoundProfileStore
from aerial_detect.config import AcousticConfig, AppConfig, FusionConfig, VisualConfig
from aerial_detect.engine import MonitoringEngine
from aerial_detect.fusion import FusionEngine
from aerial_detect.models import AlertLevel, TrackInfo, TrackState
from aerial_detect.simulation import (
    encode_wav_bytes,
    render_sky_frame,
    synthesize_ambient_noise,
    synthesize_drone_audio,
)
from aerial_detect.visual.environment import VisualEnvironmentAnalyzer
from aerial_detect.visual.tracker import classify_track_kinematics
from aerial_detect.web.app import create_app


def test_mains_hum_60hz_and_120hz_rejected_by_jitter_guard() -> None:
    """Grid-locked 120 Hz rectified AC mains hum (120..720 Hz) is rejected by jitter guard."""
    cfg = AcousticConfig(enable_mains_hum_guard=True)
    detector = AcousticDetector(cfg)
    detector.calibrate_noise(synthesize_ambient_noise(1.0, cfg.sample_rate_hz, amplitude=0.006))

    sr = cfg.sample_rate_hz
    t = np.arange(int(sr * 1.5), dtype=np.float64) / float(sr)
    # Full-wave rectified 60 Hz power-supply / transformer hum (120 Hz fundamental, zero jitter)
    hum = sum(
        w * np.sin(2.0 * math.pi * (120.0 * k) * t)
        for k, w in enumerate([1.0, 0.80, 0.62, 0.45, 0.30, 0.20], start=1)
    )
    hum = (hum / np.max(np.abs(hum)) * 0.24).astype(np.float32)

    results = detector.process_chunk(hum, profiles=[])
    assert len(results) > 15
    assert any(r.mains_hum_rejected and r.tier == "MAINS_HUM" for r in results[4:])
    assert not any(r.detected for r in results[4:])

    # Verify the same comb WOULD trigger if the mains-hum guard were disabled
    unguarded = AcousticDetector(AcousticConfig(enable_mains_hum_guard=False))
    unguarded.calibrate_noise(synthesize_ambient_noise(1.0, sr, amplitude=0.006))
    assert any(r.detected for r in unguarded.process_chunk(hum, profiles=[]))


def test_cepstrum_corroboration_and_doppler_approaching_trend() -> None:
    """A rising-pitch approaching rotor chirp yields strong cepstrum score and APPROACHING trend."""
    cfg = AcousticConfig()
    detector = AcousticDetector(cfg)
    detector.calibrate_noise(synthesize_ambient_noise(1.0, cfg.sample_rate_hz, amplitude=0.008))

    sr = cfg.sample_rate_hz
    dur = 1.4
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float64) / float(sr)
    # Linear chirp from 170 Hz to 235 Hz (+46 Hz/s)
    f0_start, f0_end = 170.0, 235.0
    slope = (f0_end - f0_start) / dur
    phase = 2.0 * math.pi * (f0_start * t + 0.5 * slope * t * t)
    sig = sum(w * np.sin(k * phase) for k, w in enumerate([1.0, 0.8, 0.6, 0.45, 0.3], start=1))
    sig = (sig / np.max(np.abs(sig)) * 0.26).astype(np.float32)

    results = detector.process_chunk(sig, profiles=[])
    detected = [r for r in results if r.detected]
    assert len(detected) >= 12
    assert max(r.cepstrum_score for r in detected) >= 0.35
    assert any(r.doppler_trend == "APPROACHING" and r.doppler_slope_hz_s > 6.0 for r in detected)


def test_negative_ignore_profile_suppresses_nuisance_without_blocking_drone(
    tmp_path: Path,
) -> None:
    """Uploaded 'ignore' profile suppresses site HVAC/fan noise while target drone still alerts."""
    cfg = AcousticConfig()
    store = SoundProfileStore(tmp_path / "profiles", cfg)

    hvac_audio = synthesize_drone_audio(
        1.5, cfg.sample_rate_hz, fundamental_hz=265.0, rpm_mod_depth=0.003, seed=21
    )
    drone_audio = synthesize_drone_audio(
        1.5, cfg.sample_rate_hz, fundamental_hz=185.0, rpm_mod_depth=0.012, seed=22
    )
    ignore_prof = store.ingest_wav_bytes(
        encode_wav_bytes(hvac_audio, cfg.sample_rate_hz),
        name="Site HVAC Blower",
        drone_class="hvac",
        profile_role="ignore",
    )
    target_prof = store.ingest_wav_bytes(
        encode_wav_bytes(drone_audio, cfg.sample_rate_hz),
        name="Quad 185Hz",
        drone_class="fpv-quad",
        profile_role="target",
    )
    assert ignore_prof.profile_role == "ignore"
    assert target_prof.profile_role == "target"

    detector = AcousticDetector(cfg)
    detector.calibrate_noise(synthesize_ambient_noise(1.0, cfg.sample_rate_hz, amplitude=0.008))
    profiles = store.list_profiles(enabled_only=True)

    # 1. Nuisance audio must be suppressed by the ignore profile
    hvac_res = detector.process_chunk(hvac_audio, profiles)
    assert any(r.suppressed_by_ignore == "Site HVAC Blower" for r in hvac_res)
    assert not any(r.detected for r in hvac_res)

    # 2. Target drone audio must still detect cleanly and match target profile
    drone_res = detector.process_chunk(drone_audio, profiles)
    assert any(r.detected and r.matched_profile_id == target_prof.profile_id for r in drone_res)


def test_horizon_estimator_detects_sky_to_ground_boundary() -> None:
    vcfg = VisualConfig(auto_sky_prior=True)
    env_an = VisualEnvironmentAnalyzer(vcfg)
    frame = render_sky_frame(width=640, height=360, target_xy=(220.0, 120.0))
    env, _, _, _ = env_an.analyze(frame)
    # Synthetic scene horizon is drawn at 0.85 * height
    assert 0.78 <= env.horizon_ratio <= 0.91


def test_kinematic_bird_vs_drone_classifier_and_fusion_penalty() -> None:
    # Smooth drone flight
    drone_trail = [(100.0 + i * 8.0, 140.0 + math.sin(i * 0.1) * 3.0) for i in range(12)]
    drone_score, drone_hint = classify_track_kinematics(drone_trail, [1.2] * 12)
    assert drone_hint == "DRONE_LIKE"
    assert drone_score >= 0.68

    # Tight hovering multirotor
    hover_trail = [(200.0 + (i % 2) * 0.5, 150.0 - (i % 2) * 0.4) for i in range(10)]
    hover_score, hover_hint = classify_track_kinematics(hover_trail, [1.1] * 10)
    assert hover_hint == "HOVERING"
    assert hover_score >= 0.80

    # Erratic zigzagging flapping bird
    bird_trail = [(150.0 + i * 3.0, 140.0 + ((-1) ** i) * 18.0) for i in range(12)]
    bird_aspects = [0.6 if i % 2 == 0 else 2.2 for i in range(12)]
    bird_score, bird_hint = classify_track_kinematics(bird_trail, bird_aspects)
    assert bird_hint == "ERRATIC_BIO"
    assert bird_score <= 0.45

    # Fusion engine must score erratic bio visual-only track lower than drone-like track
    f_drone = FusionEngine(FusionConfig())
    f_bird = FusionEngine(FusionConfig())
    t_base = dict(
        track_id=1,
        state=TrackState.CONFIRMED,
        source="AUTO",
        bbox=(100.0, 100.0, 20.0, 20.0),
        norm_center=(0.2, 0.3),
        velocity_px_s=(20.0, 0.0),
        confidence=0.82,
        ncc_score=0.85,
        age_frames=12,
        hits=12,
        misses=0,
    )
    _, s_drone, _, _ = f_drone.update(
        1.0, None, [TrackInfo(**t_base, kinematic_score=drone_score, class_hint=drone_hint)]
    )
    _, s_bird, reason_bird, _ = f_bird.update(
        1.0, None, [TrackInfo(**t_base, kinematic_score=bird_score, class_hint=bird_hint)]
    )
    assert s_bird < s_drone
    assert "ERRATIC_BIO" in reason_bird


def test_cot_xml_udp_export_and_bounded_incident_snapshots(tmp_path: Path) -> None:
    """CoT/ATAK XML packet is emitted on alert and incident snapshots respect ring limit."""
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    rx.settimeout(1.0)
    cot_port = rx.getsockname()[1]

    cfg = AppConfig(data_dir=str(tmp_path / "data"))
    cfg.telemetry.cot_enabled = True
    cfg.telemetry.cot_host = "127.0.0.1"
    cfg.telemetry.cot_port = cot_port
    cfg.telemetry.sensor_callsign = "TEST-NODE-7"
    cfg.telemetry.sensor_lat = 14.5995
    cfg.telemetry.sensor_lon = 120.9842
    cfg.telemetry.incident_snapshots_enabled = True
    cfg.telemetry.incident_min_interval_s = 0.0
    cfg.telemetry.max_incident_snapshots = 2

    engine = MonitoringEngine(cfg, seed_demo_profile=True)
    app = create_app(cfg=cfg, engine=engine, auto_start=False)
    try:
        audio = synthesize_drone_audio(0.8, cfg.acoustic.sample_rate_hz, fundamental_hz=192.0)
        engine.ingest_audio_chunk(audio)

        snap = None
        for i in range(9):
            frame = render_sky_frame(target_xy=(150.0 + i * 9.0, 140.0), target_radius=8)
            snap = engine.ingest_video_frame(frame)

        assert snap is not None
        assert snap.alert_level == AlertLevel.FUSED_CONFIRMED

        # Parse received CoT XML over UDP
        raw_xml, _ = rx.recvfrom(65535)
        root = ET.fromstring(raw_xml.decode("utf-8"))
        assert root.tag == "event"
        assert root.attrib["type"] == "a-u-A-M-H-Q"
        point = root.find("point")
        assert point is not None
        assert point.attrib["lat"] == "14.599500"
        assert point.attrib["lon"] == "120.984200"
        contact = root.find("./detail/contact")
        assert contact is not None and contact.attrib["callsign"] == "TEST-NODE-7"

        # Bounded incident ring: max_incident_snapshots=2 must cap disk files at 2 pairs
        jpgs = list(cfg.incidents_dir.glob("incident_*.jpg"))
        assert 1 <= len(jpgs) <= 2

        with TestClient(app) as client:
            inc = client.get("/api/incidents")
            assert inc.status_code == 200
            assert len(inc.json()["incidents"]) == len(jpgs)
    finally:
        engine.close()
        rx.close()
