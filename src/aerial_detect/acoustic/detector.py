"""Real-time dual-tier acoustic drone detector with uploaded profile matching.

Combines VolAnti-inspired parallel harmonic comb detection (transient adaptive-floor
tier + non-adaptive hover tier) with real-cepstrum pitch corroboration, 50/60 Hz
AC mains-hum jitter rejection, Doppler pitch-slope tracking, RPM-shift-tolerant
target & ignore profile matching, and audio environmental awareness.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Sequence

import numpy as np

from aerial_detect.acoustic.dsp import (
    EPS,
    SpectralAnalyzer,
    is_mains_hum_frequency,
    match_profile_envelope,
)
from aerial_detect.config import AcousticConfig
from aerial_detect.models import AcousticResult, AudioEnvironmentStatus, SoundProfile


# Acoustic — Real-time stateful detector with cepstrum, Doppler trend, and mains-hum guard
class AcousticDetector:
    """Processes mono float32 audio chunks and emits per-frame AcousticResult."""

    def __init__(self, cfg: AcousticConfig) -> None:
        self.cfg = cfg
        self._analyzer = SpectralAnalyzer(cfg)
        self._buffer = np.zeros(0, dtype=np.float32)
        self._noise_floor_spec: np.ndarray | None = None
        self._ambient_dbfs: float = -65.0
        self._consecutive_hits: int = 0
        self._last_result: AcousticResult | None = None
        self._f0_history: deque[tuple[float, float]] = deque(
            maxlen=max(4, cfg.doppler_window_frames)
        )
        self._mains_history: deque[float] = deque(maxlen=max(6, cfg.doppler_window_frames))

    @property
    def last_result(self) -> AcousticResult | None:
        return self._last_result

    def reset(self) -> None:
        self._buffer = np.zeros(0, dtype=np.float32)
        self._noise_floor_spec = None
        self._ambient_dbfs = -65.0
        self._consecutive_hits = 0
        self._last_result = None
        self._f0_history.clear()
        self._mains_history.clear()

    # Environment — Explicit ambient noise floor calibration from quiet background audio
    def calibrate_noise(self, samples: np.ndarray) -> float:
        """Estimate ambient baseline spectrum and dBFS from a calibration audio buffer."""
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size < self.cfg.fft_size:
            raise ValueError(f"Calibration requires at least {self.cfg.fft_size} samples")
        filtered = self._analyzer.highpass(arr)
        specs = []
        for start in range(0, filtered.size - self.cfg.fft_size + 1, self.cfg.hop_size):
            specs.append(self._analyzer.power_spectrum(filtered[start : start + self.cfg.fft_size]))
        if not specs:
            return self._ambient_dbfs
        self._noise_floor_spec = np.median(np.stack(specs, axis=0), axis=0).astype(np.float32)
        rms = float(np.sqrt(np.mean(filtered * filtered)))
        self._ambient_dbfs = float(20.0 * np.log10(max(rms, 1e-5)))
        self._consecutive_hits = 0
        self._f0_history.clear()
        self._mains_history.clear()
        return self._ambient_dbfs

    def process_chunk(
        self,
        samples: np.ndarray,
        profiles: Sequence[SoundProfile],
        timestamp_s: float | None = None,
    ) -> list[AcousticResult]:
        """Ingest an arbitrary-length float32 audio chunk and score all complete hop frames."""
        chunk = np.asarray(samples, dtype=np.float32).reshape(-1)
        if chunk.size == 0:
            return []

        if self._buffer.size:
            self._buffer = np.concatenate([self._buffer, chunk])
        else:
            self._buffer = chunk.copy()

        results: list[AcousticResult] = []
        fft_size = self.cfg.fft_size
        hop = self.cfg.hop_size
        now = time.monotonic() if timestamp_s is None else timestamp_s

        while self._buffer.size >= fft_size:
            frame = self._buffer[:fft_size]
            self._buffer = self._buffer[hop:]
            res = self._analyze_frame(frame, profiles, now)
            results.append(res)
            self._last_result = res
            now += float(hop) / float(self.cfg.sample_rate_hz)

        return results

    def _analyze_frame(
        self,
        raw_frame: np.ndarray,
        profiles: Sequence[SoundProfile],
        timestamp_s: float,
    ) -> AcousticResult:
        peak_amp = float(np.max(np.abs(raw_frame)))
        clipped = peak_amp >= self.cfg.clip_threshold

        # Compute raw spectrum before high-pass to measure low-frequency wind rumble accurately
        raw_pspec = self._analyzer.power_spectrum(raw_frame)
        wind_idx = self._analyzer.wind_index(raw_pspec)

        # High-pass filter frame for rotor analysis (> 70 Hz)
        hp_frame = self._analyzer.highpass(raw_frame)
        pspec = self._analyzer.power_spectrum(hp_frame)

        rms = float(np.sqrt(np.mean(hp_frame * hp_frame)))
        signal_dbfs = float(20.0 * np.log10(max(rms, 1e-5)))

        if self._noise_floor_spec is None:
            self._noise_floor_spec = pspec.copy()
            self._ambient_dbfs = min(signal_dbfs, -45.0)

        # Tier 1: Adaptive-floor transient comb score (rejects static machinery hum)
        comb_transient, f0_transient, _ = self._analyzer.harmonic_comb_score(
            pspec, noise_floor_spec=self._noise_floor_spec
        )
        # Tier 2: Non-adaptive hover comb score (prevents hovering drones from fading out)
        comb_hover, f0_hover, _ = self._analyzer.harmonic_comb_score(pspec, noise_floor_spec=None)
        # Independent real-cepstrum periodicity corroboration
        cep_score, _ = self._analyzer.cepstrum_pitch_score(pspec)

        # Pick strongest harmonic comb hypothesis
        if comb_transient >= comb_hover:
            best_comb = comb_transient
            best_f0 = f0_transient
            comb_tier = "COMB_TRANSIENT"
        else:
            best_comb = comb_hover
            best_f0 = f0_hover
            comb_tier = "COMB_HOVER"

        # Blend cepstral corroboration gently when a spectral comb is already plausible
        if best_comb >= 0.35 and self.cfg.cepstrum_weight > 0.0:
            w_cep = min(0.35, max(0.0, self.cfg.cepstrum_weight))
            best_comb = float(np.clip((1.0 - w_cep) * best_comb + w_cep * cep_score, 0.0, 1.0))

        # Match live frame against enabled target AND ignore (nuisance) uploaded profiles
        live_env = self._analyzer.log_band_envelope(pspec)
        _, tonality = self._analyzer.spectral_centroid_and_tonality(pspec)

        best_target_score = 0.0
        matched_target: SoundProfile | None = None
        best_ignore_score = 0.0
        matched_ignore: SoundProfile | None = None

        for prof in profiles:
            if not prof.enabled:
                continue
            prof_env = np.asarray(prof.log_band_envelope, dtype=np.float32)
            sim = match_profile_envelope(
                live_env=live_env,
                profile_env=prof_env,
                live_f0_hz=best_f0,
                profile_f0_hz=prof.fundamental_hz,
                live_tonality=tonality,
                rpm_tolerance_pct=self.cfg.rpm_shift_tolerance_pct,
                log_band_step_ratio=self._analyzer.log_band_step_ratio,
            )
            if prof.profile_role == "ignore":
                if sim > best_ignore_score:
                    best_ignore_score = sim
                    matched_ignore = prof
            else:
                if sim > best_target_score:
                    best_target_score = sim
                    matched_target = prof

        # Compute SNR relative to noise floor + spectral crest so quiet-floor signals qualify
        noise_power = float(np.sum(self._noise_floor_spec[self._analyzer.rotor_mask])) + EPS
        sig_power = float(np.sum(pspec[self._analyzer.rotor_mask])) + EPS
        snr_db = float(10.0 * np.log10(sig_power / noise_power))

        # Classify audio environment health
        env_status = self._classify_environment(signal_dbfs, wind_idx, clipped)

        # Gate out severe clipping impulses and pure wind-rumble frames
        wind_penalty = 0.80 if wind_idx > self.cfg.wind_ratio_threshold else 1.0
        effective_comb = best_comb * wind_penalty
        effective_profile = best_target_score * wind_penalty

        # Check negative ("ignore") nuisance profile suppression before raising alerts
        suppressed_by_ignore: str | None = None
        if (
            matched_ignore is not None
            and best_ignore_score >= self.cfg.ignore_match_threshold
            and best_ignore_score >= best_target_score + 0.04
        ):
            suppressed_by_ignore = matched_ignore.name

        # Check 50/60 Hz & 100/120 Hz AC mains hum guard (power grid has near-zero pitch jitter)
        mains_hum_rejected = False
        if self.cfg.enable_mains_hum_guard and is_mains_hum_frequency(
            best_f0, self.cfg.mains_hum_tolerance_hz
        ):
            self._mains_history.append(best_f0)
            if len(self._mains_history) >= 3:
                mains_jitter = float(np.std(np.asarray(self._mains_history, dtype=np.float64)))
                explicit_target = (
                    matched_target is not None
                    and effective_profile >= self.cfg.profile_match_threshold + 0.08
                )
                if mains_jitter <= self.cfg.mains_hum_max_jitter_hz and not explicit_target:
                    mains_hum_rejected = True
        else:
            if self._mains_history:
                self._mains_history.clear()

        has_signal = signal_dbfs > -62.0 and (
            snr_db >= self.cfg.min_snr_db or comb_hover >= self.cfg.comb_threshold + 0.06
        )
        suppressed = clipped or mains_hum_rejected or (suppressed_by_ignore is not None)

        profile_hit = (
            not suppressed
            and has_signal
            and matched_target is not None
            and effective_profile >= self.cfg.profile_match_threshold
            and (effective_comb >= 0.32 or tonality >= 0.35)
        )
        comb_hit = not suppressed and has_signal and effective_comb >= self.cfg.comb_threshold

        raw_positive = profile_hit or comb_hit
        if raw_positive:
            self._consecutive_hits += 1
            self._f0_history.append((timestamp_s, best_f0))
        else:
            self._consecutive_hits = max(0, self._consecutive_hits - 1)
            if self._consecutive_hits == 0:
                self._f0_history.clear()
            # Only adapt the background noise floor when no drone signature is present
            if not clipped:
                alpha = self.cfg.noise_ema_alpha
                self._noise_floor_spec = (
                    (1.0 - alpha) * self._noise_floor_spec + alpha * pspec
                ).astype(np.float32)
                self._ambient_dbfs = (1.0 - alpha) * self._ambient_dbfs + alpha * signal_dbfs

        detected = self._consecutive_hits >= self.cfg.sustain_frames
        doppler_slope, doppler_trend = self._estimate_doppler_trend(detected)

        if suppressed_by_ignore is not None:
            tier = "IGNORED"
            combined_score = 0.0
        elif mains_hum_rejected:
            tier = "MAINS_HUM"
            combined_score = 0.0
        elif profile_hit and comb_hit:
            tier = "PROFILE+COMB"
            combined_score = min(1.0, 0.55 * effective_profile + 0.45 * effective_comb + 0.08)
        elif profile_hit:
            tier = "PROFILE"
            combined_score = effective_profile
        elif comb_hit:
            tier = comb_tier
            combined_score = effective_comb
        else:
            tier = "NONE"
            combined_score = max(effective_profile * 0.6, effective_comb * 0.7)

        preview = np.clip((live_env + 85.0) / 70.0, 0.0, 1.0).tolist()

        return AcousticResult(
            timestamp_s=timestamp_s,
            detected=detected,
            score=float(np.clip(combined_score, 0.0, 1.0)),
            comb_score=float(np.clip(comb_transient, 0.0, 1.0)),
            hover_comb_score=float(np.clip(comb_hover, 0.0, 1.0)),
            cepstrum_score=float(np.clip(cep_score, 0.0, 1.0)),
            profile_score=float(np.clip(effective_profile, 0.0, 1.0)),
            matched_profile_id=(
                matched_target.profile_id if profile_hit and matched_target else None
            ),
            matched_profile_name=(matched_target.name if profile_hit and matched_target else None),
            fundamental_hz=best_f0 if raw_positive else 0.0,
            doppler_slope_hz_s=doppler_slope,
            doppler_trend=doppler_trend,
            mains_hum_rejected=mains_hum_rejected,
            suppressed_by_ignore=suppressed_by_ignore,
            snr_db=snr_db,
            ambient_dbfs=self._ambient_dbfs,
            signal_dbfs=signal_dbfs,
            wind_index=wind_idx,
            clipped=clipped,
            tier=tier,
            env_status=env_status,
            spectrum_preview=preview,
        )

    def _estimate_doppler_trend(self, detected: bool) -> tuple[float, str]:
        if not detected or len(self._f0_history) < 5:
            return 0.0, "NONE"
        pts = np.asarray(self._f0_history, dtype=np.float64)
        t = pts[:, 0] - pts[0, 0]
        f = pts[:, 1]
        if float(t[-1]) < 0.08:
            return 0.0, "HOVERING"
        t_mean = float(np.mean(t))
        f_mean = float(np.mean(f))
        denom = float(np.sum((t - t_mean) ** 2))
        if denom < 1e-6:
            return 0.0, "HOVERING"
        slope = float(np.sum((t - t_mean) * (f - f_mean)) / denom)
        if slope >= 6.0:
            return slope, "APPROACHING"
        if slope <= -6.0:
            return slope, "RECEDING"
        return slope, "HOVERING"

    def _classify_environment(
        self, signal_dbfs: float, wind_idx: float, clipped: bool
    ) -> AudioEnvironmentStatus:
        if clipped:
            return AudioEnvironmentStatus.CLIPPING
        if wind_idx > self.cfg.wind_ratio_threshold:
            return AudioEnvironmentStatus.WINDY_DEGRADED
        if self._ambient_dbfs > -30.0 or signal_dbfs > -22.0:
            return AudioEnvironmentStatus.NOISY
        if self._ambient_dbfs > -48.0:
            return AudioEnvironmentStatus.MODERATE
        return AudioEnvironmentStatus.QUIET
