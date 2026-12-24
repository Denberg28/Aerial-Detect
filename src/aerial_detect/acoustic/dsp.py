"""Pure acoustic DSP primitives shared by profile extraction and live detection.

All functions here are stateless, deterministic, and CPU-only (NumPy + SciPy).
"""

from __future__ import annotations

import io
import math
from math import gcd

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import median_filter
from scipy.signal import butter, resample_poly, sosfilt

from aerial_detect.config import AcousticConfig

EPS = 1e-10


# Audio — WAV decoding, mono conversion, normalization, and resampling
# Edit decode_wav_bytes only when adding new offline container formats.
def decode_wav_bytes(
    raw_bytes: bytes,
    target_sample_rate: int,
    max_bytes: int = 25 * 1024 * 1024,
) -> tuple[np.ndarray, float]:
    """Decode PCM or float WAV bytes into mono float32 [-1, 1] at target_sample_rate.

    Returns (samples, duration_seconds). Raises ValueError on invalid input.
    """
    if not raw_bytes:
        raise ValueError("Uploaded audio file is empty")
    if len(raw_bytes) > max_bytes:
        raise ValueError(f"Audio file exceeds maximum allowed size ({max_bytes} bytes)")

    try:
        src_rate, data = wavfile.read(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise ValueError(f"Unsupported or corrupt WAV file: {exc}") from exc

    if src_rate < 4000 or src_rate > 192000:
        raise ValueError(f"Unsupported WAV sample rate: {src_rate} Hz")

    samples = _to_mono_float32(data)
    if samples.size < int(src_rate * 0.2):
        raise ValueError("Audio clip is too short (minimum 0.20 seconds required)")

    if src_rate != target_sample_rate:
        factor = gcd(int(src_rate), int(target_sample_rate))
        up = int(target_sample_rate) // factor
        down = int(src_rate) // factor
        samples = resample_poly(samples, up, down).astype(np.float32, copy=False)

    duration_s = float(samples.size) / float(target_sample_rate)
    return samples, duration_s


def _to_mono_float32(data: np.ndarray) -> np.ndarray:
    arr = np.asarray(data)
    if arr.ndim == 2:
        arr = arr.astype(np.float64).mean(axis=1)
    elif arr.ndim != 1:
        raise ValueError("WAV audio must be 1D mono or 2D multi-channel")

    if np.issubdtype(data.dtype, np.integer):
        if data.dtype == np.uint8:
            out = (arr.astype(np.float32) - 128.0) / 128.0
        else:
            info = np.iinfo(data.dtype)
            scale = float(max(abs(info.min), info.max))
            out = arr.astype(np.float32) / scale
    elif np.issubdtype(data.dtype, np.floating):
        out = np.clip(arr.astype(np.float32), -1.0, 1.0)
    else:
        raise ValueError(f"Unsupported WAV sample dtype: {data.dtype}")

    return np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0)


# Acoustic — Precomputed FFT window, high-pass filter, and log-frequency filterbank
# Instantiated once per AcousticConfig to keep per-frame CPU overhead below 2 ms.
class SpectralAnalyzer:
    """Reusable FFT, high-pass, log-band envelope, and harmonic-comb evaluator."""

    def __init__(self, cfg: AcousticConfig) -> None:
        self.cfg = cfg
        self.window = np.hanning(cfg.fft_size).astype(np.float32)
        self.window_norm = float(np.sum(self.window))
        self.freqs = np.fft.rfftfreq(cfg.fft_size, d=1.0 / cfg.sample_rate_hz)
        self.bin_hz = float(cfg.sample_rate_hz) / float(cfg.fft_size)

        nyquist = cfg.sample_rate_hz * 0.5
        hp_norm = min(max(cfg.highpass_hz / nyquist, 0.002), 0.45)
        self.hp_sos = butter(2, hp_norm, btype="highpass", output="sos")

        self.filterbank, self.band_centers_hz = self._build_log_filterbank(
            n_bands=cfg.n_log_bands,
            f_low=cfg.band_low_hz,
            f_high=min(cfg.band_high_hz, nyquist * 0.95),
        )
        self.log_band_step_ratio = (
            float(self.band_centers_hz[1] / self.band_centers_hz[0])
            if len(self.band_centers_hz) > 1
            else 1.15
        )

        # Precompute candidate fundamental frequencies and their harmonic bin indices
        # for vectorized comb evaluation (75 Hz .. 520 Hz at ~4 Hz resolution).
        f0_step = max(3.5, self.bin_hz * 0.5)
        self.f0_grid = np.arange(
            cfg.fundamental_min_hz,
            cfg.fundamental_max_hz + f0_step * 0.5,
            f0_step,
            dtype=np.float32,
        )
        max_bin = len(self.freqs) - 1
        harm_mults = np.arange(1, cfg.max_harmonics + 1, dtype=np.float32)[None, :]
        harm_freqs = self.f0_grid[:, None] * harm_mults
        self.harm_valid = harm_freqs <= min(cfg.band_high_hz, nyquist * 0.95)
        self.harm_bins = np.clip(
            np.round(harm_freqs / self.bin_hz).astype(np.int32),
            1,
            max_bin - 1,
        )
        # Half-harmonic midpoints (1.5*f0, 2.5*f0, ...) measure inter-harmonic valleys
        mid_mults = np.arange(1, cfg.max_harmonics + 1, dtype=np.float32)[None, :] + 0.5
        mid_freqs = self.f0_grid[:, None] * mid_mults
        self.mid_valid = mid_freqs <= min(cfg.band_high_hz, nyquist * 0.95)
        self.mid_bins = np.clip(
            np.round(mid_freqs / self.bin_hz).astype(np.int32),
            1,
            max_bin - 1,
        )

        self.wind_mask = (self.freqs >= 15.0) & (self.freqs <= 95.0)
        self.rotor_mask = (self.freqs >= cfg.band_low_hz) & (self.freqs <= cfg.band_high_hz)

    def _build_log_filterbank(
        self, n_bands: int, f_low: float, f_high: float
    ) -> tuple[np.ndarray, np.ndarray]:
        edges = np.geomspace(f_low, f_high, n_bands + 2)
        centers = edges[1:-1]
        fb = np.zeros((n_bands, len(self.freqs)), dtype=np.float32)
        for i in range(n_bands):
            left, center, right = edges[i], edges[i + 1], edges[i + 2]
            up = (self.freqs >= left) & (self.freqs <= center)
            down = (self.freqs > center) & (self.freqs <= right)
            if center > left:
                fb[i, up] = (self.freqs[up] - left) / (center - left)
            if right > center:
                fb[i, down] = (right - self.freqs[down]) / (right - center)
            row_sum = float(np.sum(fb[i]))
            if row_sum > EPS:
                fb[i] /= row_sum
            else:
                nearest = int(np.argmin(np.abs(self.freqs - center)))
                fb[i, nearest] = 1.0
        return fb, centers

    def highpass(self, frame: np.ndarray) -> np.ndarray:
        return sosfilt(self.hp_sos, frame).astype(np.float32, copy=False)

    def power_spectrum(self, frame: np.ndarray) -> np.ndarray:
        """Compute Hann-windowed one-sided power spectrum."""
        if frame.size != self.cfg.fft_size:
            padded = np.zeros(self.cfg.fft_size, dtype=np.float32)
            n = min(frame.size, self.cfg.fft_size)
            padded[:n] = frame[:n]
            frame = padded
        windowed = frame * self.window
        spec = np.fft.rfft(windowed)
        mag = np.abs(spec) / max(self.window_norm * 0.5, EPS)
        return (mag * mag).astype(np.float32, copy=False)

    def log_band_envelope(self, power_spec: np.ndarray) -> np.ndarray:
        """Project power spectrum onto 32 log-spaced bands in dB."""
        band_power = self.filterbank @ power_spec
        return (10.0 * np.log10(band_power + EPS)).astype(np.float32)

    def wind_index(self, raw_power_spec: np.ndarray) -> float:
        """Fraction of spectral energy concentrated in low-frequency wind rumble (<95 Hz)."""
        wind_e = float(np.sum(raw_power_spec[self.wind_mask]))
        rotor_e = float(np.sum(raw_power_spec[self.rotor_mask]))
        total = wind_e + rotor_e + EPS
        return float(np.clip(wind_e / total, 0.0, 1.0))

    def spectral_centroid_and_tonality(self, power_spec: np.ndarray) -> tuple[float, float]:
        """Compute rotor-band spectral centroid (Hz) and tonality (1 - flatness)."""
        band_p = power_spec[self.rotor_mask] + EPS
        band_f = self.freqs[self.rotor_mask]
        centroid = float(np.sum(band_f * band_p) / np.sum(band_p))
        geo_mean = float(np.exp(np.mean(np.log(band_p))))
        arith_mean = float(np.mean(band_p))
        flatness = float(np.clip(geo_mean / max(arith_mean, EPS), 0.0, 1.0))
        return centroid, 1.0 - flatness

    def harmonic_comb_score(
        self,
        power_spec: np.ndarray,
        noise_floor_spec: np.ndarray | None = None,
    ) -> tuple[float, float, list[float]]:
        """Score harmonic comb structure (f0, 2*f0, ..., K*f0) against local valleys.

        When noise_floor_spec is None, uses local median-filtered prominence so a
        steadily hovering drone is detected without being absorbed by an adaptive floor.

        Returns (score_0_to_1, best_f0_hz, harmonic_ratios).
        """
        log_spec = 10.0 * np.log10(power_spec + EPS)
        if noise_floor_spec is not None:
            noise_db = 10.0 * np.log10(noise_floor_spec + EPS)
            excess = np.maximum(0.0, log_spec - noise_db)
        else:
            # Local spectral baseline (~140 Hz wide median window) removes smooth broadband noise
            local_base = median_filter(log_spec, size=19, mode="nearest")
            excess = np.maximum(0.0, log_spec - local_base)

        # Take max over [bin-1, bin, bin+1] to tolerate slight inter-bin leakage
        left = np.roll(excess, 1)
        right = np.roll(excess, -1)
        peak_env = np.maximum(excess, np.maximum(left, right))
        peak_env[0] = 0.0

        harm_vals = np.where(self.harm_valid, peak_env[self.harm_bins], 0.0)
        mid_vals = np.where(self.mid_valid, excess[self.mid_bins], 0.0)
        valid_counts = np.maximum(np.sum(self.harm_valid, axis=1), 1)

        # Require at least 3 distinct harmonics (> 5 dB prominence) to reject single beeps
        active_harmonics = np.sum((harm_vals >= 5.0) & self.harm_valid, axis=1)
        coverage = np.clip(active_harmonics / np.minimum(valid_counts, 4.0), 0.0, 1.0)

        # Contrast between harmonic peaks and inter-harmonic valleys
        mean_peak_db = np.sum(harm_vals, axis=1) / valid_counts
        mean_mid_db = np.sum(mid_vals, axis=1) / np.maximum(np.sum(self.mid_valid, axis=1), 1)
        contrast_db = np.maximum(0.0, mean_peak_db - mean_mid_db)

        # Fundamental must have real presence (prevents picking f0/2 sub-harmonic ghost)
        f0_present = np.clip(harm_vals[:, 0] / 8.0, 0.25, 1.0)
        raw_scores = (1.0 - np.exp(-contrast_db / 11.0)) * coverage * f0_present
        raw_scores = np.where(active_harmonics >= 3, raw_scores, raw_scores * 0.25)

        best_idx = int(np.argmax(raw_scores))
        best_score = float(np.clip(raw_scores[best_idx], 0.0, 1.0))
        best_f0 = float(self.f0_grid[best_idx])

        best_peaks = harm_vals[best_idx]
        max_peak = float(np.max(best_peaks)) if best_peaks.size else 1.0
        ratios = [
            round(float(v / max(max_peak, EPS)), 3) for v in best_peaks[: self.cfg.max_harmonics]
        ]
        return best_score, best_f0, ratios

    def cepstrum_pitch_score(self, power_spec: np.ndarray) -> tuple[float, float]:
        """Compute real-cepstrum periodicity score [0..1] across rotor quefrencies.

        Provides an independent time-domain periodicity check (queferency peak at
        tau = 1/f0) that corroborates spectral harmonic combs without GPU or ML.
        """
        log_mag = np.log(power_spec + EPS).astype(np.float64)
        cep = np.fft.irfft(log_mag, n=self.cfg.fft_size)
        q_min = max(4, int(self.cfg.sample_rate_hz / max(self.cfg.fundamental_max_hz, 50.0)))
        q_max = min(
            self.cfg.fft_size // 2 - 2,
            int(self.cfg.sample_rate_hz / max(self.cfg.fundamental_min_hz, 20.0)),
        )
        if q_max <= q_min + 2:
            return 0.0, 0.0

        band = np.abs(cep[q_min : q_max + 1])
        med = float(np.median(band))
        mad = float(np.median(np.abs(band - med)))
        peak_offset = int(np.argmax(band))
        peak_val = float(band[peak_offset])
        prominence = (peak_val - med) / max(1.4826 * mad, 1e-4)
        # Typical rotor comb gives prominence 7..25+; flat broadband noise gives 2..4
        score = float(np.clip((prominence - 4.0) / 10.0, 0.0, 1.0))
        best_q = q_min + peak_offset
        cep_f0 = float(self.cfg.sample_rate_hz) / float(best_q)
        return score, cep_f0


def is_mains_hum_frequency(f0_hz: float, tolerance_hz: float = 2.8) -> bool:
    """Return True if f0_hz sits on 50/60 Hz AC mains fundamental or 2nd harmonic (100/120 Hz)."""
    if f0_hz <= 0.0:
        return False
    return any(abs(f0_hz - mains) <= tolerance_hz for mains in (50.0, 60.0, 100.0, 120.0))


# Acoustic — Shift-tolerant uploaded sound profile similarity
# Matches live log-band envelope against stored profiles across +/- RPM shift lags.
def match_profile_envelope(
    live_env: np.ndarray,
    profile_env: np.ndarray,
    live_f0_hz: float,
    profile_f0_hz: float,
    live_tonality: float,
    rpm_tolerance_pct: float,
    log_band_step_ratio: float,
) -> float:
    """Compute shift-tolerant [0..1] similarity between live frame and uploaded profile."""
    if live_env.shape != profile_env.shape or live_env.size < 4:
        return 0.0

    # Zero-mean, unit-norm normalization makes matching invariant to loudness/distance
    a = live_env - float(np.mean(live_env))
    b = profile_env - float(np.mean(profile_env))
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a < 1.5 or norm_b < 1.5:
        return 0.0

    # Convert +/- RPM percentage shift into discrete log-frequency band lags
    tol = max(0.0, rpm_tolerance_pct) / 100.0
    max_lag = int(math.ceil(math.log(1.0 + tol) / max(math.log(log_band_step_ratio), 1e-3)))
    max_lag = min(max_lag, 4)

    best_cos = -1.0
    for lag in range(-max_lag, max_lag + 1):
        if lag == 0:
            sa, sb = a, b
        elif lag > 0:
            sa, sb = a[lag:], b[:-lag]
        else:
            sa, sb = a[:lag], b[-lag:]
        denom = float(np.linalg.norm(sa) * np.linalg.norm(sb)) + EPS
        cos = float(np.dot(sa, sb) / denom)
        if cos > best_cos:
            best_cos = cos

    env_sim = float(np.clip((best_cos + 0.15) / 1.15, 0.0, 1.0))

    # Fundamental frequency agreement (tolerates +/- rpm_tolerance_pct or octave match)
    f0_bonus = 0.5
    if profile_f0_hz > 20.0 and live_f0_hz > 20.0:
        ratio = live_f0_hz / profile_f0_hz
        best_rel_err = min(
            abs(ratio - 1.0),
            abs(ratio - 2.0) / 2.0 + 0.08,
            abs(ratio - 0.5) / 0.5 + 0.08,
        )
        allowed = max(tol + 0.08, 0.12)
        f0_bonus = float(np.clip(1.0 - (best_rel_err / (allowed * 2.0)), 0.0, 1.0))

    # Suppress flat broadband noise matching by gating on tonal energy
    tonality_gate = float(np.clip(live_tonality / 0.35, 0.25, 1.0))
    return float(np.clip((0.72 * env_sim + 0.28 * f0_bonus) * tonality_gate, 0.0, 1.0))
