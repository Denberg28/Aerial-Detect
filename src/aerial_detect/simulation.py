"""Deterministic synthetic drone audio and visual scenario generator.

Used for offline out-of-the-box simulation mode and reproducible automated tests
covering acoustic profile matching, hover persistence, wind rejection, camera
shake stabilization, occlusion coasting, and sensor fusion.
"""

from __future__ import annotations

import io
import math

import cv2
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt


# Simulation — Realistic rotor harmonic-comb + noise audio synthesis
def synthesize_drone_audio(
    duration_s: float,
    sample_rate_hz: int = 16000,
    fundamental_hz: float = 185.0,
    amplitude: float = 0.28,
    noise_level: float = 0.015,
    rpm_mod_hz: float = 0.35,
    rpm_mod_depth: float = 0.015,
    seed: int = 42,
) -> np.ndarray:
    """Generate a synthetic multirotor acoustic signature with rich harmonic comb."""
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * sample_rate_hz))
    t = np.arange(n, dtype=np.float64) / float(sample_rate_hz)

    # Subtle instantaneous frequency modulation mimics real flight controller motor corrections
    phase_base = (
        2.0
        * math.pi
        * (
            fundamental_hz * t
            + (fundamental_hz * rpm_mod_depth / max(rpm_mod_hz, 0.05))
            * np.sin(2.0 * math.pi * rpm_mod_hz * t)
        )
    )

    harmonic_weights = [1.0, 0.78, 0.62, 0.48, 0.36, 0.25, 0.16]
    sig = np.zeros(n, dtype=np.float64)
    for idx, w in enumerate(harmonic_weights, start=1):
        # Small detuning on a second rotor pair creates realistic quadcopter beating
        sig += w * np.sin(idx * phase_base)
        sig += (w * 0.42) * np.sin(idx * (phase_base * 1.012 + 0.7))

    sig = sig / max(float(np.max(np.abs(sig))), 1e-6) * amplitude
    if noise_level > 0.0:
        sig += rng.normal(0.0, noise_level, size=n)

    return np.clip(sig, -0.95, 0.95).astype(np.float32)


def synthesize_wind_noise(
    duration_s: float,
    sample_rate_hz: int = 16000,
    amplitude: float = 0.25,
    seed: int = 7,
) -> np.ndarray:
    """Generate strong low-frequency (<90 Hz) wind rumble + broadband hiss."""
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * sample_rate_hz))
    white = rng.normal(0.0, 1.0, size=n)
    lp_sos = butter(3, 85.0 / (sample_rate_hz * 0.5), btype="lowpass", output="sos")
    rumble = sosfilt(lp_sos, white)
    rumble = rumble / max(float(np.std(rumble)), 1e-6) * amplitude
    hiss = white * (amplitude * 0.12)
    return np.clip(rumble + hiss, -0.92, 0.92).astype(np.float32)


def synthesize_ambient_noise(
    duration_s: float,
    sample_rate_hz: int = 16000,
    amplitude: float = 0.008,
    seed: int = 11,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * sample_rate_hz))
    return rng.normal(0.0, amplitude, size=n).astype(np.float32)


def encode_wav_bytes(samples: np.ndarray, sample_rate_hz: int = 16000) -> bytes:
    """Encode float32 [-1, 1] mono audio into standard 16-bit PCM WAV bytes."""
    pcm16 = np.clip(np.asarray(samples, dtype=np.float32) * 32767.0, -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    wavfile.write(buf, sample_rate_hz, pcm16)
    return buf.getvalue()


# Simulation — Synthetic sky + moving drone video frame renderer
def render_sky_frame(
    width: int = 640,
    height: int = 360,
    target_xy: tuple[float, float] | None = None,
    target_radius: int = 7,
    night_mode: bool = False,
    camera_shift_xy: tuple[float, float] = (0.0, 0.0),
    cloud_offset_x: float = 0.0,
) -> np.ndarray:
    """Render a deterministic sky/horizon scene with an optional small aerial drone."""
    y_grad = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    if night_mode:
        b = 28.0 + 14.0 * y_grad
        g = 20.0 + 10.0 * y_grad
        r = 16.0 + 8.0 * y_grad
    else:
        b = 210.0 - 25.0 * y_grad
        g = 175.0 - 10.0 * y_grad
        r = 135.0 + 25.0 * y_grad

    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:, :, 0] = np.clip(b, 0, 255).astype(np.uint8)
    frame[:, :, 1] = np.clip(g, 0, 255).astype(np.uint8)
    frame[:, :, 2] = np.clip(r, 0, 255).astype(np.uint8)

    # Soft distant cloud bands + subtle horizon treeline strip at bottom 15%
    sx, sy = camera_shift_xy
    cx1 = int((180 + cloud_offset_x + sx) % (width + 120)) - 60
    cx2 = int((470 + cloud_offset_x * 0.7 + sx) % (width + 120)) - 60
    cloud_color = (42, 36, 34) if night_mode else (228, 224, 218)
    cv2.ellipse(frame, (cx1, int(92 + sy)), (75, 20), 0, 0, 360, cloud_color, -1)
    cv2.ellipse(frame, (cx2, int(130 + sy)), (90, 24), 0, 0, 360, cloud_color, -1)

    horizon_y = int(height * 0.85 + sy)
    if 0 <= horizon_y < height:
        ground_color = (18, 24, 18) if night_mode else (58, 86, 62)
        frame[horizon_y:, :] = ground_color

    if target_xy is not None:
        tx = int(round(target_xy[0] + sx))
        ty = int(round(target_xy[1] + sy))
        if 0 <= tx < width and 0 <= ty < height:
            body_color = (220, 240, 255) if night_mode else (26, 28, 32)
            # Quadcopter silhouette: central fuselage + arms + tiny nav light
            cv2.circle(frame, (tx, ty), max(3, target_radius // 2), body_color, -1)
            arm = max(5, target_radius)
            cv2.line(frame, (tx - arm, ty - 2), (tx + arm, ty + 2), body_color, 2)
            cv2.line(frame, (tx - arm, ty + 2), (tx + arm, ty - 2), body_color, 2)
            if night_mode:
                cv2.circle(frame, (tx + 2, ty), 2, (40, 40, 255), -1)

    return frame


class SyntheticScenarioGenerator:
    """Continuous looping simulator producing synchronized audio chunks and sky frames.

    Cycles cleanly through:
      0..4s   : Quiet ambient sky (verifies CLEAR baseline)
      4..14s  : Drone flyby + hover with acoustic harmonic comb & visual target (FUSED_CONFIRMED)
      14..16s : Brief visual cloud occlusion while hovering (tests COASTING + acoustic hold)
      16..20s : Drone exits scene (tests honest LOST + return to CLEAR)
    """

    def __init__(self, sample_rate_hz: int = 16000, width: int = 640, height: int = 360) -> None:
        self.sample_rate_hz = sample_rate_hz
        self.width = width
        self.height = height
        self._sample_cursor = 0
        self._cycle_s = 20.0
        self._rng = np.random.default_rng(101)
        self._drone_f0 = 192.0

    def next_audio_chunk(self, num_samples: int) -> tuple[np.ndarray, float]:
        t0 = float(self._sample_cursor) / float(self.sample_rate_hz)
        idx = np.arange(num_samples, dtype=np.float64)
        t = (self._sample_cursor + idx) / float(self.sample_rate_hz)
        self._sample_cursor += num_samples

        phase_t = np.mod(t, self._cycle_s)
        drone_active = (phase_t >= 4.0) & (phase_t < 16.5)

        sig = self._rng.normal(0.0, 0.009, size=num_samples)
        if np.any(drone_active):
            phase_base = 2.0 * math.pi * self._drone_f0 * t
            rotor = (
                1.0 * np.sin(phase_base)
                + 0.75 * np.sin(2.0 * phase_base)
                + 0.58 * np.sin(3.0 * phase_base)
                + 0.44 * np.sin(4.0 * phase_base)
                + 0.30 * np.sin(5.0 * phase_base)
                + 0.20 * np.sin(6.0 * phase_base)
            )
            rotor = rotor / 3.2 * 0.26
            sig += np.where(drone_active, rotor, 0.0)

        return np.clip(sig, -0.95, 0.95).astype(np.float32), t0

    def next_video_frame(self, elapsed_s: float) -> np.ndarray:
        phase = elapsed_s % self._cycle_s
        target_xy: tuple[float, float] | None = None
        if 4.0 <= phase < 14.0:
            prog = (phase - 4.0) / 10.0
            tx = 90.0 + prog * (self.width - 180.0)
            ty = 135.0 + 38.0 * math.sin(prog * math.pi * 2.0)
            target_xy = (tx, ty)
        elif 14.0 <= phase < 15.2:
            # Brief occlusion window (tests honest COASTING)
            target_xy = None
        elif 15.2 <= phase < 16.5:
            # Re-emerges briefly before exiting
            prog = (phase - 15.2) / 1.3
            target_xy = (self.width - 90.0 + prog * 60.0, 135.0 - prog * 20.0)

        return render_sky_frame(
            width=self.width,
            height=self.height,
            target_xy=target_xy,
            target_radius=8,
            cloud_offset_x=elapsed_s * 1.5,
        )
