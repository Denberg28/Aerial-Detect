"""Bounded audio and video capture workers with watchdogs and fault recovery.

Supports three offline source modes:
  - simulation: Built-in synthetic drone audio + sky video generator
  - live: Windows/cross-platform microphone (sounddevice/WASAPI) + webcam (OpenCV)
  - replay: Local .wav audio file and/or local video file (.mp4/.avi/.mkv)

All capture queues are bounded (drop-oldest) so slow CPUs never stall or OOM,
and device failures degrade gracefully with bounded exponential backoff retries.
"""

from __future__ import annotations

import platform
import queue
import threading
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from aerial_detect.acoustic.dsp import decode_wav_bytes
from aerial_detect.config import AcousticConfig, CaptureConfig, VisualConfig
from aerial_detect.models import SensorHealth
from aerial_detect.simulation import SyntheticScenarioGenerator


def _put_drop_oldest(q: queue.Queue, item: object) -> None:
    try:
        q.put_nowait(item)
    except queue.Full:
        try:
            q.get_nowait()
        except queue.Empty:
            pass
        try:
            q.put_nowait(item)
        except queue.Full:
            pass


# Capture — Bounded audio worker with WASAPI/PortAudio live capture and backoff recovery
class AudioCaptureWorker:
    """Produces mono float32 audio chunks in a background thread."""

    def __init__(
        self,
        capture_cfg: CaptureConfig,
        acoustic_cfg: AcousticConfig,
        sim: SyntheticScenarioGenerator,
        on_chunk: Callable[[np.ndarray, float], None],
    ) -> None:
        self.capture_cfg = capture_cfg
        self.acoustic_cfg = acoustic_cfg
        self._sim = sim
        self._on_chunk = on_chunk
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._health = SensorHealth.OFFLINE
        self._last_fresh_s: float = 0.0
        self._last_error: str = ""
        self._audio_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=8)

    @property
    def health(self) -> SensorHealth:
        if self._health in {SensorHealth.OK, SensorHealth.SIMULATED}:
            if (
                self._last_fresh_s > 0.0
                and (time.monotonic() - self._last_fresh_s) > self.capture_cfg.watchdog_timeout_s
            ):
                return SensorHealth.DEGRADED
        return self._health

    @property
    def last_error(self) -> str:
        return self._last_error

    def start(self) -> None:
        self.stop()
        self._stop_event.clear()
        self._last_error = ""
        self._last_fresh_s = time.monotonic()
        self._thread = threading.Thread(target=self._run, name="aerial-audio-capture", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
        self._health = SensorHealth.OFFLINE

    def _run(self) -> None:
        mode = self.capture_cfg.source_mode
        if mode == "simulation":
            self._run_simulation()
        elif mode == "replay":
            self._run_replay()
        else:
            self._run_live()

    def _run_simulation(self) -> None:
        self._health = SensorHealth.SIMULATED
        chunk_samples = self.acoustic_cfg.hop_size
        interval_s = float(chunk_samples) / float(self.acoustic_cfg.sample_rate_hz)
        next_tick = time.monotonic()
        while not self._stop_event.is_set():
            samples, _ = self._sim.next_audio_chunk(chunk_samples)
            self._last_fresh_s = time.monotonic()
            self._on_chunk(samples, self._last_fresh_s)
            next_tick += interval_s
            sleep_s = next_tick - time.monotonic()
            if sleep_s > 0:
                self._stop_event.wait(sleep_s)
            else:
                next_tick = time.monotonic()

    def _run_replay(self) -> None:
        path = Path(self.capture_cfg.audio_path) if self.capture_cfg.audio_path else None
        if path is None or not path.exists():
            self._health = SensorHealth.DEGRADED
            self._last_error = "Replay audio file not configured or missing"
            return
        try:
            samples, _ = decode_wav_bytes(
                path.read_bytes(),
                target_sample_rate=self.acoustic_cfg.sample_rate_hz,
                max_bytes=self.acoustic_cfg.max_upload_bytes * 4,
            )
        except Exception as exc:
            self._health = SensorHealth.DEGRADED
            self._last_error = f"Replay audio decode failed: {exc}"
            return

        self._health = SensorHealth.OK
        step = self.acoustic_cfg.hop_size
        interval_s = float(step) / float(self.acoustic_cfg.sample_rate_hz)
        cursor = 0
        while not self._stop_event.is_set():
            end = cursor + step
            if end > samples.size:
                cursor = 0
                end = min(step, samples.size)
            chunk = samples[cursor:end]
            cursor = end
            self._last_fresh_s = time.monotonic()
            self._on_chunk(chunk, self._last_fresh_s)
            self._stop_event.wait(interval_s)

    def _run_live(self) -> None:
        try:
            import sounddevice as sd
        except ImportError:
            self._health = SensorHealth.DEGRADED
            self._last_error = (
                "sounddevice is not installed; install with 'pip install aerial-detect[audio]'"
            )
            return

        attempts = 0
        backoff = self.capture_cfg.reconnect_base_s
        while not self._stop_event.is_set():
            try:

                def _callback(
                    indata: np.ndarray, frames: int, time_info: object, status: object
                ) -> None:
                    if status:
                        self._last_error = str(status)
                    mono = indata[:, 0].astype(np.float32, copy=True)
                    _put_drop_oldest(self._audio_queue, mono)

                with sd.InputStream(
                    samplerate=self.acoustic_cfg.sample_rate_hz,
                    channels=1,
                    dtype="float32",
                    blocksize=self.acoustic_cfg.hop_size,
                    device=self.capture_cfg.audio_device,
                    callback=_callback,
                ):
                    self._health = SensorHealth.OK
                    self._last_error = ""
                    attempts = 0
                    backoff = self.capture_cfg.reconnect_base_s
                    while not self._stop_event.is_set():
                        try:
                            chunk = self._audio_queue.get(timeout=0.5)
                        except queue.Empty:
                            continue
                        self._last_fresh_s = time.monotonic()
                        self._on_chunk(chunk, self._last_fresh_s)
            except Exception as exc:
                attempts += 1
                self._health = SensorHealth.DEGRADED
                self._last_error = f"Audio input error (attempt {attempts}): {exc}"
                if attempts >= self.capture_cfg.reconnect_max_attempts:
                    return
                self._stop_event.wait(backoff)
                backoff = min(self.capture_cfg.reconnect_max_s, backoff * 2.0)


# Capture — Bounded video worker with DirectShow/MSMF Windows support and backoff recovery
class VideoCaptureWorker:
    """Produces BGR video frames in a background thread."""

    def __init__(
        self,
        capture_cfg: CaptureConfig,
        visual_cfg: VisualConfig,
        sim: SyntheticScenarioGenerator,
        on_frame: Callable[[np.ndarray, float], None],
    ) -> None:
        self.capture_cfg = capture_cfg
        self.visual_cfg = visual_cfg
        self._sim = sim
        self._on_frame = on_frame
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._health = SensorHealth.OFFLINE
        self._last_fresh_s: float = 0.0
        self._last_error: str = ""

    @property
    def health(self) -> SensorHealth:
        if self._health in {SensorHealth.OK, SensorHealth.SIMULATED}:
            if (
                self._last_fresh_s > 0.0
                and (time.monotonic() - self._last_fresh_s) > self.capture_cfg.watchdog_timeout_s
            ):
                return SensorHealth.DEGRADED
        return self._health

    @property
    def last_error(self) -> str:
        return self._last_error

    def start(self) -> None:
        self.stop()
        self._stop_event.clear()
        self._last_error = ""
        self._last_fresh_s = time.monotonic()
        self._thread = threading.Thread(target=self._run, name="aerial-video-capture", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
        self._health = SensorHealth.OFFLINE

    def _run(self) -> None:
        mode = self.capture_cfg.source_mode
        if mode == "simulation":
            self._run_simulation()
        else:
            self._run_opencv(is_replay=(mode == "replay"))

    def _run_simulation(self) -> None:
        self._health = SensorHealth.SIMULATED
        interval_s = 1.0 / max(1.0, self.capture_cfg.target_fps)
        t0 = time.monotonic()
        next_tick = t0
        while not self._stop_event.is_set():
            now = time.monotonic()
            frame = self._sim.next_video_frame(now - t0)
            self._last_fresh_s = now
            self._on_frame(frame, now)
            next_tick += interval_s
            sleep_s = next_tick - time.monotonic()
            if sleep_s > 0:
                self._stop_event.wait(sleep_s)
            else:
                next_tick = time.monotonic()

    def _open_capture(self, is_replay: bool) -> cv2.VideoCapture:
        if is_replay or self.capture_cfg.video_path:
            return cv2.VideoCapture(self.capture_cfg.video_path)
        idx = self.capture_cfg.camera_index
        if platform.system() == "Windows":
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if cap.isOpened():
                return cap
            cap.release()
        return cv2.VideoCapture(idx)

    def _run_opencv(self, is_replay: bool) -> None:
        if is_replay and not self.capture_cfg.video_path:
            self._health = SensorHealth.DEGRADED
            self._last_error = "Replay video file path is not set"
            return

        attempts = 0
        backoff = self.capture_cfg.reconnect_base_s
        interval_s = 1.0 / max(1.0, self.capture_cfg.target_fps)

        while not self._stop_event.is_set():
            cap = self._open_capture(is_replay=is_replay)
            if not cap.isOpened():
                cap.release()
                attempts += 1
                self._health = SensorHealth.DEGRADED
                self._last_error = f"Unable to open video source (attempt {attempts})"
                if attempts >= self.capture_cfg.reconnect_max_attempts:
                    return
                self._stop_event.wait(backoff)
                backoff = min(self.capture_cfg.reconnect_max_s, backoff * 2.0)
                continue

            self._health = SensorHealth.OK
            self._last_error = ""
            attempts = 0
            backoff = self.capture_cfg.reconnect_base_s
            try:
                while not self._stop_event.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        if is_replay:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            continue
                        raise RuntimeError("Camera frame read returned empty")
                    self._last_fresh_s = time.monotonic()
                    self._on_frame(frame, self._last_fresh_s)
                    self._stop_event.wait(interval_s)
            except Exception as exc:
                attempts += 1
                self._health = SensorHealth.DEGRADED
                self._last_error = f"Video read error (attempt {attempts}): {exc}"
                if attempts >= self.capture_cfg.reconnect_max_attempts:
                    return
                self._stop_event.wait(backoff)
                backoff = min(self.capture_cfg.reconnect_max_s, backoff * 2.0)
            finally:
                cap.release()
