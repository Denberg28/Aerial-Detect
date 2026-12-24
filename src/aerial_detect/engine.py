"""Central MonitoringEngine owning pipeline state, snapshots, and lifecycle."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any

import cv2
import numpy as np

from aerial_detect.acoustic.detector import AcousticDetector
from aerial_detect.acoustic.profiles import SoundProfileStore
from aerial_detect.capture import AudioCaptureWorker, VideoCaptureWorker
from aerial_detect.config import AppConfig
from aerial_detect.fusion import FusionEngine
from aerial_detect.models import (
    AcousticResult,
    AlertLevel,
    ExclusionZone,
    FusionSnapshot,
    SensorHealth,
    SoundProfile,
    TrackInfo,
    VisualEnvironment,
)
from aerial_detect.simulation import (
    SyntheticScenarioGenerator,
    encode_wav_bytes,
    synthesize_drone_audio,
)
from aerial_detect.telemetry import TelemetrySink
from aerial_detect.visual.detector import VisualDetector
from aerial_detect.visual.environment import VisualEnvironmentAnalyzer
from aerial_detect.visual.tracker import MultiTargetTracker, annotate_frame


# Engine — Single authoritative owner of runtime state, frames, and telemetry snapshots
class MonitoringEngine:
    """Coordinates acoustic DSP, visual tracking, sensor fusion, and telemetry I/O."""

    def __init__(self, cfg: AppConfig, seed_demo_profile: bool = True) -> None:
        cfg.validate()
        self.cfg = cfg
        self._lock = threading.RLock()

        self.profile_store = SoundProfileStore(cfg.profiles_dir, cfg.acoustic)
        if seed_demo_profile and not self.profile_store.list_profiles():
            self._seed_default_simulation_profile()

        self.acoustic_detector = AcousticDetector(cfg.acoustic)
        self.visual_env = VisualEnvironmentAnalyzer(cfg.visual)
        self.visual_detector = VisualDetector(cfg.visual)
        self.tracker = MultiTargetTracker(cfg.tracker)
        self.fusion = FusionEngine(cfg.fusion)
        self.telemetry = TelemetrySink(cfg.telemetry, cfg.logs_dir, cfg.incidents_dir)

        self._sim = SyntheticScenarioGenerator(
            sample_rate_hz=cfg.acoustic.sample_rate_hz,
            width=cfg.visual.process_width,
            height=cfg.visual.process_height,
        )
        self._audio_worker: AudioCaptureWorker | None = None
        self._video_worker: VideoCaptureWorker | None = None

        self._exclusion_zones: list[ExclusionZone] = []
        self._last_acoustic: AcousticResult | None = None
        self._last_visual_env: VisualEnvironment | None = None
        self._last_tracks: list[TrackInfo] = []
        self._last_frame_gray: np.ndarray | None = None
        self._last_annotated_jpeg: bytes | None = None
        self._last_frame_time_s: float | None = None
        self._perf_audio_ms: float = 0.0
        self._perf_video_ms: float = 0.0
        self._seq: int = 0
        self._started_s: float = time.monotonic()
        self._calibrating_until_s: float = 0.0
        self._calibration_chunks: list[np.ndarray] = []
        self._events: deque[dict[str, Any]] = deque(maxlen=100)
        self._last_logged_alert: AlertLevel = AlertLevel.CLEAR
        self._latest_snapshot = self._build_snapshot(time.monotonic())

    def _seed_default_simulation_profile(self) -> None:
        """Create one local baseline reference profile so simulation/first-run works immediately."""
        demo_audio = synthesize_drone_audio(
            duration_s=2.0,
            sample_rate_hz=self.cfg.acoustic.sample_rate_hz,
            fundamental_hz=192.0,
            amplitude=0.30,
            noise_level=0.008,
            seed=99,
        )
        wav_bytes = encode_wav_bytes(demo_audio, self.cfg.acoustic.sample_rate_hz)
        self.profile_store.ingest_wav_bytes(
            wav_bytes=wav_bytes,
            name="Reference Quad 5-inch (Sim)",
            drone_class="fpv-quad",
            source_filename="reference_quad_5in.wav",
            notes="Built-in synthetic quadcopter reference profile for offline verification.",
        )

    def start(self) -> None:
        with self._lock:
            self.stop()
            self._started_s = time.monotonic()
            self._audio_worker = AudioCaptureWorker(
                capture_cfg=self.cfg.capture,
                acoustic_cfg=self.cfg.acoustic,
                sim=self._sim,
                on_chunk=self.ingest_audio_chunk,
            )
            self._video_worker = VideoCaptureWorker(
                capture_cfg=self.cfg.capture,
                visual_cfg=self.cfg.visual,
                sim=self._sim,
                on_frame=self.ingest_video_frame,
            )
            self._audio_worker.start()
            self._video_worker.start()

    def stop(self) -> None:
        with self._lock:
            if self._audio_worker is not None:
                self._audio_worker.stop()
                self._audio_worker = None
            if self._video_worker is not None:
                self._video_worker.stop()
                self._video_worker = None

    def close(self) -> None:
        self.stop()
        self.telemetry.close()

    def switch_source(
        self,
        source_mode: str,
        camera_index: int | None = None,
        video_path: str | None = None,
        audio_device: int | None = None,
        audio_path: str | None = None,
    ) -> dict[str, Any]:
        if source_mode not in {"simulation", "live", "replay"}:
            raise ValueError("source_mode must be 'simulation', 'live', or 'replay'")
        with self._lock:
            self.stop()
            self.cfg.capture.source_mode = source_mode
            if camera_index is not None:
                self.cfg.capture.camera_index = int(camera_index)
            if video_path is not None:
                self.cfg.capture.video_path = video_path
            if audio_device is not None:
                self.cfg.capture.audio_device = audio_device
            if audio_path is not None:
                self.cfg.capture.audio_path = audio_path
            self.acoustic_detector.reset()
            self.visual_env.reset()
            self.tracker.reset()
            self.fusion.reset()
            self._last_frame_time_s = None
            self.start()
            return self.status()

    # Audio — Chunk ingestion and 3-second ambient noise floor calibration
    def trigger_noise_calibration(self, duration_s: float = 3.0) -> None:
        with self._lock:
            self._calibration_chunks.clear()
            self._calibrating_until_s = time.monotonic() + max(0.5, min(duration_s, 10.0))

    def ingest_audio_chunk(
        self, samples: np.ndarray, timestamp_s: float | None = None
    ) -> AcousticResult | None:
        t_start = time.perf_counter()
        now = time.monotonic() if timestamp_s is None else timestamp_s
        with self._lock:
            if self._calibrating_until_s > 0.0:
                self._calibration_chunks.append(np.asarray(samples, dtype=np.float32).copy())
                if now >= self._calibrating_until_s:
                    joined = np.concatenate(self._calibration_chunks)
                    if joined.size >= self.cfg.acoustic.fft_size:
                        ambient = self.acoustic_detector.calibrate_noise(joined)
                        self._record_event(
                            "CALIBRATION", f"Ambient noise calibrated to {ambient:.1f} dBFS"
                        )
                    self._calibration_chunks.clear()
                    self._calibrating_until_s = 0.0

            profiles = self.profile_store.list_profiles(enabled_only=True)
            results = self.acoustic_detector.process_chunk(samples, profiles, timestamp_s=now)
            self._perf_audio_ms = (time.perf_counter() - t_start) * 1000.0
            if results:
                self._last_acoustic = results[-1]
                self._refresh_snapshot(now)
                return self._last_acoustic
            return None

    # Visual — Frame ingestion, tracking, Click-to-Lock, and exclusion zones
    def ingest_video_frame(
        self, frame_bgr: np.ndarray, timestamp_s: float | None = None
    ) -> FusionSnapshot:
        t_start = time.perf_counter()
        now = time.monotonic() if timestamp_s is None else timestamp_s
        with self._lock:
            prepared = self.visual_env.prepare_frame(frame_bgr)
            h, w = prepared.shape[:2]
            excl_mask = self.visual_env.build_exclusion_mask(w, h, self._exclusion_zones)
            env, gray, aligned_prev, valid_mask = self.visual_env.analyze(prepared)

            dt = (
                1.0 / max(1.0, self.cfg.capture.target_fps)
                if self._last_frame_time_s is None
                else max(0.005, min(0.5, now - self._last_frame_time_s))
            )
            self._last_frame_time_s = now
            self._last_frame_gray = gray

            detections = self.visual_detector.detect(
                frame_bgr=prepared,
                gray=gray,
                aligned_prev_gray=aligned_prev,
                valid_mask=valid_mask,
                exclusion_mask=excl_mask,
                env=env,
                acoustic_cue_active=self.fusion.acoustic_warm,
            )
            tracks = self.tracker.update(
                frame_bgr=prepared,
                gray=gray,
                aligned_prev_gray=aligned_prev,
                exclusion_mask=excl_mask,
                detections=detections,
                detector=self.visual_detector,
                dt=dt,
            )

            self._last_visual_env = env
            self._last_tracks = tracks
            self._perf_video_ms = (time.perf_counter() - t_start) * 1000.0
            snap = self._refresh_snapshot(now)

            annotated = annotate_frame(
                frame_bgr=prepared,
                tracks=tracks,
                exclusion_zones=self._exclusion_zones,
                env=env,
                alert_level=snap.alert_level.value,
            )
            ok, encoded = cv2.imencode(
                ".jpg",
                annotated,
                [int(cv2.IMWRITE_JPEG_QUALITY), int(self.cfg.server.jpeg_quality)],
            )
            if ok:
                jpeg_bytes = encoded.tobytes()
                self._last_annotated_jpeg = jpeg_bytes
                saved_path = self.telemetry.maybe_save_incident(snap, jpeg_bytes)
                if saved_path is not None:
                    self._record_event("INCIDENT", f"Saved evidence snapshot {saved_path.name}")
            return snap

    def set_exclusion_zones(self, zones: Sequence[ExclusionZone]) -> list[ExclusionZone]:
        with self._lock:
            self._exclusion_zones = [z.clamped() for z in zones if z.w > 0.01 and z.h > 0.01]
            self._record_event(
                "EXCLUSION", f"Updated visual exclusion zones ({len(self._exclusion_zones)} active)"
            )
            return list(self._exclusion_zones)

    def get_exclusion_zones(self) -> list[ExclusionZone]:
        with self._lock:
            return list(self._exclusion_zones)

    def lock_normalized_bbox(self, x: float, y: float, w: float, h: float) -> TrackInfo:
        """Lock onto a normalized [0..1] ROI box drawn by the operator on the dashboard."""
        with self._lock:
            if self._last_frame_gray is None:
                raise RuntimeError("No video frame available yet to lock onto")
            fh, fw = self._last_frame_gray.shape[:2]
            bbox = (x * fw, y * fh, w * fw, h * fh)
            info = self.tracker.lock_target(self._last_frame_gray, bbox)
            self._record_event("LOCK", f"Manual visual lock engaged (track T{info.track_id})")
            return info

    def clear_manual_lock(self) -> int:
        with self._lock:
            removed = self.tracker.clear_lock()
            if removed:
                self._record_event("LOCK", "Manual visual lock cleared")
            return removed

    # Profiles — Delegated thread-safe sound profile management
    def list_profiles(self) -> list[SoundProfile]:
        with self._lock:
            return self.profile_store.list_profiles()

    def upload_profile(
        self,
        wav_bytes: bytes,
        name: str,
        drone_class: str = "multirotor",
        filename: str = "upload.wav",
        notes: str = "",
        profile_role: str = "target",
    ) -> SoundProfile:
        with self._lock:
            prof = self.profile_store.ingest_wav_bytes(
                wav_bytes=wav_bytes,
                name=name,
                drone_class=drone_class,
                source_filename=filename,
                notes=notes,
                profile_role=profile_role,
            )
            self._record_event(
                "PROFILE",
                f"Added {prof.profile_role} profile '{prof.name}' "
                f"(f0={prof.fundamental_hz:.1f} Hz, {prof.duration_s:.1f}s)",
            )
            return prof

    def toggle_profile(self, profile_id: str, enabled: bool) -> SoundProfile:
        with self._lock:
            return self.profile_store.set_enabled(profile_id, enabled)

    def delete_profile(self, profile_id: str) -> bool:
        with self._lock:
            deleted = self.profile_store.delete(profile_id)
            if deleted:
                self._record_event("PROFILE", f"Deleted sound profile '{profile_id}'")
            return deleted

    def list_incidents(self) -> list[dict[str, Any]]:
        with self._lock:
            return self.telemetry.list_incidents()

    # Readouts — Snapshots, annotated JPEG frame, status, and event history
    def latest_telemetry(self) -> dict[str, Any]:
        with self._lock:
            return self._latest_snapshot.to_telemetry_dict()

    def latest_jpeg(self) -> bytes | None:
        with self._lock:
            return self._last_annotated_jpeg

    def recent_events(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._events)

    def status(self) -> dict[str, Any]:
        with self._lock:
            audio_h = self._audio_worker.health if self._audio_worker else SensorHealth.OFFLINE
            video_h = self._video_worker.health if self._video_worker else SensorHealth.OFFLINE
            return {
                "source_mode": self.cfg.capture.source_mode,
                "uptime_s": round(time.monotonic() - self._started_s, 1),
                "sensor_health": {
                    "audio": audio_h.value,
                    "video": video_h.value,
                },
                "sensor_errors": {
                    "audio": self._audio_worker.last_error if self._audio_worker else "",
                    "video": self._video_worker.last_error if self._video_worker else "",
                },
                "calibrating_noise": self._calibrating_until_s > 0.0,
                "profile_count": len(self.profile_store.list_profiles()),
                "exclusion_zone_count": len(self._exclusion_zones),
                "udp_enabled": self.cfg.telemetry.udp_enabled,
                "udp_packets_sent": self.telemetry.packets_sent,
                "cot_enabled": self.cfg.telemetry.cot_enabled,
                "cot_packets_sent": self.telemetry.cot_packets_sent,
                "incidents_saved": self.telemetry.incidents_saved,
            }

    def _build_snapshot(self, now_s: float) -> FusionSnapshot:
        alert, score, reason, active_count = self.fusion.update(
            now_s=now_s,
            acoustic=self._last_acoustic,
            tracks=self._last_tracks,
        )
        audio_h = self._audio_worker.health if self._audio_worker else SensorHealth.OFFLINE
        video_h = self._video_worker.health if self._video_worker else SensorHealth.OFFLINE
        self._seq += 1
        return FusionSnapshot(
            seq=self._seq,
            timestamp_utc=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            monotonic_s=now_s - self._started_s,
            alert_level=alert,
            threat_score=score,
            reason=reason,
            audio_health=audio_h,
            video_health=video_h,
            source_mode=self.cfg.capture.source_mode,
            acoustic=self._last_acoustic,
            visual_env=self._last_visual_env,
            tracks=list(self._last_tracks),
            active_track_count=active_count,
            processing_ms_audio=self._perf_audio_ms,
            processing_ms_video=self._perf_video_ms,
        )

    def _refresh_snapshot(self, now_s: float) -> FusionSnapshot:
        snap = self._build_snapshot(now_s)
        self._latest_snapshot = snap
        self.telemetry.emit(snap)
        if snap.alert_level != self._last_logged_alert:
            self._record_event(snap.alert_level.value, snap.reason)
            self._last_logged_alert = snap.alert_level
        return snap

    def _record_event(self, kind: str, message: str) -> None:
        self._events.appendleft(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "kind": kind,
                "message": message,
            }
        )
