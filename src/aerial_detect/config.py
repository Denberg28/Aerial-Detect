"""Authoritative configuration schema and defaults for Aerial Detect.

Every tunable DSP, visual, tracking, fusion, telemetry, and server setting is
defined once here with explicit units and bounds. Keep docs/CODE_EDIT_GUIDE.md
synchronized when changing parameter names or defaults.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


# Acoustic — DSP, harmonic comb, profile matching, and audio environment limits
# Edit these values to tune microphone framing, RPM shift tolerance, and wind rejection.
@dataclass
class AcousticConfig:
    sample_rate_hz: int = 16000  # Hz; 16 kHz covers 0..8 kHz rotor harmonics cleanly
    fft_size: int = 2048  # samples; 7.8125 Hz bin spacing at 16 kHz (VolAnti-inspired)
    hop_size: int = 512  # samples; 32 ms frame hop at 16 kHz
    highpass_hz: float = 70.0  # Hz; rejects sub-70 Hz rumble/handling/wind
    band_low_hz: float = 80.0  # Hz; lower bound of rotor harmonic search
    band_high_hz: float = 5500.0  # Hz; upper bound of rotor acoustic signature
    fundamental_min_hz: float = 75.0  # Hz; minimum blade-passing fundamental (f0)
    fundamental_max_hz: float = 520.0  # Hz; maximum blade-passing fundamental (f0)
    max_harmonics: int = 7  # number of integer harmonics scored in the comb
    n_log_bands: int = 32  # log-spaced spectral envelope bands for profile matching
    rpm_shift_tolerance_pct: float = 15.0  # +/- % Doppler/throttle pitch shift tolerance
    profile_match_threshold: float = 0.65  # 0..1 combined similarity threshold for uploaded profile
    comb_threshold: float = 0.56  # 0..1 harmonic comb score threshold for generic rotor detection
    min_snr_db: float = 4.5  # dB above ambient floor (or tonal crest) required to trigger
    noise_ema_alpha: float = 0.02  # 0..1 slow ambient noise floor tracking rate
    wind_ratio_threshold: float = 0.52  # 0..1 ratio of low-freq (<95 Hz) to total energy
    clip_threshold: float = 0.96  # 0..1 peak sample amplitude triggering impulse/clip gate
    sustain_frames: int = 3  # consecutive positive frames (~96 ms) to confirm acoustic cue
    enable_mains_hum_guard: bool = True  # reject ultra-steady 50/60 Hz & 100/120 Hz power hum
    mains_hum_tolerance_hz: float = 2.8  # Hz band around 50/60/100/120 Hz considered mains hum
    mains_hum_max_jitter_hz: float = 0.9  # Hz std below which a mains-band tone is rejected as hum
    cepstrum_weight: float = 0.20  # 0..1 cepstral periodicity corroboration blend in comb score
    ignore_match_threshold: float = 0.70  # 0..1 match floor for "ignore" nuisance profiles
    doppler_window_frames: int = 12  # frames (~384 ms) used to estimate f0 Doppler slope
    max_upload_bytes: int = 25 * 1024 * 1024  # 25 MB upload limit for .wav sound profiles


# Visual — Scene analysis, stabilization, and CPU blob detector parameters
# Edit min/max blob area (px^2) and mad_k to trade small-target sensitivity vs clutter.
@dataclass
class VisualConfig:
    process_width: int = 640  # px; internal working frame width for fast CPU processing
    process_height: int = 360  # px; internal working frame height
    stabilize_camera: bool = True  # align consecutive frames via phase correlation
    shake_suppress_px: float = 6.0  # px global shift above which motion blobs are suppressed
    auto_sky_prior: bool = True  # estimate horizon row to down-weight ground clutter
    ground_confidence_scale: float = 0.72  # confidence multiplier for detections below horizon
    tophat_kernel_px: int = 25  # odd px; morphological top-hat kernel for small-target contrast
    mad_k: float = 3.2  # MAD threshold multiplier for adaptive sky/night detection
    abs_contrast_floor: float = 16.0  # 0..255 absolute response floor above background
    motion_threshold: float = 14.0  # 0..255 stabilized frame-difference intensity floor
    min_blob_area_px: float = 12.0  # px^2; minimum candidate target area (captures distant drones)
    max_blob_area_px: float = 6400.0  # px^2; maximum candidate area before rejecting huge clutter
    max_aspect_ratio: float = 4.0  # max bbox width/height or height/width ratio
    min_extent: float = 0.14  # min contour area / bbox area ratio
    top_k_detections: int = 8  # max detections per frame passed to tracker
    dark_scene_luma: float = 55.0  # 0..255 mean luma below which scene is classified NIGHT
    high_clutter_edge_ratio: float = 0.16  # 0..1 edge pixel fraction indicating high clutter


# Visual — Multi-target Kalman filter, NCC correlation verification, and coasting rules
# Edit max_coast_frames and ncc_min_score to control track persistence vs lost honesty.
@dataclass
class TrackerConfig:
    n_init_hits: int = 3  # consecutive detections to promote TENTATIVE -> CONFIRMED
    max_coast_frames: int = 12  # max missed frames while COASTING before honest LOST
    dist_gate_px: float = 28.0  # px base center-distance association gate
    speed_gate_mult: float = 2.0  # multiplies per-frame speed to widen gate for fast maneuvers
    kalman_q_pos: float = 4.0  # process noise for position (higher = tracks abrupt turns faster)
    kalman_q_vel: float = 18.0  # process noise for velocity
    kalman_r_meas: float = 1.5  # measurement noise variance
    ncc_min_score: float = 0.72  # 0..1 normalized cross-correlation floor for template reacquire
    ncc_search_pad_px: int = 28  # px padding around Kalman prediction for template search
    enable_lk_flow_assist: bool = True  # sparse Lucas-Kanade optical flow assist for slow/hover
    enable_roi_rescue: bool = True  # relaxed local blob search when confirmed track goes blind
    crossing_coast_px: float = 14.0  # px proximity within which crossing tracks coast to avoid swap
    trail_length: int = 30  # history points stored per track for UI trajectory overlay


# Fusion — Multi-modal alert hysteresis and threat weighting
# Edit hold durations (seconds) to smooth intermittent acoustic or visual dropouts.
@dataclass
class FusionConfig:
    acoustic_hold_s: float = 2.5  # seconds acoustic cue remains warm after last positive frame
    visual_hold_s: float = 1.5  # seconds visual track stays warm in fusion scoring
    acoustic_weight: float = 0.45  # 0..1 weight in fused threat score
    visual_weight: float = 0.55  # 0..1 weight in fused threat score
    fused_bonus: float = 0.15  # confidence boost when both acoustic and visual concur
    fused_alert_threshold: float = 0.65  # 0..1 threat score for FUSED_CONFIRMED elevation
    bio_visual_penalty: float = 0.70  # multiplier for erratic bio/bird-like visual-only tracks


# Telemetry — Inter-system UDP output, CoT/ATAK XML, and bounded local logging/snapshots
# Keep udp_host/cot_host at 127.0.0.1 unless LAN inter-system export is intentionally configured.
@dataclass
class TelemetryConfig:
    udp_enabled: bool = False  # disabled by default; enable for inter-system JSON consumers
    udp_host: str = "127.0.0.1"  # target IPv4 address for UDP JSON packets
    udp_port: int = 9750  # target UDP port
    cot_enabled: bool = False  # optional Cursor-on-Target (ATAK/WinTAK) XML over UDP
    cot_host: str = "127.0.0.1"  # target IPv4 address for CoT XML packets
    cot_port: int = 4242  # standard CoT UDP port (4242 or 6969)
    sensor_callsign: str = "AERIAL-DETECT-01"  # callsign/UID prefix in CoT events
    sensor_lat: float = 0.0  # local sensor latitude (decimal degrees) for CoT origin
    sensor_lon: float = 0.0  # local sensor longitude (decimal degrees) for CoT origin
    incident_snapshots_enabled: bool = True  # save annotated JPEG + JSON on FUSED_CONFIRMED
    incident_min_interval_s: float = 10.0  # minimum seconds between saved incident snapshots
    max_incident_snapshots: int = 50  # bounded ring on disk; oldest snapshots pruned automatically
    log_enabled: bool = True  # write rotating local NDJSON alert/event log
    log_max_bytes: int = 5 * 1024 * 1024  # 5 MB per log file before rotation
    log_backup_count: int = 3  # rotated backup files retained on disk


# Capture — Hardware device indices, reconnect backoff, and stale-stream watchdogs
# Edit watchdog_timeout_s to adjust how quickly frozen camera/mic feeds trigger DEGRADED.
@dataclass
class CaptureConfig:
    source_mode: str = "simulation"  # "simulation" | "live" | "replay"
    camera_index: int = 0  # Windows DirectShow/MSMF camera index (or RTSP URL in video_path)
    video_path: str = ""  # optional video file or RTSP URL for replay/network cameras
    audio_device: int | None = None  # PortAudio/WASAPI input device index (None = system default)
    audio_path: str = ""  # optional .wav file for offline replay
    target_fps: float = 20.0  # Hz processing cadence for video frames
    watchdog_timeout_s: float = 2.5  # seconds without fresh data before marking sensor DEGRADED
    reconnect_base_s: float = 1.0  # initial reconnect backoff delay (seconds)
    reconnect_max_s: float = 10.0  # maximum reconnect backoff delay (seconds)
    reconnect_max_attempts: int = 20  # bounded retries before holding DEGRADED until manual reset


# Server — Local offline dashboard HTTP/WebSocket host, port, and streaming bounds
# Keep host at 127.0.0.1 for local-only security unless trusted LAN access is required.
@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8765
    video_fps_limit: float = 15.0  # max MJPEG output FPS to keep UI lightweight on laptops
    jpeg_quality: int = 75  # 1..100 MJPEG compression quality
    ws_hz: float = 10.0  # WebSocket telemetry push rate (Hz)
    open_browser: bool = True  # automatically open local dashboard on interactive launch


@dataclass
class AppConfig:
    """Root application configuration combining all subsystem sections."""

    data_dir: str = "data"
    acoustic: AcousticConfig = field(default_factory=AcousticConfig)
    visual: VisualConfig = field(default_factory=VisualConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    telemetry: TelemetryConfig = field(default_factory=TelemetryConfig)
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    server: ServerConfig = field(default_factory=ServerConfig)

    @property
    def profiles_dir(self) -> Path:
        return Path(self.data_dir) / "profiles"

    @property
    def logs_dir(self) -> Path:
        return Path(self.data_dir) / "logs"

    @property
    def incidents_dir(self) -> Path:
        return Path(self.data_dir) / "incidents"

    def validate(self) -> None:
        """Validate safety, signal-processing, and resource bounds."""
        if self.acoustic.sample_rate_hz < 8000 or self.acoustic.sample_rate_hz > 96000:
            raise ValueError("acoustic.sample_rate_hz must be between 8000 and 96000")
        if (
            self.acoustic.fft_size & (self.acoustic.fft_size - 1) != 0
            or self.acoustic.fft_size < 256
        ):
            raise ValueError("acoustic.fft_size must be a power of two >= 256")
        if self.acoustic.hop_size <= 0 or self.acoustic.hop_size > self.acoustic.fft_size:
            raise ValueError("acoustic.hop_size must be in (0, fft_size]")
        if self.visual.tophat_kernel_px < 3 or self.visual.tophat_kernel_px % 2 == 0:
            raise ValueError("visual.tophat_kernel_px must be an odd integer >= 3")
        if (
            self.visual.min_blob_area_px <= 0
            or self.visual.max_blob_area_px <= self.visual.min_blob_area_px
        ):
            raise ValueError("visual blob area bounds must satisfy 0 < min < max")
        if self.tracker.n_init_hits < 1 or self.tracker.max_coast_frames < 1:
            raise ValueError("tracker.n_init_hits and max_coast_frames must be >= 1")
        if not (1 <= self.server.port <= 65535):
            raise ValueError("server.port must be in 1..65535")
        if not (1 <= self.telemetry.udp_port <= 65535):
            raise ValueError("telemetry.udp_port must be in 1..65535")
        if not (1 <= self.telemetry.cot_port <= 65535):
            raise ValueError("telemetry.cot_port must be in 1..65535")
        if self.capture.source_mode not in {"simulation", "live", "replay"}:
            raise ValueError("capture.source_mode must be 'simulation', 'live', or 'replay'")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        self.validate()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> AppConfig:
        """Load JSON configuration, merging safely over authoritative defaults."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Configuration root must be a JSON object")
        cfg = cls(
            data_dir=str(raw.get("data_dir", cls.data_dir)),
            acoustic=_merge_section(AcousticConfig, raw.get("acoustic")),
            visual=_merge_section(VisualConfig, raw.get("visual")),
            tracker=_merge_section(TrackerConfig, raw.get("tracker")),
            fusion=_merge_section(FusionConfig, raw.get("fusion")),
            telemetry=_merge_section(TelemetryConfig, raw.get("telemetry")),
            capture=_merge_section(CaptureConfig, raw.get("capture")),
            server=_merge_section(ServerConfig, raw.get("server")),
        )
        cfg.validate()
        return cfg


def _merge_section(section_cls: type[Any], override: Any) -> Any:
    base = section_cls()
    if not isinstance(override, dict):
        return base
    valid_keys = {k for k in asdict(base)}
    filtered = {k: v for k, v in override.items() if k in valid_keys}
    return section_cls(**filtered)
