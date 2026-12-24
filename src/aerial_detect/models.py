"""Core domain models and serialization schemas for Aerial Detect."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

from aerial_detect import SCHEMA_VERSION


# Domain — Shared enumerations for alert levels, track states, and sensor health
class AlertLevel(str, Enum):
    CLEAR = "CLEAR"
    ACOUSTIC_CUE = "ACOUSTIC_CUE"
    VISUAL_TRACK = "VISUAL_TRACK"
    FUSED_CONFIRMED = "FUSED_CONFIRMED"


class TrackState(str, Enum):
    TENTATIVE = "TENTATIVE"
    CONFIRMED = "CONFIRMED"
    COASTING = "COASTING"
    LOST = "LOST"


class SensorHealth(str, Enum):
    OK = "OK"
    SIMULATED = "SIMULATED"
    DEGRADED = "DEGRADED"
    OFFLINE = "OFFLINE"


class AudioEnvironmentStatus(str, Enum):
    QUIET = "QUIET"
    MODERATE = "MODERATE"
    NOISY = "NOISY"
    WINDY_DEGRADED = "WINDY_DEGRADED"
    CLIPPING = "CLIPPING"


class SceneLighting(str, Enum):
    DAYLIGHT = "DAYLIGHT"
    OVERCAST = "OVERCAST"
    NIGHT = "NIGHT"


# Acoustic — Sound profile and per-frame DSP output structures
@dataclass
class SoundProfile:
    profile_id: str
    name: str
    drone_class: str
    sample_rate_hz: int
    duration_s: float
    fundamental_hz: float
    harmonic_ratios: list[float]
    log_band_envelope: list[float]
    spectral_centroid_hz: float
    tonality: float
    profile_role: str = "target"  # "target" (drone alert) | "ignore" (nuisance suppression)
    enabled: bool = True
    created_utc: str = ""
    source_filename: str = ""
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SoundProfile:
        role = str(data.get("profile_role", "target")).lower()
        if role not in {"target", "ignore"}:
            role = "target"
        return cls(
            profile_id=str(data["profile_id"]),
            name=str(data["name"]),
            drone_class=str(data.get("drone_class", "custom")),
            sample_rate_hz=int(data["sample_rate_hz"]),
            duration_s=float(data["duration_s"]),
            fundamental_hz=float(data["fundamental_hz"]),
            harmonic_ratios=[float(v) for v in data.get("harmonic_ratios", [])],
            log_band_envelope=[float(v) for v in data["log_band_envelope"]],
            spectral_centroid_hz=float(data.get("spectral_centroid_hz", 0.0)),
            tonality=float(data.get("tonality", 0.0)),
            profile_role=role,
            enabled=bool(data.get("enabled", True)),
            created_utc=str(data.get("created_utc", "")),
            source_filename=str(data.get("source_filename", "")),
            notes=str(data.get("notes", "")),
        )


@dataclass
class AcousticResult:
    timestamp_s: float
    detected: bool
    score: float
    comb_score: float
    hover_comb_score: float
    profile_score: float
    matched_profile_id: str | None
    matched_profile_name: str | None
    fundamental_hz: float
    snr_db: float
    ambient_dbfs: float
    signal_dbfs: float
    wind_index: float
    clipped: bool
    tier: str
    env_status: AudioEnvironmentStatus
    cepstrum_score: float = 0.0
    doppler_slope_hz_s: float = 0.0
    doppler_trend: str = "NONE"  # "NONE" | "APPROACHING" | "HOVERING" | "RECEDING"
    mains_hum_rejected: bool = False
    suppressed_by_ignore: str | None = None
    spectrum_preview: list[float] = field(default_factory=list)  # 32 normalized display bins

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["env_status"] = self.env_status.value
        return d


# Visual — Exclusion zones, scene awareness, detections, and tracked targets
@dataclass
class ExclusionZone:
    """Normalized [0..1] rectangular visual mask region."""

    x: float
    y: float
    w: float
    h: float
    label: str = "Zone"

    def clamped(self) -> ExclusionZone:
        x = max(0.0, min(1.0, float(self.x)))
        y = max(0.0, min(1.0, float(self.y)))
        w = max(0.0, min(1.0 - x, float(self.w)))
        h = max(0.0, min(1.0 - y, float(self.h)))
        return ExclusionZone(x=x, y=y, w=w, h=h, label=self.label)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VisualEnvironment:
    lighting: SceneLighting
    mean_luma: float
    clutter_index: float
    camera_shake_px: float
    shift_xy: tuple[float, float]
    shake_suppressed: bool
    frame_width: int
    frame_height: int
    horizon_ratio: float = 0.85

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["lighting"] = self.lighting.value
        d["shift_xy"] = [round(self.shift_xy[0], 2), round(self.shift_xy[1], 2)]
        d["horizon_ratio"] = round(self.horizon_ratio, 3)
        return d


@dataclass
class VisualDetection:
    bbox: tuple[float, float, float, float]  # x, y, w, h in processing pixels
    cx: float
    cy: float
    area: float
    confidence: float
    source: str = "AUTO"  # "AUTO" | "RESCUE" | "LOCK"


@dataclass
class TrackInfo:
    track_id: int
    state: TrackState
    source: str  # "AUTO" | "MANUAL_LOCK"
    bbox: tuple[float, float, float, float]
    norm_center: tuple[float, float]
    velocity_px_s: tuple[float, float]
    confidence: float
    ncc_score: float
    age_frames: int
    hits: int
    misses: int
    kinematic_score: float = 0.5
    class_hint: str = "UNKNOWN"  # "DRONE_LIKE" | "HOVERING" | "ERRATIC_BIO" | "UNKNOWN"
    trail: list[tuple[float, float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.track_id,
            "state": self.state.value,
            "source": self.source,
            "bbox": [round(v, 1) for v in self.bbox],
            "norm_center": [round(self.norm_center[0], 4), round(self.norm_center[1], 4)],
            "velocity_px_s": [round(self.velocity_px_s[0], 1), round(self.velocity_px_s[1], 1)],
            "confidence": round(self.confidence, 3),
            "ncc_score": round(self.ncc_score, 3),
            "kinematic_score": round(self.kinematic_score, 3),
            "class_hint": self.class_hint,
            "age_frames": self.age_frames,
            "hits": self.hits,
            "misses": self.misses,
            "trail": [[round(p[0], 1), round(p[1], 1)] for p in self.trail],
        }


# Fusion & Telemetry — Unified schema-versioned system snapshot
@dataclass
class FusionSnapshot:
    seq: int
    timestamp_utc: str
    monotonic_s: float
    alert_level: AlertLevel
    threat_score: float
    reason: str
    audio_health: SensorHealth
    video_health: SensorHealth
    source_mode: str
    acoustic: AcousticResult | None
    visual_env: VisualEnvironment | None
    tracks: list[TrackInfo] = field(default_factory=list)
    active_track_count: int = 0
    processing_ms_audio: float = 0.0
    processing_ms_video: float = 0.0

    def to_telemetry_dict(self) -> dict[str, Any]:
        env_block: dict[str, Any] = {
            "audio_status": (self.acoustic.env_status.value if self.acoustic else "OFFLINE"),
            "ambient_dbfs": round(self.acoustic.ambient_dbfs, 1) if self.acoustic else -96.0,
            "wind_index": round(self.acoustic.wind_index, 3) if self.acoustic else 0.0,
            "scene_lighting": (self.visual_env.lighting.value if self.visual_env else "OFFLINE"),
            "camera_shake_px": (
                round(self.visual_env.camera_shake_px, 2) if self.visual_env else 0.0
            ),
            "clutter_index": (round(self.visual_env.clutter_index, 3) if self.visual_env else 0.0),
            "horizon_ratio": (round(self.visual_env.horizon_ratio, 3) if self.visual_env else 0.85),
            "shake_suppressed": (self.visual_env.shake_suppressed if self.visual_env else False),
        }
        acoustic_block: dict[str, Any] | None = None
        if self.acoustic is not None:
            acoustic_block = {
                "detected": self.acoustic.detected,
                "score": round(self.acoustic.score, 3),
                "comb_score": round(self.acoustic.comb_score, 3),
                "hover_comb_score": round(self.acoustic.hover_comb_score, 3),
                "cepstrum_score": round(self.acoustic.cepstrum_score, 3),
                "profile_score": round(self.acoustic.profile_score, 3),
                "matched_profile": self.acoustic.matched_profile_name,
                "matched_profile_id": self.acoustic.matched_profile_id,
                "fundamental_hz": round(self.acoustic.fundamental_hz, 1),
                "doppler_slope_hz_s": round(self.acoustic.doppler_slope_hz_s, 2),
                "doppler_trend": self.acoustic.doppler_trend,
                "mains_hum_rejected": self.acoustic.mains_hum_rejected,
                "suppressed_by_ignore": self.acoustic.suppressed_by_ignore,
                "snr_db": round(self.acoustic.snr_db, 1),
                "tier": self.acoustic.tier,
                "clipped": self.acoustic.clipped,
                "spectrum_preview": [round(v, 3) for v in self.acoustic.spectrum_preview],
            }

        return {
            "schema_version": SCHEMA_VERSION,
            "seq": self.seq,
            "timestamp_utc": self.timestamp_utc,
            "monotonic_s": round(self.monotonic_s, 3),
            "alert_level": self.alert_level.value,
            "threat_score": round(self.threat_score, 3),
            "reason": self.reason,
            "source_mode": self.source_mode,
            "sensor_health": {
                "audio": self.audio_health.value,
                "video": self.video_health.value,
            },
            "environment": env_block,
            "acoustic": acoustic_block,
            "active_track_count": self.active_track_count,
            "tracks": [t.to_dict() for t in self.tracks],
            "perf_ms": {
                "audio": round(self.processing_ms_audio, 2),
                "video": round(self.processing_ms_video, 2),
            },
        }
