"""Inter-system telemetry output: NDJSON log, UDP JSON, CoT/ATAK XML, and incident snapshots."""

from __future__ import annotations

import json
import logging
import socket
import threading
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from aerial_detect.config import TelemetryConfig
from aerial_detect.models import AlertLevel, FusionSnapshot


# Telemetry — Cursor-on-Target (CoT / ATAK) XML serializer
def build_cot_xml(snapshot: FusionSnapshot, cfg: TelemetryConfig) -> str:
    """Build a standard CoT v2.0 XML <event> message for ATAK/WinTAK inter-system feeds."""
    now = datetime.now(timezone.utc)
    stale = now + timedelta(seconds=15)
    ts = now.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    stale_ts = stale.strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    uid = f"{cfg.sensor_callsign}-ALERT-{snapshot.alert_level.value}"
    # a-u-A-M-H-Q = Atom / Unknown / Air / Military-or-Civil / Rotary / UAS (standard CoT UAS code)
    cot_type = "a-u-A-M-H-Q"
    ev = ET.Element(
        "event",
        attrib={
            "version": "2.0",
            "uid": uid,
            "type": cot_type,
            "how": "m-g",
            "time": ts,
            "start": ts,
            "stale": stale_ts,
        },
    )
    ET.SubElement(
        ev,
        "point",
        attrib={
            "lat": f"{cfg.sensor_lat:.6f}",
            "lon": f"{cfg.sensor_lon:.6f}",
            "hae": "0.0",
            "ce": "50.0",
            "le": "50.0",
        },
    )
    detail = ET.SubElement(ev, "detail")
    ET.SubElement(detail, "contact", attrib={"callsign": cfg.sensor_callsign})
    remarks = ET.SubElement(detail, "remarks")
    ac_info = ""
    if snapshot.acoustic and snapshot.acoustic.detected:
        ac_info = (
            f" | acoustic={snapshot.acoustic.matched_profile_name or snapshot.acoustic.tier}"
            f" f0={snapshot.acoustic.fundamental_hz:.1f}Hz"
            f" doppler={snapshot.acoustic.doppler_trend}"
        )
    remarks.text = (
        f"Aerial Detect {snapshot.alert_level.value} "
        f"score={snapshot.threat_score:.2f} tracks={snapshot.active_track_count}{ac_info}"
    )
    return ET.tostring(ev, encoding="unicode", xml_declaration=True)


# Telemetry — Rotating NDJSON logger, UDP JSON + CoT XML, and bounded incident recorder
class TelemetrySink:
    """Writes offline NDJSON logs, bounded incident snapshots, and UDP JSON/CoT packets."""

    def __init__(
        self,
        cfg: TelemetryConfig,
        logs_dir: str | Path,
        incidents_dir: str | Path | None = None,
    ) -> None:
        self.cfg = cfg
        self.logs_dir = Path(logs_dir)
        self.incidents_dir = (
            Path(incidents_dir) if incidents_dir else self.logs_dir.parent / "incidents"
        )
        self._lock = threading.Lock()
        self._sock: socket.socket | None = None
        self._handler: RotatingFileHandler | None = None
        self._logger: logging.Logger | None = None
        self._last_alert: AlertLevel | None = None
        self._last_log_s: float = -1e9
        self._last_incident_s: float = -1e9
        self._udp_error_logged: bool = False
        self._packets_sent: int = 0
        self._cot_packets_sent: int = 0
        self._incidents_saved: int = 0

        if cfg.log_enabled:
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            log_file = self.logs_dir / "events.ndjson"
            self._handler = RotatingFileHandler(
                log_file,
                maxBytes=max(65536, cfg.log_max_bytes),
                backupCount=max(1, cfg.log_backup_count),
                encoding="utf-8",
            )
            self._handler.setFormatter(logging.Formatter("%(message)s"))
            self._logger = logging.getLogger(f"aerial_detect.ndjson.{id(self)}")
            self._logger.setLevel(logging.INFO)
            self._logger.propagate = False
            self._logger.addHandler(self._handler)

        if cfg.udp_enabled or cfg.cot_enabled:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._sock.setblocking(False)

    @property
    def packets_sent(self) -> int:
        return self._packets_sent

    @property
    def cot_packets_sent(self) -> int:
        return self._cot_packets_sent

    @property
    def incidents_saved(self) -> int:
        return self._incidents_saved

    def emit(self, snapshot: FusionSnapshot) -> dict[str, Any]:
        """Serialize snapshot, emit UDP JSON/CoT packets if enabled, and log state changes."""
        payload = snapshot.to_telemetry_dict()
        raw_json = json.dumps(payload, separators=(",", ":"))

        with self._lock:
            if self._sock is not None and self.cfg.udp_enabled:
                try:
                    self._sock.sendto(
                        raw_json.encode("utf-8"),
                        (self.cfg.udp_host, self.cfg.udp_port),
                    )
                    self._packets_sent += 1
                    self._udp_error_logged = False
                except OSError:
                    if not self._udp_error_logged:
                        self._udp_error_logged = True

            if (
                self._sock is not None
                and self.cfg.cot_enabled
                and snapshot.alert_level != AlertLevel.CLEAR
            ):
                try:
                    cot_xml = build_cot_xml(snapshot, self.cfg)
                    self._sock.sendto(
                        cot_xml.encode("utf-8"),
                        (self.cfg.cot_host, self.cfg.cot_port),
                    )
                    self._cot_packets_sent += 1
                except OSError:
                    pass

            if self._logger is not None:
                state_changed = snapshot.alert_level != self._last_alert
                periodic_active = (
                    snapshot.alert_level != AlertLevel.CLEAR
                    and (snapshot.monotonic_s - self._last_log_s) >= 2.0
                )
                if state_changed or periodic_active:
                    self._logger.info(raw_json)
                    self._last_alert = snapshot.alert_level
                    self._last_log_s = snapshot.monotonic_s

        return payload

    def maybe_save_incident(self, snapshot: FusionSnapshot, jpeg_bytes: bytes) -> Path | None:
        """Save bounded annotated JPEG + JSON evidence on FUSED_CONFIRMED (rate-limited)."""
        if (
            not self.cfg.incident_snapshots_enabled
            or snapshot.alert_level != AlertLevel.FUSED_CONFIRMED
            or not jpeg_bytes
        ):
            return None

        with self._lock:
            if (snapshot.monotonic_s - self._last_incident_s) < self.cfg.incident_min_interval_s:
                return None

            self.incidents_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
            base = self.incidents_dir / f"incident_{stamp}"
            jpg_path = base.with_suffix(".jpg")
            json_path = base.with_suffix(".json")

            jpg_path.write_bytes(jpeg_bytes)
            json_path.write_text(
                json.dumps(snapshot.to_telemetry_dict(), indent=2),
                encoding="utf-8",
            )
            self._last_incident_s = snapshot.monotonic_s
            self._incidents_saved += 1
            self._prune_old_incidents()
            return jpg_path

    def list_incidents(self) -> list[dict[str, Any]]:
        """List stored local incident metadata newest-first."""
        if not self.incidents_dir.exists():
            return []
        items: list[dict[str, Any]] = []
        for meta_path in sorted(self.incidents_dir.glob("incident_*.json"), reverse=True):
            try:
                data = json.loads(meta_path.read_text(encoding="utf-8"))
                items.append(
                    {
                        "id": meta_path.stem,
                        "timestamp_utc": data.get("timestamp_utc", ""),
                        "alert_level": data.get("alert_level", ""),
                        "threat_score": data.get("threat_score", 0.0),
                        "reason": data.get("reason", ""),
                        "image_file": meta_path.with_suffix(".jpg").name,
                    }
                )
            except Exception:
                continue
        return items

    def _prune_old_incidents(self) -> None:
        limit = max(1, self.cfg.max_incident_snapshots)
        metas = sorted(self.incidents_dir.glob("incident_*.json"))
        excess = len(metas) - limit
        for old_meta in metas[: max(0, excess)]:
            old_jpg = old_meta.with_suffix(".jpg")
            old_meta.unlink(missing_ok=True)
            old_jpg.unlink(missing_ok=True)

    def close(self) -> None:
        with self._lock:
            if self._sock is not None:
                try:
                    self._sock.close()
                except OSError:
                    pass
                self._sock = None
            if self._logger is not None and self._handler is not None:
                self._logger.removeHandler(self._handler)
                self._handler.flush()
                self._handler.close()
                self._handler = None
                self._logger = None
