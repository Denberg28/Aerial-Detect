"""Inter-system telemetry output: rotating local NDJSON logger and optional UDP broadcaster."""

from __future__ import annotations

import json
import logging
import socket
import threading
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from aerial_detect.config import TelemetryConfig
from aerial_detect.models import AlertLevel, FusionSnapshot


# Telemetry — Bounded rotating local NDJSON event log + non-blocking UDP JSON output
class TelemetrySink:
    """Writes structured offline logs and optionally broadcasts UDP JSON packets."""

    def __init__(self, cfg: TelemetryConfig, logs_dir: str | Path) -> None:
        self.cfg = cfg
        self.logs_dir = Path(logs_dir)
        self._lock = threading.Lock()
        self._sock: socket.socket | None = None
        self._handler: RotatingFileHandler | None = None
        self._logger: logging.Logger | None = None
        self._last_alert: AlertLevel | None = None
        self._last_log_s: float = -1e9
        self._udp_error_logged: bool = False
        self._packets_sent: int = 0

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

        if cfg.udp_enabled:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._sock.setblocking(False)

    @property
    def packets_sent(self) -> int:
        return self._packets_sent

    def emit(self, snapshot: FusionSnapshot) -> dict[str, Any]:
        """Serialize snapshot, emit UDP packet if enabled, and log state changes."""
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
                    # Never block engine loop on unreachable UDP target
                    if not self._udp_error_logged:
                        self._udp_error_logged = True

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
