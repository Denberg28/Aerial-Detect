"""Tests for authoritative configuration schema, persistence, and bounds validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from aerial_detect.config import AppConfig


def test_default_config_validates_and_round_trips(tmp_path: Path) -> None:
    cfg = AppConfig(data_dir=str(tmp_path / "data"))
    cfg.acoustic.profile_match_threshold = 0.72
    cfg.telemetry.udp_enabled = True
    cfg.telemetry.udp_port = 9801

    cfg_path = tmp_path / "config.json"
    cfg.save(cfg_path)
    loaded = AppConfig.load(cfg_path)

    assert loaded.acoustic.profile_match_threshold == pytest.approx(0.72)
    assert loaded.telemetry.udp_enabled is True
    assert loaded.telemetry.udp_port == 9801
    assert loaded.server.host == "127.0.0.1"


def test_config_rejects_invalid_bounds() -> None:
    cfg = AppConfig()
    cfg.visual.tophat_kernel_px = 10  # must be odd
    with pytest.raises(ValueError, match="odd"):
        cfg.validate()

    cfg2 = AppConfig()
    cfg2.acoustic.fft_size = 1000  # must be power of two
    with pytest.raises(ValueError, match="power of two"):
        cfg2.validate()

    cfg3 = AppConfig()
    cfg3.capture.source_mode = "invalid"
    with pytest.raises(ValueError, match="source_mode"):
        cfg3.validate()
