"""Acceptance tests AC-7 (CPU latency) and AC-8 (UDP/NDJSON, API, fault recovery)."""

from __future__ import annotations

import json
import socket
import time
from pathlib import Path

from fastapi.testclient import TestClient

from aerial_detect import SCHEMA_VERSION
from aerial_detect.acoustic.detector import AcousticDetector
from aerial_detect.cli import main as cli_main
from aerial_detect.config import AppConfig
from aerial_detect.engine import MonitoringEngine
from aerial_detect.models import AlertLevel, SensorHealth
from aerial_detect.simulation import (
    encode_wav_bytes,
    render_sky_frame,
    synthesize_drone_audio,
)
from aerial_detect.visual.detector import VisualDetector
from aerial_detect.visual.environment import VisualEnvironmentAnalyzer
from aerial_detect.visual.tracker import MultiTargetTracker
from aerial_detect.web.app import create_app


def test_ac7_cpu_performance_budgets() -> None:
    """AC-7: Acoustic DSP < 10 ms/frame; Visual 640x360 pipeline < 25 ms/frame on CPU."""
    cfg = AppConfig()
    ac = AcousticDetector(cfg.acoustic)
    audio = synthesize_drone_audio(2.0, cfg.acoustic.sample_rate_hz)

    t0 = time.perf_counter()
    ac_results = ac.process_chunk(audio, profiles=[])
    ac_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(ac_results))
    assert ac_ms < 10.0, f"Acoustic frame time {ac_ms:.2f} ms exceeded 10 ms budget"

    env_an = VisualEnvironmentAnalyzer(cfg.visual)
    vis_det = VisualDetector(cfg.visual)
    tracker = MultiTargetTracker(cfg.tracker)
    mask = env_an.build_exclusion_mask(cfg.visual.process_width, cfg.visual.process_height, [])
    frames = [render_sky_frame(target_xy=(120.0 + i * 6.0, 150.0)) for i in range(25)]

    t1 = time.perf_counter()
    for frame in frames:
        env, gray, prev, valid = env_an.analyze(frame)
        dets = vis_det.detect(frame, gray, prev, valid, mask, env)
        tracker.update(frame, gray, prev, mask, dets, vis_det, dt=0.05)
    vis_ms = ((time.perf_counter() - t1) * 1000.0) / len(frames)
    assert vis_ms < 25.0, f"Visual frame time {vis_ms:.2f} ms exceeded 25 ms budget"


def test_ac8_end_to_end_udp_ndjson_and_fusion(tmp_path: Path) -> None:
    """AC-8: Engine fuses audio+video, writes NDJSON log, and emits UDP schema v1.0 JSON."""
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    rx.settimeout(1.0)
    udp_port = rx.getsockname()[1]

    cfg = AppConfig(data_dir=str(tmp_path / "data"))
    cfg.telemetry.udp_enabled = True
    cfg.telemetry.udp_host = "127.0.0.1"
    cfg.telemetry.udp_port = udp_port

    engine = MonitoringEngine(cfg, seed_demo_profile=True)
    try:
        audio = synthesize_drone_audio(0.8, cfg.acoustic.sample_rate_hz, fundamental_hz=192.0)
        engine.ingest_audio_chunk(audio)

        snap = None
        for i in range(8):
            frame = render_sky_frame(target_xy=(160.0 + i * 9.0, 140.0), target_radius=8)
            snap = engine.ingest_video_frame(frame)

        assert snap is not None
        assert snap.alert_level == AlertLevel.FUSED_CONFIRMED

        # Receive and validate inter-system UDP JSON packet
        raw_pkt, _ = rx.recvfrom(65535)
        parsed = json.loads(raw_pkt.decode("utf-8"))
        assert parsed["schema_version"] == SCHEMA_VERSION
        assert "environment" in parsed
        assert "tracks" in parsed
        assert engine.telemetry.packets_sent >= 1
    finally:
        engine.close()
        rx.close()

    # Verify rotating local NDJSON log file contains valid JSON lines
    log_path = cfg.logs_dir / "events.ndjson"
    assert log_path.exists()
    lines = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert any(entry["alert_level"] == "FUSED_CONFIRMED" for entry in lines)


def test_web_api_websocket_profile_upload_lock_and_fault_recovery(tmp_path: Path) -> None:
    """Integration test across FastAPI REST, WAV upload, WebSocket, and fault recovery."""
    cfg = AppConfig(data_dir=str(tmp_path / "data"))
    cfg.capture.source_mode = "simulation"
    engine = MonitoringEngine(cfg, seed_demo_profile=True)
    app = create_app(cfg=cfg, engine=engine, auto_start=False)

    # Seed one video frame so Click-to-Lock can be tested deterministically
    engine.ingest_video_frame(render_sky_frame(target_xy=(260.0, 150.0)))

    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        status = client.get("/api/status").json()
        assert status["schema_version"] == SCHEMA_VERSION
        assert status["profile_count"] == 1

        # Upload a new .wav sound profile via HTTP multipart
        wav = encode_wav_bytes(
            synthesize_drone_audio(1.2, cfg.acoustic.sample_rate_hz, fundamental_hz=230.0),
            cfg.acoustic.sample_rate_hz,
        )
        up = client.post(
            "/api/profiles",
            data={"name": "DJI Mini Test", "drone_class": "micro"},
            files={"file": ("mini.wav", wav, "audio/wav")},
        )
        assert up.status_code == 201
        prof_id = up.json()["profile"]["profile_id"]

        # Reject invalid/corrupt WAV upload with HTTP 400
        bad_up = client.post(
            "/api/profiles",
            data={"name": "Corrupt"},
            files={"file": ("bad.wav", b"not-wav", "audio/wav")},
        )
        assert bad_up.status_code == 400

        # Toggle & delete profile
        assert client.patch(f"/api/profiles/{prof_id}", json={"enabled": False}).status_code == 200
        assert client.delete(f"/api/profiles/{prof_id}").status_code == 200

        # Exclusion zones PUT/GET
        z_res = client.put(
            "/api/exclusion-zones",
            json={"zones": [{"x": 0.1, "y": 0.7, "w": 0.3, "h": 0.25, "label": "Road"}]},
        )
        assert z_res.status_code == 200
        assert len(client.get("/api/exclusion-zones").json()["zones"]) == 1

        # Click-to-Lock & Clear Lock
        lock_res = client.post("/api/lock", json={"x": 0.35, "y": 0.35, "w": 0.1, "h": 0.1})
        assert lock_res.status_code == 200
        assert lock_res.json()["track"]["source"] == "MANUAL_LOCK"
        assert client.delete("/api/lock").json()["cleared"] == 1

        # WebSocket telemetry handshake & payload check
        with client.websocket_connect("/ws/telemetry") as ws:
            msg = ws.receive_json()
            assert msg["schema_version"] == SCHEMA_VERSION
            assert "sensor_health" in msg

        # Fault recovery: switching to missing replay paths must degrade cleanly, never crash
        fault_res = client.post(
            "/api/source",
            json={
                "source_mode": "replay",
                "video_path": str(tmp_path / "missing.mp4"),
                "audio_path": str(tmp_path / "missing.wav"),
            },
        )
        assert fault_res.status_code == 200
        time.sleep(0.15)
        st_after = client.get("/api/status").json()
        assert st_after["sensor_health"]["audio"] == SensorHealth.DEGRADED.value
        assert st_after["sensor_health"]["video"] in {
            SensorHealth.DEGRADED.value,
            SensorHealth.OFFLINE.value,
        }

        # Recover cleanly back to simulation mode
        rec_res = client.post("/api/source", json={"source_mode": "simulation"})
        assert rec_res.status_code == 200
        engine.stop()


def test_cli_profile_and_benchmark_commands(tmp_path: Path) -> None:
    wav_path = tmp_path / "sample_drone.wav"
    wav_path.write_bytes(
        encode_wav_bytes(synthesize_drone_audio(1.0, 16000, fundamental_hz=200.0), 16000)
    )
    data_dir = str(tmp_path / "cli_data")
    assert (
        cli_main(["--data-dir", data_dir, "add-profile", str(wav_path), "--name", "CLI Quad"]) == 0
    )
    assert cli_main(["--data-dir", data_dir, "list-profiles"]) == 0
    assert cli_main(["--data-dir", data_dir, "benchmark"]) == 0
