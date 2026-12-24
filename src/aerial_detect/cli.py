"""Command-line entry point for Aerial Detect (Windows & cross-platform)."""

from __future__ import annotations

import argparse
import sys
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn

from aerial_detect import __version__
from aerial_detect.acoustic.detector import AcousticDetector
from aerial_detect.acoustic.profiles import SoundProfileStore
from aerial_detect.config import AppConfig
from aerial_detect.simulation import render_sky_frame, synthesize_drone_audio
from aerial_detect.visual.detector import VisualDetector
from aerial_detect.visual.environment import VisualEnvironmentAnalyzer
from aerial_detect.visual.tracker import MultiTargetTracker
from aerial_detect.web.app import create_app


# CLI — Argument parsing and subcommand dispatch
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aerial-detect",
        description="Aerial Detect — Local offline acoustic profile & CPU visual drone monitor",
    )
    parser.add_argument("--version", action="version", version=f"aerial-detect {__version__}")
    parser.add_argument("--config", type=str, default="", help="Path to JSON config file")
    parser.add_argument("--data-dir", type=str, default="", help="Override local data directory")

    sub = parser.add_subparsers(dest="command")

    # Default run server command (also invoked when no subcommand is given)
    run_p = sub.add_parser("run", help="Start local offline monitoring console (default)")
    _add_run_flags(run_p)
    _add_run_flags(parser)

    add_p = sub.add_parser("add-profile", help="Ingest a .wav drone or nuisance profile offline")
    add_p.add_argument("wav_path", type=str, help="Path to uncompressed .wav file")
    add_p.add_argument("--name", type=str, required=True, help="Display name for the profile")
    add_p.add_argument("--class", dest="drone_class", type=str, default="multirotor")
    add_p.add_argument(
        "--role",
        choices=["target", "ignore"],
        default="target",
        help="target = alert on drone; ignore = suppress known nuisance noise",
    )
    add_p.add_argument("--notes", type=str, default="")

    sub.add_parser("list-profiles", help="List locally stored drone sound profiles")
    sub.add_parser("benchmark", help="Measure offline CPU latency for acoustic + visual pipeline")
    return parser


def _add_run_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--source", choices=["simulation", "live", "replay"], default=None)
    p.add_argument("--camera", type=int, default=None, help="Camera index for live mode")
    p.add_argument("--video", type=str, default=None, help="Video file or RTSP URL")
    p.add_argument("--audio", type=str, default=None, help="WAV file for replay mode")
    p.add_argument("--host", type=str, default=None, help="Bind host (default 127.0.0.1)")
    p.add_argument("--port", type=int, default=None, help="Bind port (default 8765)")
    p.add_argument("--udp-enabled", action="store_true", help="Enable inter-system UDP JSON stream")
    p.add_argument("--udp-host", type=str, default=None, help="UDP target IPv4 address")
    p.add_argument("--udp-port", type=int, default=None, help="UDP target port")
    p.add_argument(
        "--cot-enabled", action="store_true", help="Enable CoT/ATAK XML UDP alert export"
    )
    p.add_argument("--cot-host", type=str, default=None, help="CoT UDP target IPv4 address")
    p.add_argument("--cot-port", type=int, default=None, help="CoT UDP target port (default 4242)")
    p.add_argument("--callsign", type=str, default=None, help="Sensor callsign for CoT packets")
    p.add_argument("--no-browser", action="store_true", help="Do not auto-open dashboard browser")


def _load_config(args: argparse.Namespace) -> AppConfig:
    cfg = AppConfig.load(args.config) if args.config else AppConfig()
    if args.data_dir:
        cfg.data_dir = args.data_dir
    if getattr(args, "source", None):
        cfg.capture.source_mode = args.source
    if getattr(args, "camera", None) is not None:
        cfg.capture.camera_index = args.camera
    if getattr(args, "video", None):
        cfg.capture.video_path = args.video
    if getattr(args, "audio", None):
        cfg.capture.audio_path = args.audio
    if getattr(args, "host", None):
        cfg.server.host = args.host
    if getattr(args, "port", None) is not None:
        cfg.server.port = args.port
    if getattr(args, "udp_enabled", False):
        cfg.telemetry.udp_enabled = True
    if getattr(args, "udp_host", None):
        cfg.telemetry.udp_host = args.udp_host
    if getattr(args, "udp_port", None) is not None:
        cfg.telemetry.udp_port = args.udp_port
    if getattr(args, "cot_enabled", False):
        cfg.telemetry.cot_enabled = True
    if getattr(args, "cot_host", None):
        cfg.telemetry.cot_host = args.cot_host
    if getattr(args, "cot_port", None) is not None:
        cfg.telemetry.cot_port = args.cot_port
    if getattr(args, "callsign", None):
        cfg.telemetry.sensor_callsign = args.callsign
    if getattr(args, "no_browser", False):
        cfg.server.open_browser = False
    cfg.validate()
    return cfg


def _run_benchmark(cfg: AppConfig) -> int:
    """Measure per-frame CPU latency of acoustic DSP and visual detect+track."""
    ac = AcousticDetector(cfg.acoustic)
    audio = synthesize_drone_audio(2.5, sample_rate_hz=cfg.acoustic.sample_rate_hz)
    t0 = time.perf_counter()
    results = ac.process_chunk(audio, profiles=[])
    ac_total_ms = (time.perf_counter() - t0) * 1000.0
    ac_per_frame = ac_total_ms / max(1, len(results))

    env_analyzer = VisualEnvironmentAnalyzer(cfg.visual)
    vis_det = VisualDetector(cfg.visual)
    tracker = MultiTargetTracker(cfg.tracker)
    n_frames = 40
    frames = [
        render_sky_frame(
            width=cfg.visual.process_width,
            height=cfg.visual.process_height,
            target_xy=(120.0 + i * 8.0, 140.0 + (i % 5)),
        )
        for i in range(n_frames)
    ]
    excl_mask = env_analyzer.build_exclusion_mask(
        cfg.visual.process_width, cfg.visual.process_height, []
    )

    t1 = time.perf_counter()
    for frame in frames:
        env, gray, prev, valid = env_analyzer.analyze(frame)
        dets = vis_det.detect(frame, gray, prev, valid, excl_mask, env)
        tracker.update(frame, gray, prev, excl_mask, dets, vis_det, dt=0.05)
    vis_total_ms = (time.perf_counter() - t1) * 1000.0
    vis_per_frame = vis_total_ms / n_frames

    print(f"Aerial Detect {__version__} — Offline CPU Benchmark")
    print(
        f"  Acoustic DSP (2048 FFT @ 16 kHz): {ac_per_frame:.2f} ms/frame ({len(results)} frames)"
    )
    fps = 1000.0 / max(vis_per_frame, 0.01)
    print(
        f"  Visual Detect+Track ({cfg.visual.process_width}x{cfg.visual.process_height}): "
        f"{vis_per_frame:.2f} ms/frame ({fps:.1f} FPS)"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = _load_config(args)

    if args.command == "add-profile":
        store = SoundProfileStore(cfg.profiles_dir, cfg.acoustic)
        prof = store.ingest_wav_file(
            Path(args.wav_path),
            name=args.name,
            drone_class=args.drone_class,
            notes=args.notes,
            profile_role=args.role,
        )
        print(
            f"Saved {prof.profile_role} profile '{prof.name}' "
            f"(id={prof.profile_id}, f0={prof.fundamental_hz} Hz)"
        )
        return 0

    if args.command == "list-profiles":
        store = SoundProfileStore(cfg.profiles_dir, cfg.acoustic)
        profiles = store.list_profiles()
        if not profiles:
            print("No sound profiles stored.")
            return 0
        for p in profiles:
            status = "ENABLED" if p.enabled else "MUTED"
            print(
                f"- {p.profile_id}: {p.name} [{p.profile_role.upper()}/{p.drone_class}] "
                f"f0={p.fundamental_hz} Hz ({p.duration_s}s) {status}"
            )
        return 0

    if args.command == "benchmark":
        return _run_benchmark(cfg)

    url = f"http://{cfg.server.host}:{cfg.server.port}"
    print(f"Starting Aerial Detect {__version__} ({cfg.capture.source_mode} mode) at {url}")
    if cfg.server.open_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()

    app = create_app(cfg=cfg, auto_start=True)
    uvicorn.run(app, host=cfg.server.host, port=cfg.server.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
