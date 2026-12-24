"""FastAPI REST, WebSocket, and MJPEG server for Aerial Detect (offline loopback UI)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from aerial_detect import SCHEMA_VERSION, __version__
from aerial_detect.config import AppConfig
from aerial_detect.engine import MonitoringEngine
from aerial_detect.models import ExclusionZone

STATIC_DIR = Path(__file__).resolve().parent / "static"


class ProfileToggleRequest(BaseModel):
    enabled: bool


class ExclusionZonePayload(BaseModel):
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    w: float = Field(gt=0.0, le=1.0)
    h: float = Field(gt=0.0, le=1.0)
    label: str = "Zone"


class ExclusionZonesRequest(BaseModel):
    zones: list[ExclusionZonePayload]


class LockRequest(BaseModel):
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    w: float = Field(gt=0.0, le=1.0)
    h: float = Field(gt=0.0, le=1.0)


class SourceRequest(BaseModel):
    source_mode: str = Field(pattern="^(simulation|live|replay)$")
    camera_index: int | None = None
    video_path: str | None = None
    audio_device: int | None = None
    audio_path: str | None = None


class CalibrateRequest(BaseModel):
    duration_s: float = Field(default=3.0, ge=0.5, le=10.0)


# Web — Application factory binding routes to a single MonitoringEngine instance
def create_app(
    cfg: AppConfig | None = None,
    engine: MonitoringEngine | None = None,
    auto_start: bool = True,
) -> FastAPI:
    """Create the local offline FastAPI application."""
    app_cfg = cfg or AppConfig()
    owns_engine = engine is None
    mon_engine = engine or MonitoringEngine(app_cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if auto_start:
            mon_engine.start()
        try:
            yield
        finally:
            if owns_engine:
                mon_engine.close()
            elif auto_start:
                mon_engine.stop()

    app = FastAPI(
        title="Aerial Detect",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.engine = mon_engine
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/status")
    def get_status() -> dict[str, Any]:
        return {
            "version": __version__,
            "schema_version": SCHEMA_VERSION,
            **mon_engine.status(),
        }

    @app.get("/api/telemetry")
    def get_telemetry() -> dict[str, Any]:
        return mon_engine.latest_telemetry()

    @app.get("/api/events")
    def get_events() -> dict[str, Any]:
        return {"events": mon_engine.recent_events()}

    @app.get("/api/incidents")
    def get_incidents() -> dict[str, Any]:
        return {"incidents": mon_engine.list_incidents()}

    @app.get("/api/profiles")
    def list_profiles() -> dict[str, Any]:
        return {"profiles": [p.to_dict() for p in mon_engine.list_profiles()]}

    @app.post("/api/profiles", status_code=201)
    async def upload_profile(
        file: UploadFile = File(...),
        name: str = Form(...),
        drone_class: str = Form("multirotor"),
        profile_role: str = Form("target"),
        notes: str = Form(""),
    ) -> dict[str, Any]:
        max_bytes = mon_engine.cfg.acoustic.max_upload_bytes
        raw = await file.read(max_bytes + 1)
        if len(raw) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file exceeds maximum size ({max_bytes // (1024 * 1024)} MB)",
            )
        try:
            profile = mon_engine.upload_profile(
                wav_bytes=raw,
                name=name,
                drone_class=drone_class,
                filename=file.filename or "upload.wav",
                notes=notes,
                profile_role=profile_role,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"profile": profile.to_dict()}

    @app.patch("/api/profiles/{profile_id}")
    def patch_profile(profile_id: str, body: ProfileToggleRequest) -> dict[str, Any]:
        try:
            profile = mon_engine.toggle_profile(profile_id, body.enabled)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"profile": profile.to_dict()}

    @app.delete("/api/profiles/{profile_id}")
    def delete_profile(profile_id: str) -> dict[str, Any]:
        if not mon_engine.delete_profile(profile_id):
            raise HTTPException(status_code=404, detail="Profile not found")
        return {"deleted": profile_id}

    @app.post("/api/calibrate/noise")
    def calibrate_noise(body: CalibrateRequest | None = None) -> dict[str, Any]:
        dur = body.duration_s if body else 3.0
        mon_engine.trigger_noise_calibration(duration_s=dur)
        return {"calibrating": True, "duration_s": dur}

    @app.get("/api/exclusion-zones")
    def get_exclusion_zones() -> dict[str, Any]:
        return {"zones": [z.to_dict() for z in mon_engine.get_exclusion_zones()]}

    @app.put("/api/exclusion-zones")
    def put_exclusion_zones(body: ExclusionZonesRequest) -> dict[str, Any]:
        zones = [ExclusionZone(x=z.x, y=z.y, w=z.w, h=z.h, label=z.label) for z in body.zones]
        updated = mon_engine.set_exclusion_zones(zones)
        return {"zones": [z.to_dict() for z in updated]}

    @app.post("/api/lock")
    def lock_target(body: LockRequest) -> dict[str, Any]:
        try:
            info = mon_engine.lock_normalized_bbox(body.x, body.y, body.w, body.h)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"track": info.to_dict()}

    @app.delete("/api/lock")
    def clear_lock() -> dict[str, Any]:
        removed = mon_engine.clear_manual_lock()
        return {"cleared": removed}

    @app.post("/api/source")
    def switch_source(body: SourceRequest) -> dict[str, Any]:
        try:
            status = mon_engine.switch_source(
                source_mode=body.source_mode,
                camera_index=body.camera_index,
                video_path=body.video_path,
                audio_device=body.audio_device,
                audio_path=body.audio_path,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return status

    @app.get("/api/video/stream")
    async def video_stream() -> StreamingResponse:
        frame_interval = 1.0 / max(1.0, mon_engine.cfg.server.video_fps_limit)

        async def _generator() -> AsyncIterator[bytes]:
            while True:
                jpeg = mon_engine.latest_jpeg()
                if jpeg is not None:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: "
                        + str(len(jpeg)).encode("ascii")
                        + b"\r\n\r\n"
                        + jpeg
                        + b"\r\n"
                    )
                await asyncio.sleep(frame_interval)

        return StreamingResponse(
            _generator(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    @app.websocket("/ws/telemetry")
    async def ws_telemetry(websocket: WebSocket) -> None:
        await websocket.accept()
        interval = 1.0 / max(1.0, mon_engine.cfg.server.ws_hz)
        try:
            while True:
                await websocket.send_json(mon_engine.latest_telemetry())
                await asyncio.sleep(interval)
        except WebSocketDisconnect:
            return
        except Exception:
            return

    return app
