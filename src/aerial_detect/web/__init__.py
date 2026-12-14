"""Local offline FastAPI + WebSocket tactical console for Aerial Detect."""

from aerial_detect.web.app import create_app

__all__ = ["create_app"]
