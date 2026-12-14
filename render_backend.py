"""Compatibility entrypoint: `uvicorn render_backend:app`.

The production backend is src.fleet.server (fleet-v2). This shim exists so
older start commands keep working; it serves the same app, with models loaded
from models/registry.json (or the MODEL_REGISTRY env var). There is no silent
fallback: a model that fails verification is reported as unavailable.
"""
from src.fleet.server import app  # noqa: F401
