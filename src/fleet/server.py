"""FastAPI backend: isolated per-visitor simulation sessions driven by real policies.

Each session owns its own FleetEnv, scenario and policy object. The backend is
the only source of simulation state; the browser renders what it receives.

REST
  GET    /health                         liveness + loaded models
  GET    /api/config                     layout, fleet sizes, algorithms (with availability + checkpoint)
  POST   /api/sessions                   {fleet_size, algorithm, speed?} -> session
  GET    /api/sessions/{sid}             current snapshot
  POST   /api/sessions/{sid}/command     {type: start|pause|resume|reset|configure|set_speed, ...}
  DELETE /api/sessions/{sid}
WebSocket
  /ws/sessions/{sid}                     pushes {"type":"state", ...} on every tick and after commands;
                                         accepts the same command objects as /command.
Unknown or expired sessions return 404 / close code 4404 so clients can recreate them.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, ValidationError

from src.fleet import ENV_VERSION
from src.fleet.env import FleetEnv
from src.fleet.layout import ACTION_NAMES, FLEET_SIZES, STANDARD_LAYOUT
from src.fleet.policies import CheckpointError, load_policy
from src.fleet.scenarios import HORIZON, generate_scenario

log = logging.getLogger("fleet.server")
ALGORITHMS = ("QMIX", "IQL", "Rule-Based")
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY = ROOT / "models" / "registry.json"
# The public site and its Vercel preview deployments; override with ALLOWED_ORIGINS / ALLOWED_ORIGIN_REGEX.
DEFAULT_ORIGINS = "https://marl-qmix-warehouse-3d.vercel.app,http://localhost:5173,http://127.0.0.1:5173,http://127.0.0.1:4173"
DEFAULT_ORIGIN_REGEX = r"https://marl-qmix-warehouse-3d(-[a-z0-9-]+)?\.vercel\.app"
EVENTS_PER_FRAME = 60
MAX_SESSIONS = int(os.environ.get("MAX_SESSIONS", "30"))
IDLE_TIMEOUT = float(os.environ.get("SESSION_IDLE_SECONDS", "900"))
LIVE_SCENARIO_RANGE = 10_000


# ---------------------------------------------------------------- model registry
class Registry:
    """Maps (algorithm, fleet size) to a verified checkpoint. Nothing is substituted."""

    def __init__(self, path: Path):
        self.path = path
        self.entries: dict[tuple[str, int], dict] = {}
        self.errors: dict[tuple[str, int], str] = {}
        data = json.loads(path.read_text()) if path.exists() else {"models": []}
        for item in data.get("models", []):
            key = (item["algorithm"], int(item["fleet_size"]))
            ckpt = (path.parent / item["checkpoint"]).resolve()
            try:
                env = FleetEnv(key[1])
                env.reset(generate_scenario("live", 0, key[1]))
                load_policy(key[0], env, ckpt)       # verify it loads and matches the env
                self.entries[key] = {**item, "path": str(ckpt)}
            except (CheckpointError, OSError, KeyError, RuntimeError) as exc:
                self.errors[key] = str(exc)
                log.error("model %s unavailable: %s", key, exc)

    def availability(self) -> list[dict]:
        out = []
        for algorithm in ALGORITHMS:
            for n in FLEET_SIZES:
                if algorithm == "Rule-Based":
                    out.append({"algorithm": algorithm, "fleetSize": n, "available": True, "checkpoint": None})
                    continue
                entry = self.entries.get((algorithm, n))
                out.append({"algorithm": algorithm, "fleetSize": n, "available": entry is not None,
                            "checkpoint": entry and {k: entry[k] for k in entry if k != "path"},
                            "reason": None if entry else self.errors.get((algorithm, n), "no trained checkpoint registered")})
        return out

    def checkpoint(self, algorithm: str, n: int) -> str | None:
        entry = self.entries.get((algorithm, n))
        return entry["path"] if entry else None


# ---------------------------------------------------------------- sessions
class Command(BaseModel):
    type: Literal["start", "pause", "resume", "reset", "configure", "set_speed", "ping"]
    fleet_size: int | None = Field(default=None)
    algorithm: str | None = None
    speed: float | None = Field(default=None, ge=0.5, le=20)


class CreateSession(BaseModel):
    fleet_size: int = 5
    algorithm: str = "QMIX"
    speed: float = Field(default=4.0, ge=0.5, le=20)


@dataclass
class Session:
    sid: str
    fleet_size: int
    algorithm: str
    speed: float
    registry: Registry
    status: str = "ready"          # ready | running | paused | finished | error
    episode: int = 0
    seq: int = 0
    error: str | None = None
    created: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)
    sockets: set = field(default_factory=set)
    task: asyncio.Task | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def __post_init__(self) -> None:
        self._build()

    def _build(self) -> None:
        if self.fleet_size not in FLEET_SIZES:
            raise ValueError(f"fleet size must be one of {FLEET_SIZES}")
        if self.algorithm not in ALGORITHMS:
            raise ValueError(f"algorithm must be one of {ALGORITHMS}")
        self.env = FleetEnv(self.fleet_size)
        self.scenario_index = random.randrange(LIVE_SCENARIO_RANGE)
        self.env.reset(generate_scenario("live", self.scenario_index, self.fleet_size))
        # raises CheckpointError when the model is missing: no silent fallback
        self.policy = load_policy(self.algorithm, self.env, self.registry.checkpoint(self.algorithm, self.fleet_size))
        self.episode += 1
        self.status = "ready"
        self.decision_ms = 0.0

    def reset(self) -> None:
        self._build()

    def configure(self, fleet_size: int | None, algorithm: str | None) -> None:
        old = (self.fleet_size, self.algorithm)
        self.fleet_size = fleet_size or self.fleet_size
        self.algorithm = algorithm or self.algorithm
        try:
            self._build()
        except Exception:
            self.fleet_size, self.algorithm = old
            self._build()
            raise

    def tick(self) -> None:
        if self.env.done:
            self.status = "finished"
            return
        t0 = time.perf_counter()
        actions = self.policy.act()
        self.decision_ms = (time.perf_counter() - t0) * 1000
        _, _, done, _ = self.env.step(actions)
        if done:
            self.status = "finished"

    def _planned_routes(self) -> dict[str, list] | None:
        routes = getattr(self.policy, "routes", None)
        if routes is None:
            return None
        out = {}
        for rid, path in routes.items():
            pos = self.env.robots[rid].pos
            cells = [list(c) for c in path]
            if cells and tuple(cells[0]) != pos and pos in [tuple(c) for c in cells]:
                cells = cells[[tuple(c) for c in cells].index(pos):]     # drop the part already driven
            out[str(rid)] = cells if cells and tuple(cells[0]) == pos else []
        return out

    def frame(self) -> dict[str, Any]:
        self.seq += 1
        metrics = self.env.episode_metrics()
        return {
            "type": "state", "sessionId": self.sid, "seq": self.seq, "episode": self.episode,
            "status": self.status, "error": self.error, "speed": self.speed, "fleetSize": self.fleet_size,
            "algorithm": self.algorithm, "policy": self.policy.describe(), "decisionMs": round(self.decision_ms, 3),
            "scenario": {"split": "live", "index": self.scenario_index, "horizon": self.env.horizon},
            "envVersion": ENV_VERSION, "state": self.env.snapshot(), "metrics": metrics,
            # real environment events (task lifecycle, safety blocks, stuck robots), newest last;
            # ids are per episode so the client can merge frames without duplicates
            "events": self.env.events[-EVENTS_PER_FRAME:],
            # routes exist only for controllers that plan them (Rule-Based BFS); learned policies choose
            # one move per step and have no route, so none is sent
            "plannedRoutes": self._planned_routes(),
        }


class SessionManager:
    def __init__(self, registry: Registry):
        self.registry = registry
        self.sessions: dict[str, Session] = {}

    def create(self, req: CreateSession) -> Session:
        if len(self.sessions) >= MAX_SESSIONS:
            self.evict_idle(force_oldest=True)
        sid = uuid.uuid4().hex[:12]
        session = Session(sid, req.fleet_size, req.algorithm, req.speed, self.registry)
        self.sessions[sid] = session
        log.info("session %s created N=%d %s", sid, req.fleet_size, req.algorithm)
        return session

    def get(self, sid: str) -> Session:
        session = self.sessions.get(sid)
        if session is None:
            raise KeyError(sid)
        session.last_seen = time.time()
        return session

    def remove(self, sid: str) -> None:
        session = self.sessions.pop(sid, None)
        if session and session.task:
            session.task.cancel()

    def evict_idle(self, force_oldest: bool = False) -> int:
        now = time.time()
        stale = [s.sid for s in self.sessions.values() if not s.sockets and now - s.last_seen > IDLE_TIMEOUT]
        if force_oldest and not stale and self.sessions:
            idle = [s for s in self.sessions.values() if not s.sockets] or list(self.sessions.values())
            stale = [min(idle, key=lambda s: s.last_seen).sid]
        for sid in stale:
            log.info("session %s evicted", sid)
            self.remove(sid)
        return len(stale)


async def broadcast(session: Session) -> None:
    frame = session.frame()
    dead = []
    for ws in list(session.sockets):
        try:
            await ws.send_json(frame)
        except Exception:
            dead.append(ws)
    for ws in dead:
        session.sockets.discard(ws)


async def run_loop(session: Session) -> None:
    try:
        while session.status == "running":
            async with session.lock:
                try:
                    session.tick()
                except Exception as exc:          # surface, never hide
                    log.exception("session %s tick failed", session.sid)
                    session.status, session.error = "error", f"simulation error: {exc}"
            await broadcast(session)
            await asyncio.sleep(1.0 / session.speed)
    except asyncio.CancelledError:
        pass


async def apply_command(session: Session, cmd: Command) -> None:
    async with session.lock:
        if cmd.type in ("start", "resume"):
            if session.status == "finished":
                raise ValueError("episode finished; reset to start a new one")
            if session.status == "error":
                raise ValueError("session is in an error state; reset it")
            session.status = "running"
        elif cmd.type == "pause":
            if session.status == "running":
                session.status = "paused"
        elif cmd.type == "reset":
            session.reset()
        elif cmd.type == "configure":
            session.configure(cmd.fleet_size, cmd.algorithm)
            if cmd.speed:
                session.speed = cmd.speed
        elif cmd.type == "set_speed":
            if cmd.speed is None:
                raise ValueError("speed is required")
            session.speed = cmd.speed
        session.error = None
    if session.status == "running" and (session.task is None or session.task.done()):
        session.task = asyncio.create_task(run_loop(session))
    await broadcast(session)


def create_app(registry_path: Path | None = None) -> FastAPI:
    registry = Registry(Path(os.environ.get("MODEL_REGISTRY", registry_path or DEFAULT_REGISTRY)))
    manager = SessionManager(registry)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async def janitor():
            while True:
                await asyncio.sleep(60)
                manager.evict_idle()
        task = asyncio.create_task(janitor())
        yield
        task.cancel()
        for sid in list(manager.sessions):
            manager.remove(sid)

    app = FastAPI(title="Warehouse fleet MARL backend", version=ENV_VERSION, lifespan=lifespan)
    origins = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", DEFAULT_ORIGINS).split(",") if o.strip()]
    origin_regex = os.environ.get("ALLOWED_ORIGIN_REGEX", DEFAULT_ORIGIN_REGEX) or None
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_origin_regex=origin_regex,
                       allow_methods=["GET", "POST", "DELETE"], allow_headers=["Content-Type"])
    app.state.manager = manager
    started = time.time()

    @app.get("/health")
    async def health():
        return {"status": "ok", "envVersion": ENV_VERSION, "uptimeSeconds": round(time.time() - started),
                "sessions": len(manager.sessions),
                "models": [f"{a}/N={n}" for (a, n) in sorted(registry.entries)],
                "modelErrors": {f"{a}/N={n}": e for (a, n), e in registry.errors.items()}}

    @app.get("/api/config")
    async def config():
        return {"envVersion": ENV_VERSION, "layout": STANDARD_LAYOUT.to_dict(), "fleetSizes": list(FLEET_SIZES),
                "algorithms": list(ALGORITHMS), "availability": registry.availability(), "horizon": HORIZON,
                "actions": list(ACTION_NAMES)}

    def lookup(sid: str) -> Session:
        try:
            return manager.get(sid)
        except KeyError:
            raise HTTPException(404, "session not found (expired or backend restarted)")

    @app.post("/api/sessions")
    async def create_session(req: CreateSession):
        try:
            session = manager.create(req)
        except (ValueError, CheckpointError) as exc:
            raise HTTPException(422, str(exc))
        return session.frame()

    @app.get("/api/sessions/{sid}")
    async def get_session(sid: str):
        return lookup(sid).frame()

    @app.post("/api/sessions/{sid}/command")
    async def command(sid: str, cmd: Command):
        session = lookup(sid)
        try:
            await apply_command(session, cmd)
        except (ValueError, CheckpointError) as exc:
            raise HTTPException(422, str(exc))
        return session.frame()

    @app.delete("/api/sessions/{sid}")
    async def delete_session(sid: str):
        lookup(sid)
        manager.remove(sid)
        return {"deleted": sid}

    @app.websocket("/ws/sessions/{sid}")
    async def ws_session(websocket: WebSocket, sid: str):
        await websocket.accept()
        try:
            session = manager.get(sid)
        except KeyError:
            await websocket.send_json({"type": "error", "code": "session_not_found",
                                       "message": "session not found (expired or backend restarted)"})
            await websocket.close(code=4404)
            return
        session.sockets.add(websocket)
        try:
            await websocket.send_json(session.frame())
            while True:
                raw = await websocket.receive_text()
                session.last_seen = time.time()
                try:
                    cmd = Command(**json.loads(raw))
                    if cmd.type == "ping":
                        await websocket.send_json({"type": "pong"})
                        continue
                    await apply_command(session, cmd)
                except (ValidationError, json.JSONDecodeError, TypeError) as exc:
                    await websocket.send_json({"type": "error", "code": "invalid_command", "message": str(exc)[:300]})
                except (ValueError, CheckpointError) as exc:
                    await websocket.send_json({"type": "error", "code": "rejected", "message": str(exc)})
        except WebSocketDisconnect:
            pass
        finally:
            session.sockets.discard(websocket)

    return app


app = create_app() if os.environ.get("FLEET_APP_IMPORT", "1") == "1" else None
