"""API / WebSocket tests for the session backend. They check behaviour, not just status codes."""

import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.fleet.server import create_app
from src.fleet.train import Trainer


@pytest.fixture(scope="module")
def trained_registry(tmp_path_factory):
    """A tiny but genuinely trained QMIX N=5 checkpoint registered for the server."""
    root = tmp_path_factory.mktemp("models")
    cfg = {"algorithm": "QMIX", "fleet_size": 5, "episodes": 2, "warmup_transitions": 50, "eval_every": 2,
           "checkpoint_every": 2, "validation_scenarios": 1, "buffer_capacity": 1000}
    Trainer(cfg, root / "run", seed=0).train()
    shutil.copy(root / "run" / "best_policy.pt", root / "qmix_n5.pt")
    (root / "registry.json").write_text(json.dumps({"models": [
        {"algorithm": "QMIX", "fleet_size": 5, "checkpoint": "qmix_n5.pt"},
        {"algorithm": "QMIX", "fleet_size": 10, "checkpoint": "qmix_n5.pt"},   # wrong fleet size on purpose
    ]}))
    return root / "registry.json"


@pytest.fixture()
def client(trained_registry):
    with TestClient(create_app(trained_registry)) as c:
        yield c


def test_health_and_config_report_real_availability(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and "QMIX/N=5" in h["models"]
    assert "QMIX/N=10" in h["modelErrors"]                       # incompatible checkpoint rejected
    cfg = client.get("/api/config").json()
    avail = {(a["algorithm"], a["fleetSize"]): a for a in cfg["availability"]}
    assert avail[("QMIX", 5)]["available"]
    assert not avail[("QMIX", 10)]["available"] and avail[("QMIX", 10)]["reason"]
    assert not avail[("IQL", 5)]["available"]
    assert avail[("Rule-Based", 20)]["available"]
    assert len(cfg["layout"]["shelves"]) == 48


def test_unavailable_model_is_an_explicit_error_not_a_fallback(client):
    r = client.post("/api/sessions", json={"fleet_size": 5, "algorithm": "IQL"})
    assert r.status_code == 422 and "checkpoint" in r.json()["detail"]


def test_invalid_inputs_rejected(client):
    assert client.post("/api/sessions", json={"fleet_size": 7, "algorithm": "Rule-Based"}).status_code == 422
    assert client.post("/api/sessions", json={"fleet_size": 5, "algorithm": "Magic"}).status_code == 422
    assert client.post("/api/sessions", json={"fleet_size": 5, "algorithm": "Rule-Based", "speed": 999}).status_code == 422
    assert client.get("/api/sessions/nope").status_code == 404
    sid = client.post("/api/sessions", json={"fleet_size": 5, "algorithm": "Rule-Based"}).json()["sessionId"]
    assert client.post(f"/api/sessions/{sid}/command", json={"type": "explode"}).status_code == 422


def test_qmix_session_runs_trained_policy_and_moves_robots(client):
    frame = client.post("/api/sessions", json={"fleet_size": 5, "algorithm": "QMIX"}).json()
    assert frame["policy"]["algorithm"] == "QMIX" and frame["policy"]["checkpoint"] == "qmix_n5.pt"
    assert len(frame["policy"]["sha256"]) == 16
    sid = frame["sessionId"]
    start = [(r["x"], r["y"]) for r in frame["state"]["robots"]]
    with client.websocket_connect(f"/ws/sessions/{sid}") as ws:
        first = ws.receive_json()
        assert first["sessionId"] == sid
        ws.send_text(json.dumps({"type": "set_speed", "speed": 20}))
        ws.receive_json()
        ws.send_text(json.dumps({"type": "start"}))
        frames = [ws.receive_json() for _ in range(15)]
    ts = [f["state"]["t"] for f in frames]
    assert max(ts) >= 10 and ts == sorted(ts)
    last = frames[-1]
    moved = [(r["x"], r["y"]) for r in last["state"]["robots"]] != start
    assert moved
    positions = [(r["x"], r["y"]) for r in last["state"]["robots"]]
    assert len(set(positions)) == 5
    assert last["metrics"]["physical_collisions"] == 0


def test_sessions_are_isolated(client):
    a = client.post("/api/sessions", json={"fleet_size": 5, "algorithm": "Rule-Based"}).json()["sessionId"]
    b = client.post("/api/sessions", json={"fleet_size": 10, "algorithm": "Rule-Based"}).json()["sessionId"]
    with client.websocket_connect(f"/ws/sessions/{a}") as ws:
        ws.receive_json()
        ws.send_text(json.dumps({"type": "set_speed", "speed": 20}))
        ws.receive_json()
        ws.send_text(json.dumps({"type": "start"}))
        for _ in range(10):
            fa = ws.receive_json()
        ws.send_text(json.dumps({"type": "pause"}))
    fb = client.get(f"/api/sessions/{b}").json()
    assert fa["state"]["t"] >= 9
    assert fb["state"]["t"] == 0 and fb["fleetSize"] == 10 and fb["status"] == "ready"


def test_pickup_and_delivery_through_api(client):
    sid = client.post("/api/sessions", json={"fleet_size": 5, "algorithm": "Rule-Based", "speed": 20}).json()["sessionId"]
    with client.websocket_connect(f"/ws/sessions/{sid}") as ws:
        ws.receive_json()
        ws.send_text(json.dumps({"type": "start"}))
        delivered = picked = 0
        for _ in range(250):
            f = ws.receive_json()
            picked = f["metrics"]["picked_up"]
            delivered = f["metrics"]["delivered"]
            statuses = {t["status"] for t in f["state"]["tasks"]}
            if f["status"] == "finished":
                break
    assert picked >= delivered > 0
    assert f["status"] == "finished" and f["metrics"]["completion_rate"] == 1.0
    assert statuses == {"delivered"}


def test_pause_resume_reset_and_configure(client):
    sid = client.post("/api/sessions", json={"fleet_size": 5, "algorithm": "Rule-Based", "speed": 20}).json()["sessionId"]
    cmd = lambda body: client.post(f"/api/sessions/{sid}/command", json=body)
    assert cmd({"type": "start"}).json()["status"] == "running"
    assert cmd({"type": "pause"}).json()["status"] == "paused"
    t_paused = client.get(f"/api/sessions/{sid}").json()["state"]["t"]
    import time
    time.sleep(0.3)
    assert client.get(f"/api/sessions/{sid}").json()["state"]["t"] == t_paused
    assert cmd({"type": "resume"}).json()["status"] == "running"
    r = cmd({"type": "reset"}).json()
    assert r["state"]["t"] == 0 and r["status"] == "ready" and r["episode"] == 2
    r = cmd({"type": "configure", "fleet_size": 20, "algorithm": "Rule-Based"}).json()
    assert r["fleetSize"] == 20 and len(r["state"]["robots"]) == 20
    bad = cmd({"type": "configure", "algorithm": "IQL"})
    assert bad.status_code == 422
    assert client.get(f"/api/sessions/{sid}").json()["algorithm"] == "Rule-Based"   # unchanged


def test_ws_invalid_command_and_unknown_session(client):
    sid = client.post("/api/sessions", json={"fleet_size": 5, "algorithm": "Rule-Based"}).json()["sessionId"]
    with client.websocket_connect(f"/ws/sessions/{sid}") as ws:
        ws.receive_json()
        ws.send_text("not json")
        assert ws.receive_json()["code"] == "invalid_command"
        ws.send_text(json.dumps({"type": "configure", "fleet_size": 3}))
        assert ws.receive_json()["code"] == "rejected"
    with client.websocket_connect("/ws/sessions/doesnotexist") as ws:
        msg = ws.receive_json()
        assert msg["code"] == "session_not_found"


def test_backend_restart_loses_sessions_cleanly(trained_registry):
    with TestClient(create_app(trained_registry)) as c1:
        sid = c1.post("/api/sessions", json={"fleet_size": 5, "algorithm": "Rule-Based"}).json()["sessionId"]
    with TestClient(create_app(trained_registry)) as c2:   # new process state
        assert c2.get(f"/api/sessions/{sid}").status_code == 404
        assert c2.post("/api/sessions", json={"fleet_size": 5, "algorithm": "QMIX"}).status_code == 200


def test_planned_routes_only_for_planning_controllers(client):
    """Rule-Based frames carry the planner's real routes (starting at the robot, unit steps); learned policies send none."""
    q = client.post("/api/sessions", json={"fleet_size": 5, "algorithm": "QMIX"}).json()
    assert q["plannedRoutes"] is None
    sid = client.post("/api/sessions", json={"fleet_size": 5, "algorithm": "Rule-Based", "speed": 20}).json()["sessionId"]
    checked = 0
    with client.websocket_connect(f"/ws/sessions/{sid}") as ws:
        ws.receive_json()
        ws.send_text(json.dumps({"type": "start"}))
        for _ in range(40):
            f = ws.receive_json()
            routes = f["plannedRoutes"]
            assert isinstance(routes, dict)
            for r in f["state"]["robots"]:
                cells = routes.get(str(r["id"]), [])
                if not cells:
                    continue
                assert tuple(cells[0]) == (r["x"], r["y"])
                for a, b in zip(cells, cells[1:]):
                    assert abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1
                checked += 1
    assert checked > 20
