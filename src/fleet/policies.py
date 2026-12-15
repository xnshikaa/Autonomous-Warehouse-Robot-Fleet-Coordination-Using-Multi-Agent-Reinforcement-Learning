"""Policy loading for evaluation and the live server.

A deployable checkpoint (``policy.pt``) contains only the agent network
weights plus metadata. Learned policies act greedily on each robot's own
observation (decentralised execution) with the static legality mask.
There is no fallback: a missing or incompatible checkpoint raises.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import json

import numpy as np

from src.fleet import ENV_VERSION
from src.fleet.env import FleetEnv
from src.fleet.features import OBS_DIM, FeatureEncoder
from src.fleet.layout import NUM_ACTIONS
from src.fleet.planner import RuleBasedPlanner


class CheckpointError(RuntimeError):
    pass


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class NumpyAgent:
    """Inference-only copy of AgentNet (Linear-ReLU-Linear-ReLU-Linear) so the server needs no torch."""

    def __init__(self, weights: dict[str, np.ndarray]):
        self.layers = [(weights[f"w{i}"].astype(np.float32), weights[f"b{i}"].astype(np.float32)) for i in range(3)]

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        h = obs
        for i, (w, b) in enumerate(self.layers):
            h = h @ w.T + b
            if i < 2:
                h = np.maximum(h, 0.0)
        return h


def _agent_state_to_numpy(state: dict) -> dict[str, np.ndarray]:
    keys = ["net.0", "net.2", "net.4"]
    out = {}
    for i, k in enumerate(keys):
        out[f"w{i}"] = state[f"{k}.weight"].detach().cpu().numpy()
        out[f"b{i}"] = state[f"{k}.bias"].detach().cpu().numpy()
    return out


def load_checkpoint(path: Path) -> tuple[dict, dict[str, np.ndarray]]:
    """Return (metadata, numpy weights) from a deployable .npz or a training .pt policy file."""
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["metadata"]))
            weights = {k: data[k] for k in data.files if k != "metadata"}
        return meta, weights
    import torch  # only needed for .pt files (training machines)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return payload.get("metadata") or {}, _agent_state_to_numpy(payload["agent"])


def export_npz(pt_path: Path, npz_path: Path, extra_metadata: dict | None = None) -> Path:
    meta, weights = load_checkpoint(Path(pt_path))
    meta = {**meta, **(extra_metadata or {}), "exported_from": Path(pt_path).name,
            "source_sha256": file_sha256(Path(pt_path))}
    np.savez(npz_path, metadata=np.array(json.dumps(meta, default=str)), **weights)
    return Path(npz_path)


class LearnedPolicy:
    def __init__(self, path: str | Path, env: FleetEnv):
        path = Path(path)
        if not path.is_file():
            raise CheckpointError(f"checkpoint not found: {path}")
        meta, weights = load_checkpoint(path)
        arch = meta.get("architecture") or {}
        problems = []
        if meta.get("env_version") != ENV_VERSION:
            problems.append(f"env_version {meta.get('env_version')} != {ENV_VERSION}")
        if arch.get("num_agents") != env.n:
            problems.append(f"trained for N={arch.get('num_agents')}, env has N={env.n}")
        if arch.get("obs_dim") != OBS_DIM or arch.get("n_actions") != NUM_ACTIONS:
            problems.append("observation/action dimensions do not match")
        if weights["w0"].shape != (arch.get("agent_hidden"), OBS_DIM):
            problems.append("weight shapes do not match the declared architecture")
        if problems:
            raise CheckpointError(f"{path}: " + "; ".join(problems))
        self.metadata = meta
        self.algorithm = arch["algorithm"]
        self.name = self.algorithm
        self.path = path
        self.sha256 = file_sha256(path)
        self.net = NumpyAgent(weights)
        self.env = env
        self.encoder = FeatureEncoder(env)

    def q_values(self) -> np.ndarray:
        return self.net(self.encoder.observations())

    def act(self) -> list[int]:
        q = self.q_values()
        q[~self.env.action_masks()] = -np.inf
        return q.argmax(axis=1).tolist()

    def describe(self) -> dict:
        m = self.metadata
        return {"algorithm": self.algorithm, "checkpoint": self.path.name, "sha256": self.sha256[:16],
                "runId": m.get("run_id"), "episode": m.get("episode"), "trainingSeed": m.get("seed"),
                "validation": m.get("validation"), "trainedFleetSize": (m.get("architecture") or {}).get("num_agents"),
                "envVersion": m.get("env_version")}


def load_policy(algorithm: str, env: FleetEnv, checkpoint: str | Path | None = None):
    if algorithm == "Rule-Based":
        planner = RuleBasedPlanner(env)
        planner.describe = lambda: {"algorithm": "Rule-Based", "checkpoint": None,
                                    "note": "prioritised BFS with reservations (centralised planner)"}
        return planner
    if algorithm not in ("QMIX", "IQL"):
        raise ValueError(f"unknown algorithm {algorithm!r}")
    if checkpoint is None:
        raise CheckpointError(f"no {algorithm} checkpoint configured for N={env.n}")
    policy = LearnedPolicy(checkpoint, env)
    if policy.algorithm != algorithm:
        raise CheckpointError(f"{checkpoint} is a {policy.algorithm} checkpoint, not {algorithm}")
    return policy
