"""Policy loading for evaluation and the live server.

A deployable checkpoint (``policy.pt``) contains only the agent network
weights plus metadata. Learned policies act greedily on each robot's own
observation (decentralised execution) with the static legality mask.
There is no fallback: a missing or incompatible checkpoint raises.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from src.fleet import ENV_VERSION
from src.fleet.env import FleetEnv
from src.fleet.features import OBS_DIM, FeatureEncoder
from src.fleet.layout import NUM_ACTIONS
from src.fleet.learners import AgentNet
from src.fleet.planner import RuleBasedPlanner


class CheckpointError(RuntimeError):
    pass


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class LearnedPolicy:
    def __init__(self, path: str | Path, env: FleetEnv):
        path = Path(path)
        if not path.is_file():
            raise CheckpointError(f"checkpoint not found: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        meta = payload.get("metadata") or {}
        arch = meta.get("architecture") or {}
        problems = []
        if meta.get("env_version") != ENV_VERSION:
            problems.append(f"env_version {meta.get('env_version')} != {ENV_VERSION}")
        if arch.get("num_agents") != env.n:
            problems.append(f"trained for N={arch.get('num_agents')}, env has N={env.n}")
        if arch.get("obs_dim") != OBS_DIM or arch.get("n_actions") != NUM_ACTIONS:
            problems.append("observation/action dimensions do not match")
        if problems:
            raise CheckpointError(f"{path}: " + "; ".join(problems))
        self.metadata = meta
        self.algorithm = arch["algorithm"]
        self.name = self.algorithm
        self.path = path
        self.sha256 = file_sha256(path)
        self.net = AgentNet(arch["obs_dim"], arch["n_actions"], arch["agent_hidden"])
        self.net.load_state_dict(payload["agent"])
        self.net.eval()
        self.env = env
        self.encoder = FeatureEncoder(env)

    @torch.no_grad()
    def act(self) -> list[int]:
        obs = torch.from_numpy(self.encoder.observations())
        q = self.net(obs).numpy()
        q[~self.env.action_masks()] = -np.inf
        return q.argmax(axis=1).tolist()

    def describe(self) -> dict:
        m = self.metadata
        return {"algorithm": self.algorithm, "checkpoint": self.path.name, "checkpointPath": str(self.path),
                "sha256": self.sha256[:16], "runId": m.get("run_id"), "episode": m.get("episode"),
                "trainingSeed": m.get("seed"), "validation": m.get("validation")}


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
