"""Reproducible, resumable QMIX / IQL training on fleet-v2.

Usage:
  python -m src.fleet.train --config configs/fleet/qmix_n5.json --out runs/qmix_n5_s1 --seed 1
  (re-running the same command resumes from runs/.../latest.pt)

Outputs in --out:
  config.json        resolved configuration (+ git commit)
  episodes.csv       one row per training episode (reward, deliveries, loss, epsilon, safety counters)
  validation.csv     greedy evaluation on fixed validation scenarios every eval_every episodes
  latest.pt          full training state (networks, targets, optimiser, RNG, replay buffer)
  best_policy.pt     deployable agent weights selected by validation completion only
  final_policy.pt    agent weights at the end of training
  snapshots/         periodic deployable policies
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from src.fleet import ENV_VERSION
from src.fleet.env import FleetEnv
from src.fleet.features import OBS_DIM, FeatureEncoder, state_dim
from src.fleet.layout import NUM_ACTIONS, STANDARD_LAYOUT
from src.fleet.learners import LEARNERS
from src.fleet.scenarios import generate_scenario

DEFAULTS = {
    "algorithm": "QMIX",
    "fleet_size": 5,
    "episodes": 3000,
    "train_scenarios": 5000,       # size of the training scenario pool (cycled)
    "validation_scenarios": 20,
    "eval_every": 100,
    "checkpoint_every": 100,
    "batch_size": 64,
    "buffer_capacity": 100000,
    "warmup_transitions": 5000,
    "train_every": 1,
    "lr": 5e-4,
    "gamma": 0.99,
    "target_update": 200,
    "target_tau": None,
    "grad_clip": 10.0,
    "agent_hidden": 128,
    "mixing_hidden": 32,
    "double_q": True,
    "epsilon_start": 1.0,
    "epsilon_end": 0.05,
    "epsilon_anneal_episodes": 1000,
    "reward": {},
    "shield": True,
}

EPISODE_FIELDS = ["episode", "scenario", "steps", "epsilon", "team_return", "delivered", "tasks",
                  "completion_rate", "safety_interventions", "corridor_attempts_blocked", "conflict_events",
                  "physical_collisions", "stuck_events", "stalled", "loss", "q_tot", "grad_norm",
                  "updates", "wall_seconds"]
VALIDATION_FIELDS = ["episode", "updates", "completion_rate", "completion_ci_low", "completion_ci_high",
                     "delivered", "tasks", "mean_return", "safety_interventions_per_episode",
                     "corridor_attempts_per_episode", "physical_collisions", "stalled_episodes", "is_best"]


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_episode(env: FleetEnv, enc: FeatureEncoder, act, scenario, on_step=None) -> tuple[float, dict]:
    env.reset(scenario)
    obs, state, mask = enc.observations(), enc.state(), env.action_masks()
    total = 0.0
    while not env.done:
        actions = act(obs, mask)
        _, team, done, info = env.step(actions)
        next_obs, next_state, next_mask = enc.observations(), enc.state(), env.action_masks()
        if on_step is not None:
            on_step(obs, state, actions, team, next_obs, next_state, next_mask, done)
        total += team
        obs, state, mask = next_obs, next_state, next_mask
    return total, env.episode_metrics()


def bootstrap_ci(values, resamples=2000, seed=0):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(resamples, len(values)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


class MLflowLogger:
    """Optional MLflow tracking (local file store). Resumed runs continue the same MLflow run."""

    def __init__(self, tracking_dir: Path | None, out: Path, name: str, params: dict):
        self.mlflow = None
        if tracking_dir is None:
            return
        os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
        import mlflow
        tracking_dir = Path(tracking_dir).resolve()
        tracking_dir.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(f"sqlite:///{tracking_dir / 'mlflow.db'}")
        if mlflow.get_experiment_by_name("fleet_v2") is None:
            mlflow.create_experiment("fleet_v2", artifact_location=(tracking_dir / "artifacts").as_uri())
        mlflow.set_experiment("fleet_v2")
        id_file = out / "mlflow_run_id"
        run_id = id_file.read_text().strip() if id_file.exists() else None
        run = mlflow.start_run(run_id=run_id, run_name=None if run_id else name)
        if run_id is None:
            id_file.write_text(run.info.run_id)
            mlflow.log_params({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in params.items()})
        self.mlflow = mlflow

    def log(self, metrics: dict, step: int) -> None:
        if self.mlflow:
            self.mlflow.log_metrics({k: float(v) for k, v in metrics.items() if isinstance(v, (int, float)) and v == v}, step=step)

    def artifact(self, path: Path) -> None:
        if self.mlflow and path.exists():
            self.mlflow.log_artifact(str(path))

    def end(self) -> None:
        if self.mlflow:
            self.mlflow.end_run()


class Trainer:
    def __init__(self, config: dict, out: Path, seed: int, mlflow_dir: Path | None = None):
        self.mlflow_dir = mlflow_dir
        self.cfg = {**DEFAULTS, **config}
        self.out = out
        self.seed = seed
        n = self.cfg["fleet_size"]
        self.n = n
        self.env = FleetEnv(n, shield=self.cfg["shield"], reward=self.cfg["reward"])
        self.enc = FeatureEncoder(self.env)
        self.val_env = FleetEnv(n, shield=self.cfg["shield"], reward=self.cfg["reward"])
        self.val_enc = FeatureEncoder(self.val_env)
        self.state_dim = state_dim(n)
        set_seed(seed)
        learner_cls = LEARNERS[self.cfg["algorithm"]]
        self.learner = learner_cls(n, OBS_DIM, self.state_dim, NUM_ACTIONS, hidden=self.cfg["agent_hidden"],
                                   mixing_hidden=self.cfg["mixing_hidden"], lr=self.cfg["lr"],
                                   gamma=self.cfg["gamma"], target_update=self.cfg["target_update"],
                                   grad_clip=self.cfg["grad_clip"], double_q=self.cfg["double_q"],
                                   target_tau=self.cfg["target_tau"])
        from src.fleet.learners import ReplayBuffer
        self.buffer = ReplayBuffer(self.cfg["buffer_capacity"], n, OBS_DIM, self.state_dim, NUM_ACTIONS, seed)
        self.rng = np.random.default_rng(seed)
        self.episode = 0
        self.best_val = (-1.0, -float("inf"))
        self.total_steps = 0
        self.wall_seconds = 0.0
        self.run_id = f"{self.cfg['algorithm'].lower()}_n{n}_s{seed}"

    # --------------------------------------------------------------- persistence
    def metadata(self, extra: dict | None = None) -> dict:
        return {"env_version": ENV_VERSION, "layout": STANDARD_LAYOUT.layout_id,
                "architecture": self.learner.architecture(), "seed": self.seed, "run_id": self.run_id,
                "episode": self.episode, "updates": self.learner.updates, "total_steps": self.total_steps,
                "config": self.cfg, "git_commit": git_commit(), **(extra or {})}

    def save_policy(self, path: Path, extra: dict | None = None) -> None:
        tmp = path.with_suffix(".tmp")
        torch.save({"agent": self.learner.agent.state_dict(), "metadata": self.metadata(extra)}, tmp)
        os.replace(tmp, path)

    def save_latest(self) -> None:
        payload = {
            "learner": self.learner.state_dict(), "buffer": self.buffer.state_dict(), "episode": self.episode,
            "best_val": self.best_val, "total_steps": self.total_steps, "wall_seconds": self.wall_seconds,
            "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
                    "trainer": self.rng.bit_generator.state},
            "metadata": self.metadata(),
        }
        tmp = self.out / "latest.tmp"
        torch.save(payload, tmp)
        os.replace(tmp, self.out / "latest.pt")

    def try_resume(self) -> bool:
        path = self.out / "latest.pt"
        if not path.exists():
            return False
        payload = torch.load(path, map_location="cpu", weights_only=False)
        saved_cfg = payload["metadata"]["config"]
        # the episode budget may be extended; everything else must match exactly
        diff = {k: (saved_cfg.get(k), v) for k, v in self.cfg.items() if saved_cfg.get(k) != v and k != "episodes"}
        if diff:
            raise SystemExit(f"refusing to resume: config differs {diff}")
        self.learner.load_state_dict(payload["learner"])
        self.buffer.load_state_dict(payload["buffer"])
        self.episode = payload["episode"]
        self.best_val = tuple(payload["best_val"])
        self.total_steps = payload["total_steps"]
        self.wall_seconds = payload["wall_seconds"]
        rng = payload["rng"]
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"])
        self.rng.bit_generator.state = rng["trainer"]
        # drop log rows written after the checkpoint so the CSVs match the restored state
        for name, key in (("episodes.csv", "episode"), ("validation.csv", "episode")):
            f = self.out / name
            if f.exists():
                rows = list(csv.DictReader(open(f)))
                kept = [r for r in rows if int(r[key]) <= self.episode]
                with open(f, "w", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=rows[0].keys() if rows else [])
                    if rows:
                        w.writeheader()
                        w.writerows(kept)
        return True

    # --------------------------------------------------------------- training
    def epsilon(self) -> float:
        c = self.cfg
        frac = min(1.0, self.episode / max(1, c["epsilon_anneal_episodes"]))
        return c["epsilon_start"] + frac * (c["epsilon_end"] - c["epsilon_start"])

    def validate(self) -> dict:
        c = self.cfg
        results, returns = [], []
        act = lambda obs, mask: self.learner.act(obs, mask, 0.0, self.rng)
        for i in range(c["validation_scenarios"]):
            ret, m = run_episode(self.val_env, self.val_enc, act, generate_scenario("validation", i, self.n))
            results.append(m)
            returns.append(ret)
        comp = [m["completion_rate"] for m in results]
        lo, hi = bootstrap_ci(comp)
        return {"completion_rate": float(np.mean(comp)), "completion_ci_low": lo, "completion_ci_high": hi,
                "delivered": sum(m["delivered"] for m in results), "tasks": sum(m["tasks"] for m in results),
                "mean_return": float(np.mean(returns)),
                "safety_interventions_per_episode": float(np.mean([m["safety_interventions"] for m in results])),
                "corridor_attempts_per_episode": float(np.mean([m["corridor_attempts_blocked"] for m in results])),
                "physical_collisions": sum(m["physical_collisions"] for m in results),
                "stalled_episodes": sum(m["stalled"] for m in results)}

    def _append(self, name: str, fields: list[str], row: dict) -> None:
        path = self.out / name
        new = not path.exists() or path.stat().st_size == 0
        with open(path, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)

    def train(self, max_wall_minutes: float | None = None) -> None:
        c = self.cfg
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "snapshots").mkdir(exist_ok=True)
        resumed = self.try_resume()
        (self.out / "config.json").write_text(json.dumps({"config": self.cfg, "seed": self.seed,
                                                          "git_commit": git_commit(), "env_version": ENV_VERSION,
                                                          "obs_dim": OBS_DIM, "state_dim": self.state_dim}, indent=2))
        print(f"[{self.run_id}] {'resumed at' if resumed else 'starting'} episode {self.episode}", flush=True)
        tracker = MLflowLogger(self.mlflow_dir, self.out, self.run_id, {**self.cfg, "seed": self.seed})
        started = time.time()
        while self.episode < c["episodes"]:
            t0 = time.time()
            eps = self.epsilon()
            scenario_index = self.episode % c["train_scenarios"]
            scenario = generate_scenario("train", scenario_index, self.n)
            stats = {"loss": [], "q_tot": [], "grad_norm": []}

            def act(obs, mask):
                return self.learner.act(obs, mask, eps, self.rng)

            def on_step(obs, state, actions, team, next_obs, next_state, next_mask, done):
                self.buffer.add(obs, state, actions, team, next_obs, next_state, next_mask, done)
                self.total_steps += 1
                if self.buffer.size >= c["warmup_transitions"] and self.total_steps % c["train_every"] == 0:
                    res = self.learner.update(self.buffer.sample(c["batch_size"]))
                    for k in stats:
                        stats[k].append(res[k])

            ret, m = run_episode(self.env, self.enc, act, scenario, on_step)
            self.episode += 1
            dt = time.time() - t0
            self.wall_seconds += dt
            self._append("episodes.csv", EPISODE_FIELDS, {
                "episode": self.episode, "scenario": scenario_index, "steps": m["steps"], "epsilon": round(eps, 4),
                "team_return": round(ret, 4), "delivered": m["delivered"], "tasks": m["tasks"],
                "completion_rate": round(m["completion_rate"], 4), "safety_interventions": m["safety_interventions"],
                "corridor_attempts_blocked": m["corridor_attempts_blocked"], "conflict_events": m["conflict_events"],
                "physical_collisions": m["physical_collisions"], "stuck_events": m["stuck_events"],
                "stalled": int(m["stalled"]),
                **{k: (round(float(np.mean(v)), 5) if v else "") for k, v in stats.items()},
                "updates": self.learner.updates, "wall_seconds": round(self.wall_seconds, 1)})
            if self.episode % 10 == 0:
                tracker.log({"train_return": ret, "train_completion": m["completion_rate"], "epsilon": eps,
                             "train_interventions": m["safety_interventions"],
                             **{f"train_{k}": float(np.mean(v)) for k, v in stats.items() if v}}, self.episode)
            if self.episode % c["eval_every"] == 0 or self.episode == c["episodes"]:
                v = self.validate()
                tracker.log({f"val_{k}": x for k, x in v.items()}, self.episode)
                key = (v["completion_rate"], v["mean_return"])
                is_best = key > self.best_val
                if is_best:
                    self.best_val = key
                    self.save_policy(self.out / "best_policy.pt", {"validation": v, "selected_by": "validation completion, then return"})
                self._append("validation.csv", VALIDATION_FIELDS, {"episode": self.episode,
                                                                   "updates": self.learner.updates, **v,
                                                                   "is_best": int(is_best)})
                print(f"[{self.run_id}] ep {self.episode} eps {eps:.2f} val completion {v['completion_rate']:.3f} "
                      f"[{v['completion_ci_low']:.2f},{v['completion_ci_high']:.2f}] return {v['mean_return']:.2f} "
                      f"interventions/ep {v['safety_interventions_per_episode']:.1f} "
                      f"{'*best*' if is_best else ''} ({self.wall_seconds/60:.1f} min)", flush=True)
            if self.episode % c["checkpoint_every"] == 0 or self.episode == c["episodes"]:
                self.save_policy(self.out / "snapshots" / f"policy_ep{self.episode:05d}.pt")
                self.save_latest()
            if max_wall_minutes is not None and (time.time() - started) / 60 > max_wall_minutes:
                self.save_latest()
                print(f"[{self.run_id}] wall budget reached at episode {self.episode}; resume later", flush=True)
                tracker.end()
                return
        self.save_policy(self.out / "final_policy.pt")
        self.save_latest()
        (self.out / "DONE").write_text(str(self.episode))
        for name in ("episodes.csv", "validation.csv", "config.json", "best_policy.pt"):
            tracker.artifact(self.out / name)
        tracker.end()
        print(f"[{self.run_id}] finished {self.episode} episodes, {self.learner.updates} updates", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--episodes", type=int, help="override episode budget (e.g. smoke test)")
    p.add_argument("--max-wall-minutes", type=float)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--mlflow-dir", type=Path, help="local MLflow directory; runs go to <dir>/mlflow.db (e.g. runs/mlflow)")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    cfg = json.loads(a.config.read_text())
    if a.episodes is not None:
        cfg["episodes"] = a.episodes
    Trainer(cfg, a.out, a.seed, a.mlflow_dir).train(a.max_wall_minutes)


if __name__ == "__main__":
    main()
