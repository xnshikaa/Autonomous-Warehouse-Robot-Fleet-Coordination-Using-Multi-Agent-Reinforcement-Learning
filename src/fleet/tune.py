"""Optuna hyperparameter study for QMIX on validation scenarios only.

Each trial trains a fresh QMIX learner for ``--episodes`` episodes (default 300,
50x the 6-episode budget of the earlier study) and scores it on validation
scenarios 0..19 at the last three evaluation points (mean completion, which
rewards stable policies rather than one lucky checkpoint). Test scenarios are
never generated here. Top configurations are re-checked with extra seeds on a
disjoint validation block (indices 1000..1019) by ``--confirm``.

Run several workers in parallel against the same SQLite storage:
  python -m src.fleet.tune --study runs/optuna/study.db --trials 4 --worker 0 &
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import optuna
import torch

from src.fleet.env import FleetEnv
from src.fleet.features import FeatureEncoder
from src.fleet.scenarios import generate_scenario
from src.fleet.train import Trainer, run_episode

BASE = {"algorithm": "QMIX", "fleet_size": 5, "eval_every": 50, "checkpoint_every": 10_000,
        "epsilon_anneal_episodes": 150, "validation_scenarios": 20}


def sample(trial: optuna.Trial) -> dict:
    """Search space v2: replay ratio, discount and target schedule were the stability drivers
    found in the diagnostic runs (runs/diag), so they are searched alongside the learning rate."""
    return {
        "lr": trial.suggest_float("lr", 1e-4, 1e-3, log=True),
        "gamma": trial.suggest_categorical("gamma", [0.9, 0.95, 0.99]),
        "train_every": trial.suggest_categorical("train_every", [1, 2, 4, 8]),
        "target_update": trial.suggest_categorical("target_update", [250, 500, 1000, 2000]),
        "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256]),
        "mixing_hidden": trial.suggest_categorical("mixing_hidden", [16, 32, 64]),
    }


def objective_factory(root: Path, episodes: int):
    def objective(trial: optuna.Trial) -> float:
        cfg = {**BASE, **sample(trial), "episodes": episodes}
        out = root / f"trial_{trial.number:03d}"
        trainer = Trainer(cfg, out, seed=1000 + trial.number)
        trainer.train()
        rows = [l.split(",") for l in (out / "validation.csv").read_text().splitlines()[1:]]
        completions = [float(r[2]) for r in rows]
        score = float(np.mean(completions[-3:]))
        trial.set_user_attr("validation_curve", completions)
        trial.set_user_attr("config", cfg)
        trial.set_user_attr("training_seed", 1000 + trial.number)
        return score
    return objective


def confirm(study: optuna.Study, root: Path, top: int, seeds: list[int], episodes: int) -> dict:
    done = [t for t in study.trials if t.value is not None]
    best = sorted(done, key=lambda t: t.value, reverse=True)[:top]
    report = {}
    for t in best:
        cfg = t.user_attrs["config"]
        scores = []
        for seed in seeds:
            out = root / f"confirm_t{t.number:03d}_s{seed}"
            trainer = Trainer({**cfg, "episodes": episodes}, out, seed=seed)
            trainer.train()
            # score the final policy on a disjoint validation block
            env = FleetEnv(cfg["fleet_size"])
            enc = FeatureEncoder(env)
            act = lambda o, m: trainer.learner.act(o, m, 0.0, trainer.rng)
            comp = [run_episode(env, enc, act, generate_scenario("validation", 1000 + i, cfg["fleet_size"]))[1]["completion_rate"]
                    for i in range(20)]
            scores.append(float(np.mean(comp)))
        report[t.number] = {"search_score": t.value, "params": t.params, "confirm_seeds": seeds,
                            "confirm_scores": scores, "confirm_mean": float(np.mean(scores))}
    (root / "confirmation.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--trials", type=int, default=4)
    p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--confirm", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    root = a.study.parent
    root.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{a.study}"
    sampler = optuna.samplers.TPESampler(seed=20261214 + a.worker, n_startup_trials=8)
    study = optuna.create_study(study_name="fleet_v2_qmix_n5_v2", storage=storage, direction="maximize",
                                sampler=sampler, load_if_exists=True)
    if a.confirm:
        print(json.dumps(confirm(study, root, top=3, seeds=[7, 8], episodes=a.episodes), indent=2))
        return
    study.optimize(objective_factory(root, a.episodes), n_trials=a.trials)


if __name__ == "__main__":
    main()
