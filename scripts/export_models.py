"""Select one deployable checkpoint per (algorithm, N) and export it to models/.

Selection uses validation data only (validation scenarios 0..19 evaluated during
training). For each run the trainer already kept best_policy.pt (highest validation
completion, ties broken by return). Across seeds we pick the run whose best
validation score is highest. Test scenarios are never consulted here.

  PYTHONPATH=. python scripts/export_models.py --runs runs/main --out models
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src.fleet.policies import export_npz, file_sha256

ALGS = {"qmix": "QMIX", "iql": "IQL"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path("runs/main"))
    ap.add_argument("--out", type=Path, default=Path("models"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    models, candidates = [], {}
    for run in sorted(a.runs.iterdir()):
        best = run / "best_policy.pt"
        if not best.exists():
            continue
        alg, n, seed = run.name.split("_")
        meta = torch.load(best, map_location="cpu", weights_only=False)["metadata"]
        v = meta["validation"]
        candidates.setdefault((alg, int(n[1:])), []).append({
            "run": run.name, "seed": int(seed[1:]), "episode": meta["episode"], "updates": meta["updates"],
            "validation_completion": v["completion_rate"], "validation_return": v["mean_return"],
            "finished": (run / "DONE").exists(), "path": best})
    for (alg, n), cands in sorted(candidates.items()):
        chosen = max(cands, key=lambda c: (c["validation_completion"], c["validation_return"]))
        dst = a.out / f"{alg}_n{n}.npz"
        export_npz(chosen["path"], dst, {"selection": "best validation completion across seeds (validation 0..19)"})
        models.append({
            "algorithm": ALGS[alg], "fleet_size": n, "checkpoint": dst.name, "sha256": file_sha256(dst),
            "run": chosen["run"], "seed": chosen["seed"], "episode": chosen["episode"], "updates": chosen["updates"],
            "validation_completion": chosen["validation_completion"],
            "candidates": [{k: c[k] for k in c if k != "path"} for c in cands]})
        print(f"{ALGS[alg]:5s} N={n:2d}: {chosen['run']} ep {chosen['episode']} val {chosen['validation_completion']:.3f}"
              f"  (others: {[round(c['validation_completion'], 3) for c in cands if c is not chosen]})")
    (a.out / "registry.json").write_text(json.dumps({"env_version": "fleet-v2.0", "models": models}, indent=2) + "\n")


if __name__ == "__main__":
    main()
