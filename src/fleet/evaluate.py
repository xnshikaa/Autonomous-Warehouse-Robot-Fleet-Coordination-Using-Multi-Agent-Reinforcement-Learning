"""Held-out evaluation of QMIX, IQL and Rule-Based on matched scenarios.

  python -m src.fleet.evaluate --registry models/registry.json --split test --episodes 50 --out results/fleet_v2/test

Writes:
  manifest.json      scenario seeds + task digests, checkpoint hashes, protocol constants, git commit
  episodes.jsonl     one record per (algorithm, N, shield, scenario)
  summary.json       per-configuration means with 95% bootstrap CIs
  comparisons.json   paired comparisons with Holm-corrected Wilcoxon p-values
  report.md          tables
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from src.fleet import ENV_VERSION
from src.fleet.env import FleetEnv
from src.fleet.layout import FLEET_SIZES, STANDARD_LAYOUT
from src.fleet.policies import file_sha256, load_policy
from src.fleet.scenarios import HORIZON, TASKS_PER_ROBOT, generate_scenario
from src.fleet.train import git_commit

METRICS = ["completion_rate", "delivered", "avg_delivery_time", "avg_service_time", "throughput_per_100_steps",
           "physical_collisions", "safety_interventions", "conflict_events", "corridor_attempts_blocked",
           "corridor_violations", "stuck_events", "stalled", "avg_path_length", "wait_steps",
           "voluntary_wait_steps", "blocked_steps", "steps"]


def bootstrap(values, resamples=10_000, seed=0):
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if len(v) == 0:
        return {"mean": None, "ci_low": None, "ci_high": None, "n": 0}
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(resamples, len(v)))].mean(axis=1)
    return {"mean": float(v.mean()), "ci_low": float(np.percentile(means, 2.5)),
            "ci_high": float(np.percentile(means, 97.5)), "n": int(len(v))}


def run(algorithm: str, n: int, checkpoint: str | None, scenarios, shield: bool) -> list[dict]:
    env = FleetEnv(n, shield=shield)
    records = []
    for sc in scenarios:
        env.reset(sc)
        policy = load_policy(algorithm, env, checkpoint)   # fresh planner state per episode
        t0 = time.perf_counter()
        decisions = 0.0
        while not env.done:
            d0 = time.perf_counter()
            actions = policy.act()
            decisions += time.perf_counter() - d0
            env.step(actions)
        m = env.episode_metrics()
        m.update(algorithm=algorithm, scenario_index=sc.index, scenario_seed=sc.seed, scenario_digest=sc.digest(),
                 decision_ms_per_step=1000 * decisions / max(1, env.t), wall_s=time.perf_counter() - t0)
        records.append(m)
    return records


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m, adjusted, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adjusted[k] = running
    return adjusted


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", type=Path, required=True)
    ap.add_argument("--split", default="test", choices=["validation", "test"])
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--fleet-sizes", type=int, nargs="+", default=list(FLEET_SIZES))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    reg = json.loads(a.registry.read_text())
    ckpts = {(m["algorithm"], m["fleet_size"]): str((a.registry.parent / m["checkpoint"]).resolve()) for m in reg["models"]}

    manifest = {"env_version": ENV_VERSION, "layout": STANDARD_LAYOUT.layout_id, "split": a.split,
                "episodes_per_config": a.episodes, "horizon": HORIZON, "tasks_per_robot": TASKS_PER_ROBOT,
                "git_commit": git_commit(), "checkpoints": {}, "scenarios": {}}
    records: list[dict] = []
    for n in a.fleet_sizes:
        scenarios = [generate_scenario(a.split, a.start + i, n) for i in range(a.episodes)]
        manifest["scenarios"][str(n)] = [{"index": s.index, "seed": s.seed, "digest": s.digest()} for s in scenarios]
        for algorithm in ("QMIX", "IQL", "Rule-Based"):
            ck = ckpts.get((algorithm, n))
            if algorithm != "Rule-Based":
                if ck is None:
                    print(f"skip {algorithm} N={n}: no checkpoint registered")
                    continue
                manifest["checkpoints"][f"{algorithm}/N={n}"] = {"path": str(Path(ck).relative_to(Path.cwd())) if Path(ck).is_relative_to(Path.cwd()) else ck,
                                                                  "sha256": file_sha256(Path(ck))}
            shields = (True, False) if algorithm != "Rule-Based" else (True,)
            for shield in shields:
                t0 = time.time()
                recs = run(algorithm, n, ck, scenarios, shield)
                for r in recs:
                    r["fleet_size"] = n
                records.extend(recs)
                comp = np.mean([r["completion_rate"] for r in recs])
                print(f"{algorithm:10s} N={n:2d} shield={'on ' if shield else 'off'} completion {comp:.3f} "
                      f"({time.time()-t0:.0f}s)", flush=True)

    with open(a.out / "episodes.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    summary = {}
    for (alg, n, shield) in sorted({(r["algorithm"], r["fleet_size"], r["shield"]) for r in records}):
        rs = [r for r in records if (r["algorithm"], r["fleet_size"], r["shield"]) == (alg, n, shield)]
        key = f"{alg}/N={n}/shield={'on' if shield else 'off'}"
        summary[key] = {"episodes": len(rs), "total_delivered": sum(r["delivered"] for r in rs),
                        "total_tasks": sum(r["tasks"] for r in rs),
                        "stalled_episodes": sum(bool(r["stalled"]) for r in rs),
                        "mean_decision_ms": float(np.mean([r["decision_ms_per_step"] for r in rs])),
                        **{m: bootstrap([r[m] for r in rs]) for m in METRICS if m != "stalled"}}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))

    comparisons, pvals = {}, {}
    for n in a.fleet_sizes:
        base = {r["scenario_index"]: r for r in records if r["algorithm"] == "QMIX" and r["fleet_size"] == n and r["shield"]}
        for other in ("IQL", "Rule-Based"):
            oth = {r["scenario_index"]: r for r in records if r["algorithm"] == other and r["fleet_size"] == n and r["shield"]}
            idx = sorted(set(base) & set(oth))
            if not idx:
                continue
            diff = [base[i]["completion_rate"] - oth[i]["completion_rate"] for i in idx]
            key = f"QMIX-{other}/N={n}"
            p = float(wilcoxon(diff).pvalue) if any(d != 0 for d in diff) else 1.0
            pvals[key] = p
            comparisons[key] = {"metric": "completion_rate", "pairs": len(idx), "mean_difference": bootstrap(diff),
                                "wilcoxon_p": p, "qmix_better": sum(d > 0 for d in diff),
                                "other_better": sum(d < 0 for d in diff), "ties": sum(d == 0 for d in diff)}
    for k, p in holm(pvals).items():
        comparisons[k]["holm_p"] = p
    (a.out / "comparisons.json").write_text(json.dumps(comparisons, indent=2))
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    write_report(a.out, summary, comparisons, manifest)
    print(f"wrote {a.out}")


def _fmt(s, pct=False, d=2):
    if s["mean"] is None:
        return "n/a"
    f = (lambda x: f"{100*x:.1f}%") if pct else (lambda x: f"{x:.{d}f}")
    return f"{f(s['mean'])} ({f(s['ci_low'])}–{f(s['ci_high'])})"


def write_report(out: Path, summary: dict, comparisons: dict, manifest: dict) -> None:
    lines = [f"# Fleet-v2 {manifest['split']} evaluation", "",
             f"{manifest['episodes_per_config']} matched episodes per configuration; horizon {manifest['horizon']} steps; "
             f"{manifest['tasks_per_robot']}·N tasks per episode. 95% bootstrap CIs in parentheses. Commit `{manifest['git_commit']}`.", "",
             "## Shielded (production) results", "",
             "| Algorithm | N | Delivered / tasks | Completion | Delivery time | Throughput /100 steps | Physical collisions/ep | Safety interventions/ep | Corridor attempts blocked/ep | Stalled episodes | Path length | Waiting robot-steps/ep |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, s in summary.items():
        alg, n, shield = key.split("/")
        if shield != "shield=on":
            continue
        lines.append(f"| {alg} | {n[2:]} | {s['total_delivered']}/{s['total_tasks']} | {_fmt(s['completion_rate'], True)} | "
                     f"{_fmt(s['avg_delivery_time'], d=1)} | {_fmt(s['throughput_per_100_steps'])} | {_fmt(s['physical_collisions'])} | "
                     f"{_fmt(s['safety_interventions'], d=1)} | {_fmt(s['corridor_attempts_blocked'], d=1)} | "
                     f"{s['stalled_episodes']}/{s['episodes']} | {_fmt(s['avg_path_length'], d=1)} | {_fmt(s['wait_steps'], d=1)} |")
    lines += ["", "## Learned policies without the safety shield (same scenarios)", "",
              "| Algorithm | N | Completion | Physical collisions/ep | Corridor violations/ep |", "|---|---:|---:|---:|---:|"]
    for key, s in summary.items():
        alg, n, shield = key.split("/")
        if shield == "shield=off":
            lines.append(f"| {alg} | {n[2:]} | {_fmt(s['completion_rate'], True)} | {_fmt(s['physical_collisions'])} | {_fmt(s['corridor_violations'])} |")
    lines += ["", "## Paired comparisons (completion rate, matched scenarios)", "",
              "| Comparison | Mean difference (95% CI) | QMIX better / worse / tie | Wilcoxon p | Holm p |", "|---|---:|---:|---:|---:|"]
    for k, c in comparisons.items():
        md = c["mean_difference"]
        lines.append(f"| {k} | {100*md['mean']:+.1f} pts ({100*md['ci_low']:+.1f}, {100*md['ci_high']:+.1f}) | "
                     f"{c['qmix_better']} / {c['other_better']} / {c['ties']} | {c['wilcoxon_p']:.3g} | {c.get('holm_p', float('nan')):.3g} |")
    (out / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
