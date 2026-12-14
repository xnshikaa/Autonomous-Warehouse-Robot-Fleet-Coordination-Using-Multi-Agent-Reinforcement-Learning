"""Training and evaluation figures from the real run logs (no synthetic data).

  python -m src.fleet.plots --runs runs/main --eval results/fleet_v2/test --out results/fleet_v2/figures
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"QMIX": "#257de0", "IQL": "#f47230", "Rule-Based": "#00b894"}   # fixed categorical order
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 2})


def read_csv(path: Path) -> list[dict]:
    return list(csv.DictReader(open(path))) if path.exists() else []


def smooth(y, k=50):
    y = np.asarray(y, float)
    if len(y) < k:
        return y
    c = np.cumsum(np.insert(np.nan_to_num(y), 0, 0))
    out = (c[k:] - c[:-k]) / k
    return np.concatenate([np.full(k - 1, np.nan), out])


def runs_by(runs: Path):
    groups: dict[tuple[str, int], list[Path]] = {}
    for d in sorted(runs.glob("*_n*_s*")):
        alg, n, _ = d.name.split("_")
        groups.setdefault(({"qmix": "QMIX", "iql": "IQL"}[alg], int(n[1:])), []).append(d)
    return groups


def training_figure(runs: Path, out: Path, column: str, ylabel: str, fname: str, source="episodes.csv", k=50):
    groups = runs_by(runs)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=False)
    for ax, n in zip(axes, (5, 10, 20)):
        for alg in ("QMIX", "IQL"):
            for i, d in enumerate(groups.get((alg, n), [])):
                rows = read_csv(d / source)
                if not rows:
                    continue
                x = [int(r["episode"]) for r in rows]
                y = [float(r[column]) if r[column] not in ("", None) else np.nan for r in rows]
                y = smooth(y, k) if source == "episodes.csv" else y
                ax.plot(x, y, color=COLORS[alg], alpha=1.0 if i == 0 else 0.55,
                        linestyle="-" if i == 0 else "--", label=f"{alg} seed {d.name.split('_s')[-1]}")
        ax.set_title(f"N = {n}", color=TEXT, loc="left")
        ax.set_xlabel("training episode")
    axes[0].set_ylabel(ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper right", frameon=False, ncol=4)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out / fname, dpi=130)
    plt.close(fig)


def eval_figure(eval_dir: Path, out: Path) -> None:
    summary = json.loads((eval_dir / "summary.json").read_text())
    metrics = [("completion_rate", "Task completion rate", 100, "%"),
               ("throughput_per_100_steps", "Deliveries per 100 steps", 1, ""),
               ("safety_interventions", "Safety interventions / episode", 1, ""),
               ("avg_delivery_time", "Delivery time (steps)", 1, "")]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    for ax, (m, title, scale, unit) in zip(axes, metrics):
        for alg in ("QMIX", "IQL", "Rule-Based"):
            xs, ys, lo, hi = [], [], [], []
            for n in (5, 10, 20):
                s = summary.get(f"{alg}/N={n}/shield=on")
                if not s or s[m]["mean"] is None:
                    continue
                xs.append(n)
                ys.append(s[m]["mean"] * scale)
                lo.append((s[m]["mean"] - s[m]["ci_low"]) * scale)
                hi.append((s[m]["ci_high"] - s[m]["mean"]) * scale)
            if xs:
                ax.errorbar(xs, ys, yerr=[lo, hi], color=COLORS[alg], marker="o", markersize=7, capsize=3,
                            label=alg)
                ax.annotate(f"{ys[-1]:.0f}{unit}" if scale == 100 else f"{ys[-1]:.1f}", (xs[-1], ys[-1]),
                            textcoords="offset points", xytext=(6, 0), fontsize=8, color=TEXT, va="center")
        ax.set_xticks([5, 10, 20])
        ax.set_xlabel("fleet size N")
        ax.set_title(title, color=TEXT, loc="left", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False, ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(out / "test_scalability.png", dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path("runs/main"))
    ap.add_argument("--eval", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    training_figure(a.runs, a.out, "team_return", "team return (50-ep mean)", "train_return.png")
    training_figure(a.runs, a.out, "completion_rate", "training completion (50-ep mean)", "train_completion.png")
    training_figure(a.runs, a.out, "loss", "TD loss (50-ep mean)", "train_loss.png")
    training_figure(a.runs, a.out, "safety_interventions", "safety interventions / ep (50-ep mean)", "train_interventions.png")
    training_figure(a.runs, a.out, "completion_rate", "greedy validation completion", "validation_completion.png",
                    source="validation.csv")
    if a.eval:
        eval_figure(a.eval, a.out)
    print(f"figures in {a.out}")


if __name__ == "__main__":
    main()
