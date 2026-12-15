"""Entry point for the hosted warehouse simulator."""

import json
import os
from pathlib import Path

import torch

from src.api.warehouse_backend import create_app

ROOT = Path(__file__).resolve().parent


def create_hosted_app():
    # A small CPU instance serves inference only. Avoid OpenMP thread fan-out.
    torch.set_num_threads(int(os.environ.get("WAREHOUSE_TORCH_THREADS", "1")))
    for algorithm in ("qmix", "iql"):
        for fleet in (5, 10, 20):
            key = f"{algorithm.upper()}_CHECKPOINT_N{fleet}"
            if key not in os.environ:
                manifest = ROOT / "results" / "project25_validation" / f"{algorithm}_n{fleet}.json"
                selection = json.loads(manifest.read_text(encoding="utf-8"))
                checkpoint = ROOT / selection["selected_checkpoint"]
                if not checkpoint.exists():
                    raise FileNotFoundError(f"Missing {algorithm} N={fleet} checkpoint: {checkpoint.name}")
                os.environ[key] = str(checkpoint)
    return create_app(policy_source="auto", interval_seconds=0.35)


app = create_hosted_app()
