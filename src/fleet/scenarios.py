"""Seeded task-stream scenarios with disjoint train / validation / test splits.

A scenario is fully determined by ``(split, index, fleet_size)``. Splits use
disjoint seed ranges, so a test scenario can never be generated during training
or validation. Manifests record the seeds and a hash of every task list.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass

from src.fleet.layout import STANDARD_LAYOUT, Layout

SPLIT_SEED_BASE = {"train": 1_000_000, "validation": 2_000_000, "test": 3_000_000, "live": 4_000_000}
SCENARIOS_PER_SPLIT = 10_000

# Protocol constants (fixed before any results were seen; see docs/rebuild/EVALUATION_PROTOCOL.md)
HORIZON = 200               # environment steps per episode
TASKS_PER_ROBOT = 2         # total tasks per episode = 2 * N
INITIAL_FRACTION = 0.5      # half the tasks are released at step 0
RELEASE_WINDOW = 80         # the rest are released uniformly over steps 1..80


@dataclass(frozen=True)
class TaskSpec:
    task_id: int
    release_step: int
    pickup: tuple[int, int]
    dock: tuple[int, int]


@dataclass(frozen=True)
class Scenario:
    split: str
    index: int
    seed: int
    fleet_size: int
    horizon: int
    tasks: tuple[TaskSpec, ...]

    def digest(self) -> str:
        payload = json.dumps([asdict(t) for t in self.tasks], sort_keys=True).encode()
        return hashlib.sha256(payload).hexdigest()[:16]


def scenario_seed(split: str, index: int, fleet_size: int) -> int:
    """Disjoint seed ranges: split base + 10,000 * N + index (index < 10,000)."""
    if split not in SPLIT_SEED_BASE:
        raise ValueError(f"unknown split {split!r}")
    if not 0 <= index < SCENARIOS_PER_SPLIT:
        raise ValueError("scenario index out of range")
    return SPLIT_SEED_BASE[split] + 10_000 * fleet_size + index


def generate_scenario(split: str, index: int, fleet_size: int, layout: Layout = STANDARD_LAYOUT,
                      horizon: int = HORIZON) -> Scenario:
    seed = scenario_seed(split, index, fleet_size)
    rng = random.Random(seed)
    total = TASKS_PER_ROBOT * fleet_size
    initial = int(round(total * INITIAL_FRACTION))
    releases = [0] * initial + sorted(rng.randint(1, RELEASE_WINDOW) for _ in range(total - initial))
    tasks = []
    for task_id, release in enumerate(releases):
        pickup = rng.choice(layout.pickup_stations)
        dock = rng.choice(layout.docks)
        tasks.append(TaskSpec(task_id, release, pickup, dock))
    return Scenario(split, index, seed, fleet_size, horizon, tuple(tasks))


def manifest(split: str, fleet_size: int, count: int, start: int = 0) -> dict:
    scenarios = [generate_scenario(split, start + i, fleet_size) for i in range(count)]
    return {
        "split": split,
        "fleet_size": fleet_size,
        "count": count,
        "horizon": HORIZON,
        "tasks_per_episode": TASKS_PER_ROBOT * fleet_size,
        "layout": STANDARD_LAYOUT.layout_id,
        "scenarios": [{"index": s.index, "seed": s.seed, "digest": s.digest()} for s in scenarios],
    }
