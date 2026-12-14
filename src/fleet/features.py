"""Decentralised observations and centralised state for fleet-v2.

Observation (per robot, identical layout for every fleet size):
  [0:147]   7x7 local window around the robot, 3 channels flattened channel-major:
            static blocked (shelf/obstacle/out of bounds), other robot, restricted corridor
  [147:149] own position x/(W-1), y/(H-1)
  [149:152] phase one-hot: idle, heading to pickup, carrying to dock
  [152:154] target offset dx/(W-1), dy/(H-1)
  [154]     shortest-path distance to target / (W+H)
  [155:159] change in shortest-path distance for UP, DOWN, LEFT, RIGHT
            (-1 closer, 0 same, +1 further; +1 also for illegal/corridor cells)
  [159]     fraction of the episode remaining
  [160]     released-but-unassigned tasks / N
Total: 161 values. Only local sensing plus the robot's own task — no other
robot's task or intent — so execution is decentralised.

Global state (centralised training only): per robot x, y, phase one-hot (3),
target x, y = 7 values, then time remaining, pending/N, open tasks/N
=> 7N + 3 (38 for N=5, 73 for N=10, 143 for N=20).
"""

from __future__ import annotations

import numpy as np

from src.fleet.env import FleetEnv, TaskStatus

RADIUS = 3
WINDOW = 2 * RADIUS + 1
OBS_DIM = 3 * WINDOW * WINDOW + 2 + 3 + 2 + 1 + 4 + 1 + 1


def state_dim(n: int) -> int:
    return 7 * n + 3


class FeatureEncoder:
    def __init__(self, env: FleetEnv):
        self.env = env
        layout = env.layout
        h, w = layout.height, layout.width
        pad = RADIUS
        static = np.ones((h + 2 * pad, w + 2 * pad), dtype=np.float32)
        static[pad:pad + h, pad:pad + w] = layout.static_grid
        corridor = np.zeros_like(static)
        corridor[pad:pad + h, pad:pad + w] = layout.corridor_grid
        self._static = static
        self._corridor = corridor
        self._w, self._h = w, h

    def observations(self) -> np.ndarray:
        env = self.env
        n, w, h, pad = env.n, self._w, self._h, RADIUS
        robots_grid = np.zeros_like(self._static)
        for r in env.robots:
            robots_grid[r.pos[1] + pad, r.pos[0] + pad] = 1.0
        pending = sum(t.status is TaskStatus.PENDING for t in env.tasks)
        remaining = max(0.0, 1.0 - env.t / env.horizon)
        out = np.zeros((n, OBS_DIM), dtype=np.float32)
        size = WINDOW * WINDOW
        for r in env.robots:
            x, y = r.pos
            ys, xs = slice(y, y + WINDOW), slice(x, x + WINDOW)
            row = out[r.rid]
            row[0:size] = self._static[ys, xs].ravel()
            other = robots_grid[ys, xs].copy()
            other[RADIUS, RADIUS] = 0.0
            row[size:2 * size] = other.ravel()
            row[2 * size:3 * size] = self._corridor[ys, xs].ravel()
            k = 3 * size
            row[k] = x / (w - 1)
            row[k + 1] = y / (h - 1)
            row[k + 2 + env.phase(r)] = 1.0
            tx, ty = env.target(r)
            row[k + 5] = (tx - x) / (w - 1)
            row[k + 6] = (ty - y) / (h - 1)
            d = env.distance(r.pos, (tx, ty))
            row[k + 7] = (d if d >= 0 else w + h) / (w + h)
            for a, (dx, dy) in enumerate(((0, -1), (0, 1), (-1, 0), (1, 0))):
                cell = (x + dx, y + dy)
                if env.layout.is_allowed(cell):
                    nd = env.distance(cell, (tx, ty))
                    row[k + 8 + a] = 1.0 if nd < 0 or d < 0 else float(np.sign(nd - d))
                else:
                    row[k + 8 + a] = 1.0
            row[k + 12] = remaining
            row[k + 13] = pending / n
        return out

    def state(self) -> np.ndarray:
        env = self.env
        w, h = self._w, self._h
        s = np.zeros(state_dim(env.n), dtype=np.float32)
        for r in env.robots:
            base = 7 * r.rid
            s[base] = r.pos[0] / (w - 1)
            s[base + 1] = r.pos[1] / (h - 1)
            s[base + 2 + env.phase(r)] = 1.0
            tx, ty = env.target(r)
            s[base + 5] = tx / (w - 1)
            s[base + 6] = ty / (h - 1)
        k = 7 * env.n
        s[k] = max(0.0, 1.0 - env.t / env.horizon)
        s[k + 1] = sum(t.status is TaskStatus.PENDING for t in env.tasks) / env.n
        s[k + 2] = sum(t.status in (TaskStatus.PENDING, TaskStatus.ASSIGNED, TaskStatus.PICKED_UP)
                       for t in env.tasks) / env.n
        return s
