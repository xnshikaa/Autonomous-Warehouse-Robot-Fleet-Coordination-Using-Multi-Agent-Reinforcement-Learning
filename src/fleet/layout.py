"""Static 20x20 warehouse layout used by the environment and the 3D scene.

Coordinates are ``(x, y)`` with ``x`` to the right and ``y`` downward, matching
``gridToWorld`` in ``src/scene/gridConfig.ts``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

Cell = tuple[int, int]

# Movement actions. Ids 0-3 keep the legacy meaning; 4 is new.
UP, DOWN, LEFT, RIGHT, WAIT = 0, 1, 2, 3, 4
ACTION_NAMES = ("UP", "DOWN", "LEFT", "RIGHT", "WAIT")
ACTION_DELTAS: tuple[Cell, ...] = ((0, -1), (0, 1), (-1, 0), (1, 0), (0, 0))
NUM_ACTIONS = 5


@dataclass(frozen=True)
class Layout:
    layout_id: str
    width: int
    height: int
    shelves: frozenset[Cell]
    obstacles: frozenset[Cell]          # non-shelf obstacles (packing tables, pillars)
    corridor: frozenset[Cell]           # restricted human-worker cells (robots must not enter)
    pickup_stations: tuple[Cell, ...]   # shelf faces where items are collected
    docks: tuple[Cell, ...]             # drop-off / delivery docks
    starts: tuple[Cell, ...]            # home/parking cells, ordered so prefixes spread out
    meta: dict = field(default_factory=dict, compare=False, hash=False)

    def __post_init__(self) -> None:
        self.validate()

    # ------------------------------------------------------------------ geometry
    @cached_property
    def blocked(self) -> frozenset[Cell]:
        return self.shelves | self.obstacles

    def in_bounds(self, cell: Cell) -> bool:
        return 0 <= cell[0] < self.width and 0 <= cell[1] < self.height

    def is_free(self, cell: Cell) -> bool:
        """Physically traversable (in bounds and not shelf/obstacle)."""
        return self.in_bounds(cell) and cell not in self.blocked

    def is_allowed(self, cell: Cell) -> bool:
        """Traversable by robots under the safety rules (free and not corridor)."""
        return self.is_free(cell) and cell not in self.corridor

    @cached_property
    def static_grid(self) -> np.ndarray:
        """(H, W) float array: 1 for shelf/obstacle, else 0."""
        grid = np.zeros((self.height, self.width), dtype=np.float32)
        for x, y in self.blocked:
            grid[y, x] = 1.0
        return grid

    @cached_property
    def corridor_grid(self) -> np.ndarray:
        grid = np.zeros((self.height, self.width), dtype=np.float32)
        for x, y in self.corridor:
            grid[y, x] = 1.0
        return grid

    @cached_property
    def distance(self) -> np.ndarray:
        """All-pairs shortest path lengths over robot-allowed cells.

        ``distance[ty, tx, y, x]`` is the number of moves from (x, y) to (tx, ty);
        ``-1`` when unreachable or either cell is not allowed.
        """
        h, w = self.height, self.width
        dist = np.full((h, w, h, w), -1, dtype=np.int16)
        for ty in range(h):
            for tx in range(w):
                if not self.is_allowed((tx, ty)):
                    continue
                d = dist[ty, tx]
                d[ty, tx] = 0
                queue = deque([(tx, ty)])
                while queue:
                    cx, cy = queue.popleft()
                    for dx, dy in ACTION_DELTAS[:4]:
                        nx, ny = cx + dx, cy + dy
                        if 0 <= nx < w and 0 <= ny < h and d[ny, nx] < 0 and self.is_allowed((nx, ny)):
                            d[ny, nx] = d[cy, cx] + 1
                            queue.append((nx, ny))
        return dist

    def path_distance(self, start: Cell, goal: Cell) -> int:
        return int(self.distance[goal[1], goal[0], start[1], start[0]])

    # ---------------------------------------------------------------- validation
    def validate(self) -> None:
        for name, cells in (("shelves", self.shelves), ("obstacles", self.obstacles), ("corridor", self.corridor),
                            ("pickup_stations", self.pickup_stations), ("docks", self.docks), ("starts", self.starts)):
            for cell in cells:
                if not self.in_bounds(cell):
                    raise ValueError(f"{name} cell {cell} out of bounds")
        if self.shelves & self.obstacles:
            raise ValueError("shelves and obstacles overlap")
        if self.corridor & self.blocked:
            raise ValueError("corridor overlaps a shelf/obstacle")
        special = list(self.pickup_stations) + list(self.docks) + list(self.starts)
        for cell in special:
            if cell in self.blocked or cell in self.corridor:
                raise ValueError(f"station/dock/start {cell} is not an allowed robot cell")
        if len(set(self.starts)) != len(self.starts):
            raise ValueError("duplicate start cells")
        if set(self.pickup_stations) & set(self.docks):
            raise ValueError("pickup stations and docks overlap")

    def check_connected(self) -> None:
        """Every station, dock and start must reach every other one."""
        cells = list(self.pickup_stations) + list(self.docks) + list(self.starts)
        for a in cells:
            for b in cells:
                if self.path_distance(a, b) < 0:
                    raise ValueError(f"{a} cannot reach {b}")

    def to_dict(self) -> dict:
        return {
            "layout_id": self.layout_id,
            "width": self.width,
            "height": self.height,
            "shelves": sorted([list(c) for c in self.shelves]),
            "obstacles": sorted([list(c) for c in self.obstacles]),
            "corridor": sorted([list(c) for c in self.corridor]),
            "pickup_stations": [list(c) for c in self.pickup_stations],
            "docks": [list(c) for c in self.docks],
            "starts": [list(c) for c in self.starts],
        }


SHELF_COLUMNS = (1, 2, 5, 6, 11, 12, 16, 17)
SHELF_ROWS = range(2, 8)
CORRIDOR_ROW = 9
CORRIDOR_CROSSINGS = (0, 4, 9, 14, 19)


def _standard_layout() -> Layout:
    shelves = frozenset((x, y) for x in SHELF_COLUMNS for y in SHELF_ROWS)
    # Packing tables in the dispatch area force real routing decisions.
    obstacles = frozenset({(x, y) for x in (3, 4) for y in (13, 14)}
                          | {(x, y) for x in (9, 10) for y in (13, 14)}
                          | {(x, y) for x in (15, 16) for y in (13, 14)})
    corridor = frozenset((x, CORRIDOR_ROW) for x in range(20) if x not in CORRIDOR_CROSSINGS)
    # Pickup stations: aisle cells facing a shelf, three per shelf face.
    faces = (0, 3, 4, 7, 10, 13, 15, 18)
    pickup = tuple((x, y) for y in (3, 5, 7) for x in faces)
    docks = tuple((x, 19) for x in (1, 4, 7, 10, 13, 16, 19))
    # Home cells in two parking rows; order interleaves so any prefix is spread.
    row_a = [(x, 16) for x in range(0, 20, 2)]
    row_b = [(x, 17) for x in range(1, 20, 2)]
    starts = []
    for a, b in zip(row_a, row_b):
        starts.extend((a, b))
    # Reorder so the first 5 / 10 are spread across the width.
    order = [0, 8, 16, 4, 12, 2, 10, 18, 6, 14, 1, 9, 17, 5, 13, 3, 11, 19, 7, 15]
    starts = tuple(starts[i] for i in order)
    layout = Layout("standard_v2", 20, 20, shelves, obstacles, corridor, pickup, docks, starts,
                    meta={"corridor_row": CORRIDOR_ROW, "corridor_crossings": list(CORRIDOR_CROSSINGS)})
    layout.check_connected()
    return layout


STANDARD_LAYOUT = _standard_layout()
FLEET_SIZES = (5, 10, 20)
