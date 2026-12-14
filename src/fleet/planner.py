"""Rule-Based baseline: prioritised BFS planning with next-cell reservations.

Each tick, robots plan in priority order (carrying > heading to pickup > idle,
rotating within a class so nobody starves). A robot plans a shortest path that
avoids static obstacles, the restricted corridor, cells reserved by
higher-priority robots and the current cells of robots that have not planned
yet. If no such path exists it takes the best free neighbouring step on the
static distance field, or waits. It never proposes a swap with a
higher-priority robot. The environment's safety layer still checks every move.
"""

from __future__ import annotations

from collections import deque

from src.fleet.env import FleetEnv
from src.fleet.layout import ACTION_DELTAS, WAIT, Cell


class RuleBasedPlanner:
    name = "Rule-Based"

    def __init__(self, env: FleetEnv):
        self.env = env
        self.routes: dict[int, list[Cell]] = {}

    def _bfs(self, start: Cell, goal: Cell, blocked: set[Cell]) -> list[Cell]:
        layout = self.env.layout
        if start == goal:
            return [start]
        parent: dict[Cell, Cell | None] = {start: None}
        queue = deque([start])
        while queue:
            cell = queue.popleft()
            for dx, dy in ACTION_DELTAS[:4]:
                nxt = (cell[0] + dx, cell[1] + dy)
                if nxt in parent or nxt in blocked or not layout.is_allowed(nxt):
                    continue
                parent[nxt] = cell
                if nxt == goal:
                    path = [nxt]
                    while parent[path[-1]] is not None:
                        path.append(parent[path[-1]])
                    return path[::-1]
                queue.append(nxt)
        return []

    def act(self) -> list[int]:
        env = self.env
        n = env.n
        shift = env.t % n
        order = sorted(env.robots, key=lambda r: (-env.phase(r) if env.phase(r) else 0,
                                                  (r.rid - shift) % n))
        # phase 2 (carrying) first, then phase 1, then idle (phase 0)
        order = sorted(order, key=lambda r: {2: 0, 1: 1, 0: 2}[env.phase(r)])
        positions = {r.rid: r.pos for r in env.robots}
        reserved: set[Cell] = set()
        incoming: dict[Cell, Cell] = {}   # next cell -> from cell, for swap avoidance
        planned: set[int] = set()
        actions = [WAIT] * n
        self.routes = {}
        for robot in order:
            goal = env.target(robot)
            others_now = {positions[o] for o in positions if o != robot.rid and o not in planned}
            blocked = (reserved | others_now) - {robot.pos}
            path = self._bfs(robot.pos, goal, blocked) if robot.pos != goal else [robot.pos]
            nxt = robot.pos
            if len(path) > 1:
                nxt = path[1]
            elif robot.pos != goal:
                # no collision-free route: greedy step on the static field if it helps
                here = env.distance(robot.pos, goal)
                best = None
                for dx, dy in ACTION_DELTAS[:4]:
                    cell = (robot.pos[0] + dx, robot.pos[1] + dy)
                    if cell in blocked or not env.layout.is_allowed(cell):
                        continue
                    d = env.distance(cell, goal)
                    if d >= 0 and (here < 0 or d < here) and (best is None or d < best[0]):
                        best = (d, cell)
                if best is not None:
                    nxt = best[1]
            # never swap with a robot that already reserved our cell
            if nxt != robot.pos and incoming.get(robot.pos) == nxt:
                nxt = robot.pos
            if nxt in reserved:
                nxt = robot.pos
            self.routes[robot.rid] = path
            reserved.add(nxt)
            if nxt != robot.pos:
                incoming[nxt] = robot.pos
                delta = (nxt[0] - robot.pos[0], nxt[1] - robot.pos[1])
                actions[robot.rid] = ACTION_DELTAS.index(delta)
            planned.add(robot.rid)
        return actions
