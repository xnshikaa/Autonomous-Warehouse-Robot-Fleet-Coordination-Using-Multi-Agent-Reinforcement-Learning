"""Multi-robot warehouse environment with a dynamic task stream (fleet-v2).

Step order (one environment tick):
  1. every robot submits an action (UP/DOWN/LEFT/RIGHT/WAIT);
  2. moves into shelves/walls are illegal (masked; if submitted anyway they are
     counted as ``static`` interventions and replaced by WAIT);
  3. safety layer (``shield=True``): corridor entries and robot-robot conflicts
     (same-cell, edge swaps, moving into a robot that stays) are blocked and
     counted as interventions. With ``shield=False`` the same conflicts become
     physical collisions (involved robots bounce back) and corridor entries are
     executed and counted as violations;
  4. positions are committed and physically re-checked;
  5. pickups / deliveries are applied on the new positions;
  6. the clock advances, newly released tasks become PENDING and the shared
     dispatcher assigns pending tasks to idle robots;
  7. rewards are computed; the episode ends at the horizon or when every task
     is delivered. Tasks not delivered by then become FAILED.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Sequence

import numpy as np

from src.fleet.layout import ACTION_DELTAS, NUM_ACTIONS, STANDARD_LAYOUT, WAIT, Cell, Layout
from src.fleet.scenarios import Scenario


class TaskStatus(str, Enum):
    SCHEDULED = "scheduled"    # not yet released
    PENDING = "pending"        # released, waiting for a robot
    ASSIGNED = "assigned"      # robot travelling to pickup
    PICKED_UP = "picked_up"    # robot carrying item to dock
    DELIVERED = "delivered"
    FAILED = "failed"          # not delivered by the end of the episode


@dataclass
class Task:
    task_id: int
    release_step: int
    pickup: Cell
    dock: Cell
    status: TaskStatus = TaskStatus.SCHEDULED
    robot: int | None = None
    assigned_step: int | None = None
    pickup_step: int | None = None
    delivered_step: int | None = None
    moves: int = 0
    failure_reason: str | None = None


@dataclass
class Robot:
    rid: int
    pos: Cell
    home: Cell
    task: int | None = None
    carrying: bool = False
    last_action: int | None = None
    last_executed: int | None = None
    blocked_reason: str | None = None
    best_distance: int = 10**6
    no_progress: int = 0
    stuck: bool = False


DEFAULT_REWARD = {
    "progress": 0.1,          # per cell of shortest-path progress toward the current target
    "pickup": 1.0,
    "delivery": 5.0,
    "time": -0.01,            # per step while holding a task
    "intervention": -0.25,    # robot-robot conflict blocked by the safety layer
    "corridor": -1.0,         # attempted (shield) or executed (no shield) corridor entry
    "static": -0.25,          # attempted move into shelf / wall (normally masked)
    "collision": -2.0,        # physical collision (only possible with shield=False)
}

STUCK_STEPS = 25   # robot with a task makes no shortest-path progress for this long
STALL_STEPS = 40   # no pickup/delivery anywhere for this long while tasks are open


@dataclass
class StepInfo:
    picked_up: list[int] = field(default_factory=list)
    delivered: list[int] = field(default_factory=list)
    interventions: dict[str, int] = field(default_factory=dict)
    conflict_events: int = 0
    collisions: int = 0
    corridor_entries: int = 0
    blocked: dict[int, str] = field(default_factory=dict)


class FleetEnv:
    def __init__(self, num_robots: int, layout: Layout = STANDARD_LAYOUT, *, shield: bool = True,
                 reward: dict | None = None):
        if not isinstance(num_robots, int) or isinstance(num_robots, bool) or num_robots <= 0:
            raise ValueError("num_robots must be a positive integer")
        if num_robots > len(layout.starts):
            raise ValueError(f"layout supports at most {len(layout.starts)} robots")
        self.n = num_robots
        self.layout = layout
        self.shield = shield
        self.reward_cfg = {**DEFAULT_REWARD, **(reward or {})}
        unknown = set(reward or {}) - set(DEFAULT_REWARD)
        if unknown:
            raise ValueError(f"unknown reward keys {sorted(unknown)}")
        self.scenario: Scenario | None = None
        self.robots: list[Robot] = []
        self.tasks: list[Task] = []
        self.t = 0
        self.done = True

    # ------------------------------------------------------------------ lifecycle
    def reset(self, scenario: Scenario) -> None:
        if scenario.fleet_size != self.n:
            raise ValueError(f"scenario is for N={scenario.fleet_size}, env has N={self.n}")
        self.scenario = scenario
        self.horizon = scenario.horizon
        self.robots = [Robot(i, self.layout.starts[i], self.layout.starts[i]) for i in range(self.n)]
        self.tasks = [Task(s.task_id, s.release_step, tuple(s.pickup), tuple(s.dock)) for s in scenario.tasks]
        for task in self.tasks:
            for cell in (task.pickup, task.dock):
                if not self.layout.is_allowed(cell):
                    raise ValueError(f"task {task.task_id} uses invalid cell {cell}")
        self.t = 0
        self.done = False
        self.last_event_step = 0
        self.stats = {
            "interventions": {"robot_conflict": 0, "swap": 0, "occupied": 0, "corridor": 0, "static": 0},
            "conflict_events": 0,
            "physical_collisions": 0,
            "corridor_entries": 0,
            "wait_steps": 0,          # robot-steps holding a task without moving
            "voluntary_wait_steps": 0,
            "blocked_steps": 0,
            "moves": 0,
            "stuck_events": 0,
            "stall_windows": 0,
            "max_quiet_steps": 0,
        }
        self._in_stall = False
        # operational event log (real state transitions only), read by the live server
        self.events: list[dict] = []
        self._blocker: dict[int, int] = {}
        self._release_and_dispatch()
        for robot in self.robots:
            self._reset_progress(robot)

    # ------------------------------------------------------------------ helpers
    def target(self, robot: Robot) -> Cell:
        if robot.task is None:
            return robot.home
        task = self.tasks[robot.task]
        return task.dock if robot.carrying else task.pickup

    def phase(self, robot: Robot) -> int:
        """0 idle, 1 heading to pickup, 2 carrying to dock."""
        if robot.task is None:
            return 0
        return 2 if robot.carrying else 1

    def distance(self, cell: Cell, goal: Cell) -> int:
        """Shortest allowed path length, or -1 (e.g. robot inside a corridor without shield)."""
        return self.layout.path_distance(cell, goal)

    def action_masks(self) -> np.ndarray:
        masks = np.zeros((self.n, NUM_ACTIONS), dtype=bool)
        for robot in self.robots:
            for a, (dx, dy) in enumerate(ACTION_DELTAS):
                masks[robot.rid, a] = a == WAIT or self.layout.is_free((robot.pos[0] + dx, robot.pos[1] + dy))
        return masks

    def _emit(self, kind: str, t: int, **fields) -> None:
        self.events.append({"id": len(self.events), "t": t, "type": kind,
                            **{k: v for k, v in fields.items() if v is not None}})

    def _reset_progress(self, robot: Robot) -> None:
        d = self.distance(robot.pos, self.target(robot))
        robot.best_distance = d if d >= 0 else 10**6
        robot.no_progress = 0
        robot.stuck = False

    def _release_and_dispatch(self) -> None:
        for task in self.tasks:
            if task.status is TaskStatus.SCHEDULED and task.release_step <= self.t:
                task.status = TaskStatus.PENDING
                self._emit("task_released", self.t, task=task.task_id)
        pending = sorted((t for t in self.tasks if t.status is TaskStatus.PENDING),
                         key=lambda t: (t.release_step, t.task_id))
        for task in pending:
            idle = [r for r in self.robots if r.task is None]
            if not idle:
                break

            def cost(r: Robot) -> tuple[int, int]:
                d = self.distance(r.pos, task.pickup)
                return (d if d >= 0 else 10**6, r.rid)

            robot = min(idle, key=cost)
            robot.task = task.task_id
            robot.carrying = False
            task.status = TaskStatus.ASSIGNED
            task.robot = robot.rid
            task.assigned_step = self.t
            self._reset_progress(robot)
            self._emit("task_assigned", self.t, task=task.task_id, robot=robot.rid)
            if robot.pos == task.pickup:          # already standing on the station
                self._pickup(robot, task)
                self._emit("picked_up", self.t, task=task.task_id, robot=robot.rid)

    def _pickup(self, robot: Robot, task: Task) -> None:
        robot.carrying = True
        task.status = TaskStatus.PICKED_UP
        task.pickup_step = self.t
        self._reset_progress(robot)

    # ------------------------------------------------------------------ step
    def step(self, actions: Sequence[int]) -> tuple[np.ndarray, float, bool, StepInfo]:
        if self.done:
            raise RuntimeError("episode finished; call reset()")
        actions = [int(a) for a in actions]
        if len(actions) != self.n:
            raise ValueError(f"expected {self.n} actions, got {len(actions)}")
        for a in actions:
            if not 0 <= a < NUM_ACTIONS:
                raise ValueError(f"invalid action {a}")
        cfg = self.reward_cfg
        info = StepInfo(interventions={k: 0 for k in self.stats["interventions"]})
        rewards = np.zeros(self.n, dtype=np.float64)
        start = {r.rid: r.pos for r in self.robots}
        targets_before = {r.rid: self.target(r) for r in self.robots}
        dist_before = {r.rid: self.distance(r.pos, targets_before[r.rid]) for r in self.robots}

        # --- 1/2: static legality
        dest: dict[int, Cell] = {}
        reason: dict[int, str] = {}
        for robot, action in zip(self.robots, actions):
            robot.last_action = action
            dx, dy = ACTION_DELTAS[action]
            cell = (robot.pos[0] + dx, robot.pos[1] + dy)
            if action != WAIT and not self.layout.is_free(cell):
                reason[robot.rid] = "static"
                info.interventions["static"] += 1
                rewards[robot.rid] += cfg["static"]
                cell = robot.pos
            dest[robot.rid] = cell

        # --- 3a: restricted corridor
        for robot in self.robots:
            cell = dest[robot.rid]
            if cell != robot.pos and cell in self.layout.corridor:
                rewards[robot.rid] += cfg["corridor"]
                if self.shield:
                    reason[robot.rid] = "corridor"
                    info.interventions["corridor"] += 1
                    dest[robot.rid] = robot.pos
                else:
                    info.corridor_entries += 1

        # --- 3b: robot-robot conflicts
        stays = self._resolve_conflicts(start, dest, reason, info, rewards)

        # --- 4: commit
        for robot in self.robots:
            moved_to = robot.pos if robot.rid in stays else dest[robot.rid]
            robot.last_executed = None if moved_to == robot.pos else actions[robot.rid]
            robot.blocked_reason = reason.get(robot.rid) if robot.rid in stays and actions[robot.rid] != WAIT else None
            robot.pos = moved_to
        self._verify_physical(start, info)
        for robot in self.robots:
            if robot.blocked_reason:
                self._emit("blocked", self.t + 1, robot=robot.rid, reason=robot.blocked_reason,
                           other=self._blocker.get(robot.rid))
        self._blocker = {}

        # --- 5: task events
        for robot in self.robots:
            moved = robot.pos != start[robot.rid]
            if robot.task is not None:
                task = self.tasks[robot.task]
                if moved:
                    task.moves += 1
                    self.stats["moves"] += 1
                else:
                    self.stats["wait_steps"] += 1
                    if actions[robot.rid] == WAIT:
                        self.stats["voluntary_wait_steps"] += 1
                    else:
                        self.stats["blocked_steps"] += 1
                rewards[robot.rid] += cfg["time"]
                if not robot.carrying and robot.pos == task.pickup:
                    self._pickup(robot, task)
                    info.picked_up.append(robot.rid)
                    self._emit("picked_up", self.t + 1, task=task.task_id, robot=robot.rid)
                    rewards[robot.rid] += cfg["pickup"]
                elif robot.carrying and robot.pos == task.dock:
                    robot.carrying = False
                    robot.task = None
                    task.status = TaskStatus.DELIVERED
                    task.delivered_step = self.t + 1
                    info.delivered.append(robot.rid)
                    self._emit("delivered", self.t + 1, task=task.task_id, robot=robot.rid)
                    rewards[robot.rid] += cfg["delivery"]
                    self._reset_progress(robot)
            elif moved:
                self.stats["moves"] += 1

        # progress toward the target held at the start of the step
        for robot in self.robots:
            before = dist_before[robot.rid]
            after = self.distance(robot.pos, targets_before[robot.rid])
            if before >= 0 and after >= 0:
                rewards[robot.rid] += cfg["progress"] * (before - after)

        # --- 6: clock, releases, dispatch
        self.t += 1
        if info.picked_up or info.delivered:
            self.last_event_step = self.t
        self._release_and_dispatch()

        # deadlock / stuck bookkeeping
        open_tasks = any(t.status in (TaskStatus.PENDING, TaskStatus.ASSIGNED, TaskStatus.PICKED_UP)
                         for t in self.tasks)
        for robot in self.robots:
            if robot.task is None:
                continue
            d = self.distance(robot.pos, self.target(robot))
            if 0 <= d < robot.best_distance:
                robot.best_distance, robot.no_progress, robot.stuck = d, 0, False
            else:
                robot.no_progress += 1
                if robot.no_progress >= STUCK_STEPS and not robot.stuck:
                    robot.stuck = True
                    self.stats["stuck_events"] += 1
                    self._emit("stuck", self.t, robot=robot.rid, task=robot.task)
        quiet = self.t - self.last_event_step
        if open_tasks:
            self.stats["max_quiet_steps"] = max(self.stats["max_quiet_steps"], quiet)
        if open_tasks and quiet >= STALL_STEPS and not self._in_stall:
            self._in_stall = True
            self.stats["stall_windows"] += 1
            self._emit("stalled", self.t, quiet_steps=quiet)
        elif quiet < STALL_STEPS:
            self._in_stall = False

        for key, value in info.interventions.items():
            self.stats["interventions"][key] += value
        self.stats["conflict_events"] += info.conflict_events
        self.stats["physical_collisions"] += info.collisions
        self.stats["corridor_entries"] += info.corridor_entries

        all_delivered = all(t.status is TaskStatus.DELIVERED for t in self.tasks)
        self.done = all_delivered or self.t >= self.horizon
        if self.done:
            for task in self.tasks:
                if task.status is not TaskStatus.DELIVERED:
                    task.failure_reason = task.status.value
                    task.status = TaskStatus.FAILED
                    self._emit("task_failed", self.t, task=task.task_id, robot=task.robot, stage=task.failure_reason)
            self._emit("episode_finished", self.t, delivered=sum(t.status is TaskStatus.DELIVERED for t in self.tasks),
                       tasks=len(self.tasks), reason="all_delivered" if all_delivered else "horizon")
        team = float(rewards.mean())
        return rewards, team, self.done, info

    def _resolve_conflicts(self, start, dest, reason, info, rewards) -> set[int]:
        """Return the robots that stay in place this tick.

        Conflicts: two robots swapping cells, several robots entering the same
        cell, or a robot entering a cell whose occupant stays. With the shield,
        the conflicting moves are blocked (the vertex-conflict winner still
        moves). Without it, every robot involved collides and bounces back.
        """
        cfg = self.reward_cfg
        occupant = {pos: rid for rid, pos in start.items()}
        stays = {rid for rid in start if dest[rid] == start[rid]}

        def block(rid: int, kind: str, other: int | None = None) -> None:
            if rid in stays:
                return
            stays.add(rid)
            if other is not None:
                self._blocker[rid] = other
            if self.shield:
                reason[rid] = kind
                info.interventions[kind] += 1
                rewards[rid] += cfg["intervention"]
            else:
                reason[rid] = "collision"
                rewards[rid] += cfg["collision"]

        # edge swaps
        for rid in sorted(start):
            if rid in stays:
                continue
            other = occupant.get(dest[rid])
            if other is not None and other != rid and other not in stays and dest[other] == start[rid] and rid < other:
                info.conflict_events += 1
                if not self.shield:
                    info.collisions += 1
                block(rid, "swap", other)
                block(other, "swap", rid)

        changed = True
        while changed:
            changed = False
            # same-cell contention among robots still moving
            groups: dict[Cell, list[int]] = {}
            for rid in start:
                if rid not in stays:
                    groups.setdefault(dest[rid], []).append(rid)
            for cell, ids in groups.items():
                if len(ids) > 1:
                    info.conflict_events += 1
                    changed = True
                    if self.shield:
                        # carrying robots first, then lowest id
                        winner = min(ids, key=lambda r: (not self.robots[r].carrying, r))
                        for rid in ids:
                            if rid != winner:
                                block(rid, "robot_conflict", winner)
                    else:
                        info.collisions += 1
                        for rid in ids:
                            block(rid, "robot_conflict")
            # entering a cell whose occupant stays
            for rid in sorted(start):
                if rid in stays:
                    continue
                other = occupant.get(dest[rid])
                if other is not None and other != rid and other in stays:
                    info.conflict_events += 1
                    if not self.shield:
                        info.collisions += 1
                        # the stationary robot is hit as well
                        rewards[other] += cfg["collision"]
                    block(rid, "occupied", other)
                    changed = True
        return stays

    def _verify_physical(self, start: dict[int, Cell], info: StepInfo) -> None:
        """Independent check on committed positions: overlaps and executed swaps."""
        positions = [r.pos for r in self.robots]
        overlaps = len(positions) - len(set(positions))
        swaps = 0
        for i in range(self.n):
            for j in range(i + 1, self.n):
                if positions[i] == start[j] and positions[j] == start[i] and positions[i] != positions[j]:
                    swaps += 1
        if overlaps or swaps:
            # should never happen: both modes resolve conflicts before committing
            info.collisions += overlaps + swaps
            raise AssertionError(f"physical overlap/swap after commit at t={self.t}: {overlaps} {swaps}")
        for robot in self.robots:
            if robot.pos in self.layout.blocked or not self.layout.in_bounds(robot.pos):
                raise AssertionError(f"robot {robot.rid} inside obstacle at {robot.pos}")

    # ------------------------------------------------------------------ metrics
    def episode_metrics(self) -> dict:
        delivered = [t for t in self.tasks if t.status is TaskStatus.DELIVERED]
        total = len(self.tasks)
        s = self.stats
        interventions = dict(s["interventions"])
        return {
            "fleet_size": self.n,
            "steps": self.t,
            "tasks": total,
            "delivered": len(delivered),
            "completion_rate": len(delivered) / total if total else 0.0,
            "picked_up": sum(t.pickup_step is not None for t in self.tasks),
            "failed": sum(t.status is TaskStatus.FAILED for t in self.tasks),
            "failed_never_assigned": sum(t.failure_reason == "pending" for t in self.tasks),
            "avg_delivery_time": float(np.mean([t.delivered_step - t.release_step for t in delivered])) if delivered else None,
            "avg_service_time": float(np.mean([t.delivered_step - t.assigned_step for t in delivered])) if delivered else None,
            "avg_path_length": float(np.mean([t.moves for t in delivered])) if delivered else None,
            "throughput_per_100_steps": 100.0 * len(delivered) / self.t if self.t else 0.0,
            "physical_collisions": s["physical_collisions"],
            "safety_interventions": sum(interventions.values()),
            "interventions": interventions,
            "conflict_events": s["conflict_events"],
            "corridor_attempts_blocked": interventions["corridor"],
            "corridor_violations": s["corridor_entries"],
            "wait_steps": s["wait_steps"],
            "voluntary_wait_steps": s["voluntary_wait_steps"],
            "blocked_steps": s["blocked_steps"],
            "moves": s["moves"],
            "stuck_events": s["stuck_events"],
            "stall_windows": s["stall_windows"],
            "stalled": s["stall_windows"] > 0,
            "max_quiet_steps": s["max_quiet_steps"],
            "shield": self.shield,
        }

    def snapshot(self) -> dict:
        """JSON-ready state used by the server and the 3D scene."""
        return {
            "t": self.t,
            "horizon": self.horizon,
            "done": self.done,
            "robots": [{
                "id": r.rid, "x": r.pos[0], "y": r.pos[1], "home": list(r.home),
                "task": r.task, "carrying": r.carrying, "phase": ["idle", "to_pickup", "to_dock"][self.phase(r)],
                "target": list(self.target(r)), "lastAction": r.last_action, "lastExecuted": r.last_executed,
                "blockedReason": r.blocked_reason, "stuck": r.stuck,
            } for r in self.robots],
            "tasks": [{
                "id": t.task_id, "status": t.status.value, "pickup": list(t.pickup), "dock": list(t.dock),
                "robot": t.robot, "releaseStep": t.release_step, "assignedStep": t.assigned_step,
                "pickupStep": t.pickup_step, "deliveredStep": t.delivered_step,
            } for t in self.tasks if t.status is not TaskStatus.SCHEDULED],
            "scheduledTasks": sum(t.status is TaskStatus.SCHEDULED for t in self.tasks),
        }
