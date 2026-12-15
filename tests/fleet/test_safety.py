"""Deterministic safety-layer tests: each scenario deliberately submits unsafe actions.

For every collision type we check (a) the unsafe move is detected, (b) with the shield it
is blocked and counted as an intervention (never as a physical collision), (c) without the
shield it is counted as a physical collision event and the robots bounce back, and (d) the
committed positions stay valid. Physical collisions are never possible on committed
positions; `_verify_physical` is tested separately by forcing the resolver to let one through.
"""

import numpy as np
import pytest

from src.fleet.env import STALL_STEPS, STUCK_STEPS, FleetEnv, TaskStatus
from src.fleet.layout import DOWN, LEFT, RIGHT, STANDARD_LAYOUT, UP, WAIT
from src.fleet.scenarios import Scenario, TaskSpec, generate_scenario

L = STANDARD_LAYOUT
FAR = ((7, 3), (7, 19))          # a task far from the test area, used to give robots a task


def scenario(n, tasks, horizon=200):
    return Scenario("test", 0, 0, n, horizon, tuple(TaskSpec(i, r, p, d) for i, (r, p, d) in enumerate(tasks)))


def make(n, positions, shield=True, tasks=None):
    env = FleetEnv(n, shield=shield)
    env.reset(scenario(n, tasks or [(0, *FAR)] * n))
    for robot, pos in zip(env.robots, positions):
        robot.pos = pos
        env._reset_progress(robot)
    return env


def assign(env, pairs):
    """Explicitly set robot->task assignments (reset() dispatched from the start cells)."""
    for robot in env.robots:
        robot.task, robot.carrying = None, False
    for rid, tid in pairs:
        robot, task = env.robots[rid], env.tasks[tid]
        robot.task, task.robot, task.status = tid, rid, TaskStatus.ASSIGNED
        env._reset_progress(robot)


def positions(env):
    return [r.pos for r in env.robots]


def assert_valid(env):
    pos = positions(env)
    assert len(set(pos)) == len(pos), f"overlap {pos}"
    assert all(L.is_free(p) for p in pos)


# ---------------------------------------------------------------- 1/2 same cell, simultaneous entry
@pytest.mark.parametrize("shield", [True, False])
def test_three_robots_entering_one_cell(shield):
    env = make(3, [(8, 11), (10, 11), (9, 12)], shield)
    env.step([RIGHT, LEFT, UP])                       # all three into (9, 11)
    assert_valid(env)
    m = env.episode_metrics()
    assert m["conflict_events"] == 1
    if shield:
        assert positions(env).count((9, 11)) == 1     # exactly one winner moves
        assert m["safety_interventions"] == 2 and m["interventions"]["robot_conflict"] == 2
        assert m["physical_collisions"] == 0
    else:
        assert positions(env) == [(8, 11), (10, 11), (9, 12)]   # everyone bounces back
        assert m["physical_collisions"] == 1 and m["safety_interventions"] == 0


def test_carrying_robot_wins_a_cell_conflict():
    env = make(2, [(8, 11), (10, 11)])
    env.robots[1].carrying = True
    env.tasks[1].status = TaskStatus.PICKED_UP
    env.step([RIGHT, LEFT])
    assert positions(env) == [(8, 11), (9, 11)]
    assert env.robots[0].blocked_reason == "robot_conflict" and env.robots[1].blocked_reason is None


# ---------------------------------------------------------------- 3 swaps
@pytest.mark.parametrize("shield", [True, False])
def test_swap(shield):
    env = make(2, [(8, 11), (9, 11)], shield)
    env.step([RIGHT, LEFT])
    assert positions(env) == [(8, 11), (9, 11)]
    m = env.episode_metrics()
    assert m["conflict_events"] == 1
    if shield:
        assert m["interventions"]["swap"] == 2 and m["physical_collisions"] == 0
    else:
        assert m["physical_collisions"] == 1 and m["safety_interventions"] == 0


# ---------------------------------------------------------------- 4 occupied cells, chains
@pytest.mark.parametrize("shield", [True, False])
def test_entering_a_waiting_robot(shield):
    env = make(2, [(8, 11), (9, 11)], shield)
    env.step([RIGHT, WAIT])
    assert positions(env) == [(8, 11), (9, 11)]
    m = env.episode_metrics()
    assert m["conflict_events"] == 1
    assert (m["interventions"]["occupied"], m["physical_collisions"]) == ((1, 0) if shield else (0, 1))


def test_block_cascades_down_a_chain():
    # head blocked by a waiting robot -> every robot behind it is blocked too, nobody overlaps
    env = make(4, [(7, 11), (8, 11), (9, 11), (10, 11)])
    env.step([RIGHT, RIGHT, RIGHT, WAIT])
    assert positions(env) == [(7, 11), (8, 11), (9, 11), (10, 11)]
    assert env.stats["interventions"]["occupied"] == 3


def test_rotation_in_a_2x2_block_is_allowed():
    # four robots moving around a 2x2 square: every target cell is vacated in the same tick,
    # no two robots exchange cells, so this is a legal synchronous move (documented behaviour)
    env = make(4, [(10, 10), (11, 10), (11, 11), (10, 11)])
    env.step([RIGHT, DOWN, LEFT, UP])
    assert positions(env) == [(11, 10), (11, 11), (10, 11), (10, 10)]
    assert env.episode_metrics()["safety_interventions"] == 0


# ---------------------------------------------------------------- 5 static obstacles
@pytest.mark.parametrize("shield", [True, False])
def test_forced_move_into_shelf_never_executes(shield):
    env = make(1, [(0, 2)], shield)
    assert not env.action_masks()[0, RIGHT]            # (1, 2) is a shelf: masked for policies
    env.step([RIGHT])
    assert positions(env) == [(0, 2)]
    m = env.episode_metrics()
    assert m["interventions"]["static"] == 1 and m["physical_collisions"] == 0
    assert env.robots[0].blocked_reason == "static"


def test_moving_off_the_grid_never_executes():
    env = make(1, [(0, 0)])
    env.step([LEFT])
    env.step([UP])
    assert positions(env) == [(0, 0)] and env.stats["interventions"]["static"] == 2


# ---------------------------------------------------------------- 6 restricted corridor
def test_corridor_blocked_with_shield_and_violation_without():
    env = make(1, [(2, 8)])
    env.step([DOWN])                                    # (2, 9) is corridor
    assert positions(env) == [(2, 8)]
    assert env.episode_metrics()["corridor_attempts_blocked"] == 1
    env = make(1, [(2, 8)], shield=False)
    env.step([DOWN])
    assert positions(env) == [(2, 9)]
    m = env.episode_metrics()
    assert m["corridor_violations"] == 1 and m["corridor_attempts_blocked"] == 0


def test_corridor_crossing_points_are_open():
    env = make(1, [(4, 8)])
    env.step([DOWN])
    env.step([DOWN])
    assert positions(env) == [(4, 10)] and env.episode_metrics()["safety_interventions"] == 0


# ---------------------------------------------------------------- 7 atomic commit / blocked robots
def test_blocked_robot_keeps_position_while_others_move():
    env = make(3, [(8, 11), (9, 11), (12, 11)])
    before = positions(env)
    env.step([RIGHT, WAIT, RIGHT])
    after = positions(env)
    assert after[0] == before[0] and after[1] == before[1]     # blocked and waiting robots unchanged
    assert after[2] == (13, 11)                                 # unrelated robot moved in the same tick
    assert env.robots[0].last_executed is None and env.robots[2].last_executed == RIGHT


def test_overlap_after_commit_is_detected_independently(monkeypatch):
    env = make(2, [(8, 11), (10, 11)])
    monkeypatch.setattr(env, "_resolve_conflicts", lambda *a, **k: set())   # disable conflict resolution
    with pytest.raises(AssertionError, match="overlap"):
        env.step([RIGHT, LEFT])


def test_swap_after_commit_is_detected_independently(monkeypatch):
    env = make(2, [(8, 11), (9, 11)])
    monkeypatch.setattr(env, "_resolve_conflicts", lambda *a, **k: set())
    with pytest.raises(AssertionError, match="swap"):
        env.step([RIGHT, LEFT])


# ---------------------------------------------------------------- waiting
def test_wait_is_not_an_intervention_and_is_counted_as_waiting():
    env = make(2, [(8, 11), (12, 11)])
    env.step([WAIT, RIGHT])
    m = env.episode_metrics()
    assert m["safety_interventions"] == 0 and m["conflict_events"] == 0
    assert m["wait_steps"] == 1 and m["voluntary_wait_steps"] == 1 and m["blocked_steps"] == 0
    assert env.robots[0].blocked_reason is None
    env.step([RIGHT, WAIT])         # robot 0 still free to move; robot 1 waits
    env2 = make(2, [(8, 11), (9, 11)])
    env2.step([RIGHT, WAIT])        # blocked move counts as waiting, but as blocked, not voluntary
    m2 = env2.episode_metrics()
    assert m2["wait_steps"] == 2 and m2["blocked_steps"] == 1 and m2["voluntary_wait_steps"] == 1


# ---------------------------------------------------------------- 8/9 stuck robots and deadlock
def test_head_on_deadlock_is_detected_as_stuck_and_stalled():
    # two robots that keep trying to swap: every step is blocked; both become stuck, and the
    # episode registers a stall window once nothing has been picked up or delivered for 40 steps
    env = make(2, [(8, 11), (9, 11)], tasks=[(0, (19, 11), (19, 19)), (0, (0, 11), (1, 19))])
    for _ in range(STALL_STEPS):
        env.step([RIGHT, LEFT])
    assert all(r.stuck for r in env.robots)
    m = env.episode_metrics()
    assert m["stuck_events"] == 2 and m["stalled"] and m["stall_windows"] == 1
    assert m["interventions"]["swap"] == 2 * STALL_STEPS and m["physical_collisions"] == 0
    assert positions(env) == [(8, 11), (9, 11)]


def test_stuck_flag_clears_on_progress_and_is_counted_once():
    env = make(1, [(10, 11)], tasks=[(0, (10, 7), (10, 19))])
    for _ in range(STUCK_STEPS + 5):
        env.step([WAIT])
    assert env.robots[0].stuck and env.stats["stuck_events"] == 1
    env.step([UP])
    assert not env.robots[0].stuck and env.stats["stuck_events"] == 1


# ---------------------------------------------------------------- 10 stations
def test_two_robots_contending_for_a_pickup_station():
    # robot 0 is assigned the task at pickup (0, 3); robot 1 (other task) also steps onto it
    env = make(2, [(0, 2), (0, 4)], tasks=[(0, (0, 3), (1, 19)), (0, (7, 3), (7, 19))])
    assign(env, [(0, 0), (1, 1)])
    env.step([DOWN, UP])
    assert_valid(env)
    assert positions(env) == [(0, 3), (0, 4)]                   # lower id wins (nobody carrying)
    assert env.tasks[0].status is TaskStatus.PICKED_UP
    assert env.tasks[1].status is TaskStatus.ASSIGNED          # robot 1 never picks up a task not assigned to it


def test_standing_on_someone_elses_station_does_not_pick_up():
    env = make(2, [(0, 2), (10, 11)], tasks=[(0, (7, 3), (7, 19)), (0, (0, 3), (1, 19))])
    assign(env, [(0, 0), (1, 1)])
    env.step([DOWN, WAIT])                                      # robot 0 crosses robot 1's pickup
    assert env.tasks[1].status is TaskStatus.ASSIGNED and not env.robots[0].carrying


def test_two_carrying_robots_contending_for_a_dock():
    env = make(2, [(1, 18), (0, 19)], tasks=[(0, (7, 3), (1, 19)), (0, (10, 3), (4, 19))])
    assign(env, [(0, 0), (1, 1)])
    for r, t in zip(env.robots, env.tasks):
        r.carrying, t.status = True, TaskStatus.PICKED_UP
    env.step([DOWN, RIGHT])                                     # both into dock (1, 19)
    assert_valid(env)
    assert env.tasks[0].status is TaskStatus.DELIVERED
    assert env.tasks[1].status is TaskStatus.PICKED_UP         # wrong dock / blocked: no delivery
    assert env.episode_metrics()["interventions"]["robot_conflict"] == 1


# ---------------------------------------------------------------- counters
def test_counters_reset_between_episodes():
    env = make(2, [(8, 11), (9, 11)])
    env.step([RIGHT, LEFT])
    assert env.episode_metrics()["safety_interventions"] == 2
    env.reset(scenario(2, [(0, *FAR)] * 2))
    m = env.episode_metrics()
    assert m["safety_interventions"] == 0 and m["conflict_events"] == 0 and m["wait_steps"] == 0


@pytest.mark.parametrize("shield", [True, False])
def test_random_stress_metrics_are_consistent(shield):
    """Random (including illegal) actions on full scenarios: committed positions always valid,
    and the per-step counters add up to the episode totals."""
    rng = np.random.default_rng(1)
    for n in (5, 10, 20):
        for index in range(3):
            env = FleetEnv(n, shield=shield)
            env.reset(generate_scenario("validation", 100 + index, n))
            totals = {"collisions": 0, "conflicts": 0, "interventions": 0, "corridor": 0}
            while not env.done:
                _, _, _, info = env.step(rng.integers(0, 5, size=n))
                assert_valid(env) if shield else None
                pos = positions(env)
                assert len(set(pos)) == n and all(L.is_free(p) for p in pos)
                if shield:
                    assert not any(p in L.corridor for p in pos)
                totals["collisions"] += info.collisions
                totals["conflicts"] += info.conflict_events
                totals["interventions"] += sum(info.interventions.values())
                totals["corridor"] += info.corridor_entries
            m = env.episode_metrics()
            assert m["physical_collisions"] == totals["collisions"]
            assert m["conflict_events"] == totals["conflicts"]
            assert m["safety_interventions"] == totals["interventions"] == sum(m["interventions"].values())
            assert m["corridor_violations"] == totals["corridor"]
            if shield:
                assert m["physical_collisions"] == 0 and m["corridor_violations"] == 0
            else:
                if n == 20:
                    assert m["physical_collisions"] > 0          # dense random fleets do collide unshielded
                assert m["safety_interventions"] == m["interventions"]["static"]   # only obstacle attempts


# ---------------------------------------------------------------- event log matches state transitions
@pytest.mark.parametrize("n", [5, 20])
def test_event_log_matches_metrics(n):
    from src.fleet.planner import RuleBasedPlanner
    rng = np.random.default_rng(3)
    env = FleetEnv(n)
    env.reset(generate_scenario("validation", 7, n))
    planner = RuleBasedPlanner(env)
    while not env.done:
        actions = planner.act()
        if rng.random() < 0.3:                      # inject unsafe moves so blocks occur
            actions = list(actions)
            actions[int(rng.integers(n))] = int(rng.integers(4))
        env.step(actions)
    m = env.episode_metrics()
    kinds = [e["type"] for e in env.events]
    assert kinds.count("task_released") == m["tasks"]
    assert kinds.count("picked_up") == m["picked_up"]
    assert kinds.count("delivered") == m["delivered"]
    assert kinds.count("task_failed") == m["failed"]
    assert kinds.count("blocked") == m["safety_interventions"]   # one event per blocked robot-step
    assert kinds.count("stuck") == m["stuck_events"]
    assert kinds.count("episode_finished") == 1
    assert [e["id"] for e in env.events] == list(range(len(env.events)))
    assert all(a["t"] <= b["t"] for a, b in zip(env.events, env.events[1:]))   # chronological
    for e in env.events:
        if e["type"] == "delivered":
            assert env.tasks[e["task"]].delivered_step == e["t"] and env.tasks[e["task"]].robot == e["robot"]
