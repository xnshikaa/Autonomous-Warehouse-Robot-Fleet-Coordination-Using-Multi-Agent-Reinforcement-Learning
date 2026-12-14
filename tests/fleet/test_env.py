"""Correctness tests for the fleet-v2 environment, safety layer and task lifecycle."""

import numpy as np
import pytest

from src.fleet.env import FleetEnv, TaskStatus
from src.fleet.layout import DOWN, LEFT, RIGHT, STANDARD_LAYOUT, UP, WAIT
from src.fleet.planner import RuleBasedPlanner
from src.fleet.scenarios import Scenario, TaskSpec, generate_scenario, scenario_seed

L = STANDARD_LAYOUT


def scenario(n, tasks, horizon=200):
    return Scenario("test", 0, 0, n, horizon, tuple(TaskSpec(i, r, p, d) for i, (r, p, d) in enumerate(tasks)))


def place(env, positions):
    for robot, pos in zip(env.robots, positions):
        robot.pos = pos
        env._reset_progress(robot)


# ------------------------------------------------------------------ layout
def test_layout_is_20x20_and_consistent():
    assert (L.width, L.height) == (20, 20)
    assert len(L.shelves) == 48
    assert not (L.corridor & L.blocked)
    for cell in L.pickup_stations + L.docks + L.starts:
        assert L.is_allowed(cell)
    L.check_connected()
    assert len(L.starts) >= 20


def test_distance_matches_bfs_and_avoids_corridor():
    # crossing the corridor row is only possible at the crossings
    d = L.path_distance((2, 8), (2, 10))
    assert d > 2
    assert L.path_distance((4, 8), (4, 10)) == 2
    assert L.path_distance((1, 2), (0, 0)) == -1  # shelf cell is not a robot cell


# ------------------------------------------------------------------ scenarios
def test_scenario_splits_are_disjoint_and_deterministic():
    seeds = {s: {scenario_seed(s, i, n) for i in range(500) for n in (5, 10, 20)} for s in ("train", "validation", "test")}
    assert not (seeds["train"] & seeds["validation"]) and not (seeds["train"] & seeds["test"]) \
        and not (seeds["validation"] & seeds["test"])
    a, b = generate_scenario("test", 7, 10), generate_scenario("test", 7, 10)
    assert a == b and a.digest() == b.digest()
    assert generate_scenario("test", 8, 10).digest() != a.digest()
    assert len(a.tasks) == 20 and all(t.pickup in L.pickup_stations and t.dock in L.docks for t in a.tasks)


# ------------------------------------------------------------------ task lifecycle
def test_full_pickup_delivery_cycle_and_reassignment():
    env = FleetEnv(1)
    s = scenario(1, [(0, (7, 3), (7, 19)), (0, (10, 5), (10, 19))])
    env.reset(s)
    t0, t1 = env.tasks
    assert t0.status is TaskStatus.ASSIGNED and t0.robot == 0
    assert t1.status is TaskStatus.PENDING        # only one robot
    planner = RuleBasedPlanner(env)
    seen = []
    while not env.done:
        _, _, _, info = env.step(planner.act())
        seen.append((t0.status, t1.status))
        if info.picked_up:
            assert env.robots[0].pos == env.tasks[env.robots[0].task].pickup
    assert t0.status is TaskStatus.DELIVERED and t1.status is TaskStatus.DELIVERED
    # order: assigned -> picked up -> delivered, then the second task gets assigned
    statuses0 = [a for a, _ in seen]
    assert statuses0.index(TaskStatus.PICKED_UP) < statuses0.index(TaskStatus.DELIVERED)
    first_delivery = statuses0.index(TaskStatus.DELIVERED)
    assert seen[first_delivery][1] is TaskStatus.ASSIGNED
    assert t0.pickup_step < t0.delivered_step <= t1.assigned_step + 0 or t1.assigned_step == t0.delivered_step
    m = env.episode_metrics()
    assert m["delivered"] == 2 and m["completion_rate"] == 1.0 and m["failed"] == 0


def test_reaching_dock_without_item_is_not_a_delivery():
    env = FleetEnv(1)
    env.reset(scenario(1, [(0, (7, 3), (7, 19))]))
    place(env, [(7, 18)])
    env.step([DOWN])                       # robot now on the dock, not carrying
    assert env.robots[0].pos == (7, 19)
    assert env.tasks[0].status is TaskStatus.ASSIGNED
    assert env.episode_metrics()["delivered"] == 0


def test_undelivered_tasks_fail_at_horizon():
    env = FleetEnv(1)
    env.reset(scenario(1, [(0, (7, 3), (7, 19)), (5, (10, 5), (10, 19))], horizon=10))
    for _ in range(10):
        env.step([WAIT])
    assert env.done
    assert all(t.status is TaskStatus.FAILED for t in env.tasks)
    assert env.tasks[0].failure_reason == "assigned" and env.tasks[1].failure_reason == "pending"


def test_tasks_release_on_schedule():
    env = FleetEnv(2)
    env.reset(scenario(2, [(0, (7, 3), (7, 19)), (3, (10, 5), (10, 19))]))
    assert env.tasks[1].status is TaskStatus.SCHEDULED
    for _ in range(3):
        env.step([WAIT, WAIT])
    assert env.tasks[1].status is TaskStatus.ASSIGNED and env.tasks[1].assigned_step == 3


# ------------------------------------------------------------------ movement and safety
def test_obstacles_are_masked_and_counted_if_forced():
    env = FleetEnv(1)
    env.reset(scenario(1, [(0, (7, 3), (7, 19))]))
    place(env, [(0, 3)])                    # shelf at (1,3) to the right
    assert not env.action_masks()[0, RIGHT]
    env.step([RIGHT])
    assert env.robots[0].pos == (0, 3)
    assert env.stats["interventions"]["static"] == 1


def test_corridor_entry_blocked_by_shield_and_counted():
    env = FleetEnv(1)
    env.reset(scenario(1, [(0, (7, 3), (7, 19))]))
    place(env, [(2, 8)])
    assert env.action_masks()[0, DOWN]      # corridor is NOT masked: the policy can attempt it
    _, team, _, info = env.step([DOWN])
    assert env.robots[0].pos == (2, 8)
    assert info.interventions["corridor"] == 1
    m = env.episode_metrics()
    assert m["corridor_attempts_blocked"] == 1 and m["corridor_violations"] == 0
    assert team < 0


def test_corridor_entry_without_shield_is_a_violation():
    env = FleetEnv(1, shield=False)
    env.reset(scenario(1, [(0, (7, 3), (7, 19))]))
    place(env, [(2, 8)])
    env.step([DOWN])
    assert env.robots[0].pos == (2, 9)
    assert env.episode_metrics()["corridor_violations"] == 1


def test_same_cell_conflict_one_winner():
    env = FleetEnv(2)
    env.reset(scenario(2, [(0, (7, 3), (7, 19)), (0, (10, 5), (10, 19))]))
    place(env, [(8, 10), (10, 10)])
    env.step([RIGHT, LEFT])                 # both into (9,10)
    positions = {r.pos for r in env.robots}
    assert len(positions) == 2
    assert (9, 10) in positions
    m = env.episode_metrics()
    assert m["physical_collisions"] == 0 and m["safety_interventions"] == 1 and m["conflict_events"] == 1


def test_edge_swap_is_blocked():
    env = FleetEnv(2)
    env.reset(scenario(2, [(0, (7, 3), (7, 19)), (0, (10, 5), (10, 19))]))
    place(env, [(8, 10), (9, 10)])
    env.step([RIGHT, LEFT])
    assert [r.pos for r in env.robots] == [(8, 10), (9, 10)]
    assert env.stats["interventions"]["swap"] == 2


def test_following_a_moving_robot_is_allowed_but_not_into_a_stopped_one():
    env = FleetEnv(3)
    env.reset(scenario(3, [(0, (7, 3), (7, 19))] * 3))
    place(env, [(8, 11), (9, 11), (10, 11)])
    env.step([RIGHT, RIGHT, RIGHT])         # a moving train
    assert [r.pos for r in env.robots] == [(9, 11), (10, 11), (11, 11)]
    env.step([RIGHT, RIGHT, WAIT])          # head stops -> the chain is blocked
    assert [r.pos for r in env.robots] == [(9, 11), (10, 11), (11, 11)]
    assert env.stats["interventions"]["occupied"] == 2


def test_without_shield_conflicts_are_physical_collisions():
    env = FleetEnv(2, shield=False)
    env.reset(scenario(2, [(0, (7, 3), (7, 19)), (0, (10, 5), (10, 19))]))
    place(env, [(8, 10), (10, 10)])
    env.step([RIGHT, LEFT])
    assert [r.pos for r in env.robots] == [(8, 10), (10, 10)]   # both bounce back
    m = env.episode_metrics()
    assert m["physical_collisions"] == 1 and m["safety_interventions"] == 0


def test_random_policies_never_overlap_or_enter_obstacles():
    rng = np.random.default_rng(0)
    for n in (5, 20):
        env = FleetEnv(n)
        env.reset(generate_scenario("validation", 0, n))
        while not env.done:
            env.step([rng.integers(0, 5) for _ in range(n)])  # includes illegal moves
            positions = [r.pos for r in env.robots]
            assert len(set(positions)) == n
            assert all(L.is_free(p) for p in positions)
            assert not any(p in L.corridor for p in positions)
        assert env.episode_metrics()["physical_collisions"] == 0


def test_rule_based_planner_completes_validation_scenarios():
    for n in (5, 10, 20):
        env = FleetEnv(n)
        env.reset(generate_scenario("validation", 1, n))
        planner = RuleBasedPlanner(env)
        while not env.done:
            env.step(planner.act())
        m = env.episode_metrics()
        assert m["completion_rate"] == 1.0, m
        assert m["physical_collisions"] == 0


def test_rewards_pickup_delivery_and_progress():
    env = FleetEnv(1)
    env.reset(scenario(1, [(0, (7, 3), (7, 19))]))
    place(env, [(7, 4)])
    rewards, _, _, info = env.step([UP])   # arrives at pickup
    assert info.picked_up == [0]
    cfg = env.reward_cfg
    assert rewards[0] == pytest.approx(cfg["pickup"] + cfg["progress"] + cfg["time"])
    place(env, [(7, 18)])
    env.robots[0].carrying = True
    rewards, _, _, info = env.step([DOWN])
    assert info.delivered == [0]
    assert rewards[0] == pytest.approx(cfg["delivery"] + cfg["progress"] + cfg["time"])


def test_stuck_detection():
    env = FleetEnv(1)
    env.reset(scenario(1, [(0, (7, 3), (7, 19))]))
    for _ in range(30):
        env.step([WAIT])
    assert env.robots[0].stuck and env.stats["stuck_events"] == 1
    for _ in range(20):
        env.step([WAIT])
    assert env.episode_metrics()["stalled"]


def test_invalid_actions_rejected():
    env = FleetEnv(2)
    env.reset(generate_scenario("validation", 0, 2) if False else scenario(2, [(0, (7, 3), (7, 19))]))
    with pytest.raises(ValueError):
        env.step([0])
    with pytest.raises(ValueError):
        env.step([0, 7])
