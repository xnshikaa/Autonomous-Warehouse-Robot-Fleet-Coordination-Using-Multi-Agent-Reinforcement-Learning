import sys; sys.path.insert(0,'.')
from random import Random
import statistics as st
from src.ai.environment import WarehouseEnvironment
from src.warehouse.task_generation import generate_task_assignments
from src.ai.baselines.rule_based import RuleBasedController
from src.ai.live_navigation import WarehouseNavigator

def setup(n, seed, conservative):
    env = WarehouseEnvironment(num_robots=n, max_steps=100, conservative_motion=conservative)
    env.reset()
    for t in generate_task_assignments(env, Random(seed)):
        env.add_task(t.task_id, t.pickup_position, t.delivery_position, t.assigned_robot)
    return env

for n in (5,10,20):
    env = setup(n, 1, False)
    L = []
    for s in range(20):
        env = setup(n, 1000+s, False)
        for r in env.robots:
            t = env._get_robot_task(r.robot_id)
            L.append(env._path_distance(r.position, t.pickup_position)+env._path_distance(t.pickup_position, t.delivery_position))
    print(f"N={n} solo shortest path start->pickup->delivery: mean {st.mean(L):.1f} max {max(L)} min {min(L)}")
    for name, ctl, cons in (("greedy RuleBasedController", RuleBasedController, False), ("WarehouseNavigator (live)", WarehouseNavigator, True)):
        done = tot = 0; overrides = 0
        for s in range(20):
            env = setup(n, 1000+s, cons); c = ctl(env)
            for _ in range(100):
                _,_,term,_ = env.step(c.get_actions())
                if term: break
            done += sum(t.completed for t in env.tasks); tot += len(env.tasks); overrides += env.safety_overrides
        print(f"   {name}: {done}/{tot} = {done/tot:.1%}, safety overrides/ep {overrides/20:.1f}")
print("starts:", WarehouseEnvironment(20).get_active_layout().robot_starts)
