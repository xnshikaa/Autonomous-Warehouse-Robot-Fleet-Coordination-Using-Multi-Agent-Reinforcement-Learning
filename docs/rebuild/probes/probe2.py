import sys; sys.path.insert(0,'.')
from random import Random
from src.ai.environment import WarehouseEnvironment
from src.warehouse.task_generation import generate_task_assignments
from src.evaluation.trace_generator import _qmix_provider
import glob
for n in (5,10,20):
    ck = {5:"artifacts/training/qmix_n5_v1/snapshots/episode_00600/checkpoint_state.pt",10:"artifacts/training/qmix_n10_v1/snapshots/episode_00500/checkpoint_state.pt",20:"artifacts/training/qmix_n20_v1/snapshots/episode_00200/checkpoint_state.pt"}[n]
    import os
    if not os.path.exists(ck): print(n, "missing", ck); continue
    prov = _qmix_provider(ck, n)
    done=tot=ov=0
    for s in range(20):
        env = WarehouseEnvironment(num_robots=n, max_steps=100); env.reset()
        for t in generate_task_assignments(env, Random(777000+s)): env.add_task(t.task_id,t.pickup_position,t.delivery_position,t.assigned_robot)
        for _ in range(100):
            _,_,term,_=env.step(prov(env))
            if term: break
        done+=sum(t.completed for t in env.tasks); tot+=len(env.tasks); ov+=env.safety_overrides
    print(f"existing QMIX N={n}: {done}/{tot}={done/tot:.1%} overrides/ep {ov/20:.1f}")
