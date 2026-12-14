# Evaluation protocol (fixed before any test-set episode was run)

Written 2026-12-14, before generating or running any `test` scenario. Changes after
test results are seen are not allowed; if something must change, the old and new
results are both reported.

## Scenario splits

Scenarios come from `src/fleet/scenarios.py`. Seeds are `base + 10,000·N + index`:

| Split | Base seed | Used for |
|---|---|---|
| train | 1,000,000 | training episodes only (pool of 5,000 per fleet size, cycled) |
| validation | 2,000,000 | checkpoint selection (indices 0–19), Optuna (0–19), confirmation (1000–1019) |
| test | 3,000,000 | final evaluation only (indices 0–49) |
| live | 4,000,000 | website sessions |

The ranges are disjoint (unit test `test_scenario_splits_are_disjoint_and_deterministic`).
The test manifest records every seed and a SHA-256 digest of every task list.

## Episode definition

- Layout `standard_v2` (20×20, 48 shelf cells, 12 packing-table cells, worker corridor on row 9 with 5 crossings, 24 pickup stations, 7 docks).
- Horizon **200 steps**. Tasks per episode **2·N** (10 / 20 / 40). Half released at step 0, the rest uniformly over steps 1–80.
- Shared dispatcher: pending tasks (release order) go to the nearest idle robot. Identical for all algorithms.
- Safety shield **on** (production setting). Learned policies are also run with the shield **off** on the same scenarios to measure what the policy would physically do on its own.

## Episodes per configuration

**50 test episodes** per (algorithm, N), test indices 0–49, identical for all algorithms (matched). 3 algorithms × 3 fleet sizes = 450 shielded episodes, plus 300 unshielded episodes for QMIX and IQL. An episode is one scenario run once; robots and tasks are never counted as separate episodes.

## Policies evaluated

- **QMIX**: per fleet size, the checkpoint chosen by validation completion (ties broken by validation return) across all training seeds. Greedy decentralised execution, static legality mask only.
- **IQL**: same selection rule.
- **Rule-Based**: prioritised BFS with reservations (`src/fleet/planner.py`). Note: this is a *centralised* planner that knows every robot's plan, so it is an upper-reference baseline, not a decentralised one.

## Metrics (definitions fixed)

| Metric | Definition |
|---|---|
| Task completion rate | delivered tasks / tasks in the scenario (2·N), per episode |
| Total completed deliveries | sum of delivered tasks |
| Average delivery time | delivered_step − release_step, over delivered tasks |
| Service time | delivered_step − assigned_step |
| Throughput | delivered × 100 / episode steps |
| Physical collisions | robot overlaps or executed swaps on committed positions (shield on), or conflicts that occurred (shield off) |
| Safety interventions | moves the safety layer blocked, by type: robot conflict, swap, occupied cell, corridor, static |
| Restricted-corridor violations | executed corridor entries (shield off); blocked corridor attempts (shield on) |
| Stuck / deadlock | robot with a task makes no shortest-path progress for 25 steps (stuck event); episode with no pickup or delivery for 40 steps while tasks are open (stalled episode) |
| Average path length | moves made while holding the task, over delivered tasks |
| Waiting time | robot-steps holding a task without moving (voluntary WAIT + blocked) |

## Statistics

- 95% percentile bootstrap CIs over episodes (10,000 resamples) for per-episode means.
- Paired comparisons on matched scenarios: QMIX − IQL and QMIX − Rule-Based completion rate per episode, paired bootstrap CI of the mean difference and a two-sided Wilcoxon signed-rank test; Holm correction across the 6 comparisons.
- The N=5 target (≥ 80% completion) is reported as met only if the **lower** bound of the 95% CI is ≥ 0.80. A point estimate ≥ 0.80 with a lower bound below is reported as "point estimate above target, not statistically established".
