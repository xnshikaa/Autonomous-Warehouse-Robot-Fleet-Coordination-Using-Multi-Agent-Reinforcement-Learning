# Phase 1 — Baseline audit (before any code changes)

Audited commit: `e921d0a` (main, 2026-12-14). Branch for all rebuild work: `rebuild/qmix-end-to-end`.
Machine used: 4 CPU cores, 15 GB RAM, **no GPU**, Python 3.13, torch 2.15 (CPU), Node 22.

Every claim below was checked by reading the code or running it. Probe scripts are in `docs/rebuild/probes/`.

## 1. What was run

| Check | Result |
|---|---|
| `pytest` (whole suite) | **289 passed, 2 failed** in 18 s. Both failures are `tests/test_onnx_export.py`, caused by the missing `onnxscript` package (environment, not logic). |
| `npm ci && npm run build` | Builds (792 kB JS bundle, size warning only). |
| `npm run test:frontend` | 6 assertions passed (connection-status helper only; no scene, telemetry or WebSocket tests). |
| Re-measure existing QMIX N=5 checkpoint (`snapshots/episode_00600`, the one the report selected) on 20 fresh seeds | **67/100 = 67%** (report claims 78% on its holdout; plausible variance, but below 80%). |
| Final QMIX N=5 checkpoint `qmix_n5_v1/qmix.pt` on the same seeds | **45/100 = 45%**. |
| QMIX N=10 / N=20 checkpoints used in the published benchmark | **Not in the repository.** `.gitignore` excludes `qmix_n10_v1/qmix.pt` and `qmix_n20_v1/qmix.pt`. Snapshots that *are* present score 0/200 (N=10, ep 500) and 1/400 (N=20, ep 200). The published N=10/N=20 QMIX numbers cannot be reproduced from the repo. |
| Evaluation "Rule-Based" baseline (`src/ai/baselines/rule_based.py`) on 20 seeds | N=5 42%, N=10 38%, N=20 10%, with 386–1,900 safety overrides per episode. |
| Live-app rule-based navigator (`src/ai/live_navigation.py`, BFS + reservations) on the same seeds | **N=5 100%, N=10 100%, N=20 99.5%**, 0 safety overrides. |
| Public backend `marl-warehouse-backend.onrender.com` | Not reachable from this sandbox (network allowlist); status unknown. `render.yaml` sets **no checkpoint env vars and `plan: free`**, so a deployed backend would run Rule-Based only and sleep when idle. |

## 2. Architecture as implemented

```
React/Three.js (src/App.tsx, src/scene/*)
  ├─ DEFAULT: DemoStateProvider → TypeScript WarehouseEnvironment + DemoController (random waypoints)   ← frontend-only fake simulation
  └─ if WS connects: PythonWebSocketProvider → ws://…/ws
FastAPI (src/api/warehouse_backend.py, via render_backend.py)
  └─ ONE global WarehouseEnvironment shared by every connected browser
       └─ policy: QMIXController | IQL provider | WarehouseNavigator (BFS)
            auto mode: if QMIX checkpoint missing → silently Rule-Based (startupWarning only)
Python environment (src/ai/environment.py) + layouts (src/warehouse/layouts.py)
Training (src/marl/qmix_trainer.py, iql_trainer.py, train_p2_policy.py) → artifacts/training/*
Evaluation (src/evaluation/run_benchmark.py, trace_generator.py) → results/*
```

Execution chain traced: env reset → `generate_task_assignments` (1 task per robot) → `ObservationEncoder` (456-d) → `QMIXLearner.select_actions` (masked ε-greedy) → `WarehouseEnvironment.step` (safety layer, conflict resolution) → per-robot rewards → mean team reward → `ReplayBuffer` (single transitions) → `train_batch` (QMIX TD) → `CheckpointManager` → `QMIXController` → backend tick → WebSocket JSON → `WarehouseSceneController`.

## 3. Findings, by component

### Environment (`src/ai/environment.py`, `src/warehouse/*`)
- Grid 20×20, shelves at x∈{1,2,5,6,11,12,16,17}, y∈2..7 (48 cells). Human corridor = row y=9 except crossings at x∈{0,4,9,14,19}. Consistent with what the backend sends the frontend (shelves are sent in the payload, not hard-coded in Three.js). ✔
- **No dynamic tasks.** Exactly one task per robot, generated at reset. After delivery a robot has nothing to do. The brief's "become available for another task" does not exist.
- **No task state machine.** `TaskState` has only `completed: bool`; pickup state lives on the robot (`carrying_item`). No pending / assigned / failed states.
- Pickup → delivery ordering is enforced correctly (delivery only counts if `carrying_item`). ✔
- **No WAIT action.** Learned policies have 4 actions (UP/DOWN/LEFT/RIGHT) and must move every step. The rule-based navigator can return `None` (wait). This is a structural disadvantage for the learned agents and a main cause of the oscillation documented at N=20.
- Pickup cells = any free cell in the top half; delivery = any free cell in the bottom half. There are no explicit pickup or drop-off stations.
- All 20 robot starts sit in three aisle columns (x=0, 4, 9; y=0..7), which are also three of the five corridor crossings. At N=20 the fleet starts jammed in the aisles.
- Episode terminates at 100 steps; the trainer feeds this time-limit as a true terminal (`done = terminated or truncated`) while the observation contains no time feature — a non-Markov target.

### Safety
- Obstacles/bounds and the human corridor are removed by the **action mask** before the policy chooses. Corridor violations are therefore impossible by construction, and the "20/20 corridor intrusions blocked" gate tests the mask, not the policy.
- Robot–robot conflicts (same cell, swaps, follow-into-blocked) are resolved before positions are committed, so **physical collisions are always 0 by construction**. The existing reports do say this honestly and report "safety conflicts" separately. ✔
- No deadlock / stuck detection anywhere.

### QMIX (`src/marl/qmix_network.py`, `qmix_learner.py`, `qmix_trainer.py`)
- Agent network: shared 2-layer MLP (no RNN, no agent ID). Acceptable for a fully-observed-ish feed-forward setting.
- Mixer: hypernetwork weights passed through `abs()` → monotonic in each agent Q. Mathematically correct QMIX. ✔ Decentralised argmax is therefore consistent with argmax of Q_tot. ✔
- Target: max over masked next actions from target agent net, target mixer on next state; Huber loss; grad clip 10; hard target sync. ✔ (no Double-Q).
- Global state = 11·N (robot x,y,carrying + 8 task features) → 55 for N=5. ✔ matches docs.
- Observation = 456 = 50 local + 2 position + **400-cell static map (identical every step, for every robot)** + 4 path costs. The 400 static values carry no information that varies, and dominate the input.
- Time-limit handled as terminal (see above).
- Training budgets: published runs 1,000 episodes (QMIX) / 500 (IQL). `artifacts/final_training_summary.json` records an earlier run that **diverged** (loss 9.3e15, 0 completions).

### Optuna
- 100 trials, but **each trial trained for 6 episodes (369 optimizer updates)** and was scored on 6 validation episodes. Trial 47's "objective" is mostly noise; it cannot rank hyperparameters.

### Evaluation
- Separate validation (seed 20261120) and holdout manifests exist ✔, 20 episodes per config ✔, bootstrap CIs and Holm-corrected paired tests ✔. The statistics code is reasonable.
- **The "Rule-Based" baseline in the benchmark is the weak greedy controller (ignores other robots), not the BFS/reservation navigator the live app uses.** The published "QMIX 78% vs Rule-Based 46%" comparison uses a strawman; the real BFS baseline scores ~100%.
- N=10/N=20 QMIX checkpoints behind the published numbers are not committed.

### Backend (`src/api/warehouse_backend.py`)
- **Single shared mutable simulation for all visitors** (one `env`, one clock, closure state). Two browsers fight over the same robots.
- `policy_source="auto"` silently falls back to Rule-Based when no QMIX checkpoint is configured (Render config sets none).
- Has `/health`, `/readiness`, `/state`, `/ws`. No session creation endpoint, no session cleanup, no CORS config, no input schema beyond a hand-rolled parser.

### Frontend
- **Default mode is a frontend-only fake simulation** (`DemoStateProvider` + `DemoController` picking random aisle waypoints with `Math.random`). It shows "QMIX" as the algorithm while no model runs. Live mode only replaces it after a WebSocket connects.
- Scene geometry (shelves, corridors) is driven from backend state in live mode ✔; `gridToWorld` is a pure function of grid coordinates ✔.
- Hard-coded production URL `wss://marl-warehouse-backend.onrender.com/ws`.

### MLflow / deployment
- `mlruns/` is git-ignored; only screenshots of MLflow are committed. No MLflow records are reproducible from the repo.
- `render.yaml`: free plan (sleeps after 15 min idle, 512 MB RAM), no checkpoints. `Dockerfile` runs a different app (`inference_service`) than Render (`render_backend`).

## 4. Fake / demo behaviour inventory

| Item | Kind | Action planned |
|---|---|---|
| `src/state/DemoStateProvider.ts`, `src/controllers/DemoController.ts`, `FutureRLController.ts`, TS `WarehouseEnvironment.ts` | Frontend-only simulation presented as QMIX | Remove from production path |
| `policy_source="auto"` → silent Rule-Based | Silent fallback | Replace with explicit "unavailable" state |
| `"demo": "Rule-Based"` alias, `isDemoMode` | Demo logic | Remove |
| `_next_policy_actions` "visual fallback" | Demo controller in backend | Remove |
| `Math.random` in ShelfSystem/WarehouseFloor | Cosmetic crate/texture noise only | Keep (decorative, not state) |
| Generated scenario manifests, seeded task generation | Genuine generated inputs | Keep |
| `tests/*` fixtures | Test fixtures | Keep |

## 5. Discrepancies with the historical spec

| Spec | Actual |
|---|---|
| 456-d observation | True, but 400 of it is a constant static map |
| 55-d global state at N=5 | True |
| ONNX inference | Only N=5 exported; the live backend uses PyTorch, not ONNX |
| Dynamic delivery tasks | Not implemented (1 static task per robot) |
| Rule-Based/BFS baseline | Benchmark uses a greedy non-BFS-coordinated controller |
| 80% N=5 target | Missed (78% reported; 67% on fresh seeds) |

## 6. Plan for Phase 2 (decisions taken, reversible)

1. New environment core (v2) reusing the layout library: explicit pickup stations (shelf faces) and drop-off docks, **dynamic task stream** with states PENDING → ASSIGNED → PICKED_UP → DELIVERED / FAILED, a shared deterministic dispatcher (same for every algorithm), robots re-assigned after delivery.
2. Action space 5 = UP, DOWN, LEFT, RIGHT, **WAIT**.
3. Static moves into shelves/walls stay masked (physically impossible). **The corridor is no longer masked**: the safety layer blocks entries and counts them, so corridor attempts measure the policy.
4. Separate counters: physical collisions (checked on committed positions), safety interventions by type (robot vertex conflict, swap, corridor), deadlock/stuck detection.
5. Compact N-independent observation (local window + task/path features + time), time-aware global state, horizon treated consistently as terminal with time in the state.
6. QMIX kept as primary; add Double-Q targets; IQL uses the same agent net and the same team reward (ablation of the mixer). Rule-Based baseline = the BFS/reservation planner.
7. Old modules stay in the repo (their tests keep passing) but are removed from the production path.
