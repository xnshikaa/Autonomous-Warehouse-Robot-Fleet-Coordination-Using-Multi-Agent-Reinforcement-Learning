# Autonomous Warehouse Robot Fleet Coordination with Multi-Agent Reinforcement Learning

**Project documentation and technical report**

| | |
|---|---|
| Branch documented | `redesign/digital-twin` (the branch chosen for deployment) |
| Environment version | `fleet-v2.0` (layout `standard_v2`) |
| Final test evaluation | commit `58e8503`, `results/fleet_v2/test/` |
| Extended audit | commit `116c513`, `results/fleet_v2/audit/` |
| Report date | 15 December 2026 |

> **How to read this report.** Every number in a results table was copied from a saved
> evaluation artifact in this repository, and the file is named next to each table. Where a
> claim cannot be re-checked from a saved artifact, the text says so. Section 13 separates
> **what the system implements** from **what was experimentally demonstrated**, and
> Section 14 lists the limitations. Older documents in the repository root (for example
> `FINAL_EVALUATION_REPORT.md`, `PROJECT_COMPLETION_REPORT.md` and `MODEL_CARD.md`) describe the
> **previous** system. They are superseded and their numbers do not match this one (Section 13.4).

---

## Executive summary

This project trains a fleet of warehouse robots (5, 10 or 20 robots) to pick up and deliver
parcels on a shared 20×20 grid without colliding. The robots learn with **QMIX**, a cooperative
multi-agent reinforcement learning algorithm. Two baselines run on exactly the same scenarios:
**IQL**, where each robot learns on its own, and a **centralised Rule-Based planner** (prioritised
BFS with reservations). A web application runs the trained models live in the browser as a 3D
digital twin. The Python backend is the only source of truth for every robot position and task.

The project was rebuilt end to end after an audit showed that the original repository's
published results could not be reproduced (Section 2.2). The rebuild has these parts:

- a new environment with a defined task lifecycle and a safety shield;
- hyperparameter tuning with Optuna on validation scenarios only;
- 12 training runs (2 seeds × 2 algorithms × 3 fleet sizes) on CPU;
- an evaluation protocol written before the test set was touched;
- 50 matched test episodes per configuration, with bootstrap confidence intervals and paired
  statistical tests;
- a 200-episode extended audit and an other-seed audit.

**Main results** (shielded, 50 test episodes per configuration, `results/fleet_v2/test/report.md`):

| Fleet size | QMIX completion | IQL completion | Rule-Based completion | Collisions (all) |
|---|---|---|---|---|
| N = 5 | **99.8%** (99.4–100.0) | 98.6% (97.4–99.6) | 100.0% | 0 |
| N = 10 | **99.3%** (98.7–99.8) | 98.1% (96.8–99.2) | 99.7% | 0 |
| N = 20 | **99.1%** (98.7–99.5) | 93.0% (91.8–94.2) | 99.8% | 0 |

What these results mean:

- **QMIX beats IQL at N=20 by a clear margin:** +6.1 percentage points, Holm-corrected
  p = 1.1×10⁻⁷. On the 200-episode extended audit the margin is +8.3 points, and QMIX is
  significantly better at every fleet size.
- **QMIX does not beat the centralised planner.** The planner sees every robot's plan, so it is
  an upper reference. It completes slightly more tasks (0.1–0.8 points), but QMIX delivers
  parcels faster at N=10 and N=20 (mean delivery time 53.2 vs 61.3 steps at N=20).
- **The learned policies rely on the safety shield.** With the shield turned off, QMIX completes
  only 73.6–83.0% of tasks and collides often. The deployed system always runs with the shield on.

---

## Most important achievements

1. **Reproducible MARL pipeline.** The pipeline is environment, then tuning, then training,
   then checkpoint selection, then numpy export, then held-out evaluation. Seeds,
   scenario digests and commit hashes are recorded, and re-running the final test gave identical metrics.
2. **QMIX scales better than independent learning.** Its completion stays at 99.1% for 20
   robots, while IQL falls to 93.0%. At N=20, throughput is 26.9 vs 18.9 deliveries per 100
   steps.
3. **Zero physical collisions** in all 2,550 shielded evaluation episodes: 450 on the test set,
   1,800 in the extended audit and 300 in the other-seed audit.
4. **Honest statistics.** The protocol was fixed before testing. The report has bootstrap 95%
   CIs, paired Wilcoxon tests with Holm correction, a stronger centralised baseline reported
   even though it wins on completion, and unshielded results reported even though they are worse.
5. **Measured weaknesses.** Failure modes were found and measured, not hidden: an N=20
   two-cell oscillation (livelock) and dependence on the safety shield.
6. **Real-time inference without PyTorch.** Trained networks are exported to `.npz` and run in
   numpy, at about 0.4 ms per decision step for N=5 on the free Render server (read from the live UI).
7. **Multi-user live system.** Each visitor gets an isolated session over a WebSocket,
   with idle eviction and visible error states. It is deployed on free tiers (₹0 hosting cost).
8. **3D digital twin.** It is built with Three.js: animated AMRs, racks, pick stations and
   docks. Every animation is driven by backend frames and events, and nothing is invented in
   the browser.
9. **Testing.** 359 automated Python tests and 68/68 browser end-to-end checks pass. The checks
   include backend outage, cold start and restart, and two visitors at once.
10. **Audit of the original project.** It found that published accuracy numbers could not be
    reproduced and that the old frontend showed a fake simulation. Both were fixed.

---

## Table of contents

1. Project overview and objective
2. Problem statement and motivation
3. System architecture
4. Warehouse environment
5. Algorithms
6. Training methodology
7. Evaluation methodology
8. Results
9. Safety and collision handling
10. 3D digital twin and user experience
11. Testing and reliability
12. Deployment
13. What was achieved: implemented vs. demonstrated
14. Limitations and future scope
15. End-to-end execution flow

Appendices: A. Glossary · B. Viva questions · C. Resume and LinkedIn wording · D. Artifact index

---

## 1. Project overview and objective

### 1.1 What the project does

A warehouse has shelves, pick stations next to the shelves, a restricted corridor where human
workers walk, and loading docks. Orders arrive over time. Each order (a *task*) says:
*pick up at station P and deliver to dock D*. A fleet of autonomous mobile robots (AMRs) must
complete as many tasks as possible in a fixed time window without colliding with each other,
the shelves, or the worker corridor.

The project has five parts:

1. **Training.** The robots learn how to move with multi-agent reinforcement learning (QMIX).
2. **Comparison.** QMIX is compared fairly with an independent-learning baseline (IQL) and a
   classical planner (Rule-Based BFS).
3. **Evaluation.** Everything is measured on held-out test scenarios with confidence intervals.
4. **Live serving.** The trained policies are served live, with real model inference on every step.
5. **Visualisation.** The live simulation is shown as a 3D digital twin in the browser.

### 1.2 Objectives and whether they were met

| Objective | Status | Evidence |
|---|---|---|
| Train cooperative policies for N = 5, 10, 20 robots | Met | 12 runs in `results/fleet_v2/training/main/`, 6 selected models in `models/` |
| N = 5 completion ≥ 80% (lower CI bound) | Met | QMIX N=5 lower bound 99.4% |
| Compare against IQL and a BFS baseline on matched scenarios | Met | `results/fleet_v2/test/comparisons.json` |
| No tuning on the test set | Met | Splits are disjoint by seed (unit test), and the protocol was dated before the test |
| Live web simulation using the real models | Met | `src/fleet/server.py`; `LearnedPolicy` refuses mismatched checkpoints and there is no silent fallback |
| Free public deployment | Partly met | Render backend runs `1f438d9`. The latest visual commit `660e5e4` and the Vercel preview were not yet verified when this report was written (Section 12.5) |

---

## 2. Problem statement and motivation

### 2.1 Why multi-robot coordination is hard

- **The joint action space is huge.** Each robot has 5 actions, so 20 robots have
  5²⁰ ≈ 9.5×10¹³ joint actions per step. One controller that picks the joint action directly
  does not scale.
- **Robots interfere with each other.** One robot's best path depends on where every other
  robot goes. Narrow aisles create head-on conflicts and deadlocks.
- **Credit assignment.** The warehouse earns reward as a team. When a parcel is delivered,
  which robot's earlier "wait" made it possible?
- **Execution must be decentralised.** In a real deployment each robot decides from its own
  sensors in milliseconds, without a central server planning every step.

QMIX targets the last three directly. It trains with a central view of the whole warehouse but
executes with each robot acting on its own observation. This is called *centralised training
with decentralised execution* (CTDE).

### 2.2 Motivation for the rebuild: audit of the original repository

The original repository (audited at commit `e921d0a`, full findings in
`docs/rebuild/PHASE1_AUDIT.md`) had these problems:

- Tests: 289 passed, 2 failed (missing `onnxscript`).
- The reported QMIX N=5 accuracy was **78%**. Re-running the shipped checkpoint gave **67%**,
  and the final saved checkpoint gave **45%**.
- The N=10 and N=20 checkpoints were **not in the repository** (they were git-ignored), so the
  published numbers for them could not be reproduced.
- The old Rule-Based baseline completed only 42 / 38 / 10% of tasks, which made it a weak
  comparison.
- The frontend **defaulted to a fake animation** (`DemoController`) rather than the model.
  All browser visitors shared one global environment. When a model failed to load, the backend
  silently fell back to the Rule-Based planner.

The rebuild therefore had two goals: make the system real, and make every claim checkable.

---

## 3. System architecture

### 3.1 Component overview

```mermaid
flowchart LR
  subgraph Offline["Offline (training machine, 4 CPU, no GPU)"]
    SC[Scenario generator<br/>src/fleet/scenarios.py] --> ENV[FleetEnv fleet-v2.0<br/>src/fleet/env.py]
    ENV <--> TR[Trainer QMIX / IQL<br/>src/fleet/train.py, learners.py]
    OPT[Optuna tuner<br/>src/fleet/tune.py] --> TR
    TR --> CK[best_policy.pt<br/>per run]
    CK --> EX[export_models.py] --> NPZ[models/*.npz<br/>+ registry.json]
    NPZ --> EV[Evaluator<br/>src/fleet/evaluate.py] --> RES[results/fleet_v2/*]
  end
  subgraph Backend["Backend (Render free, Python 3.12, no torch)"]
    API[FastAPI app<br/>src/fleet/server.py] --> SES[Session per visitor<br/>FleetEnv + policy]
    SES --> POL[LearnedPolicy numpy<br/>or RuleBasedPlanner]
  end
  subgraph Frontend["Frontend (Vercel, React + Three.js)"]
    UI[App.tsx controls, KPIs,<br/>Tasks/Events/Inspect] --> CL[fleetClient.ts]
    CL --> TW[TwinScene 3D]
  end
  NPZ -. bundled with backend .-> POL
  CL -- "REST: create session, commands" --> API
  API -- "WebSocket: frames + events" --> CL
```

The same diagram in plain text:

```
 Browser (Vercel)                              Server (Render)
┌───────────────────────────┐   REST     ┌────────────────────────────────────┐
│ React UI  ──► fleetClient ├──────────► │ FastAPI  /api/sessions, /command   │
│                           │            │   │                                │
│ Three.js TwinScene ◄──────┤◄────────── │   ├─ Session A: FleetEnv + QMIX N=5│
│  (renders frames only)    │ WebSocket  │   ├─ Session B: FleetEnv + IQL N=20│
└───────────────────────────┘  frames    │   └─ janitor (evicts idle 900 s)   │
                                         │ models/*.npz  (numpy inference)    │
                                         └────────────────────────────────────┘
```

### 3.2 Responsibilities

| Layer | Owns | Never does |
|---|---|---|
| Environment (`src/fleet/env.py`) | robot positions, task states, shield, rewards, events | rendering |
| Policies (`src/fleet/policies.py`, `planner.py`) | choosing actions from observations | moving robots directly |
| Backend (`src/fleet/server.py`) | sessions, the simulation loop, broadcasting frames | inventing state |
| Frontend (`src/App.tsx`, `src/twin/*`) | drawing and animating frames, user controls | computing positions or task progress |

### 3.3 WebSocket protocol

1. `POST /api/sessions` creates an isolated session and returns its `sid`, which includes a
   policy and a fleet size.
2. The browser opens `WS /ws/sessions/{sid}`. An unknown `sid` is closed with code **4404**.
3. The browser sends commands with `POST /api/sessions/{sid}/command`. The commands are
   `start`, `pause`, `resume`, `reset`, `configure` (algorithm and fleet size), `set_speed`
   (0.5–20 steps/s, default 4) and `ping`.
4. The server's `run_loop` repeats three steps: **tick** (choose actions, step the
   environment), **broadcast** one frame, then **sleep** 1/speed. Each frame carries:
   - robot positions, status and carrying flags;
   - task states;
   - KPIs;
   - up to 60 new events;
   - decision time;
   - checkpoint identity;
   - for Rule-Based only, the planner's real planned routes (`plannedRoutes`).
5. If a tick raises an error, the session status becomes `error` and the UI shows it. Nothing
   is hidden or replaced.

Other endpoints: `GET /health` (status and loaded models), `GET /api/config`,
`GET /api/sessions/{sid}`, `DELETE /api/sessions/{sid}`. Limits: `MAX_SESSIONS` = 30
(configurable by environment variable) and an idle timeout of 900 s.

### 3.4 Model serving

The server does not install PyTorch. `scripts/export_models.py` converts each selected
checkpoint to a `.npz` file of weight arrays. `models/registry.json` records, for each model:

- the SHA-256 hash;
- the source run, episode and update count;
- validation scores;
- the environment version.

`LearnedPolicy` refuses to load a model when any of these does not match the environment:
environment version, fleet size, observation dimension, action dimension or weight shapes.
A mismatch raises an error instead of falling back silently.

---

## 4. Warehouse environment

### 4.1 Grid and layout (`src/fleet/layout.py`, `standard_v2`)

The map is a 20 × 20 grid. Coordinates are `(x, y)`, with x increasing to the right and y
increasing downward.

```
    x→ 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9
 y 0   . . . . . . . . . . . . . . . . . . . .
   1   . . . . . . . . . . . . . . . . . . . .
   2   . S S . . S S . . . . S S . . . S S . .
   3   P S S P P S S P . . P S S P . P S S P .     S = shelf (48 cells)
   4   . S S . . S S . . . . S S . . . S S . .     P = pickup station (24)
   5   P S S P P S S P . . P S S P . P S S P .     C = worker corridor (15)
   6   . S S . . S S . . . . S S . . . S S . .     + = corridor crossing (5)
   7   P S S P P S S P . . P S S P . P S S P .     T = packing table (12)
   8   . . . . . . . . . . . . . . . . . . . .     H = robot start/home (20)
   9   + C C C + C C C C + C C C C + C C C C +     D = dock (7)
  10   . . . . . . . . . . . . . . . . . . . .
  11   . . . . . . . . . . . . . . . . . . . .
  12   . . . . . . . . . . . . . . . . . . . .
  13   . . . T T . . . . T T . . . . T T . . .
  14   . . . T T . . . . T T . . . . T T . . .
  15   . . . . . . . . . . . . . . . . . . . .
  16   H . H . H . H . H . H . H . H . H . H .     (start cells: even x on row 16,
  17   . H . H . H . H . H . H . H . H . H . H      odd x on row 17; 20 in total)
  18   . . . . . . . . . . . . . . . . . . . .
  19   . D . . D . . D . . D . . D . . D . . D
```

*Drawn from the cell sets in `src/fleet/layout.py` (`_standard_layout`).*

| Element | Definition in code | Count |
|---|---|---|
| Shelves | columns {1,2,5,6,11,12,16,17} × rows 2–7 | 48 cells |
| Packing tables (obstacles) | x ∈ {3,4}, {9,10}, {15,16} × y ∈ {13,14} | 12 cells |
| Worker corridor | row 9, except crossings at x ∈ {0,4,9,14,19} | 15 cells |
| Pickup stations | x ∈ {0,3,4,7,10,13,15,18} × y ∈ {3,5,7} | 24 |
| Docks | (x, 19) for x ∈ {1,4,7,10,13,16,19} | 7 |
| Start (home) cells | (even x, 16) and (odd x, 17), assigned in interleaved order [0,8,16,4,12,2,10,18,6,14,1,9,17,5,13,3,11,19,7,15] | 20 |

Rules about cells:

- `is_free` means the cell is not a shelf or a packing table.
- `is_allowed` means the cell is free **and** not in the corridor.
- `check_connected()` verifies at build time that every allowed cell can reach every other.
- All-pairs shortest-path (BFS) distances over allowed cells are precomputed and used for
  progress rewards, features and dispatch.

The interleaved start order means that smaller fleets are spread across the whole width of the
warehouse, instead of being crowded into one corner.

### 4.2 Actions

| Index | Action | Δ(x, y) |
|---|---|---|
| 0 | UP | (0, −1) |
| 1 | DOWN | (0, +1) |
| 2 | LEFT | (−1, 0) |
| 3 | RIGHT | (+1, 0) |
| 4 | WAIT | (0, 0) |

**Action mask.** WAIT is always legal. A move is legal if the target cell is inside the grid
and `is_free`. The corridor is deliberately **not** masked. Robots must learn to avoid it, and
the shield blocks any attempt (Section 9).

### 4.3 Robot state

Each robot stores these fields:

- `pos` and `home`;
- `task` and `carrying`;
- `last_action` and `last_executed`;
- `blocked_reason`;
- `best_distance`, `no_progress` and `stuck`.

Derived values:
- `phase`: 0 = idle, 1 = heading to the pickup, 2 = carrying to the dock.
- `target`: home when idle, the pickup cell in phase 1, the dock in phase 2.

### 4.4 Task lifecycle

```
 scheduled ──(release_step reached)──► pending ──(dispatcher)──► assigned
     assigned ──(robot on pickup cell)──► picked_up ──(robot on dock)──► delivered
     any open state at the horizon ──► failed
```

**Dispatcher** (`_release_and_dispatch`). This step is identical for all algorithms.
1. Pending tasks are processed in (release_step, task_id) order.
2. Each one goes to the **nearest idle robot** by BFS distance; ties go to the lowest robot id.
3. If that robot is already standing on the pickup cell, it picks up immediately.

This matters for interpreting the results: **the learned policies control movement and
conflict avoidance, not task allocation.**

### 4.5 One environment step

1. All robots submit actions.
2. Moves into a shelf, table or wall become WAIT and are counted as `static` interventions.
3. **Safety shield.** Corridor entries and robot-robot conflicts are blocked (Section 9).
   With the shield off, conflicting robots *collide*: they bounce back and the collision is
   counted, and corridor entries are executed.
4. The moves are committed and `_verify_physical` checks that no two robots share a cell.
5. Pickups and deliveries are processed.
6. The clock advances, new tasks are released and dispatched.
7. Rewards are computed. The episode ends at the horizon (200 steps) or when every task has
   been delivered. Undelivered tasks become `failed`.

Every state change emits an event: `task_released`, `task_assigned`, `picked_up`, `blocked`,
`delivered`, `stuck`, `stalled`, `task_failed`, `episode_finished`. The UI's event log and its
3D effects are driven only by these events.

**Stuck and stalled.**
- A robot is **stuck** when it holds a task and makes no shortest-path progress for **25**
  steps (`STUCK_STEPS`).
- An episode is **stalled** when no pickup or delivery happens anywhere for **40** steps while
  tasks are open (`STALL_STEPS`).

### 4.6 Observations (`src/fleet/features.py`)

Each robot sees a local observation vector of **161** numbers:

| Part | Size | Content |
|---|---|---|
| Local window | 7×7×3 = 147 | channels: static blocked cell, other robot, corridor cell |
| Own position | 2 | x/W, y/H |
| Phase | 3 | one-hot (idle, to pickup, carrying) |
| Target offset | 2 | (target − position), normalised |
| Shortest-path distance | 1 | BFS distance to target / (W + H) |
| Per-direction distance change | 4 | how the distance to the target changes for UP/DOWN/LEFT/RIGHT |
| Remaining time | 1 | fraction of the episode left |
| Pending tasks | 1 | open pending tasks / N |

Two of these inputs are **not strictly local sensing**:
- The pending-task count is global information.
- The shortest-path distances come from a precomputed map.

Both would need a map and a task feed on a real robot. This is noted in `FINAL_AUDIT.md`.

**Global state** (used only by the QMIX mixer during training): 7N + 3 numbers, which is
38 / 73 / 143 for N = 5 / 10 / 20.

### 4.7 Reward (`DEFAULT_REWARD`, per robot per step)

| Term | Value | When |
|---|---|---|
| progress | +0.1 per cell | shortest-path distance to target decreases (negative if it increases) |
| pickup | +1.0 | task picked up |
| delivery | +5.0 | task delivered |
| time | −0.01 | each step while holding a task |
| intervention | −0.25 | shield blocked this robot's move |
| corridor | −1.0 | tried to enter the worker corridor |
| static | −0.25 | tried to move into a shelf, table or wall |
| collision | −2.0 | physical collision (only possible with the shield off) |

The **team reward** used by QMIX and IQL is the mean of the per-robot rewards:

$$ r_t = \frac{1}{N}\sum_{i=1}^{N} r_t^{(i)} $$

**Worked example.** With N = 5, robot 2 delivers a parcel (+5.0) after moving one cell
closer to the dock (+0.1) while holding the task (−0.01). The other four robots each make one
cell of progress (+0.1 − 0.01). The team reward is
(5.09 + 4 × 0.09) / 5 = **1.09**.

### 4.8 Scenarios (`src/fleet/scenarios.py`)

Each scenario has a seed:

seed = base + 10,000 · N + index

| Split | Base | Used for |
|---|---|---|
| train | 1,000,000 | training (5,000 scenarios per fleet size, cycled) |
| validation | 2,000,000 | checkpoint selection and Optuna (indices 0–19), Optuna confirmation (1000–1019) |
| test | 3,000,000 | final evaluation only (indices 0–49, extended audit 50–249) |
| live | 4,000,000 | website sessions |

How a scenario is built:
- Horizon 200 steps; **2N tasks** (10 / 20 / 40).
- Half the tasks are released at step 0, the rest uniformly over steps 1–80.
- Each task gets a random pickup station and a random dock.
- Every scenario's task list has a SHA-256 digest, stored in the test manifest.

---

## 5. Algorithms

### 5.1 Shared agent network

All robots share one network (parameter sharing), so the same model works for every robot.

```
obs (161) → Linear 128 → ReLU → Linear 128 → ReLU → Linear 5  =  Q_i(o_i, ·)
```

It has **37,893 parameters**. At execution time each robot takes the arg-max over its legal
actions.

### 5.2 QMIX

QMIX learns one Q-function per agent, Q_i(o_i, u_i). A **mixing network** combines them into a
team value Q_tot. The mixer's weights are generated by **hypernetworks** from the global state s:

$$ Q_{tot}(s, \mathbf{u}) = W_2(s)^\top \, \mathrm{ReLU}\big(W_1(s)^\top \mathbf{Q} + b_1(s)\big) + b_2(s) $$

Written plainly, with hidden width H = `mixing_hidden`:

```
Q   = [Q_1(o_1,u_1), …, Q_N(o_N,u_N)]                     (1 × N)
W1  = |hyper_w1(s)|   hyper_w1: Linear(state, H·N) → ReLU → Linear(H·N, H·N)   reshaped N × H
b1  =  hyper_b1(s)    hyper_b1: Linear(state, H)
h   = ReLU(Q · W1 + b1)                                    (1 × H)
W2  = |hyper_w2(s)|   hyper_w2: Linear(state, H) → ReLU → Linear(H, H)          reshaped H × 1
b2  =  hyper_b2(s)    hyper_b2: Linear(state, H) → ReLU → Linear(H, 1)
Q_tot = h · W2 + b2
```

*The code (`src/marl/qmix_network.py`) takes the absolute value of the W1 and W2 hypernetwork
outputs (`torch.abs`) and uses ReLU in the hidden layer (the original QMIX paper uses ELU).*

**Why the absolute value matters (monotonicity).** Because the mixing weights are
non-negative,

$$ \frac{\partial Q_{tot}}{\partial Q_i} \ge 0 \quad \forall i. $$

So when each robot picks its own arg-max Q_i, that also maximises Q_tot. This is the
**Individual-Global-Max** property. It lets each robot act alone at run time (decentralised
execution) while it is trained on a team objective (centralised training).

**Mixer size** with H = 16: 11,761 / 41,441 / 156,001 parameters for N = 5 / 10 / 20.

**Training target** (double-Q with legal-action masks, target networks marked ⁻):

$$ u'^{*}_i = \arg\max_{u' \in \mathcal{A}_i^{legal}(o'_i)} Q_i(o'_i, u') \quad\text{(online network)} $$

$$ y = r + \gamma (1 - d)\, Q^{-}_{tot}\big(s', [Q^{-}_i(o'_i, u'^{*}_i)]_i\big) $$

$$ \mathcal{L} = \mathrm{Huber}\big(Q_{tot}(s, \mathbf{u}) - y\big) $$

### 5.3 IQL (Independent Q-Learning)

IQL uses the same agent network and the same team reward, but **has no mixer**. Each agent
treats the others as part of the environment:

$$ y_i = r + \gamma (1-d)\, Q_i^{-}\big(o'_i, \arg\max_{u'} Q_i(o'_i, u')\big), \qquad \mathcal{L} = \sum_i \mathrm{Huber}(Q_i(o_i,u_i) - y_i) $$

IQL is the natural ablation for QMIX. Any difference between the two comes from the mixer and
centralised training, because everything else is the same.

### 5.4 Rule-Based planner (`src/fleet/planner.py`)

The planner is a **centralised prioritised BFS with next-cell reservations**:

- Priority order: carrying > heading to pickup > idle. The order rotates within each class so
  no robot is always last.
- Each robot plans a BFS path in priority order. The path avoids the corridor, cells already
  reserved by higher-priority robots, and cells of robots not yet planned. A robot never swaps
  cells with a higher-priority robot.
- The planned routes (`self.routes`) are sent to the 3D view as chevrons.

The planner knows every robot's intention, which no decentralised robot does. It is therefore
an **upper reference baseline**, not a like-for-like competitor.

### 5.5 Why these algorithms

| Algorithm | Why it is included |
|---|---|
| QMIX | Standard CTDE value-factorisation method for cooperative MARL. It handles credit assignment and runs decentralised. |
| IQL | Simplest MARL baseline. It shows what coordination adds. |
| Rule-Based BFS | Classical engineering answer. It shows how close learning gets to a hand-designed centralised planner. |

---

## 6. Training methodology

### 6.1 Pipeline

```
scenarios (train split) ─► FleetEnv ─► ε-greedy actions ─► replay buffer
          ▲                                                    │ sample batch
          │                                                    ▼
   every eval_every episodes:                      double-Q target, Huber loss,
   greedy rollout on 20 validation scenarios       Adam, grad-clip 10, hard target
   → keep best_policy.pt by (completion, return)   sync every target_update updates
```

### 6.2 Implementation details (`src/fleet/train.py`, `learners.py`)

- **Replay buffer:** circular, observations stored as float16, uniform sampling.
- **Exploration:** ε-greedy over legal actions only. ε falls linearly from 1.0 to 0.05.
- **Optimiser:** Adam with gradient-norm clipping at 10.
- **Target networks:** hard copy every `target_update` gradient updates.
- **Double-Q:** on.
- **Safety shield:** on during training (the same setting as in production).
- **Seeds:** `set_seed` seeds Python, numpy and torch. Training scenarios come from the train
  split only.
- **Resumable:** each run directory keeps `latest.pt`, which holds the networks, optimiser, RNG
  state and replay buffer.
- **Logging:** `episodes.csv` (per episode), `validation.csv` (per evaluation) and MLflow
  (SQLite backend).

### 6.3 Hyperparameter tuning with Optuna (`src/fleet/tune.py`)

| Setting | Value |
|---|---|
| Study | `fleet_v2_qmix_n5_v2` (`results/fleet_v2/training/optuna/study.db`) |
| Trials | 12 completed, 300 episodes each, QMIX N=5, ε anneal 150 episodes |
| Objective | mean **validation** completion at the last 3 evaluations (validation 0–19) |
| Search space | lr 1e-4…1e-3 (log); γ ∈ {0.9, 0.95, 0.99}; train_every ∈ {1,2,4,8}; target_update ∈ {250,500,1000,2000}; batch ∈ {64,128,256}; mixing_hidden ∈ {16,32,64} |

Trial scores: #4 0.980, #10 0.975, #9 0.952, #8 0.92, #1 0.892, #7 0.888, #3 0.873, #2 0.65,
#0 0.348, #5 0.155, #11 0.003, #6 0.0.

**Confirmation step.** A single short trial can be lucky. The top 3 were re-trained on new seeds
and scored on a different validation block (1000–1019) (`confirmation.json`):

| Trial | Seed 7 | Seed 8 | Mean |
|---|---|---|---|
| 4 | 0.44 | 0.085 | 0.2625 |
| **10** | 0.955 | 0.96 | **0.9575 (selected)** |
| 9 | 0.91 | 0.93 | 0.92 |

Trial 4 had the best search score but did not reproduce on new seeds, so it was rejected.
Trial 10 was selected.

### 6.4 Final configurations (`configs/fleet/*.json`)

| Parameter | N = 5 and N = 10 (QMIX and IQL) | N = 20 (QMIX and IQL) |
|---|---|---|
| Episodes | 2000 | 2000 |
| Learning rate | 0.000834 (8.341e-4) | 0.00025 |
| γ | 0.95 | 0.95 |
| Batch size | 64 | 128 |
| Replay buffer | 100,000 | 30,000 |
| train_every (env steps per update) | 2 | 4 |
| target_update (updates) | 250 | 1000 |
| Mixer hidden width | 16 | 16 |
| ε schedule | 1.0 → 0.05 over 300 episodes | same |
| Validation | every 50 episodes on 20 scenarios | same |
| Agent hidden | 128 | 128 |
| Gradient clip | 10 | 10 |

**Why N=20 is different.** The trial-10 settings *diverged* at N=20, with 0% validation
completion after 250 episodes (kept in `training/diverged/`). Two more conservative variants
were each piloted for 400 episodes **on validation scenarios only**. Variant A (above) reached
0.905 validation completion and was adopted (`training/pilot_n20/`). The test set was never
used.

### 6.5 Training runs (`results/fleet_v2/training/main/`)

There are 12 runs: {QMIX, IQL} × {N=5, 10, 20} × seeds {1, 2}. All ran for 2000 episodes with
40 validation evaluations each, on a 4-CPU machine with no GPU.

| Run | Wall time (min) | Gradient updates | Run | Wall time (min) | Gradient updates |
|---|---|---|---|---|---|
| qmix_n5_s1 | 33.1 | 140,040 | iql_n5_s1 | 27.5 | 162,546 |
| qmix_n5_s2 | 33.1 | 142,271 | iql_n5_s2 | 27.1 | 159,812 |
| qmix_n10_s1 | 46.3 | 151,115 | iql_n10_s1 | 41.9 | 188,330 |
| qmix_n10_s2 | 44.9 | 140,723 | iql_n10_s2 | 26.3 | 185,071 |
| qmix_n20_s1 | 35.5 | 82,036 | iql_n20_s1 | 29.6 | 98,731 |
| qmix_n20_s2 | 32.1 | 82,503 | iql_n20_s2 | 32.0 | 98,751 |

Training curves are in `results/fleet_v2/figures/`:
`train_return.png`, `train_completion.png`, `train_loss.png`, `train_interventions.png` and
`validation_completion.png`. The audit found no NaN or infinite values in any training log.

### 6.6 Checkpoint selection

For each (algorithm, N), the checkpoint is chosen **across both seeds** by:
1. highest validation completion;
2. then highest validation mean return.

Validation uses scenarios 0–19 and never the test split. The results are in
`models/registry.json`:

| Model | SHA-256 prefix | Source run | Episode | Updates | Val. completion (return) | Other seed's best |
|---|---|---|---|---|---|---|
| qmix_n5.npz | 041342436249 | qmix_n5_s1 | 1850 | 131,314 | 1.0 (20.09) | s2: ep 1800, 1.0 (20.02) |
| qmix_n10.npz | 49240532ec43 | qmix_n10_s1 | 1900 | 144,764 | 1.0 (19.43) | s2: ep 1300, 1.0 (19.35) |
| qmix_n20.npz | 45fb4d04a86e | qmix_n20_s1 | 950 | 42,581 | 1.0 (18.75) | s2: ep 1950, 0.99875 (18.82) |
| iql_n5.npz | 34d96cf8a07b | iql_n5_s2 | 1850 | 148,538 | 1.0 (19.35) | s1: 1.0 (18.95) |
| iql_n10.npz | 06ef1963899d | iql_n10_s2 | 1750 | 163,708 | 0.9875 | s1: 0.985 |
| iql_n20.npz | 15f2a6b56c6b | iql_n20_s2 | 1350 | 66,251 | 0.90875 | s1: 0.8775 |

### 6.7 Inference

At run time the backend does the following on each step:
1. Load the `.npz` file and validate it against the environment (Section 3.4).
2. For each robot, build its 161-dimensional observation.
3. Run three matrix multiplications with ReLU in numpy.
4. Mask illegal actions and take the arg-max.

The mixer is **not** used at run time. Decision time is shown in the UI. On the free Render
server it was about 0.41 ms per step for N=5 (read from the live UI, not a saved benchmark).

---

## 7. Evaluation methodology

The protocol is in `docs/rebuild/EVALUATION_PROTOCOL.md`. It was written on 14 December 2026,
**before any test scenario was generated or run**, and changing it after seeing results is
not allowed.

### 7.1 Test design

- **Held-out data.** 50 test scenarios per fleet size (test seeds, indices 0–49). A unit test
  (`test_scenario_splits_are_disjoint_and_deterministic`) checks that they are disjoint from
  the train and validation splits.
- **Matched episodes.** Every algorithm runs on exactly the same 50 scenarios, which allows
  paired statistics.
- **Size.** 3 algorithms × 3 fleet sizes × 50 = 450 shielded episodes, plus 300 unshielded
  episodes (QMIX and IQL).
- **Execution.** Learned policies run greedily and decentralised, using only the static
  legality mask.
- **Reproducibility.** The manifest (`results/fleet_v2/test/manifest.json`) records the commit,
  every seed and every scenario digest. Per-episode records are in `episodes.jsonl`.

### 7.2 Metrics (fixed before testing)

| Metric | Definition |
|---|---|
| Task completion rate | delivered / 2N, per episode |
| Delivery time | delivered_step − release_step, over delivered tasks |
| Throughput | delivered × 100 / episode steps |
| Physical collisions | robot overlaps or executed swaps (shield on), or conflicts that occurred (shield off) |
| Safety interventions | moves blocked by the shield (robot conflict, swap, occupied, corridor, static) |
| Corridor violations | executed corridor entries (shield off), or blocked attempts (shield on) |
| Stalled episodes | ≥ 40 steps with no pickup or delivery while tasks are open |
| Path length | moves while holding a task, over delivered tasks |
| Waiting time | robot-steps holding a task without moving |

### 7.3 Statistics

- **95% percentile bootstrap CIs** over episodes, with 10,000 resamples.
- **Paired comparisons**, QMIX − IQL and QMIX − Rule-Based, on per-episode completion:
  - paired bootstrap CI of the mean difference;
  - two-sided **Wilcoxon signed-rank test**;
  - **Holm correction** across the 6 comparisons.
- **Success rule for the N=5 target (≥ 80%).** The **lower** CI bound must be ≥ 80%, not just
  the point estimate.

### 7.4 Safety-layer evaluation

Learned policies are run twice on the same scenarios: once with the shield **on** (production)
and once with it **off**. The shield-off run measures what the network would physically do on
its own. This is reported even though it is unflattering (Section 8.3).

### 7.5 Additional audits (after the main test)

Both audits use the same frozen models and code.
- **Extended test** (`audit/test_extended_50_249`, commit `116c513`): 200 more test scenarios
  (indices 50–249) per configuration.
- **Other-seed models** (`audit/other_seed_test_0_49`): the checkpoints from the seed that was
  *not* selected, on the original 50 test scenarios. This checks that the result is not
  limited to one lucky seed.

---

## 8. Results

Values are means, with 95% bootstrap CIs in parentheses. Source: `results/fleet_v2/test/report.md`
(summary in `summary.json`, raw data in `episodes.jsonl`).

### 8.1 Main test results (shield on, 50 matched episodes)

| Algorithm | N | Delivered | Completion | Delivery time (steps) | Throughput /100 steps | Collisions/ep | Interventions/ep | Corridor blocked/ep | Stalled eps | Path length | Waiting robot-steps/ep |
|---|---|---|---|---|---|---|---|---|---|---|---|
| IQL | 5 | 493/500 | 98.6% (97.4–99.6) | 58.7 (56.2–61.4) | 7.33 | 0.00 | 11.0 | 0.1 | 6/50 | 51.8 | 10.9 |
| **QMIX** | 5 | 499/500 | **99.8% (99.4–100.0)** | 44.2 (42.3–46.4) | 8.89 | 0.00 | 7.5 | 0.0 | 2/50 | 40.1 | 4.9 |
| Rule-Based | 5 | 500/500 | 100.0% (100.0–100.0) | 44.0 (42.6–45.4) | 9.15 | 0.00 | 0.0 | 0.0 | 0/50 | 40.3 | 0.4 |
| IQL | 10 | 981/1000 | 98.1% (96.8–99.2) | 56.3 (54.7–58.0) | 13.35 | 0.00 | 43.2 | 6.5 | 11/50 | 50.0 | 38.4 |
| **QMIX** | 10 | 993/1000 | **99.3% (98.7–99.8)** | 44.9 (43.7–46.3) | 16.10 | 0.00 | 21.2 | 0.1 | 8/50 | 40.7 | 19.6 |
| Rule-Based | 10 | 997/1000 | 99.7% (99.1–100.0) | 48.0 (46.9–49.2) | 16.91 | 0.00 | 0.0 | 0.0 | 1/50 | 43.8 | 13.2 |
| IQL | 20 | 1861/2000 | 93.0% (91.8–94.2) | 84.9 (82.9–87.0) | 18.87 | 0.00 | 181.7 | 0.6 | 0/50 | 66.2 | 288.9 |
| **QMIX** | 20 | 1982/2000 | **99.1% (98.7–99.5)** | 53.2 (52.0–54.5) | 26.92 | 0.00 | 69.6 | 1.4 | 14/50 | 45.5 | 142.6 |
| Rule-Based | 20 | 1997/2000 | 99.8% (99.5–100.0) | 61.3 (60.2–62.3) | 28.21 | 0.00 | 0.0 | 0.0 | 1/50 | 53.8 | 38.0 |

**Scalability at a glance (completion, shielded test):**

```
          N=5      N=10     N=20
QMIX      99.8     99.3     99.1    ▇▇▇▇▇▇▇▇▇▇  stays flat
IQL       98.6     98.1     93.0    ▇▇▇▇▇▇▇▇▇▁  drops at 20 robots
RB       100.0     99.7     99.8    ▇▇▇▇▇▇▇▇▇▇  centralised reference
```

There is a figure version in `results/fleet_v2/figures/test_scalability.png`.

### 8.2 Paired comparisons (completion, matched scenarios, `comparisons.json`)

| Comparison | Mean difference (95% CI) | QMIX better / worse / tie | Wilcoxon p | Holm p | Verdict at α = 0.05 |
|---|---|---|---|---|---|
| QMIX − IQL, N=5 | +1.2 pts (+0.2, +2.4) | 6 / 1 / 43 | 0.0578 | 0.231 | not significant |
| QMIX − RB, N=5 | −0.2 pts (−0.6, +0.0) | 0 / 1 / 49 | 0.317 | 0.439 | not significant |
| QMIX − IQL, N=10 | +1.2 pts (−0.0, +2.5) | 12 / 5 / 33 | 0.0894 | 0.268 | not significant |
| QMIX − RB, N=10 | −0.4 pts (−1.2, +0.5) | 1 / 6 / 43 | 0.219 | 0.439 | not significant |
| QMIX − IQL, N=20 | **+6.1 pts (+4.8, +7.3)** | 41 / 1 / 8 | 1.89e-08 | **1.14e-07** | **QMIX better** |
| QMIX − RB, N=20 | −0.8 pts (−1.3, −0.2) | 1 / 15 / 34 | 0.00466 | 0.0233 | **RB better** |

### 8.3 Without the safety shield (same 50 test scenarios)

| Algorithm | N | Completion | Collisions/ep | Corridor violations/ep |
|---|---|---|---|---|
| IQL | 5 | 90.2% (86.0–94.0) | 63.42 | 0.36 |
| IQL | 10 | 86.0% (82.3–89.4) | 159.92 | 4.58 |
| IQL | 20 | 29.2% (23.4–35.3) | 506.78 | 2.58 |
| QMIX | 5 | 83.0% (76.8–88.8) | 150.08 | 0.76 |
| QMIX | 10 | 75.6% (70.3–80.7) | 386.90 | 6.96 |
| QMIX | 20 | 73.6% (68.3–78.4) | 708.66 | 0.18 |

Note: in the shield-off setting a "collision" is counted for every conflict attempt that
results in a bounce-back, and the same pair can collide on many steps. The counts are large
for that reason, and they measure how much the policy leans on the shield.

### 8.4 Extended audit: 200 more test scenarios (indices 50–249)

| Algorithm | N=5 | N=10 | N=20 |
|---|---|---|---|
| QMIX completion | 99.9% (99.7–100.0) | 99.5% (99.3–99.7) | 99.2% (98.9–99.4) |
| IQL completion | 98.5% (97.8–99.2) | 97.7% (97.1–98.2) | 90.9% (90.0–91.7) |
| Rule-Based completion | 100.0% | 99.9% (99.8–100.0) | 99.5% (98.9–99.9) |
| QMIX delivery time | 43.7 | 45.4 | 54.6 |
| Rule-Based delivery time | 43.8 | 49.0 | 61.4 |
| QMIX throughput | 9.09 | 16.22 | 26.84 |
| QMIX stalled episodes | 3/200 | 24/200 | 33/200 |
| Collisions (all, shielded) | 0 | 0 | 0 |
| QMIX unshielded completion | 79.0% | 77.0% | 72.2% |
| IQL unshielded completion | 89.7% | 82.9% | 25.2% |

| Comparison (extended) | Mean difference (95% CI) | Better / worse / tie | Holm p |
|---|---|---|---|
| QMIX − IQL, N=5 | +1.4 (+0.7, +2.1) | 21 / 1 / 178 | 0.00101 |
| QMIX − RB, N=5 | −0.1 (−0.3, +0.0) | 0 / 1 / 199 | 0.317 |
| QMIX − IQL, N=10 | +1.9 (+1.3, +2.5) | 65 / 10 / 125 | 7.01e-09 |
| QMIX − RB, N=10 | −0.4 (−0.7, −0.1) | 2 / 17 / 181 | 0.0186 |
| QMIX − IQL, N=20 | +8.3 (+7.4, +9.2) | 186 / 4 / 10 | 1.69e-31 |
| QMIX − RB, N=20 | −0.3 (−0.8, +0.3) | 7 / 42 / 151 | 0.0051 |

With 4× more data, QMIX's advantage over IQL becomes statistically significant at **all three**
fleet sizes. The Rule-Based planner remains marginally ahead on completion at N=10 and N=20.

**Consistency note.** At N=20 the bootstrap CI of the QMIX − RB difference includes 0, but the
Wilcoxon test is significant. This is not a contradiction. The two tests answer different
questions: the bootstrap is about the *mean* difference, and Wilcoxon is about the
*signed ranks* (RB wins 42 episodes vs. 7). Both values are reported as computed.

### 8.5 Other-seed audit (the non-selected checkpoints, test 0–49)

| Algorithm | N=5 | N=10 | N=20 |
|---|---|---|---|
| QMIX (other seed) | 100.0% | 99.9% | 99.8% (throughput 30.28) |
| IQL (other seed) | 98.0% | 99.1% | 88.4% |
| QMIX unshielded | 77.4% | 77.3% | 77.9% |
| IQL unshielded | 83.4% | 86.0% | 38.7% |

The QMIX result is not a single-seed fluke: the other seed's models do at least as well.

### 8.6 How to interpret the results

1. **QMIX vs IQL.** Centralised training helps, and it helps more as the fleet grows. At N=20,
   IQL robots spend about twice as many robot-steps waiting as QMIX robots (288.9 vs 142.6)
   and need 2.6× more shield interventions.
2. **QMIX vs Rule-Based.** The planner completes slightly more tasks. QMIX robots finish each
   delivery **faster at N=10 and N=20**: 44.9 vs 48.0 steps at N=10 and 53.2 vs 61.3 steps at
   N=20. They also take shorter paths. The planner's routing is more conservative.
3. **Safety.** Zero collisions in production comes from the shield, not from the network alone.
4. **Unshielded numbers on different scenario sets.** The test set gives 83.0 / 75.6 / 73.6%
   and the extended audit gives 79.0 / 77.0 / 72.2%. They differ because they are different
   scenarios, and the CIs overlap.

---

## 9. Safety and collision handling

### 9.1 Defence in depth

| Layer | Mechanism | What it prevents |
|---|---|---|
| 1. Action mask | moves into shelves, tables or walls are illegal for the policy | static collisions |
| 2. Static check | any illegal move that gets through becomes WAIT (`static` intervention, −0.25) | wall or shelf hits |
| 3. Corridor rule | entering a corridor cell is blocked (−1.0 penalty) | entering the human-worker zone |
| 4. Conflict resolver | `_resolve_conflicts`, see below | robot-robot collisions |
| 5. Physical verification | `_verify_physical` raises an error if two robots ever share a cell | silent bugs |
| 6. Stuck and stall detection | events after 25 and 40 steps without progress | hidden deadlocks |

### 9.2 Conflict resolution (shield on)

The resolver repeats these rules until no more changes occur:
- **Edge swap.** Two robots try to exchange cells. Both are blocked (`swap`).
- **Same-cell contention.** Several robots target one cell. One winner moves: a carrying robot
  first, then the lowest id. The others are blocked (`robot_conflict`).
- **Occupied cell.** A robot tries to enter a cell whose occupant stays. It is blocked
  (`occupied`).

Each block is counted as an intervention, costs the robot −0.25 reward, and emits a `blocked`
event that the UI shows. With the shield **off**, the same situations are executed as
collisions: robots bounce back and the collision is counted with −2.0 reward.

### 9.3 What has been shown

- 0 physical collisions in all 2,550 shielded evaluation episodes (450 test, 1,800 extended audit,
  300 other-seed audit).
- 28 unit tests in `tests/fleet/test_safety.py` cover swaps, contention, occupied cells, corridor
  crossings and physical verification.
- The audit (`FINAL_AUDIT.md`) found **no learned collision-free behaviour without the shield.**
  Collisions per episode run in the hundreds without it. The shield is a required part of the
  system, not a backup.

### 9.4 Known safety-adjacent weakness: livelock at N=20

In the 50 test episodes, QMIX N=20 left **18 tasks undelivered across 15 episodes**. The causes
were classified from per-step traces:

| Cause | Undelivered tasks |
|---|---|
| robot oscillates between two cells (livelock) | 9 |
| robot keeps waiting | 5 |
| robot shuffles near its goal | 3 |
| robot keeps trying the corridor | 1 |

None of these is unsafe, because no collision occurs, but they cost throughput. Section 14
gives possible fixes.

---

## 10. 3D digital twin and user experience

### 10.1 Principle: the backend is the source of truth

The browser never computes robot positions, task progress or events. Each WebSocket frame gives
the committed grid positions. The frontend only **animates between them**. Load and unload
effects play **only** when the backend sends a real `picked_up` or `delivered` event. Planned
routes are drawn **only** for the Rule-Based planner, which actually has them. Learned policies
plan nothing ahead, so nothing is drawn for them.

### 10.2 Scene (`src/twin/`)

| Module | What it draws |
|---|---|
| `WarehouseBuilding.ts` | blue-grey concrete floor, safety markings (red hatched worker walkway, orange outlines, cyan dock bays, home circles), walls, columns, dock doors, signage |
| `RackSystem.ts` | instanced pallet racks with about 350 cartons, rack labels A–D |
| `StationSystem.ts` | pick lights (orange = task waiting, cyan = robot assigned or arriving), dock conveyors, packing stations |
| `RobotModel.ts` | AMR body, status band and ring (cyan normal, red blocked or stuck), spinning LiDAR while running, id label |
| `FleetVisuals.ts` | per-step motion tweens (turn, then drive), cargo that follows the backend `carrying` flag, event-driven load and unload effects |
| `RouteSystem.ts` | driven trails, planned-route chevrons (Rule-Based only), glowing target rings |
| `TwinCamera.ts` | Overview, Top, Follow and Inspect presets, orbit controls with limits |
| `TwinScene.ts` | lighting (hemisphere, sun with shadows on High quality, blue fill), fog, picking and hover, automatic quality reduction based on FPS |

The look is a cool navy and blue-grey environment with restrained cyan glow and red/orange alert
accents, aiming for realism rather than neon.

### 10.3 User interface (`src/App.tsx`)

- **Top bar:** algorithm (QMIX, IQL, Rule-Based), fleet size, start, pause, reset, speed and
  episode progress.
- **Stage:** the 3D view with a camera toolbar, layer toggles, a legend, hover tooltips and a
  selection card for the clicked robot.
- **Right rail:**
  - a policy card showing the loaded checkpoint and decision time;
  - live KPIs;
  - tabs **Tasks**, **Events** and **Inspect**.
  The developer panel was removed at the user's request.
- `?quality=high|low` pins the graphics quality.

### 10.4 Validation of the twin

- A layout audit (`footprintAudit`) checks that about 1,030–1,190 scene objects do not intrude
  on the walkable cells. It found 0 violations, and a negative-tolerance run confirmed that the
  audit does catch intrusions.
- E2E checks confirm that robots end each step exactly on the backend's cells and that cargo
  matches the `carrying` flag. They also confirm that 11 of 11 sampled load and unload events
  were animated.
- **Not yet measured:** rendering performance on real GPU hardware. Tests ran in software
  rendering (SwiftShader). Full details are in `docs/rebuild/DIGITAL_TWIN.md`.

---

## 11. Testing and reliability

### 11.1 Automated tests

| Suite | Result | Notes |
|---|---|---|
| `pytest tests` | **359 passed** | fleet-v2 suites below. The rest cover legacy modules that are kept for history |
| `tests/fleet/test_env.py` | 19 | layout, BFS distances, task lifecycle, rewards, stuck detection, disjoint deterministic splits, Rule-Based completes validation |
| `tests/fleet/test_learners.py` | 11 | observation/state dims, locality, mixer monotonicity, decentralised argmax = argmax Q_tot, terminal bootstrapping, target sync, masks, cooperative toy game, checkpoint save/load, numpy-vs-torch parity |
| `tests/fleet/test_safety.py` | 28 | shield cases, physical verification |
| `tests/fleet/test_server.py` | 10 | sessions, commands, isolation, errors, `plannedRoutes` |
| `tests/e2e/e2e.mjs` (Playwright) | **68/68** (67 PASS + 1 NOTE) | output in `results/fleet_v2/e2e_twin/` |

The E2E suite runs the real backend and the built frontend. It covers:
- the full episode flow and all three policies;
- two isolated visitors at once;
- speed control;
- backend **outage**, **cold start** and **restart** recovery;
- 3D/backend position agreement and the layout audit.

### 11.2 Reliability features

- **Per-visitor isolation.** Each visitor has a separate environment and policy, so one user's
  reset never affects another.
- **No silent fallback.** A missing or mismatched model is an error, not a quiet swap to
  Rule-Based.
- **Visible errors.** A tick exception sets the session status to `error`, and the UI shows it.
- **Resource limits.** At most 30 sessions, idle sessions are evicted after 15 minutes, and each
  frame carries at most 60 events.
- **Reproducibility.** The final test evaluation was re-run from the committed models and every metric was **identical** (only timing fields differ; `FINAL_AUDIT.md`).

### 11.3 Load test (not independently reproducible from artifacts)

`docs/rebuild/FINAL_REPORT.md` reports the following run in Docker on 4 cores:
- 25 concurrent N=20 QMIX sessions at 20 steps/s held 19.8 frames/s each, using about 0.5 core
  and 50 MB;
- 30 N=5 sessions used about 0.3 core.

The script is `scripts/load_test.py`, but **its raw output was not saved to the repository**,
so these figures cannot be re-checked from artifacts. Re-run the script to confirm them.

---

## 12. Deployment

### 12.1 Topology (₹0 hosting cost)

| Part | Host | Plan | Configuration |
|---|---|---|---|
| Frontend | Vercel, existing project `marl-qmix-warehouse-3d` | Free (Hobby) | Vite build; `.env.production` sets `VITE_BACKEND_URL=https://marl-warehouse-backend.onrender.com` |
| Backend | Render web service `marl-warehouse-backend` | Free | `render.yaml`: Python runtime, Singapore region, `pip install -r requirements-backend.txt`, `uvicorn render_backend:app --host 0.0.0.0 --port $PORT`, health check `/health`, `PYTHON_VERSION=3.12.8` |

Other details:
- The backend requirements are FastAPI, Uvicorn, numpy and pydantic. There is **no PyTorch**,
  which keeps the image small enough for the free tier.
- **CORS** allows the production Vercel domain and its preview URLs, using the regex
  `https://marl-qmix-warehouse-3d(-[a-z0-9-]+)?\.vercel\.app`.
- **Secrets:** none are needed. The repository contains no API keys.
- `Dockerfile.backend` gives a portable alternative to Render.

### 12.2 Free-tier behaviour

A free Render service sleeps when idle. The first visitor then waits for a **cold start** of
about a minute. The UI shows a "waking the server" state, and the E2E suite tests this path.

### 12.3 Release process

1. Work on a branch; `main` stays untouched.
2. Vercel builds a **preview** URL from the branch.
3. Test the preview end to end: HTTPS, WSS, CORS, the correct checkpoints (not the Rule-Based
   fallback), two visitors, and the 3D view.
4. Promote the preview to production. The URL https://marl-qmix-warehouse-3d.vercel.app/ stays
   the same.

### 12.4 Verified state

- The Render backend runs branch `redesign/digital-twin` at commit `1f438d9`.
- `/health` reports 6 loaded models.
- The live UI showed checkpoint `qmix_n5.npz` and about 0.41 ms decision time.

### 12.5 Pending when this report was written

- Commit `660e5e4` (visual refinement, developer panel removed) and this report's commit are
  not yet pushed.
- The Vercel preview of the new frontend has not yet been end-to-end verified against the live
  backend.
- Production promotion therefore has not happened yet.

---

## 13. What was achieved: implemented vs. demonstrated

### 13.1 Implemented (exists in code and runs)

- fleet-v2 environment:
  - layout, task lifecycle, dispatcher, reward;
  - safety shield and physical verification;
  - stuck/stall detection and the event log.
- QMIX and IQL learners: double-Q, masks, Huber loss, target networks, replay buffer.
- Optuna tuning with a confirmation step; MLflow logging; resumable training.
- Centralised Rule-Based planner with real route output.
- Numpy model export with a hashed registry and strict compatibility checks.
- Evaluation harness: bootstrap CIs, paired Wilcoxon and Holm correction, shield on/off.
- FastAPI and WebSocket backend with per-visitor sessions, limits and error surfacing.
- React and Three.js 3D digital twin driven by backend frames and events.
- Render and Vercel deployment configuration.

### 13.2 Experimentally demonstrated (backed by saved artifacts)

| Claim | Evidence |
|---|---|
| QMIX ≥ 99.1% completion at N=5/10/20 on held-out test | `results/fleet_v2/test/report.md` |
| QMIX > IQL at N=20 on the test set; at all N on the 200-episode audit | `comparisons.json` (test and audit) |
| Rule-Based ≥ QMIX on completion (significant at N=20, and at N=10 in the audit) | same |
| QMIX delivers faster than Rule-Based at N=10 and N=20 | delivery-time columns, non-overlapping CIs at N=20 |
| Zero collisions with the shield on (2,550 episodes) | test and audit reports |
| Policies depend on the shield | unshielded tables |
| Result holds for the other training seed | `audit/other_seed_test_0_49` |
| The test evaluation reproduces (identical metrics) | `docs/rebuild/FINAL_AUDIT.md`, Reproduction |
| Live system uses the real models | `/health` shows 6 models; the UI shows the checkpoint name; E2E checks |

### 13.3 Not demonstrated, or only partly demonstrated

| Item | Status |
|---|---|
| Load-test figures | reported in FINAL_REPORT, **raw output not saved** |
| Decision time 0.41 ms | read from the live UI once; no saved benchmark file |
| GPU rendering performance | not measured (software rendering only) |
| Real-robot transfer | not attempted; grid world only |
| Generalisation to other layouts or fleet sizes | not tested; one model per N, one layout |
| More than 2 training seeds | not run (CPU budget) |
| Full training checkpoints (`.pt` with replay buffers) | kept in git-ignored `runs/`, **not in the repository**. The repository holds the exported `.npz` files, CSV logs, configs and the Optuna DB, so evaluation is reproducible but re-selecting checkpoints requires re-training |
| Frontend deployed with the latest visuals | pending (Section 12.5) |

### 13.4 Inconsistencies a reader may find

- The **root README and older root reports** (`FINAL_EVALUATION_REPORT.md`,
  `PROJECT_COMPLETION_REPORT.md`, `MODEL_CARD.md`, `WEEK_*` reports and others) describe the
  pre-rebuild system and its unreproducible numbers. For example, the README still shows
  `src.marl.train_p2_policy` commands. They were kept as history ("do not delete existing
  evidence") but are **superseded** by `docs/rebuild/` and this document.
- `docs/rebuild/FINAL_REPORT.md` mentions "330 tests". The count is now 359 after the server and
  twin work.
- The unshielded completion differs between the test set (83.0 / 75.6 / 73.6) and the extended
  audit (79.0 / 77.0 / 72.2). This is expected, because the scenario sets differ.

---

## 14. Limitations and future scope

### 14.1 Limitations

1. **Shield dependence.** The networks alone collide frequently, so safety comes from the rule
   layer.
2. **Allocation is not learned.** A greedy nearest-idle dispatcher assigns tasks. The learning
   covers only motion and conflict avoidance.
3. **Livelock at N=20.** In 15 of 50 QMIX N=20 test episodes (30%) at least one task is left undelivered (18 tasks in total).
4. **Not fully local observations.** The pending-task count and the map-based distances are
   global information.
5. **Simplified world.** The world is a discrete grid with one cell per step and no robot
   dynamics, battery, sensor noise or humans actually in the corridor.
6. **One layout, fixed fleet sizes.** Each model is trained for one N on one map.
7. **Small statistical base for training variance.** Only 2 seeds per configuration.
8. **The centralised planner is still marginally better on completion.**
9. **Twin limitations:** robots do not decelerate before stopping, labels overlap at N=20,
   there is no hover on touch screens, and packing stations and conveyors are scenery only.
10. **Free hosting:** cold starts, and capacity is limited by the 30-session cap.

### 14.2 Future scope

- **Learn without the shield.** Add shield-aware training (penalise interventions more, or
  learn a safe policy and use the shield only as a fallback) and report shield-off
  completion as a target.
- **Fix livelock.** Add an anti-oscillation feature (last-k positions), a recurrent agent
  network (DRQN/GRU), or randomised tie-breaking.
- **Learn allocation.** Add a learned or auction-based task-assignment head and compare it with
  the greedy dispatcher.
- **Stronger MARL baselines.** QPLEX, MAPPO, and communication-based methods.
- **Generalisation.** Train across fleet sizes and random layouts, and evaluate on unseen maps.
- **Realism.** Continuous kinematics, battery and charging, dynamic human agents, ROS/Gazebo
  transfer.
- **Engineering.** Save load-test outputs as artifacts, benchmark GPU rendering, add more seeds.

---

## 15. End-to-end execution flow

### 15.1 Reproducing the research results

```bash
python -m venv venv && . venv/bin/activate
pip install -r requirements-train.txt          # torch from PyPI (CPU)
pytest tests                                   # expect 359 passed

# 1. Tune (optional, ~1 h on 4 cores)
for w in 0 1 2 3; do python -m src.fleet.tune --study runs/optuna/study.db --trials 3 --worker $w & done; wait
python -m src.fleet.tune --study runs/optuna/study.db --confirm

# 2. Train 12 runs (resumable; keep ≤ 10 runs in parallel on 15 GB RAM)
SEEDS="1 2" bash scripts/train_all.sh
#    each run: python -m src.fleet.train --config configs/fleet/<alg>_n<N>.json --out runs/main/<alg>_n<N>_s<seed> --seed <seed>

# 3. Select best checkpoints and export to numpy
PYTHONPATH=. python scripts/export_models.py --runs runs/main --out models

# 4. Evaluate on the held-out test split
python -m src.fleet.evaluate --registry models/registry.json --split test --episodes 50 --out results/fleet_v2/test

# 5. Figures
python -m src.fleet.plots --runs runs/main --eval results/fleet_v2/test --out results/fleet_v2/figures
```

### 15.2 Running the live system locally

```bash
docker build -f Dockerfile.backend -t fleet-backend .
docker run -p 8000:8000 -e ALLOWED_ORIGINS=http://127.0.0.1:4173 fleet-backend
VITE_BACKEND_URL=http://127.0.0.1:8000 npm run build && npx vite preview --host 127.0.0.1
```

### 15.3 What happens when a visitor clicks Start

```
Browser                         Backend                               Environment / Policy
───────                         ───────                               ────────────────────
open page ──GET /health──────►  models loaded? (6)
choose QMIX, N=10
──POST /api/sessions─────────►  create Session(sid):
                                  scenario = live split seed
                                  env = FleetEnv(standard_v2, N=10)
                                  policy = LearnedPolicy(qmix_n10.npz)  (shape/version check)
◄─────────────── sid ─────────
──WS /ws/sessions/sid────────►  attach socket
──POST …/command {start}─────►  run_loop starts
                                loop every 1/speed s:
                                  obs_i = features(env, i)  ───────►  161-d vector per robot
                                  actions = argmax masked Q_i  ◄─────  numpy MLP (~0.4 ms)
                                  env.step(actions)  ────────────────►  mask → shield → commit
                                                                       → pickup/deliver → dispatch
                                  frame = positions, tasks, KPIs,
                                          events (≤ 60), decision ms
◄──────────── frame ──────────  broadcast
TwinScene: tween robots to
committed cells; play load
effect only on 'picked_up';
update KPIs, Tasks, Events
… until horizon 200 or all delivered → 'episode_finished'
idle 900 s → janitor deletes the session
```

### 15.4 Worked example of one decision

At N=5, robot 3 is at (8, 10), carrying, and its target is dock (7, 19).
1. Its observation contains:
   - phase one-hot [0, 0, 1];
   - the target offset (−1, +9) normalised;
   - the BFS distance 10 / 40 = 0.25;
   - the per-direction distance changes: DOWN −1, LEFT −1, UP +1, RIGHT +1;
   - the 7×7 window, which shows robot 1 at (8, 12).
2. The network outputs five Q-values. WAIT is always legal and all four moves are free, so
   nothing is masked.
3. Suppose DOWN has the highest Q-value. The shield checks whether another robot wants
   (8, 11) this step. If robot 1 moves up into (8, 11) at the same time, the carrying robot
   (robot 3) wins and robot 1 is blocked with a `blocked` event.
4. Robot 3 moves to (8, 11) and receives +0.1 for progress and −0.01 for time. The 3D twin
   tweens its model one cell south.

*This is an illustrative walk-through of the code path, not a recorded episode.*

---

## Appendix A. Glossary

| Term | Meaning |
|---|---|
| MARL | Multi-agent reinforcement learning |
| CTDE | Centralised training, decentralised execution |
| Q-value | Expected future reward of taking an action in a state |
| QMIX | MARL method that mixes per-agent Q-values with a monotonic, state-conditioned network |
| IQL | Independent Q-learning; each agent learns alone |
| Hypernetwork | A network that outputs the weights of another network |
| Double-Q | Choose the next action with the online network and evaluate it with the target network, to reduce over-estimation |
| Huber loss | Squared error near zero, absolute error far away; robust to outliers |
| Safety shield | Rule layer that blocks unsafe moves before they execute |
| Livelock | Robots keep moving but make no progress (for example, oscillating) |
| Bootstrap CI | Confidence interval from resampling episodes with replacement |
| Wilcoxon signed-rank | Non-parametric paired test |
| Holm correction | Adjusts p-values when several tests are run together |

## Appendix B. Likely viva questions (short answers)

1. **Why QMIX over a single central controller?** The joint action space grows as 5ᴺ. QMIX
   factorises it, so each robot picks its own action, while training still optimises the team.
2. **Why the absolute value in the mixer?** It enforces ∂Q_tot/∂Q_i ≥ 0, so each agent's greedy
   action is also the team-greedy action (IGM).
3. **Is the mixer used at run time?** No. Only the agent network runs. The mixer is a training
   device.
4. **How do you know you did not overfit to the test set?** The splits are disjoint by seed,
   which a unit test checks. Tuning and checkpoint selection used only validation scenarios, and
   the protocol was dated before the test.
5. **Why does Rule-Based win on completion?** It is centralised and knows every robot's next
   move. QMIX robots see only a 7×7 window.
6. **Why not report results without the shield as the headline?** Production runs with it. The
   shield-off numbers are reported separately to show the dependence honestly.
7. **Why did N=20 need different hyperparameters?** The N=5 settings diverged at N=20. A larger
   batch, a lower learning rate, slower target updates and a smaller buffer stabilised training.
   They were chosen on validation scenarios only.
8. **What is the biggest weakness?** Dependence on the shield, plus the N=20 livelock.

## Appendix C. Resume and LinkedIn wording (accurate to the evidence)

**Resume bullet:**
> Rebuilt a multi-robot warehouse coordination system using QMIX (PyTorch): Optuna tuning,
> 12 CPU training runs, and a pre-registered evaluation on held-out scenarios. Reached
> 99.1–99.8% task completion for 5–20 robots with zero collisions under a safety shield,
> +6.1 pts over independent Q-learning at 20 robots (Holm p ≈ 1e-7). Served live through
> FastAPI/WebSockets and a Three.js 3D digital twin on free-tier hosting.

**LinkedIn summary:**
> I rebuilt our warehouse-robot MARL project end to end. 20 robots learn to share aisles with
> QMIX, and they deliver 99% of orders on held-out scenarios, while independent learners drop to
> 93%. The part I'm proudest of is the honesty. The evaluation plan was written before testing,
> every number has a confidence interval, and we report where a classical centralised planner
> is still slightly better, and that the robots rely on a safety layer. You can watch the live
> 3D twin run the actual trained models in the browser.

Avoid claiming real-robot deployment, GPU training, or that QMIX beats the centralised planner.

## Appendix D. Artifact index

| What | Where |
|---|---|
| Environment, layout, features, scenarios | `src/fleet/env.py`, `layout.py`, `features.py`, `scenarios.py` |
| Learners, training, tuning, evaluation | `src/fleet/learners.py`, `train.py`, `tune.py`, `evaluate.py`; mixer in `src/marl/qmix_network.py` |
| Rule-Based planner, policies | `src/fleet/planner.py`, `policies.py` |
| Backend | `src/fleet/server.py`, `render_backend.py`, `render.yaml`, `Dockerfile.backend` |
| Frontend | `src/App.tsx`, `src/api/fleetClient.ts`, `src/components/`, `src/twin/` |
| Configs | `configs/fleet/*.json` |
| Optuna | `results/fleet_v2/training/optuna/` |
| Training logs | `results/fleet_v2/training/main/*/{config.json,episodes.csv,validation.csv}` |
| Models | `models/*.npz`, `models/registry.json` |
| Test evaluation | `results/fleet_v2/test/` |
| Audits | `results/fleet_v2/audit/` |
| Figures | `results/fleet_v2/figures/` |
| Protocol, audits, reports | `docs/rebuild/EVALUATION_PROTOCOL.md`, `PHASE1_AUDIT.md`, `FINAL_AUDIT.md`, `FINAL_REPORT.md`, `DEPLOYMENT.md`, `DIGITAL_TWIN.md` |
| E2E results | `results/fleet_v2/e2e_twin/` |
