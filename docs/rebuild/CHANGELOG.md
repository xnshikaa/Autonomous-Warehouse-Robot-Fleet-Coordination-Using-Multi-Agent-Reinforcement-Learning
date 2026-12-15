# Rebuild changelog (branch `rebuild/qmix-end-to-end`)

Newest first.

## Visual refinement (branch `redesign/digital-twin`)
- The Developer tab was removed from the public page. Tests now read the session, checkpoint and events through hidden `window.__fleetDebug` hooks.
- The scene now uses a cool blue-grey and navy palette with blue-toned lighting and contact shadows.
- Additive cyan glow rings mark working robots, targets, the docks and pickups being served, and the selected robot (pulsing, with a low glow wall).
- Red and orange mark the restricted walkway, no-access outlines, waiting items and held-back robots.
- Geometry, layout, simulation and backend are unchanged. The E2E suite passes 68/68 and pytest passes 359.

## 3D digital twin (branch `redesign/digital-twin`, cut from `rebuild/qmix-end-to-end`)
- New 3D scene (`src/twin/`) replacing `src/scene/` and `src/camera/`:
  - procedural building, racks with instanced stock on shelf cells only, pickup pick-lights, dock conveyors and packing stations;
  - detailed AMR robots with a LiDAR, status band, label and cargo;
  - eased per-step motion with turning;
  - route layers (driven trail, planner route when sent, target);
  - load and unload animations driven by real events;
  - camera presets with limits; hover and click picking; layers; automatic Light graphics.
- UI rebuilt around the 3D view: top bar with controls, right rail with KPIs and Tasks/Events/Inspect/Developer tabs, legend; task selection lights up stations.
- Server frames carry `plannedRoutes` (Rule-Based only; `null` for learned policies) with a test.
- The client feeds every frame to the scene in order (no skipped steps under React batching).
- E2E extended to 68 checks (layout audit, cargo vs backend, event-matched animations, smooth motion, picking, cameras, layers, GPU leaks, planner routes). See `docs/rebuild/DIGITAL_TWIN.md`.

## Final polish and audit
- Dashboard: plain-language public view; session, checkpoint hash, run ids, latency and raw logs moved to a collapsed Technical details section; normal page scrolling; phone layout puts controls under the 3D view.
- Tasks section redesigned (totals, Active/Waiting/Completed/Failed tabs, task cards with named stations, route bar and lifecycle stages, empty states, no horizontal scrolling).
- Real event log in the environment (`FleetEnv.events`) streamed by the server and shown as a plain-language timeline with filters and history; tested 1:1 against metrics.
- `tests/fleet/test_safety.py`: 28 deterministic safety tests (all collision types, shield on/off, atomic commit, deadlock, stations, counters).
- Visitor E2E rewritten (46 checks incl. mobile, refresh, outage, cold start, completion).
- Audit evaluations: reproduction of the pre-registered test run, 200 extra test scenarios, other-seed checkpoints (`results/fleet_v2/audit/`); `docs/rebuild/FINAL_AUDIT.md`.
- Deployment on the existing free services: Render build/start commands unchanged, CORS for the public site and previews, backend URL in `.env.production`. Original history on `main` is untouched; legacy modules
(`src/ai`, `src/marl`, `src/api/warehouse_backend.py`) are kept and their tests still run.

## Training
- N=20 configs (QMIX and IQL) switched to a slower-replay config (lr 2.5e-4,
  target_update 1000, train_every 4, batch 128). The N=5-tuned config diverged for
  QMIX at N=20 (0% validation, Q_tot rising while returns fell). Two variants were
  piloted for 400 episodes on validation scenarios only; the diverged runs are kept
  under `runs/diverged/`.
- `scripts/export_models.py`: picks one checkpoint per (algorithm, N) by validation
  completion across seeds and writes `models/*.npz` + `models/registry.json`.
- `scripts/train_all.sh`: launches/resumes all (algorithm, N, seed) runs.
- Configs `configs/fleet/{qmix,iql}_n{5,10,20}.json` from Optuna study
  `fleet_v2_qmix_n5_v2` trial 10, chosen after a replication check on two extra seeds
  (the top trial, 4, failed to replicate).

## Deployment
- `render.yaml` now builds `Dockerfile.backend` (Docker runtime, `/health` check,
  `ALLOWED_ORIGINS` set in the dashboard). Plan stays `free` until the owner approves a paid plan.
- `render_backend.py` is a shim over `src.fleet.server:app`.
- `Dockerfile.backend`: python 3.12-slim, numpy-only inference, models baked in, non-root.
- `requirements-server.txt` / `requirements-train.txt` split.
- `docs/rebuild/DEPLOYMENT.md`.

## Tracking
- MLflow tracking with a sqlite backend (`runs/mlflow/mlflow.db`), resumable runs keep their run id.

## Inference
- Torch-free numpy agent and `.npz` export; parity with torch tested.

## Frontend
- Scene driven by isolated backend sessions over REST + WebSocket (`src/api/fleetClient.ts`,
  `src/api/fleetAdapter.ts`). Removed the in-browser demo simulation, demo controllers,
  test runner panel and other dead code. Docks, pickup pads and packing tables come from the
  backend layout. Scene boundary sized to cover the grid. Playwright E2E (`tests/e2e/e2e.mjs`).

## Evaluation
- `docs/rebuild/EVALUATION_PROTOCOL.md` pre-registered before any test-set run.
- `src/fleet/evaluate.py`: test-split evaluation with bootstrap CIs, paired Wilcoxon tests and Holm correction.
- `src/fleet/plots.py`: training and evaluation figures.

## Backend
- `src/fleet/server.py`: FastAPI app with per-visitor sessions, a model registry that
  verifies checkpoints and never substitutes another policy, and WebSocket streaming.

## Environment and learners
- `src/fleet/`: fleet-v2 environment (dynamic task stream, WAIT action, safety shield with
  intervention counting, unshielded mode with physical collisions), BFS reservation planner,
  QMIX and IQL learners, resumable trainer, Optuna study.

## Audit
- `docs/rebuild/PHASE1_AUDIT.md` and probe scripts.
