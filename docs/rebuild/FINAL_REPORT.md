# Warehouse fleet QMIX rebuild: final evidence report

Branch `rebuild/qmix-end-to-end` (local; not pushed). Original `main` history untouched.
Sandbox: 4 CPU cores, 15 GB RAM, no GPU. All numbers below come from files in this branch.

## 1. Outcome in one paragraph

On 50 held-out test scenarios per fleet size, evaluated with a protocol committed before
any test run, QMIX completes **99.8% of tasks at N=5 (95% CI 99.4–100.0%)**, 99.3% at N=10
and 99.1% at N=20, with zero physical collisions while the safety shield is on. It beats
IQL clearly at N=20 (+6.1 points, Holm-adjusted p = 1.1e-7) and is within one point of
the centralised BFS planner, which remains slightly better (−0.8 points at N=20, Holm p = 0.023).
The N=5 ≥ 80% target is **met** under the pre-registered rule (CI lower bound ≥ 0.80).
Two honest caveats: the learned policies lean on the safety shield (without it they
collide often and complete 74–83%), and the system is not deployed yet because
deployment needs the owner's approval for pushing and hosting.

## 2. Acceptance criteria

| Criterion | Status | Evidence |
|---|---|---|
| Phase 1 audit | PASS | `docs/rebuild/PHASE1_AUDIT.md`, probe scripts in `docs/rebuild/probes/` |
| Environment, task transitions, safety fixed | PASS | `src/fleet/env.py`; `tests/fleet/test_env.py` (19 tests) |
| QMIX correct (monotonic mixer, Double-Q, masks, terminal handling) | PASS | `tests/fleet/test_learners.py` |
| Real, reproducible training, thousands of episodes, N=5/10/20 configs | PASS | 12 runs × 2,000 episodes (24,000 episodes, 1.6M gradient updates); `results/fleet_v2/training/` |
| Logs, graphs, checkpoints with metadata | PASS | episodes/validation CSVs, `results/fleet_v2/figures/`, `models/*.npz` with embedded metadata + sha256 |
| MLflow | PASS | `results/fleet_v2/training/mlflow.db` (experiment `fleet_v2`, 12 finished + 4 runs marked KILLED with reason) |
| Resumable training | PASS | bit-exact resume test; two runs killed by OOM were resumed from checkpoints |
| Improved Optuna study | PASS | 12 trials × 300 episodes (was 6 episodes), replication check on 2 fresh seeds; `results/fleet_v2/training/optuna/` |
| Independent train/val/test manifests | PASS | disjoint seed bases; `results/fleet_v2/test/manifest.json` (seeds, task digests, checkpoint hashes) |
| ≥ 20 episodes/config, all metrics, CIs, paired tests | PASS | 50 episodes; `results/fleet_v2/test/{summary,comparisons}.json`, `report.md` |
| N=5 ≥ 80% completion | PASS | 99.8% (99.4–100.0%) |
| FastAPI + WebSocket backend, real inference, isolated sessions | PASS | `src/fleet/server.py`; `tests/fleet/test_server.py` (9 tests); E2E isolation checks |
| Frontend reflects real backend state | PASS | Playwright E2E 23/23 with QMIX against the Docker image; `results/fleet_v2/e2e/` |
| No fake/demo behaviour in production path | PASS | demo provider/controllers removed; missing checkpoints raise instead of falling back (tested) |
| Public deployment (HTTPS/WSS, CORS, health, models) | **NOT DONE** | Needs approval to push the branch and a hosting choice. Configs ready and tested locally: `render.yaml`, `Dockerfile.backend`, `vercel.json`, `docs/rebuild/DEPLOYMENT.md` |
| Tests | PASS | `pytest tests`: 330 passed (legacy + new); `npm run build` passes |

## 3. Architecture

```
src/fleet/layout.py      20×20 warehouse: shelves, pickup stations, docks, worker corridor, BFS distances
src/fleet/scenarios.py   seeded task streams; splits train / validation / test / live with disjoint seeds
src/fleet/env.py         FleetEnv: 5 actions incl. WAIT; task lifecycle; dispatcher; safety shield; metrics
src/fleet/features.py    161-d local observation per robot, 7N+3 global state for the mixer
src/fleet/planner.py     Rule-Based: prioritised BFS with reservations (centralised reference)
src/fleet/learners.py    QMIX + IQL (shared agent net, Double-Q, masks, replay)
src/fleet/train.py       resumable trainer, validation-based checkpoint selection, MLflow
src/fleet/tune.py        Optuna study + replication check
src/fleet/evaluate.py    pre-registered test evaluation
src/fleet/policies.py    numpy-only inference, .npz export, checkpoint verification
src/fleet/server.py      FastAPI sessions + WebSocket
src/App.tsx, src/api/    React/Three.js frontend driven only by backend frames
```

The backend image does not include torch; inference is ~0.07–0.2 ms per decision.

## 4. Training

| | N=5 | N=10 | N=20 |
|---|---|---|---|
| Config source | Optuna trial 10 | Optuna trial 10 | validation pilot (see below) |
| lr / gamma | 8.3e-4 / 0.95 | 8.3e-4 / 0.95 | 2.5e-4 / 0.95 |
| train_every / batch / target_update | 2 / 64 / 250 | 2 / 64 / 250 | 4 / 128 / 1000 |
| Replay buffer | 100k | 60k | 30k |
| Episodes × seeds | 2000 × 2 | 2000 × 2 | 2000 × 2 |
| Wall time per run (shared 4 cores) | 27–33 min | 26–46 min | 30–35 min |
| Selected checkpoint (QMIX) | seed 1, ep 1850, val 1.000 | seed 1, ep 1900, val 1.000 | seed 1, ep 950, val 1.000 |
| Selected checkpoint (IQL) | seed 2, ep 1850, val 1.000 | seed 2, ep 1750, val 0.988 | seed 2, ep 1350, val 0.909 |

Things that went wrong, and what was done:
- **QMIX divergence.** With a high replay ratio or gamma 0.99, Q_tot grew far above
  achievable returns and validation fell to 0%. Slower target updates and gamma 0.95 fixed it.
- **Optuna top trial did not replicate.** Trial 4 (0.98) scored 0.44 and 0.085 on two fresh
  seeds; trial 10 (0.955, 0.96) was chosen instead. `optuna/confirmation.json`.
- **The N=5-tuned config diverged for QMIX at N=20** (0% validation after 250 episodes).
  Two variants were piloted for 400 episodes on validation scenarios only; variant A won and
  was applied to both QMIX and IQL at N=20. Diverged runs are kept in
  `results/fleet_v2/training/diverged/`.
- **Two runs were killed by the kernel for lack of memory** with 12 runs in parallel; both
  were resumed from their last checkpoints.

Selection uses validation scenarios 0–19 only. Picking the maximum over many validation
checks is optimistic, which is why the test set is separate.

## 5. Evaluation (test split, 50 matched episodes per configuration)

Full tables: `results/fleet_v2/test/report.md`. Figure: `results/fleet_v2/figures/test_scalability.png`.

| Algorithm | N | Completion (95% CI) | Delivery time | Throughput /100 steps | Collisions | Interventions/ep |
|---|---:|---:|---:|---:|---:|---:|
| QMIX | 5 | 99.8% (99.4–100.0) | 44.2 | 8.89 | 0 | 7.5 |
| QMIX | 10 | 99.3% (98.7–99.8) | 44.9 | 16.10 | 0 | 21.2 |
| QMIX | 20 | 99.1% (98.7–99.5) | 53.2 | 26.92 | 0 | 69.6 |
| IQL | 5 | 98.6% (97.4–99.6) | 58.7 | 7.33 | 0 | 11.0 |
| IQL | 10 | 98.1% (96.8–99.2) | 56.3 | 13.35 | 0 | 43.2 |
| IQL | 20 | 93.0% (91.8–94.2) | 84.9 | 18.87 | 0 | 181.7 |
| Rule-Based | 5 | 100.0% (100–100) | 44.0 | 9.15 | 0 | 0 |
| Rule-Based | 10 | 99.7% (99.1–100.0) | 48.0 | 16.91 | 0 | 0 |
| Rule-Based | 20 | 99.8% (99.5–100.0) | 61.3 | 28.21 | 0 | 0 |

Remaining metrics (shield on), mean (95% CI):

| Algorithm | N | Service time | Stuck events/ep | Voluntary WAIT steps/ep | Decision ms |
|---|---|---:|---:|---:|---:|
| QMIX | 5 | 40.5 (39.4–41.9) | 0.2 (0.0–0.4) | 1.1 (0.1–3.1) | 0.07 |
| QMIX | 10 | 41.6 (40.8–42.6) | 0.6 (0.2–1.0) | 4.7 (2.2–7.8) | 0.13 |
| QMIX | 20 | 48.6 (47.7–49.5) | 0.9 (0.6–1.2) | 94.7 (80.6–110.6) | 0.20 |
| IQL | 5 | 52.8 (51.3–54.4) | 0.7 (0.5–1.0) | 2.8 (0.8–5.8) | 0.07 |
| IQL | 10 | 51.6 (50.6–52.5) | 1.7 (1.2–2.3) | 6.4 (3.6–9.6) | 0.12 |
| IQL | 20 | 72.5 (71.3–73.8) | 11.7 (10.5–12.9) | 159.5 (145.3–173.8) | 0.20 |
| Rule-Based | 5 | 40.4 (39.7–41.1) | 0.0 (0.0–0.0) | 0.4 (0.2–0.6) | 0.40 |
| Rule-Based | 10 | 44.0 (43.3–44.6) | 0.1 (0.0–0.2) | 13.2 (2.8–33.8) | 0.82 |
| Rule-Based | 20 | 54.5 (53.8–55.2) | 1.1 (0.8–1.4) | 38.0 (25.3–58.5) | 1.86 |

Paired completion differences (Holm-corrected across 6 tests):
QMIX−IQL +1.2 / +1.2 / **+6.1** points (N=5/10/20; only N=20 significant);
QMIX−Rule-Based −0.2 / −0.4 / **−0.8** points (only N=20 significant, in favour of Rule-Based).

Without the shield (same scenarios), QMIX completes 83.0% / 75.6% / 73.6% with
150 / 387 / 709 collisions per episode, and IQL 90.2% / 86.0% / 29.2%. The policies were
trained with the shield, which they rely on to resolve conflicts.

## 6. Live system checks

- Browser E2E (Playwright, Chrome) against the Docker backend with trained QMIX: 23/23 checks,
  including rendered robot cells matching backend state at N=5/10/20, visitor isolation and
  recovery after a backend restart. Screenshots in `results/fleet_v2/e2e/`.
- Load (Docker, 4 cores): 25 concurrent N=20 QMIX sessions at the maximum 20 steps/s held
  19.8 frames/s each, using about 0.5 of one core and 50 MB of memory. 30 N=5 sessions:
  about 0.3 core. Script: `scripts/load_test.py`. A 0.1-CPU host would serve roughly five
  N=20 sessions at maximum speed, or more at the default 4 steps/s.

## 7. Limitations

1. Not deployed (needs approval and a hosting choice; see `DEPLOYMENT.md`).
2. Learned policies depend on the shield for collision-free operation.
3. Rule-Based is a centralised planner with full knowledge; it is a reference, not a
   decentralised peer, and it is still marginally better.
4. Two training seeds per configuration; seed variance is visible in the curves.
5. One fixed layout; no transfer to other layouts was tested.
6. N=20 hyperparameters were chosen on a 400-episode validation pilot with one seed.
7. Legacy modules (`src/ai`, `src/marl`, old backend) remain in the repo, untouched, with
   their earlier published numbers; they are not used by the production path.

## 8. Reproduction

```bash
python -m venv venv && . venv/bin/activate
pip install -r requirements-train.txt            # torch from PyPI
pytest tests                                     # 330 tests
# tuning (optional, ~1 h on 4 cores)
for w in 0 1 2 3; do python -m src.fleet.tune --study runs/optuna/study.db --trials 3 --worker $w & done; wait
python -m src.fleet.tune --study runs/optuna/study.db --confirm
# training (all 12 runs; resumable: re-run the same command)
SEEDS="1 2" bash scripts/train_all.sh            # keep ≤ 10 runs in parallel on 15 GB
PYTHONPATH=. python scripts/export_models.py --runs runs/main --out models
python -m src.fleet.evaluate --registry models/registry.json --split test --episodes 50 --out results/fleet_v2/test
python -m src.fleet.plots --runs runs/main --eval results/fleet_v2/test --out results/fleet_v2/figures
# live system
docker build -f Dockerfile.backend -t fleet-backend . && docker run -p 8000:8000 -e ALLOWED_ORIGINS=http://127.0.0.1:4173 fleet-backend
VITE_BACKEND_URL=http://127.0.0.1:8000 npm run build && npx vite preview --host 127.0.0.1
FRONTEND_URL=http://127.0.0.1:4173 BACKEND_URL=http://127.0.0.1:8000 E2E_ALGORITHM=QMIX npm run test:e2e
```
