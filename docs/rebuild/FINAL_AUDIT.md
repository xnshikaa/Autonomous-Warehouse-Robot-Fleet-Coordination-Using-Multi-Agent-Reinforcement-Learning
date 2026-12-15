# Final polish and independent audit

Branch `rebuild/qmix-end-to-end`. Everything below was checked against code, saved artifacts
and fresh runs, not against earlier reports. Local and staging-style checks only: the public
deployment still needs the owner's push and the Render/Vercel steps (see DEPLOYMENT.md).

## Status summary

| Area | Status |
|---|---|
| Dashboard UI (public vs technical information) | PASS |
| Tasks section | PASS |
| Event timeline | PASS |
| Collision detection and safety metrics | PASS WITH LIMITATIONS |
| QMIX implementation | PASS |
| Trained checkpoints | PASS |
| Training quality | PASS WITH LIMITATIONS |
| Evaluation defensibility | PASS WITH LIMITATIONS |
| Visitor experience (local, production build) | PASS |
| Deployed site | NOT VERIFIED (not deployed yet) |

## 1. UI changes

**Main view vs technical details.** The public panels show the controller in plain words
("QMIX (cooperative multi-agent RL)", "a trained QMIX model for exactly 5 robots ... chosen on
validation scenarios, where it completed 100.0% of tasks"), the fleet size, a Running / Paused /
Completed status, and an episode progress bar. Session id, live scenario id, checkpoint file,
sha256, training run, seed and episode, the policy's trained fleet size, decision latency,
interventions by type, the waiting split, the last raw error and the raw event log were moved into
a collapsed **Technical details** section.

**Tasks** (now below the 3D view, full width):
- totals for delivered / carrying / waiting / upcoming;
- Active / Waiting / Completed / Failed tabs with counts;
- one card per task showing its id, status badge, robot, named pickup (P1–P24) and dock
  (D1–D7), a route bar, a four-stage lifecycle (Queued → Assigned → Picked up → Delivered)
  and how long the task has been open;
- cards being carried are highlighted, completed cards are dimmed, failed cards are red;
- every tab has an empty state;
- cards reflow to a single column on phones, with no horizontal scrolling.

**What just happened** (event timeline). The environment now records real state transitions
(`FleetEnv.events`): task released, assigned, picked up, delivered, blocked by the safety
layer (with the reason and the other robot), robot stuck, fleet stalled, task failed, and
episode finished.
- The server streams the latest 60 events per frame.
- The browser merges them by per-episode id, so there are no duplicates and the real order is
  kept. The log resets on a new episode.
- Each event is rendered as one plain sentence, e.g. "Robot R03 delivered task T7." or
  "Safety layer: Robot R04 held back so R02 could enter the same cell first."
- Entries can be filtered by tasks, robots or safety. The latest 12 show by default, with a
  "Show older events" button.
- Anything that cannot be described reliably is left out of the public feed but stays in the
  raw technical log.
- A test checks that the event counts equal the metrics one-to-one: releases = tasks, pickups,
  deliveries, failures, blocks = safety interventions, stuck = stuck events.

**Other fixes found while testing:**
- The page now scrolls normally (it was a fixed-height inner scroller).
- On phones, the controls come right after the 3D view.
- A disconnected first load no longer marks QMIX "(unavailable)" and no longer shows empty
  statistic panels.
- Raw server errors are mapped to plain messages; the raw text is kept in Technical details.
- The cold-start message explains that the free server can take about a minute to wake.

## 2. Safety

Read `src/fleet/env.py` step by step. One tick: static legality → corridor rule → robot-robot
conflict resolution → commit → independent physical check → task events. Positions are
committed in one loop from the resolved destinations. A blocked robot keeps its start cell.

`tests/fleet/test_safety.py` has 28 deterministic tests that deliberately submit unsafe actions.
All pass.

| Case | Shield on | Shield off (controlled test only) |
|---|---|---|
| 2 or 3 robots entering one cell | one winner moves (carrying robot first); others blocked; 1 conflict, N−1 interventions, 0 collisions | all bounce back; 1 collision |
| Swap in one tick | both blocked; 2 interventions | both bounce; 1 collision |
| Entering a waiting robot's cell | blocked; "occupied" intervention | 1 collision |
| Chain behind a stopped robot | the whole chain is blocked, no overlap | — |
| Shelf / wall / off-grid | never executed in either mode; "static" intervention | same (obstacles are hard constraints) |
| Worker corridor | blocked; counted | executed; counted as violation |
| Atomic commit | blocked and waiting robots unchanged while others move in the same tick | — |
| Overlap/swap after commit | `_verify_physical` raises (tested by disabling the resolver) | — |
| WAIT | not an intervention; counted as voluntary waiting | — |
| Head-on deadlock | 2 stuck events after 25 steps, one stall window after 40 steps | — |
| Pickup station / dock contention | one robot enters; only the assigned robot picks up; only the carrier at its own dock delivers | — |
| Counters | reset between episodes; per-step totals equal episode totals over random N=5/10/20 runs in both modes | same |

**Findings:**
- **Physical collisions are 0 by construction with the shield.** That claim is backed by
  three things:
  - an independent post-commit check that does fire when conflict resolution is disabled;
  - random-action stress runs, including illegal actions, at N=5/10/20;
  - unshielded runs, where the same detector reports 131 collision events in a single
    random N=20 episode.
- Interventions, conflicts and collisions are separate counters with no double counting.
  - One conflict can cause several interventions: one per robot held back.
  - A robot gets at most one intervention per step.
- Known limitations:
  - A 2×2 rotation of four robots is allowed. Every target cell is vacated in the same tick
    and no pair swaps.
  - Without the shield, driving into a shelf is still physically prevented and counted as a
    "static" intervention, not as a collision.
  - A pickup that happens at the moment of dispatch (robot already on the station) is counted
    in the pickups metric but did not reset the stall timer. This affects the "stalled"
    metric only in that rare case. I left it unchanged because that metric was pre-registered
    before the test run.
- **The learned policies depend on the shield.**
  - Without it, QMIX completes 79.0% / 77.0% / 72.2% (N=5/10/20, 200 test scenarios) with
    155 / 347 / 723 collision events per episode.
  - IQL completes 89.7% / 82.9% / 25.2%.
  - The public site always runs with the shield on.
  - The unsafe configuration exists only in the evaluation code and tests, not in the API.

## 3. QMIX audit

**Implementation** (`src/fleet/learners.py`, `src/marl/qmix_network.py`):
- Agent Q-net: shared MLP 161→128→128→5 over local observations.
- Mixer: state-conditioned hypernetworks with `abs()` weights, so Q_tot is monotone in every
  agent Q.
- TD target: r + γ(1−done)·Q_tot⁻(s′, argmax over legal actions of the online Q), i.e. Double-Q
  with masks. Uses the Huber loss, grad-norm clip 10, and hard target sync of both agent net and
  mixer every `target_update` updates.
- Execution is decentralised. Each robot takes the argmax of its own Q; the mixer and global
  state are used only in training.
- Tests cover:
  - non-negative mixer gradients;
  - decentralised argmax = joint argmax;
  - terminal transitions not bootstrapping;
  - the target-sync schedule;
  - masks respected;
  - a one-step cooperative game that QMIX and IQL both learn;
  - numpy-vs-torch inference parity;
  - checkpoints with the wrong N or algorithm rejected.
- Replay: uniform sampling from a circular buffer, with warm-up before updates.
- Numerics: training logs show no NaN or inf in loss, Q_tot or gradients for the 12 kept runs.
  - The earlier trial-10 config did diverge at N=20 (Q_tot rose while returns fell). Those
    runs are kept as evidence, and N=20 was retuned on validation scenarios only.

**Checkpoints.** Each `models/*.npz` embeds its env version, fleet size, dimensions, run id,
seed, training episode and the validation score used to select it.
- The loader refuses any mismatch, and the server never substitutes another policy.
- The live frame reports `trainedFleetSize`. The browser test confirms `qmix_n5/10/20.npz`
  run at N = 5/10/20 respectively.

**Data separation.**
- Train, validation, test and live scenarios use disjoint seed ranges.
- Selection used only validation: Optuna (scenarios 0–19), replication (1000–1019), and
  checkpoint and seed choice (0–19).
- The test set was first used after the protocol was committed.
- Same scenarios, horizon, shield and metrics for every algorithm.
- Rule-Based is a centralised planner with full knowledge. It is labelled as a reference, not
  a decentralised peer.

**Observation scope.** Agents see a local 7×7 window plus their own target information. Two
inputs are not strictly local:
- the global count of pending tasks (one scalar);
- map-based shortest-path distances.

Task allocation is done by a shared nearest-idle dispatcher for every algorithm. QMIX learns
movement and conflict avoidance, not allocation.

**Reproduction.**
- The pre-registered test evaluation (50 episodes × 15 configurations) was re-run from the
  committed models: every metric is identical (only timing fields differ).
- Additional checks (not part of the pre-registered protocol):
  - 200 further unseen test scenarios (indices 50–249) with the same models:
    - QMIX completes 99.9% (99.7–100.0) / 99.5% (99.3–99.7) / 99.2% (98.9–99.4) at
      N = 5 / 10 / 20.
    - QMIX beats IQL at every N. Holm-corrected p ≤ 0.001 at N=5 and far smaller at N=10
      and N=20.
    - The BFS planner is slightly better than QMIX at N=10 (−0.4 points, Holm p = 0.019) and
      N=20 (−0.3 points, Holm p = 0.005).
  - The other training seed's checkpoints on test 0–49: QMIX completes 100.0% / 99.9% /
    99.8%. Seed choice does not drive the result.
- Files: `results/fleet_v2/audit/`.

**Weakness found.** Most QMIX failures are a learned livelock, not a safety block:
- At N=20, 15 of 50 test episodes left one task undelivered (18 failed tasks in total).
- Replaying them:
  - 9 robots oscillate between two cells (UP/DOWN or LEFT/RIGHT) for the last 30 steps,
    often while carrying across the whole map from the top-left corner;
  - 5 wait in place;
  - 3 shuffle near their goal;
  - 1 keeps trying to enter the worker corridor and is blocked.
- These appear as "stuck" events in the UI.

I did not patch the policy with an escape heuristic. That would mix rule-based control into
"QMIX". The fix, if wanted, is a retraining change (e.g. more long-distance tasks in training,
or a small penalty for revisiting cells), and it is not needed for the reported results.

**Retraining needed?** No. Artifacts are valid, results reproduce, and the weakness is
documented.

## 4. Visitor experience

Browser test `tests/e2e/e2e.mjs`: Chrome, production build, trained models. **46/46 checks
pass**, plus 1 note: no task failed in that run, so the Failed tab was only seen empty.

The checks cover:
- **First visit and controls:**
  - first visit and connection;
  - the plain-language policy card;
  - checkpoint shown only in Technical details, and matching the backend;
  - Start, Pause and Resume;
  - an episode running to Completed, with "New episode" offered;
  - Reset clearing the timeline.
- **Page matches backend:**
  - Operations, Safety and Task totals equal the backend;
  - Active and Completed tabs equal the backend's tasks;
  - events have no duplicates and stay in order;
  - the timeline is plain language;
  - rendered robots sit at the backend's cells at N=5/10/20;
  - fleet switching uses checkpoints trained for that N.
- **Several visitors and screen sizes:**
  - a second (mobile) visitor is isolated from the first;
  - no horizontal scrolling on mobile or desktop;
  - refreshing opens a fresh session.
- **Outages:**
  - an outage is shown with disabled controls and a "not live" overlay;
  - a cold-start visitor sees a waiting message and connects when the server comes up;
  - an existing visitor reconnects into a new session and is told why;
  - no unexpected console errors.

Screenshots and `results.json` are in `results/fleet_v2/e2e/`. Python suite: 358 passed.

**Not verified:**
- **The public deployment.** The site at https://marl-qmix-warehouse-3d.vercel.app/ still
  serves the old build until the branch is pushed and deployed.
- **A real Render sleep/wake cycle.** This was emulated by stopping and starting the backend.
- **Screen readers.** Only the basics were checked: labels, roles, focus outlines, reduced
  motion.
