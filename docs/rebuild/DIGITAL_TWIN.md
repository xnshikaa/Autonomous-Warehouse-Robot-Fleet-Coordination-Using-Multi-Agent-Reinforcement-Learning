# 3D digital twin (branch `redesign/digital-twin`)

The web app was rebuilt around a 3D warehouse. The backend is still the only source of truth: the 3D view draws
what each backend frame says, and nothing else. Training code, rewards, environment rules and policies are unchanged.
The only backend change is that frames now carry `plannedRoutes`. These are the Rule-Based planner's real routes; learned policies send `null`.

![Overview, 20 robots, QMIX](twin/overview-n20.png)

## Look

The hall uses a cool blue-grey palette: sealed blue-grey concrete, navy surroundings and fog, a cool sky fill, blue high-bay lamps and blue rim light. A neutral-warm key light casts shadows and keeps the cardboard and racking warm and readable. Soft contact shadows sit under racks, benches and robots.

Accents follow one rule:
- **Cyan** means live operations. It covers:
  - glowing rings under working robots;
  - a pulsing cyan ring with a low glow wall for the selected robot, plus its bright cyan trail, route and target;
  - glowing rings at docks expecting an item and at pickups a robot is heading to.
- **Red and orange** mean attention or restriction. They cover:
  - the walkway, which is a red hatched lane robots may not use;
  - orange no-access outlines around racks and benches;
  - an orange ring for an item still waiting for a robot;
  - red rings and pulses for robots held back by the safety layer or stuck.

Pulsing is restrained and only appears on markers that reflect a real state.

## What is in the scene

| Area | What you see | Where it comes from |
|---|---|---|
| Building | concrete floor, walls (single-sided, so the camera sees in from any side), columns, dock doors, wall signs | outside the 20×20 grid only |
| Racks A–D | pallet racking with uprights, beams, decks, pallets and about 350 varied cartons (instanced), with end-cap name plates | only on `layout.shelves` cells |
| Pickup stations P1–P24 | painted pads, a pick light on the rack face, and a floor halo when a task is waiting or a robot is on its way | `layout.pickup_stations` plus task status |
| Docks D1–D7 | painted pads, roller conveyors out to the dock doors, a beacon, and a halo when an item is on its way | `layout.docks` plus task status |
| Packing stations 1–3 | benches, a roller line, screens and cartons | on the `layout.obstacles` blocks only. The simulation does not model packing, and the inspector says so |
| Worker walkway | green lane with zebra crossings exactly at the cells robots may cross | `layout.corridor` |
| Robot homes | dashed slots | `layout.starts` |
| Robots | chassis, wheels, bumpers, front and rear sensor windows, LiDAR on a mast, a status light band, a per-robot accent colour, a name plate, a cargo deck | backend robot state |

An automated layout audit (`footprintAudit`, run in the E2E test) checks about 1,190 solid objects. Each one must stand on a shelf or obstacle cell, or outside the grid, so no extra obstacle sits in a navigable aisle.

## Data fidelity rules (as implemented)

- **Positions:** each robot is drawn at its backend cell. A one-cell move between consecutive steps is interpolated: the robot turns to face its travel direction, eases in from rest, and moves linearly when it keeps going straight. Anything else snaps to the backend cell, with no invented path. That covers missed frames, reconnects, a new episode and a fleet change. Every frame goes straight from the socket to the scene, so React batching cannot skip steps.
- **Cargo:** a parcel is shown on exactly the robots whose backend `carrying` flag is set.
- **Load and unload animations:** these play only for real `picked_up` and `delivered` events. A parcel slides from the rack face onto the deck, or from the deck onto the dock conveyor and out through the door. Old events are not replayed after a reconnect. The E2E test matches every played animation to its event (id, type, robot and task).
- **Routes:** three distinct layers, each switchable (off / selected robot / all robots):
  - the *driven trail* is a solid ribbon over the cells actually occupied in received frames;
  - the *planned route* is dashed chevrons, drawn only when the backend sends it (Rule-Based);
  - the *current target* is a square outline on the robot's target cell.

  QMIX and IQL choose one move per step and have no route, so none is drawn, and the legend says why.
- **Status lights:** amber means going to pickup, teal means carrying, grey-blue means idle, and red means held back by the safety layer this step or stuck. The red ring pulse appears only when the frame reports `blockedReason`. If two robots ever shared a cell (a physical collision), both turn red.
- **Motion when paused:** the LiDAR spins only while the backend status is `running`. Once paused, robots finish their current one-cell move and stop, which the E2E test verifies. Conveyors do not run unless a real parcel is on them.

## Interface

- **Top bar:** fleet size, controller, speed, Start/Pause/Resume, Reset/New episode, episode progress, connection status and a run summary.
- **3D view:**
  - camera presets: Overview, Top-down, Follow, Inspect (close-up) and Reset view;
  - Layers: routes, robot labels, racks, simulation grid, and graphics quality;
  - a collapsible legend; hover tooltips; and clicks on robots, pickups, docks, racks and packing stations;
  - a selection card with Follow and clear.
- **Camera limits:** the camera never goes below the floor, zoom stays between 3 and 95 m, and the orbit centre is clamped inside the building.
- **Right rail:** the controller in plain language, operations and safety KPIs, then tabs.
  - *Tasks:* select a task to light up its pickup, dock and robot.
  - *Events:* the real event timeline.
  - *Inspect:* robot or place details.

  There is no developer panel on the public page (removed at Nimit's request). The E2E test reads the session, checkpoint and event log through read-only `window.__fleetDebug` hooks instead; the checkpoint is also visible in `/api/sessions/{id}`.
- **Graphics:** High has shadows and all cartons. Light has no shadows, 1× pixel ratio and about 55% of the cartons.
  - Light is chosen automatically for software renderers, low-memory devices and small touch screens.
  - It is also chosen after 4 s below about 24 fps; the Layers panel says when that happened.
  - `?quality=high|low` pins the preset.
- **Small screens:** the layout stacks (controls, 3D view, statistics, tabs) with no horizontal scrolling.

## Validation (this branch, local production build, headless Chrome with software WebGL)

- Python: `pytest tests`: **359 passed**. This includes a new server test that Rule-Based frames carry valid routes that start at the robot and move in unit steps, and that QMIX frames carry none.
- Visitor E2E (`tests/e2e/e2e.mjs`): **68/68 checks** (`results/fleet_v2/e2e_twin/`). New checks on top of the earlier ones:
  - layout audit, 0 violations;
  - robots drawn at backend cells after pause, at N=5, 10 and 20, and after smooth motion;
  - robots face their last move;
  - parcels shown exactly on carrying robots;
  - animations played only for real events (9 of 9 in the run, none unmatched);
  - motion interpolated with no teleport: 63 samples at 2 steps/s, largest step between samples 0.6 m against a 2 m cell;
  - rendered robots stay still while paused;
  - clicking a robot in the canvas selects it and the inspector shows its backend cell; hover tooltip;
  - all five camera presets, with the camera above the floor;
  - layer toggles;
  - no GPU resource growth across five fleet switches (geometries 131→131, textures stable, 0 live effects);
  - Rule-Based route marks equal the backend routes (104 = 104);
  - the earlier checks: two independent visitors, mobile layout, refresh, outage, cold start and backend restart.
- Browser console: no unexpected errors.

## Limitations (honest list)

- Performance was measured only with software rendering in a container (about 5–10 fps, which is why the automatic Light preset exists). A typical scene is about 100–170 draw calls and 15–25k triangles. It has **not** been measured on a real GPU, phone or laptop here.
- Robots ease in from rest but do not slow down before a stop that follows a straight run. Doing that would need the next step in advance, so it would lag the backend by one step.
- At N=20 some name plates overlap when robots are adjacent. Labels can be turned off in Layers.
- Touch devices have no hover; tapping selects.
- The JavaScript bundle is about 0.83 MB minified (mostly Three.js), and Vite warns about it.
- Packing stations and conveyors are scenery. The simulation does not model packing, and conveyors only move a parcel after a real delivery event.
