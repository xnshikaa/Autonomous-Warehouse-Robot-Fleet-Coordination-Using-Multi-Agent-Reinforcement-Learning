import * as THREE from 'three';
import gsap from 'gsap';
import type { FleetEvent, FleetLayout, FleetRobot } from '../api/fleetClient';
import { CELL, ROBOT_ACCENTS, cellToWorld, headingOf, worldToCell } from './coords';
import { RobotKit, RobotLight, RobotModel } from './RobotModel';

export const robotName = (id: number) => `R${String(id + 1).padStart(2, '0')}`;

interface Entry {
  model: RobotModel;
  cell: [number, number];
  dir: [number, number] | null;      // direction of the last executed move
  lastMoveT: number;
  move?: gsap.core.Tween;
  turn?: gsap.core.Tween;
  cargoAnim: boolean;               // a real pickup animation is placing the parcel
  carrying: boolean;
}

const HEADINGS: Record<number, [number, number]> = { 0: [0, -1], 1: [0, 1], 2: [-1, 0], 3: [1, 0] };

/**
 * Robots on the floor. Every position comes from a backend frame:
 * - a one-cell move between consecutive steps is interpolated (turn to face travel, ease from rest, linear when continuing);
 * - anything else (missed frames, reconnect, new episode) snaps to the backend cell;
 * - cargo is shown exactly when the backend says the robot is carrying; pickup/delivery animations play only on real events.
 */
export class FleetVisuals {
  readonly group = new THREE.Group();
  readonly effects = new THREE.Group();
  private kit = new RobotKit();
  private robots = new Map<number, Entry>();
  private labels = true;
  private selected: number | null = null;
  private lastEventId = -1;
  private tmp = new THREE.Vector3();
  private fx = new Set<THREE.Object3D>();
  /** every load/unload animation played, with the event that triggered it (checked by the E2E test) */
  readonly played: { type: string; event: number; robot: number; task: number }[] = [];
  conveyorFor: (cell: [number, number]) => { start: THREE.Vector3; end: THREE.Vector3 } | null = () => null;

  constructor(private layout: FleetLayout) {
    this.group.name = 'FleetVisuals';
    this.effects.name = 'EventEffects';
  }

  get size() { return { width: this.layout.width, height: this.layout.height }; }

  /** Apply one backend frame. resync = new session/episode/reconnect: snap everything, replay no events. */
  applyFrame(robots: FleetRobot[], t: number, tickSec: number, resync: boolean) {
    const seen = new Set<number>();
    const cells = new Map<string, number[]>();
    for (const r of robots) {
      seen.add(r.id);
      const k = `${r.x},${r.y}`;
      cells.set(k, [...(cells.get(k) ?? []), r.id]);
      let e = this.robots.get(r.id);
      const target = cellToWorld(r.x, r.y, this.size);
      if (!e) {
        const model = new RobotModel(robotName(r.id), ROBOT_ACCENTS[r.id % ROBOT_ACCENTS.length], this.kit);
        model.root.position.copy(target);
        model.root.rotation.y = Math.PI;                     // parked facing the racks
        model.setLabelVisible(this.labels);
        model.hit.userData = { kind: 'robot', id: r.id };
        this.group.add(model.root);
        e = { model, cell: [r.x, r.y], dir: null, lastMoveT: -10, cargoAnim: false, carrying: r.carrying };
        this.robots.set(r.id, e);
      }
      const dx = r.x - e.cell[0], dy = r.y - e.cell[1];
      if (resync || Math.abs(dx) + Math.abs(dy) > 1) {
        e.move?.kill(); e.turn?.kill();
        e.model.root.position.copy(target);
        const h = r.lastExecuted != null ? HEADINGS[r.lastExecuted] : null;
        if (h) e.model.root.rotation.y = headingOf(h[0], h[1]);
        e.dir = null;
      } else if (dx !== 0 || dy !== 0) {
        e.move?.kill(); e.turn?.kill();
        cellToWorld(e.cell[0], e.cell[1], this.size, 0, e.model.root.position);   // finish any late segment exactly
        const continuing = e.dir && e.dir[0] === dx && e.dir[1] === dy && e.lastMoveT === t - 1;
        const heading = headingOf(dx, dy);
        const delta = Math.atan2(Math.sin(heading - e.model.root.rotation.y), Math.cos(heading - e.model.root.rotation.y));
        const dur = Math.max(0.05, tickSec * 0.94);
        if (Math.abs(delta) > 1e-3) {
          e.turn = gsap.to(e.model.root.rotation, { y: e.model.root.rotation.y + delta, duration: Math.min(0.35, dur * 0.45), ease: 'power2.inOut' });
        }
        e.move = gsap.to(e.model.root.position, { x: target.x, z: target.z, duration: dur, ease: continuing ? 'none' : 'power1.inOut' });
        e.dir = [dx, dy];
        e.lastMoveT = t;
      }
      e.cell = [r.x, r.y];
      e.carrying = r.carrying;
      if (!e.cargoAnim) e.model.setCarrying(r.carrying);
      let light: RobotLight = r.phase === 'to_dock' ? 'carrying' : r.phase === 'to_pickup' ? 'to_pickup' : 'idle';
      if (r.blockedReason) light = 'blocked';
      if (r.stuck) light = 'stuck';
      e.model.setLight(light);
      if (r.blockedReason && !resync) e.model.safetyPulse();
    }
    // two robots in one cell would be a physical collision: make it impossible to miss
    cells.forEach(ids => { if (ids.length > 1) ids.forEach(id => { const e = this.robots.get(id)!; e.model.setLight('blocked'); e.model.safetyPulse(); }); });
    this.robots.forEach((e, id) => {
      if (!seen.has(id)) { e.move?.kill(); e.turn?.kill(); this.group.remove(e.model.root); e.model.dispose(); this.robots.delete(id); }
    });
    this.setSelected(this.selected);
  }

  /** Play load/unload animations for new real events. On resync the log is only skipped forward. */
  applyEvents(events: FleetEvent[], t: number, tickSec: number, resync: boolean, pickupCellOf: (task: number) => [number, number] | null,
    dockCellOf: (task: number) => [number, number] | null) {
    if (resync) { this.lastEventId = events.length ? events[events.length - 1].id : -1; return; }
    if (events.length && events[events.length - 1].id < this.lastEventId) this.lastEventId = -1;   // new log
    for (const ev of events) {
      if (ev.id <= this.lastEventId) continue;
      this.lastEventId = ev.id;
      if (ev.t < t - 2 || ev.robot == null) continue;          // stale burst after a reconnect: no replay
      if (ev.task == null || (ev.type !== 'picked_up' && ev.type !== 'delivered')) continue;
      const ok = ev.type === 'picked_up' ? this.loadEffect(ev.robot, pickupCellOf(ev.task), tickSec)
        : this.unloadEffect(ev.robot, dockCellOf(ev.task), tickSec);
      if (ok) {
        this.played.push({ type: ev.type, event: ev.id, robot: ev.robot, task: ev.task });
        if (this.played.length > 400) this.played.shift();
      }
    }
  }

  private loadEffect(robot: number, pickup: [number, number] | null, tickSec: number) {
    const e = this.robots.get(robot);
    if (!e || !pickup) return false;
    const shelf = this.shelfBeside(pickup);
    const from = cellToWorld(pickup[0], pickup[1], this.size, 1.3);
    if (shelf) from.add(this.tmp.set((shelf[0] - pickup[0]) * CELL * 0.45, 0, (shelf[1] - pickup[1]) * CELL * 0.45));
    const parcel = new THREE.Mesh(e.model.cargo.geometry, e.model.cargo.material);
    parcel.castShadow = true;
    e.model.root.add(parcel);
    e.model.root.updateMatrixWorld();
    parcel.position.copy(e.model.root.worldToLocal(from.clone()));
    parcel.scale.setScalar(0.85);
    e.cargoAnim = true; e.model.setCarrying(false);
    this.fx.add(parcel);
    const done = () => {
      e.model.root.remove(parcel); this.fx.delete(parcel);
      e.cargoAnim = false; e.model.setCarrying(e.carrying);
    };
    const dur = Math.min(0.6, Math.max(0.2, tickSec * 0.8));
    gsap.timeline({ onComplete: done })
      .to(parcel.position, { x: e.model.cargo.position.x, z: e.model.cargo.position.z, duration: dur, ease: 'power2.out' }, 0)
      .to(parcel.position, { y: e.model.cargo.position.y, duration: dur, ease: 'power1.in' }, 0)
      .to(parcel.scale, { x: 1, y: 1, z: 1, duration: dur }, 0);
    return true;
  }

  private unloadEffect(robot: number, dock: [number, number] | null, tickSec: number) {
    const e = this.robots.get(robot);
    const conv = dock ? this.conveyorFor(dock) : null;
    if (!e || !conv) return false;
    e.model.root.updateMatrixWorld();
    const start = e.model.cargo.getWorldPosition(new THREE.Vector3());
    const mat = (e.model.cargo.material as THREE.MeshStandardMaterial).clone();
    mat.transparent = true;
    const parcel = new THREE.Mesh(e.model.cargo.geometry, mat);
    parcel.position.copy(start); parcel.castShadow = true;
    this.effects.add(parcel); this.fx.add(parcel);
    const dur = Math.min(0.6, Math.max(0.2, tickSec * 0.8));
    const top = conv.start.y + 0.25;
    gsap.timeline({ onComplete: () => { this.effects.remove(parcel); mat.dispose(); this.fx.delete(parcel); } })
      .to(parcel.position, { x: conv.start.x, z: conv.start.z, y: top, duration: dur, ease: 'power2.inOut' })
      .to(parcel.position, { z: conv.end.z, duration: 2.2, ease: 'none' })
      .to(mat, { opacity: 0, duration: 0.4 }, '-=0.4');
    return true;
  }

  private shelfBeside(cell: [number, number]): [number, number] | null {
    const shelves = new Set(this.layout.shelves.map(c => `${c[0]},${c[1]}`));
    for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
      if (shelves.has(`${cell[0] + dx},${cell[1] + dy}`)) return [cell[0] + dx, cell[1] + dy];
    }
    return null;
  }

  setSelected(id: number | null) {
    this.selected = id;
    this.robots.forEach((e, rid) => e.model.setSelected(rid === id));
  }

  setLabels(on: boolean) { this.labels = on; this.robots.forEach(e => e.model.setLabelVisible(on)); }

  get hitTargets() { return [...this.robots.values()].map(e => e.model.hit); }

  object(id: number) { return this.robots.get(id)?.model.root ?? null; }

  accent(id: number) { return ROBOT_ACCENTS[id % ROBOT_ACCENTS.length]; }

  update(dt: number, running: boolean) { this.robots.forEach(e => e.model.update(dt, running)); }

  /** For tests: rendered and committed cells, whether the robot has arrived, and what the deck shows. */
  debug() {
    const out: Record<string, { rendered: [number, number]; committed: [number, number]; settled: boolean; cargoVisible: boolean; backendCarrying: boolean; heading: number; world: [number, number] }> = {};
    this.robots.forEach((e, id) => {
      const target = cellToWorld(e.cell[0], e.cell[1], this.size);
      const p = e.model.root.position;
      out[robotName(id)] = {
        rendered: worldToCell(p, this.size), committed: [...e.cell] as [number, number],
        settled: Math.hypot(p.x - target.x, p.z - target.z) < 1e-3,
        cargoVisible: e.model.cargo.visible || e.cargoAnim, backendCarrying: e.carrying, heading: e.model.root.rotation.y,
        world: [p.x, p.z],
      };
    });
    return out;
  }

  /** Number of in-flight effect objects (used by the leak check). */
  get activeEffects() { return this.fx.size; }

  dispose() {
    this.robots.forEach(e => { e.move?.kill(); e.turn?.kill(); e.model.dispose(); });
    this.robots.clear();
    this.fx.forEach(o => gsap.killTweensOf((o as THREE.Mesh).position));
    this.kit.dispose();
  }
}
