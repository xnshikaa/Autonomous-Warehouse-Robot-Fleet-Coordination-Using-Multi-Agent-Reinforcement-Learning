import * as THREE from 'three';
import type { FleetLayout, FleetRobot } from '../api/fleetClient';
import { CELL, cellToWorld } from './coords';
import { ACCENT, GlowKit } from './glow';

export type RouteMode = 'off' | 'selected' | 'all';

const TRAIL_LEN = 30;
const MAX_ROBOTS = 24;

/**
 * Route layers, each drawn only from backend data and visually distinct:
 * - driven trail: solid ribbon over the cells the robot actually occupied (from received frames);
 * - planned route: dashed chevrons, only when the backend sends one (Rule-Based planner);
 * - current target: glowing cyan ring on the robot's target cell (pickup or dock) from the frame.
 * The selected robot's trail, route and target are drawn in bright cyan.
 * Learned policies (QMIX, IQL) choose one move per step and have no route, so none is drawn for them.
 */
export class RouteSystem {
  readonly group = new THREE.Group();
  private trails = new Map<number, [number, number][]>();
  private trailMesh: THREE.InstancedMesh;
  private planMesh: THREE.InstancedMesh;
  private targetMesh: THREE.InstancedMesh;
  private mode: RouteMode = 'selected';
  private selected: number | null = null;
  private last: { robots: FleetRobot[]; routes: Record<string, [number, number][]> | null; accent: (id: number) => string } | null = null;
  private disposables: { dispose(): void }[] = [];

  constructor(private layout: FleetLayout, glow: GlowKit) {
    this.group.name = 'RouteSystem';
    const plane = this.track(new THREE.PlaneGeometry(1, 1)); plane.rotateX(-Math.PI / 2);
    const chevron = this.track(new THREE.ShapeGeometry(new THREE.Shape([
      new THREE.Vector2(-0.22, -0.16), new THREE.Vector2(0, 0.1), new THREE.Vector2(0.22, -0.16),
      new THREE.Vector2(0.22, -0.02), new THREE.Vector2(0, 0.24), new THREE.Vector2(-0.22, -0.02),
    ])));
    chevron.rotateZ(Math.PI); chevron.rotateX(-Math.PI / 2);   // tip along +Z, facing up
    const mk = (geo: THREE.BufferGeometry, n: number, opacity: number, y: number, name: string) => {
      const m = new THREE.InstancedMesh(geo, this.track(new THREE.MeshBasicMaterial({ transparent: true, opacity, depthWrite: false })), n);
      m.count = 0; m.position.y = y; m.name = name; m.frustumCulled = false; m.renderOrder = 2;
      m.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(n * 3), 3);
      this.group.add(m); return m;
    };
    this.trailMesh = mk(plane, MAX_ROBOTS * TRAIL_LEN, 0.7, 0.045, 'driven-trails');
    this.planMesh = mk(chevron, MAX_ROBOTS * 160, 0.95, 0.055, 'planned-routes');
    this.targetMesh = mk(glow.ringGeo, MAX_ROBOTS, 1, 0.05, 'targets');
    const tm = this.targetMesh.material as THREE.MeshBasicMaterial;
    tm.map = glow.ringTex; tm.blending = THREE.AdditiveBlending; tm.toneMapped = false;
  }

  private track<T extends { dispose(): void }>(x: T): T { this.disposables.push(x); return x; }

  reset() { this.trails.clear(); }

  /** Record the cells robots occupy in each received frame. */
  record(robots: FleetRobot[]) {
    for (const r of robots) {
      const tr = this.trails.get(r.id) ?? [];
      const last = tr[tr.length - 1];
      if (!last || last[0] !== r.x || last[1] !== r.y) {
        // a jump (missed frames) breaks the ribbon instead of drawing a shortcut
        if (last && Math.abs(last[0] - r.x) + Math.abs(last[1] - r.y) > 1) tr.length = 0;
        tr.push([r.x, r.y]);
        if (tr.length > TRAIL_LEN) tr.shift();
      }
      this.trails.set(r.id, tr);
    }
  }

  setMode(mode: RouteMode) { this.mode = mode; this.redraw(); }
  setSelected(id: number | null) { this.selected = id; this.redraw(); }

  update(robots: FleetRobot[], routes: Record<string, [number, number][]> | null | undefined, accent: (id: number) => string) {
    this.last = { robots, routes: routes ?? null, accent };
    this.redraw();
  }

  /** What is drawn now (for tests and the legend). */
  stats() { return { mode: this.mode, trailSegments: this.trailMesh.count, plannedMarks: this.planMesh.count, targets: this.targetMesh.count }; }

  private redraw() {
    this.trailMesh.count = this.planMesh.count = this.targetMesh.count = 0;
    if (!this.last || this.mode === 'off') return this.flush();
    const show = (id: number) => this.mode === 'all' || id === this.selected;
    const m = new THREE.Matrix4(), q = new THREE.Quaternion(), s = new THREE.Vector3(), p = new THREE.Vector3();
    const up = new THREE.Vector3(0, 1, 0), col = new THREE.Color(), floor = new THREE.Color('#3e4a5c');
    for (const r of this.last.robots) {
      if (!show(r.id)) continue;
      const sel = r.id === this.selected;
      const accent = sel ? '#22e6f2' : this.last.accent(r.id);
      // driven trail: ribbon segments between consecutive cells, fading with age
      const tr = this.trails.get(r.id) ?? [];
      for (let i = 1; i < tr.length && this.trailMesh.count < this.trailMesh.instanceMatrix.count; i++) {
        const a = cellToWorld(tr[i - 1][0], tr[i - 1][1], this.layout), b = cellToWorld(tr[i][0], tr[i][1], this.layout);
        p.addVectors(a, b).multiplyScalar(0.5);
        q.setFromAxisAngle(up, Math.atan2(b.x - a.x, b.z - a.z));
        m.compose(p, q, s.set(0.16, 1, CELL + 0.16));
        const k = this.trailMesh.count++;
        this.trailMesh.setMatrixAt(k, m);
        this.trailMesh.setColorAt(k, col.set(accent).lerp(floor, (sel ? 0.5 : 0.75) * (1 - i / tr.length)));
      }
      // planned route from the backend, if any
      const plan = this.last.routes?.[String(r.id)] ?? [];
      for (let i = 1; i < plan.length && this.planMesh.count < this.planMesh.instanceMatrix.count - 2; i++) {
        const a = cellToWorld(plan[i - 1][0], plan[i - 1][1], this.layout), b = cellToWorld(plan[i][0], plan[i][1], this.layout);
        q.setFromAxisAngle(up, Math.atan2(b.x - a.x, b.z - a.z));
        for (const f of [0.3, 0.7]) {
          p.lerpVectors(a, b, f);
          m.compose(p, q, s.set(1.1, 1, 1.1));
          const k = this.planMesh.count++;
          this.planMesh.setMatrixAt(k, m); this.planMesh.setColorAt(k, col.set(accent));
        }
      }
      // current target cell (pickup or dock) for robots with a task
      if (r.task != null) {
        const t = cellToWorld(r.target[0], r.target[1], this.layout);
        m.compose(t, new THREE.Quaternion(), s.setScalar(sel ? 2.2 : 1.8));
        const k = this.targetMesh.count++;
        this.targetMesh.setMatrixAt(k, m); this.targetMesh.setColorAt(k, col.copy(ACCENT.cyan).multiplyScalar(sel ? 1 : 0.6));
      }
    }
    this.flush();
  }

  private flush() {
    for (const im of [this.trailMesh, this.planMesh, this.targetMesh]) {
      im.instanceMatrix.needsUpdate = true;
      if (im.instanceColor) im.instanceColor.needsUpdate = true;
    }
  }

  dispose() { this.disposables.forEach(d => d.dispose()); }
}
