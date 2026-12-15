import * as THREE from 'three';
import type { FleetLayout } from '../api/fleetClient';
import { CELL, cellToWorld, key, rng } from './coords';
import { cardboardTexture, rollerTexture, signTexture } from './textures';
import { ACCENT, GlowKit, disposeMarker, tintMarker } from './glow';

export type PickupState = 'waiting' | 'assigned';
export type DockState = 'assigned' | 'incoming';

interface Indicator { halo: THREE.Group; light: THREE.Mesh; state: string | null; selected: boolean; color: THREE.Color }

const COLORS = {
  // a waiting item is an attention state (orange); anything a robot is already handling is cyan
  pickupWaiting: ACCENT.orange, pickupAssigned: ACCENT.cyan,
  dockIncoming: ACCENT.cyan, dockAssigned: ACCENT.cyanDim,
  off: new THREE.Color('#2a2f36'),
};

/**
 * Pickup stations (pick lights on the rack face + floor halo), delivery docks (conveyor out through the dock door)
 * and the packing stations that stand on the layout's obstacle cells.
 * Indicators light up only for tasks the backend reports; conveyors are static unless a real parcel rides them.
 */
export class StationSystem {
  readonly group = new THREE.Group();
  readonly hitTargets: THREE.Object3D[] = [];
  private pickups = new Map<string, Indicator>();
  private docks = new Map<string, Indicator>();
  private conveyors = new Map<string, { start: THREE.Vector3; end: THREE.Vector3 }>();
  private disposables: { dispose(): void }[] = [];
  private clock = 0;
  readonly packingBlocks: { id: string; cells: [number, number][]; center: THREE.Vector3 }[] = [];

  constructor(private layout: FleetLayout, private glow: GlowKit) {
    this.group.name = 'StationSystem';
    this.buildPickups();
    this.buildDocks();
    this.buildPacking();
  }

  private track<T extends { dispose(): void }>(x: T): T { this.disposables.push(x); return x; }

  private halo(color: THREE.Color) {
    const m = this.glow.marker(color, 2.3, 0.45, 0.9);
    this.disposables.push({ dispose: () => disposeMarker(m) });
    m.visible = false;
    return m;
  }

  private buildPickups() {
    const L = this.layout;
    const shelves = new Set(L.shelves.map(key));
    const lightGeo = this.track(new THREE.BoxGeometry(0.9, 0.14, 0.06));
    L.pickup_stations.forEach(([x, y], i) => {
      const c = cellToWorld(x, y, L);
      const dirs: [number, number][] = [[1, 0], [-1, 0], [0, 1], [0, -1]];
      const d = dirs.find(([dx, dy]) => shelves.has(`${x + dx},${y + dy}`)) ?? [0, -1];
      const light = new THREE.Mesh(lightGeo, this.track(new THREE.MeshStandardMaterial({ color: 0x1a1d22, emissive: COLORS.off, emissiveIntensity: 1 })));
      // on the rack face that borders this pickup cell, at pick height
      light.position.set(c.x + d[0] * (CELL / 2 - 0.02), 1.15, c.z + d[1] * (CELL / 2 - 0.02));
      light.rotation.y = Math.atan2(d[0], d[1]);
      const tag = new THREE.Mesh(this.track(new THREE.PlaneGeometry(0.55, 0.3)),
        this.track(new THREE.MeshBasicMaterial({ map: this.track(signTexture(`P${i + 1}`, { bg: '#f0a020', fg: '#1b1f24', w: 192, h: 104, font: 72 })), toneMapped: false })));
      tag.position.set(0, 0.28, -0.04); tag.rotation.y = Math.PI; light.add(tag);
      const halo = this.halo(COLORS.pickupWaiting);
      halo.position.x = c.x; halo.position.z = c.z;
      this.group.add(light, halo);
      this.pickups.set(key([x, y]), { halo, light, state: null, selected: false, color: COLORS.pickupWaiting });
      const hit = new THREE.Mesh(this.track(new THREE.BoxGeometry(CELL * 0.95, 0.25, CELL * 0.95)), this.invisible);
      hit.position.set(c.x, 0.12, c.z); hit.userData = { kind: 'pickup', id: i, cell: [x, y] };
      this.hitTargets.push(hit); this.group.add(hit);
    });
  }
  private invisible = this.track(new THREE.MeshBasicMaterial({ visible: false }));

  private buildDocks() {
    const L = this.layout, halfH = (L.height * CELL) / 2, wallZ = halfH + 5.5;
    const len = wallZ - halfH - 0.35;
    const frameMat = this.track(new THREE.MeshStandardMaterial({ color: 0x59636e, roughness: 0.5, metalness: 0.6 }));
    const rollers = this.track(rollerTexture());
    rollers.repeat.set(1, len * 2);
    const bedMat = this.track(new THREE.MeshStandardMaterial({ map: rollers, roughness: 0.4, metalness: 0.6 }));
    const bedGeo = this.track(new THREE.BoxGeometry(1.3, 0.08, len));
    const railGeo = this.track(new THREE.BoxGeometry(0.08, 0.16, len));
    const legGeo = this.track(new THREE.BoxGeometry(0.08, 0.72, 0.08));
    const postGeo = this.track(new THREE.CylinderGeometry(0.05, 0.05, 2.2, 10));
    const beaconGeo = this.track(new THREE.CylinderGeometry(0.16, 0.16, 0.26, 16));
    L.docks.forEach(([x, y], i) => {
      const c = cellToWorld(x, y, L);
      const g = new THREE.Group();
      g.position.set(c.x, 0, halfH + 0.2 + len / 2);
      const bed = new THREE.Mesh(bedGeo, bedMat); bed.position.y = 0.76; bed.receiveShadow = true;
      g.add(bed);
      for (const sx of [-0.69, 0.69]) {
        const rail = new THREE.Mesh(railGeo, frameMat); rail.position.set(sx, 0.82, 0); g.add(rail);
        for (const z of [-len / 2 + 0.3, 0, len / 2 - 0.3]) {
          const leg = new THREE.Mesh(legGeo, frameMat); leg.position.set(sx, 0.36, z); g.add(leg);
        }
      }
      const post = new THREE.Mesh(postGeo, frameMat); post.position.set(1.0, 1.1, -len / 2 + 0.2); g.add(post);
      const light = new THREE.Mesh(beaconGeo, this.track(new THREE.MeshStandardMaterial({ color: 0x1a1d22, emissive: COLORS.off, emissiveIntensity: 1.2 })));
      light.position.set(1.0, 2.3, -len / 2 + 0.2); g.add(light);
      this.group.add(g);
      const halo = this.halo(COLORS.dockIncoming);
      halo.position.x = c.x; halo.position.z = c.z;
      this.group.add(halo);
      this.docks.set(key([x, y]), { halo, light, state: null, selected: false, color: COLORS.dockIncoming });
      this.conveyors.set(key([x, y]), {
        start: new THREE.Vector3(c.x, 0.84, halfH + 0.5), end: new THREE.Vector3(c.x, 0.84, wallZ - 0.4),
      });
      const hit = new THREE.Mesh(this.track(new THREE.BoxGeometry(CELL * 0.95, 0.25, CELL * 0.95)), this.invisible);
      hit.position.set(c.x, 0.12, c.z); hit.userData = { kind: 'dock', id: i, cell: [x, y] };
      const hit2 = new THREE.Mesh(this.track(new THREE.BoxGeometry(1.5, 1, len)), this.invisible);
      hit2.position.set(c.x, 0.5, halfH + 0.2 + len / 2); hit2.userData = hit.userData;
      this.hitTargets.push(hit, hit2); this.group.add(hit, hit2);
    });
  }

  /** Packing stations on the obstacle blocks: benches either side of a roller line, screens, cartons. */
  private buildPacking() {
    const L = this.layout, obstacles = new Set(L.obstacles.map(key)), seen = new Set<string>();
    const comps: [number, number][][] = [];
    for (const c of L.obstacles) {
      if (seen.has(key(c))) continue;
      const comp: [number, number][] = [], st = [c]; seen.add(key(c));
      while (st.length) {
        const [x, y] = st.pop()!; comp.push([x, y]);
        for (const n of [[x + 1, y], [x - 1, y], [x, y + 1], [x, y - 1]] as [number, number][]) {
          if (obstacles.has(key(n)) && !seen.has(key(n))) { seen.add(key(n)); st.push(n); }
        }
      }
      comps.push(comp);
    }
    comps.sort((a, b) => Math.min(...a.map(c => c[0])) - Math.min(...b.map(c => c[0])));
    const steel = this.track(new THREE.MeshStandardMaterial({ color: 0x7b8794, roughness: 0.45, metalness: 0.6 }));
    const top = this.track(new THREE.MeshStandardMaterial({ color: 0xd8c7a6, roughness: 0.7 }));
    const mat = this.track(new THREE.MeshStandardMaterial({ color: 0x2b2f35, roughness: 0.95 }));
    const screen = this.track(new THREE.MeshStandardMaterial({ color: 0x0e1116, emissive: 0x1d3a5c, emissiveIntensity: 0.6, roughness: 0.3 }));
    const carton = this.track(new THREE.MeshStandardMaterial({ map: this.track(cardboardTexture()), roughness: 0.9 }));
    const rollers = this.track(rollerTexture());
    rollers.repeat.set(1, 6);
    const rollerMat = this.track(new THREE.MeshStandardMaterial({ map: rollers, roughness: 0.4, metalness: 0.6 }));
    const box = this.track(new THREE.BoxGeometry(1, 1, 1));
    const r = rng(5);
    const put = (g: THREE.Group, m: THREE.Material, x: number, y: number, z: number, sx: number, sy: number, sz: number, shadow = true) => {
      const mesh = new THREE.Mesh(box, m); mesh.position.set(x, y, z); mesh.scale.set(sx, sy, sz);
      mesh.castShadow = shadow; mesh.receiveShadow = true; g.add(mesh); return mesh;
    };
    comps.forEach((cells, i) => {
      const xs = cells.map(c => c[0]), ys = cells.map(c => c[1]);
      const a = cellToWorld(Math.min(...xs), Math.min(...ys), L), b = cellToWorld(Math.max(...xs), Math.max(...ys), L);
      const w = b.x - a.x + CELL - 0.3, d = b.z - a.z + CELL - 0.3;
      const center = new THREE.Vector3((a.x + b.x) / 2, 0, (a.z + b.z) / 2);
      const g = new THREE.Group(); g.position.copy(center);
      g.add(this.glow.blob(w + 1.0, d + 1.0));                 // contact shadow
      put(g, mat, 0, 0.015, 0, w, 0.03, d, false);
      // roller line through the middle (along X)
      const line = put(g, rollerMat, 0, 0.82, 0, w - 0.1, 0.06, 0.8);
      line.material = rollerMat;
      for (const sx of [-w / 2 + 0.25, w / 2 - 0.25]) for (const sz of [-0.36, 0.36]) put(g, steel, sx, 0.4, sz, 0.07, 0.8, 0.07);
      // benches on both long sides with a screen, cartons and a tape stand
      for (const side of [-1, 1]) {
        const bz = side * (d / 2 - 0.55);
        put(g, top, 0, 0.9, bz, w - 0.6, 0.06, 0.8);
        for (const sx of [-(w - 0.8) / 2, (w - 0.8) / 2]) put(g, steel, sx, 0.44, bz, 0.07, 0.88, 0.7);
        put(g, steel, -w / 4, 1.12, bz + side * 0.25, 0.05, 0.4, 0.05);
        const scr = put(g, screen, -w / 4, 1.42, bz + side * 0.25, 0.62, 0.38, 0.04);
        scr.rotation.x = side * -0.15;
        for (let k = 0; k < 3; k++) {
          const h = 0.2 + r() * 0.25;
          put(g, carton, w / 6 + k * 0.42, 0.93 + h / 2, bz - side * 0.05, 0.36, h, 0.34 + r() * 0.12);
        }
        put(g, carton, w / 2 - 0.45, 0.25, bz + side * 0.55, 0.6, 0.5, 0.45);           // flat-pack stock
      }
      const signTex = this.track(signTexture(`PACK ${i + 1}`, { bg: '#2f5d8a', fg: '#ffffff', w: 384, h: 128, font: 70 }));
      const sign = new THREE.Mesh(this.track(new THREE.PlaneGeometry(1.5, 0.5)), this.track(new THREE.MeshBasicMaterial({ map: signTex, toneMapped: false, side: THREE.DoubleSide })));
      sign.position.set(0, 2.6, 0); g.add(sign);
      put(g, steel, 0, 1.75, 0, 0.06, 1.7, 0.06);
      this.group.add(g);
      const hit = new THREE.Mesh(this.track(new THREE.BoxGeometry(w, 2.8, d)), this.invisible);
      hit.position.set(center.x, 1.4, center.z); hit.userData = { kind: 'packing', id: i };
      this.hitTargets.push(hit); this.group.add(hit);
      this.packingBlocks.push({ id: `PACK ${i + 1}`, cells, center });
    });
  }

  conveyorFor(cell: [number, number]) { return this.conveyors.get(key(cell)) ?? null; }

  /** Light pickup stations and docks that have open tasks; everything else goes dark. */
  setActivity(pickups: Map<string, PickupState>, docks: Map<string, DockState>, selected: { pickup?: string; dock?: string }) {
    this.pickups.forEach((ind, k) => this.apply(ind, pickups.get(k) ?? null, selected.pickup === k,
      pickups.get(k) === 'waiting' ? COLORS.pickupWaiting : COLORS.pickupAssigned));
    this.docks.forEach((ind, k) => this.apply(ind, docks.get(k) ?? null, selected.dock === k,
      docks.get(k) === 'incoming' ? COLORS.dockIncoming : COLORS.dockAssigned));
  }

  private apply(ind: Indicator, state: string | null, selected: boolean, color: THREE.Color) {
    ind.state = state; ind.selected = selected;
    const lm = ind.light.material as THREE.MeshStandardMaterial;
    lm.emissive.copy(state ? color : COLORS.off);
    ind.color = selected && !state ? ACCENT.cyan : color;
    ind.halo.visible = Boolean(state) || selected;
  }

  update(dt: number) {
    this.clock += dt;
    const pulse = 0.55 + 0.35 * Math.sin(this.clock * 4);
    const set = (ind: Indicator) => {
      if (!ind.halo.visible) return;
      const o = ind.selected ? 1 : ind.state === 'waiting' || ind.state === 'incoming' ? pulse : 0.5;
      tintMarker(ind.halo, ind.color, o, o * 0.35);
      ind.halo.scale.setScalar(ind.selected ? 1.12 : 1);
    };
    this.pickups.forEach(set); this.docks.forEach(set);
  }

  dispose() { this.disposables.forEach(d => d.dispose()); }
}
