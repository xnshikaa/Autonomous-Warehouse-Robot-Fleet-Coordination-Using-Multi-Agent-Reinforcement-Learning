import * as THREE from 'three';
import type { FleetLayout } from '../api/fleetClient';
import { CELL, cellToWorld, key } from './coords';
import { concreteTexture, signTexture } from './textures';

/**
 * Building shell and floor markings, drawn from the backend layout:
 * - one floor-marking texture painted cell by cell (aisles, walkway, crossings, pickup and dock pads, robot homes);
 * - walls are single-sided planes facing inwards, so the camera always sees into the hall from outside;
 * - columns, doors and signs stand outside the navigable grid and never occupy a cell.
 */
export class WarehouseBuilding {
  readonly group = new THREE.Group();
  readonly grid: THREE.LineSegments;
  readonly bounds: { minX: number; maxX: number; minZ: number; maxZ: number };
  private disposables: { dispose(): void }[] = [];

  constructor(private layout: FleetLayout) {
    this.group.name = 'WarehouseBuilding';
    const halfW = (layout.width * CELL) / 2, halfH = (layout.height * CELL) / 2;
    this.bounds = { minX: -halfW - 1.5, maxX: halfW + 1.5, minZ: -halfH - 1.5, maxZ: halfH + 5.5 };
    this.buildFloor();
    this.grid = this.buildGrid(halfW, halfH);
    this.group.add(this.grid);
    this.buildWalls();
  }

  private track<T extends { dispose(): void }>(x: T): T { this.disposables.push(x); return x; }

  private buildFloor() {
    const b = this.bounds;
    const w = b.maxX - b.minX, d = b.maxZ - b.minZ;
    const concrete = this.track(concreteTexture([w / 8, d / 8]));
    const slab = new THREE.Mesh(this.track(new THREE.PlaneGeometry(w, d)),
      this.track(new THREE.MeshStandardMaterial({ map: concrete, roughness: 0.55, metalness: 0.12 })));
    slab.rotation.x = -Math.PI / 2;
    slab.position.set((b.minX + b.maxX) / 2, 0, (b.minZ + b.maxZ) / 2);
    slab.receiveShadow = true;
    slab.name = 'floor';
    this.group.add(slab);

    // painted markings for the navigable grid
    const L = this.layout, px = 96;                              // pixels per cell
    const c = document.createElement('canvas');
    c.width = L.width * px; c.height = L.height * px;
    const g = c.getContext('2d')!;
    const cellRect = (x: number, y: number) => [x * px, y * px, px, px] as const;
    const has = (list: [number, number][]) => { const s = new Set(list.map(key)); return (x: number, y: number) => s.has(`${x},${y}`); };
    const isShelf = has(L.shelves), isObstacle = has(L.obstacles), isCorridor = has(L.corridor);

    // rack and bench footprints: darker concrete with a yellow safety outline around each block
    g.fillStyle = 'rgba(40,44,50,0.35)';
    [...L.shelves, ...L.obstacles].forEach(([x, y]) => g.fillRect(...cellRect(x, y)));
    g.strokeStyle = 'rgba(255,138,61,0.85)'; g.lineWidth = 5;      // orange safety outline: no robot access
    [...L.shelves, ...L.obstacles].forEach(([x, y]) => {
      const blocked = (xx: number, yy: number) => isShelf(xx, yy) || isObstacle(xx, yy);
      const x0 = x * px, y0 = y * px, o = 4;
      g.beginPath();
      if (!blocked(x, y - 1)) { g.moveTo(x0 - o, y0 - o); g.lineTo(x0 + px + o, y0 - o); }
      if (!blocked(x, y + 1)) { g.moveTo(x0 - o, y0 + px + o); g.lineTo(x0 + px + o, y0 + px + o); }
      if (!blocked(x - 1, y)) { g.moveTo(x0 - o, y0 - o); g.lineTo(x0 - o, y0 + px + o); }
      if (!blocked(x + 1, y)) { g.moveTo(x0 + px + o, y0 - o); g.lineTo(x0 + px + o, y0 + px + o); }
      g.stroke();
    });

    // worker walkway: green lane; crossings are zebra stripes (robots may cross only there)
    const crossings = new Set<string>();
    for (let x = 0; x < L.width; x++) {
      const yRow = L.corridor[0]?.[1];
      if (yRow != null && !isCorridor(x, yRow)) crossings.add(`${x},${yRow}`);
    }
    L.corridor.forEach(([x, y]) => {
      // restricted for robots: deep red lane, diagonal hatching, orange edge lines
      g.fillStyle = 'rgba(120,28,36,0.55)'; g.fillRect(...cellRect(x, y));
      g.save(); g.beginPath(); g.rect(...cellRect(x, y)); g.clip();
      g.strokeStyle = 'rgba(255,77,94,0.22)'; g.lineWidth = 8;
      for (let k = -px; k < px * 2; k += 24) { g.beginPath(); g.moveTo(x * px + k, y * px); g.lineTo(x * px + k + px, y * px + px); g.stroke(); }
      g.restore();
      g.fillStyle = 'rgba(255,138,61,0.9)';
      g.fillRect(x * px, y * px + 3, px, 5); g.fillRect(x * px, y * px + px - 8, px, 5);
    });
    crossings.forEach(k => {
      const [x, y] = k.split(',').map(Number);
      g.fillStyle = 'rgba(225,232,240,0.8)';
      for (let i = 0; i < 6; i++) g.fillRect(x * px + 6 + i * 15, y * px + 8, 8, px - 16);
    });
    if (L.corridor.length) {
      const yRow = L.corridor[0][1];
      g.save(); g.fillStyle = 'rgba(255,200,190,0.85)'; g.font = `700 ${px * 0.32}px Inter, Arial, sans-serif`;
      g.textBaseline = 'middle';
      const runs: number[][] = [];
      L.corridor.map(c => c[0]).sort((a, b) => a - b).forEach(x => {
        const last = runs[runs.length - 1];
        if (last && last[last.length - 1] === x - 1) last.push(x); else runs.push([x]);
      });
      runs.filter(r => r.length >= 3).forEach(r => {
        g.textAlign = 'center';
        g.fillText('WALKWAY', ((r[0] + r[r.length - 1] + 1) / 2) * px, (yRow + 0.53) * px);
      });
      g.restore();
    }

    // pickup pads (amber) and delivery docks (teal) with their names
    const pad = (x: number, y: number, color: string, fill: string, label: string) => {
      g.fillStyle = fill; g.fillRect(x * px + 8, y * px + 8, px - 16, px - 16);
      g.strokeStyle = color; g.lineWidth = 6; g.strokeRect(x * px + 8, y * px + 8, px - 16, px - 16);
      g.fillStyle = color; g.font = `800 ${px * 0.3}px Inter, Arial, sans-serif`;
      g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(label, (x + 0.5) * px, (y + 0.52) * px);
    };
    L.pickup_stations.forEach(([x, y], i) => pad(x, y, 'rgba(150,200,235,0.85)', 'rgba(120,170,220,0.10)', `P${i + 1}`));
    L.docks.forEach(([x, y], i) => {
      pad(x, y, '#22d3ee', 'rgba(34,211,238,0.12)', `D${i + 1}`);
      g.fillStyle = '#22d3ee';                                  // arrow out through the dock door
      g.beginPath(); g.moveTo((x + 0.5) * px - 12, (y + 1) * px - 14); g.lineTo((x + 0.5) * px + 12, (y + 1) * px - 14);
      g.lineTo((x + 0.5) * px, (y + 1) * px - 2); g.fill();
    });
    // robot home slots
    g.setLineDash([10, 8]); g.strokeStyle = 'rgba(34,211,238,0.4)'; g.lineWidth = 3;
    L.starts.forEach(([x, y]) => { g.beginPath(); g.arc((x + 0.5) * px, (y + 0.5) * px, px * 0.36, 0, Math.PI * 2); g.stroke(); });
    g.setLineDash([]);

    const tex = this.track(new THREE.CanvasTexture(c));
    tex.colorSpace = THREE.SRGBColorSpace; tex.anisotropy = 8;
    const marks = new THREE.Mesh(this.track(new THREE.PlaneGeometry(L.width * CELL, L.height * CELL)),
      this.track(new THREE.MeshStandardMaterial({ map: tex, transparent: true, roughness: 0.7, depthWrite: false })));
    marks.rotation.x = -Math.PI / 2; marks.position.y = 0.012; marks.receiveShadow = true;
    marks.name = 'floor-markings';
    this.group.add(marks);
  }

  private buildGrid(halfW: number, halfH: number) {
    const pts: number[] = [];
    for (let i = 0; i <= this.layout.width; i++) pts.push(-halfW + i * CELL, 0.02, -halfH, -halfW + i * CELL, 0.02, halfH);
    for (let j = 0; j <= this.layout.height; j++) pts.push(-halfW, 0.02, -halfH + j * CELL, halfW, 0.02, -halfH + j * CELL);
    const geo = this.track(new THREE.BufferGeometry());
    geo.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
    const lines = new THREE.LineSegments(geo, this.track(new THREE.LineBasicMaterial({ color: 0x8fc8ff, transparent: true, opacity: 0.14 })));
    lines.name = 'cell-grid';
    return lines;
  }

  private buildWalls() {
    const b = this.bounds, H = 8.5, L = this.layout;
    const wallMat = this.track(new THREE.MeshStandardMaterial({ color: 0x3a4759, roughness: 0.88, side: THREE.FrontSide }));
    const bandMat = this.track(new THREE.MeshStandardMaterial({ color: 0x1d4068, roughness: 0.75 }));
    const wall = (w: number, cx: number, cz: number, rotY: number) => {
      const m = new THREE.Mesh(this.track(new THREE.PlaneGeometry(w, H)), wallMat);
      m.position.set(cx, H / 2, cz); m.rotation.y = rotY; m.receiveShadow = true;
      const band = new THREE.Mesh(this.track(new THREE.PlaneGeometry(w, 1.1)), bandMat);
      band.position.set(0, -H / 2 + 0.55, 0.01); m.add(band);
      this.group.add(m);
      return m;
    };
    const w = b.maxX - b.minX, d = b.maxZ - b.minZ;
    wall(w, (b.minX + b.maxX) / 2, b.minZ, 0);                  // back, faces +Z
    wall(w, (b.minX + b.maxX) / 2, b.maxZ, Math.PI);            // dock wall, faces -Z
    wall(d, b.minX, (b.minZ + b.maxZ) / 2, Math.PI / 2);        // left, faces +X
    wall(d, b.maxX, (b.minZ + b.maxZ) / 2, -Math.PI / 2);       // right, faces -X

    // steel columns along the walls (instanced), with yellow guards at the base
    const spots: [number, number][] = [];
    for (let x = b.minX; x <= b.maxX + 0.01; x += w / 6) spots.push([x, b.minZ + 0.3], [x, b.maxZ - 0.3]);
    for (let z = b.minZ + d / 6; z < b.maxZ - 0.5; z += d / 6) spots.push([b.minX + 0.3, z], [b.maxX - 0.3, z]);
    const col = new THREE.InstancedMesh(this.track(new THREE.BoxGeometry(0.45, H, 0.45)),
      this.track(new THREE.MeshStandardMaterial({ color: 0x3a4658, roughness: 0.55, metalness: 0.45 })), spots.length);
    const guard = new THREE.InstancedMesh(this.track(new THREE.BoxGeometry(0.6, 1.1, 0.6)),
      this.track(new THREE.MeshStandardMaterial({ color: 0xe2b521, roughness: 0.6 })), spots.length);
    const m4 = new THREE.Matrix4();
    spots.forEach(([x, z], i) => {
      col.setMatrixAt(i, m4.makeTranslation(x, H / 2, z));
      guard.setMatrixAt(i, m4.makeTranslation(x, 0.55, z));
    });
    col.name = 'columns'; guard.name = 'column-guards';
    this.group.add(col, guard);

    // dock doors and signs on the dock wall, one per dock
    const doorMat = this.track(new THREE.MeshStandardMaterial({ color: 0x7f8a96, roughness: 0.55, metalness: 0.5 }));
    const frameMat = this.track(new THREE.MeshStandardMaterial({ color: 0x1b1f24, roughness: 0.7 }));
    const doorGeo = this.track(new THREE.PlaneGeometry(2.6, 3.2));
    const frameGeo = this.track(new THREE.PlaneGeometry(3.0, 3.5));
    L.docks.forEach(([x, y], i) => {
      const p = cellToWorld(x, y, L);
      const frame = new THREE.Mesh(frameGeo, frameMat);
      frame.position.set(p.x, 1.75, b.maxZ - 0.02); frame.rotation.y = Math.PI;
      const door = new THREE.Mesh(doorGeo, doorMat);
      door.position.set(0, -0.15, 0.01); frame.add(door);
      const sign = this.sign(`D${i + 1}`, 1.1, 0.5, '#19a7a0', '#ffffff');
      sign.position.set(0, 2.15, 0.02); frame.add(sign);
      this.group.add(frame);
    });

    // wall signage (plain words for what each area is)
    const shelfZ = avg(L.shelves.map(c => cellToWorld(c[0], c[1], L).z));
    const benchZ = avg(L.obstacles.map(c => cellToWorld(c[0], c[1], L).z));
    const homeZ = avg(L.starts.map(c => cellToWorld(c[0], c[1], L).z));
    // signs sit between wall columns (columns every w/6 along X, d/6 along Z)
    const between = (v: number, min: number, step: number) => min + (Math.floor((v - min) / step) + 0.5) * step;
    const sx = between(0, b.minX, w / 6), sz = (z: number) => between(z, b.minZ, d / 6);
    const s1 = this.sign('STORAGE RACKS', 5.2, 1.0); s1.position.set(sx, 6.6, b.minZ + 0.03);
    const s2 = this.sign('SHIPPING DOCKS', 5.2, 1.0); s2.position.set(sx, 6.6, b.maxZ - 0.03); s2.rotation.y = Math.PI;
    const s3 = this.sign('PACKING', 4.2, 1.0); s3.position.set(b.minX + 0.03, 5.6, sz(benchZ)); s3.rotation.y = Math.PI / 2;
    const s4 = this.sign('ROBOT HOME', 4.6, 1.0); s4.position.set(b.maxX - 0.03, 5.6, sz(homeZ)); s4.rotation.y = -Math.PI / 2;
    const s5 = this.sign('PICK AISLES', 4.6, 1.0); s5.position.set(b.maxX - 0.03, 5.6, sz(shelfZ)); s5.rotation.y = -Math.PI / 2;
    this.group.add(s1, s2, s3, s4, s5);
  }

  sign(text: string, w: number, h: number, bg = '#1d2530', fg = '#f3f5f7') {
    const tex = this.track(signTexture(text, { bg, fg, w: Math.round(128 * w), h: Math.round(128 * h), font: Math.round(128 * h * 0.55) }));
    const m = new THREE.Mesh(this.track(new THREE.PlaneGeometry(w, h)), this.track(new THREE.MeshBasicMaterial({ map: tex, toneMapped: false })));
    return m;
  }

  dispose() { this.disposables.forEach(d => d.dispose()); }
}

const avg = (xs: number[]) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0);
