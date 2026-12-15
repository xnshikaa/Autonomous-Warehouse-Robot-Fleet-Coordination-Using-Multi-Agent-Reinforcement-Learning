import * as THREE from 'three';
import type { FleetLayout } from '../api/fleetClient';
import { CELL, cellToWorld, key, rng } from './coords';
import { cardboardTexture, signTexture } from './textures';
import type { GlowKit } from './glow';

export interface RackBlock { id: string; cells: [number, number][]; alongZ: boolean; center: THREE.Vector3 }

const LEVELS = [0.12, 1.3, 2.5, 3.7];
const TOP = 4.9;
const INSET = 0.07;

/** Connected groups of shelf cells (4-neighbour), named A, B, C… from left to right. */
export function rackBlocks(layout: FleetLayout): RackBlock[] {
  const cells = new Set(layout.shelves.map(key));
  const seen = new Set<string>();
  const blocks: [number, number][][] = [];
  for (const c of layout.shelves) {
    if (seen.has(key(c))) continue;
    const comp: [number, number][] = [];
    const stack = [c];
    seen.add(key(c));
    while (stack.length) {
      const [x, y] = stack.pop()!;
      comp.push([x, y]);
      for (const n of [[x + 1, y], [x - 1, y], [x, y + 1], [x, y - 1]] as [number, number][]) {
        if (cells.has(key(n)) && !seen.has(key(n))) { seen.add(key(n)); stack.push(n); }
      }
    }
    blocks.push(comp);
  }
  blocks.sort((a, b) => Math.min(...a.map(c => c[0])) - Math.min(...b.map(c => c[0])) || Math.min(...a.map(c => c[1])) - Math.min(...b.map(c => c[1])));
  return blocks.map((cells, i) => {
    const xs = cells.map(c => c[0]), ys = cells.map(c => c[1]);
    const alongZ = Math.max(...ys) - Math.min(...ys) >= Math.max(...xs) - Math.min(...xs);
    const center = cellToWorld((Math.min(...xs) + Math.max(...xs)) / 2, (Math.min(...ys) + Math.max(...ys)) / 2, layout);
    return { id: String.fromCharCode(65 + i), cells, alongZ, center };
  });
}

/**
 * Pallet racking on shelf cells only: instanced uprights, beams, decks, pallets and cartons.
 * Nothing extends beyond the shelf cells, so the navigable aisles are exactly the backend's free cells.
 */
export class RackSystem {
  readonly group = new THREE.Group();
  readonly blocks: RackBlock[];
  readonly hitTargets: THREE.Object3D[] = [];
  private boxes!: THREE.InstancedMesh;
  private boxCount = 0;
  private disposables: { dispose(): void }[] = [];

  constructor(private layout: FleetLayout, private glow?: GlowKit) {
    this.group.name = 'RackSystem';
    this.blocks = rackBlocks(layout);
    this.build();
  }

  private track<T extends { dispose(): void }>(x: T): T { this.disposables.push(x); return x; }

  private build() {
    const L = this.layout, half = CELL / 2;
    const uprights: THREE.Matrix4[] = [], beams: THREE.Matrix4[] = [], decks: THREE.Matrix4[] = [];
    const pallets: THREE.Matrix4[] = [], boxes: { m: THREE.Matrix4; c: THREE.Color }[] = [];
    const r = rng(42);
    const tints = ['#ffffff', '#ead7b6', '#dcc096', '#f4ead6', '#cfae86', '#e2cba6'].map(c => new THREE.Color(c));
    const tote = new THREE.Color('#6f96c4');
    const q = new THREE.Quaternion(), s = new THREE.Vector3(), p = new THREE.Vector3();
    const mat = (x: number, y: number, z: number, sx: number, sy: number, sz: number) =>
      new THREE.Matrix4().compose(p.set(x, y, z), q, s.set(sx, sy, sz));

    for (const block of this.blocks) {
      // uprights: along each rack row, at every cell boundary (shared between neighbouring bays)
      const cellSet = new Set(block.cells.map(key));
      for (const [x, y] of block.cells) {
        const c = cellToWorld(x, y, L);
        const along = block.alongZ;
        const prevInRow = along ? cellSet.has(`${x},${y - 1}`) : cellSet.has(`${x - 1},${y}`);
        const nextInRow = along ? cellSet.has(`${x},${y + 1}`) : cellSet.has(`${x + 1},${y}`);
        // two faces across the row
        for (const sideSign of [-1, 1]) {
          const across = sideSign * (half - INSET);
          const startU = prevInRow ? -half : -half + INSET;
          const endU = nextInRow ? half : half - INSET;
          const ux = (u: number) => (along ? c.x + across : c.x + u);
          const uz = (u: number) => (along ? c.z + u : c.z + across);
          uprights.push(mat(ux(startU), TOP / 2 + 0.05, uz(startU), 0.09, TOP + 0.1, 0.09));
          if (!nextInRow) uprights.push(mat(ux(endU), TOP / 2 + 0.05, uz(endU), 0.09, TOP + 0.1, 0.09));
          // beams per level on this face
          const len = endU - startU, mid = (startU + endU) / 2;
          for (const h of [...LEVELS.slice(1), TOP]) {
            beams.push(along ? mat(ux(mid), h, uz(mid), 0.06, 0.12, len) : mat(ux(mid), h, uz(mid), len, 0.12, 0.06));
          }
        }
        // decks and goods per level
        LEVELS.forEach((h, level) => {
          const deckY = level === 0 ? 0.02 : h + 0.07;
          if (level > 0) decks.push(mat(c.x, deckY, c.z, CELL - 2 * INSET, 0.03, CELL - 2 * INSET));
          let base = deckY + 0.02;
          if (level === 0) {
            base = 0.16;
            const pal = along2(block.alongZ, 1.7, 1.2);
            pallets.push(mat(c.x, 0.08, c.z, pal[0], 0.14, pal[1]));
          }
          const maxH = (level < LEVELS.length - 1 ? LEVELS[level + 1] : TOP) - base - 0.12;
          // fill the bay along the row with cartons of varied size; leave some slots empty
          let u = -half + INSET + 0.06;
          while (u < half - INSET - 0.35) {
            const len = 0.42 + r() * 0.5;
            if (u + len > half - INSET - 0.04) break;
            if (r() < 0.14) { u += len + 0.05; continue; }
            const depth = 0.9 + r() * 0.8, hgt = Math.min(maxH, 0.35 + r() * 0.65);
            const isTote = r() < 0.08;
            const stack = !isTote && hgt < maxH / 2 - 0.05 && r() < 0.5 ? 2 : 1;
            for (let k = 0; k < stack; k++) {
              const cu = u + len / 2, offA = (r() - 0.5) * (CELL - 2 * INSET - depth) * 0.6;
              const bx = block.alongZ ? c.x + offA : c.x + cu, bz = block.alongZ ? c.z + cu : c.z + offA;
              const dims = block.alongZ ? [depth, hgt, len] : [len, hgt, depth];
              boxes.push({ m: mat(bx, base + hgt / 2 + k * hgt, bz, dims[0], dims[1] * (isTote ? 0.8 : 1), dims[2]),
                c: isTote ? tote : tints[Math.floor(r() * tints.length)] });
            }
            u += len + 0.04 + r() * 0.06;
          }
        });
      }
      // end-cap name plates and an invisible hit box for hover / click
      const xs = block.cells.map(c => c[0]), ys = block.cells.map(c => c[1]);
      const minC = cellToWorld(Math.min(...xs), Math.min(...ys), L), maxC = cellToWorld(Math.max(...xs), Math.max(...ys), L);
      const plate = this.track(signTexture(`RACK ${block.id}`, { bg: '#e2b521', fg: '#1b1f24', w: 512, h: 160, font: 84 }));
      const plateMat = this.track(new THREE.MeshBasicMaterial({ map: plate, toneMapped: false }));
      const plateGeo = this.track(new THREE.PlaneGeometry(1.7, 0.53));
      for (const end of [-1, 1]) {
        const m = new THREE.Mesh(plateGeo, plateMat);
        if (block.alongZ) {
          m.position.set(block.center.x, TOP + 0.45, end < 0 ? minC.z - half + 0.02 : maxC.z + half - 0.02);
          m.rotation.y = end < 0 ? Math.PI : 0;
        } else {
          m.position.set(end < 0 ? minC.x - half + 0.02 : maxC.x + half - 0.02, TOP + 0.45, block.center.z);
          m.rotation.y = end < 0 ? -Math.PI / 2 : Math.PI / 2;
        }
        this.group.add(m);
      }
      const hit = new THREE.Mesh(this.track(new THREE.BoxGeometry(maxC.x - minC.x + CELL, TOP, maxC.z - minC.z + CELL)),
        this.track(new THREE.MeshBasicMaterial({ visible: false })));
      hit.position.set(block.center.x, TOP / 2, block.center.z);
      hit.userData = { kind: 'rack', id: block.id };
      if (this.glow) {                                           // contact shadow / ambient occlusion on the floor
        const blob = this.glow.blob(maxC.x - minC.x + CELL + 1.0, maxC.z - minC.z + CELL + 1.0, 0.7);
        blob.position.set(block.center.x, 0.006, block.center.z);
        this.group.add(blob);
      }
      this.hitTargets.push(hit);
      this.group.add(hit);
    }

    const box = this.track(new THREE.BoxGeometry(1, 1, 1));
    const add = (list: THREE.Matrix4[], material: THREE.Material, name: string, shadow: boolean) => {
      const im = new THREE.InstancedMesh(box, material, list.length);
      list.forEach((m, i) => im.setMatrixAt(i, m));
      im.castShadow = shadow; im.receiveShadow = true; im.name = name;
      this.group.add(im);
      return im;
    };
    add(uprights, this.track(new THREE.MeshStandardMaterial({ color: 0x2c5c9c, roughness: 0.5, metalness: 0.45 })), 'rack-uprights', true);
    add(beams, this.track(new THREE.MeshStandardMaterial({ color: 0xe07a1f, roughness: 0.45, metalness: 0.35 })), 'rack-beams', true);
    add(decks, this.track(new THREE.MeshStandardMaterial({ color: 0x9aa3ad, roughness: 0.6, metalness: 0.5 })), 'rack-decks', false);
    add(pallets, this.track(new THREE.MeshStandardMaterial({ color: 0xa57c4f, roughness: 0.9 })), 'pallets', false);

    // shuffle so that a lower instance count (low quality) thins the cartons evenly
    for (let i = boxes.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [boxes[i], boxes[j]] = [boxes[j], boxes[i]]; }
    const tex = this.track(cardboardTexture());
    this.boxes = new THREE.InstancedMesh(box, this.track(new THREE.MeshStandardMaterial({ map: tex, roughness: 0.88 })), boxes.length);
    boxes.forEach((b, i) => { this.boxes.setMatrixAt(i, b.m); this.boxes.setColorAt(i, b.c); });
    this.boxes.castShadow = true; this.boxes.receiveShadow = true; this.boxes.name = 'cartons';
    this.boxCount = boxes.length;
    this.group.add(this.boxes);
  }

  setQuality(high: boolean) { this.boxes.count = high ? this.boxCount : Math.round(this.boxCount * 0.55); }

  get cartonCount() { return this.boxes.count; }

  dispose() { this.disposables.forEach(d => d.dispose()); }
}

const along2 = (alongZ: boolean, a: number, b: number): [number, number] => (alongZ ? [b, a] : [a, b]);
