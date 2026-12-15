import * as THREE from 'three';

/** One grid cell is 2 m. Grid x maps to world X, grid y to world Z; the grid is centred on the origin. */
export const CELL = 2;

export interface GridSize { width: number; height: number }

export function cellToWorld(x: number, y: number, size: GridSize, h = 0, out = new THREE.Vector3()): THREE.Vector3 {
  return out.set((x - size.width / 2 + 0.5) * CELL, h, (y - size.height / 2 + 0.5) * CELL);
}

/** Nearest grid cell of a world position (no clamping, so off-grid positions are visible to tests). */
export function worldToCell(p: THREE.Vector3, size: GridSize): [number, number] {
  return [Math.round(p.x / CELL + size.width / 2 - 0.5), Math.round(p.z / CELL + size.height / 2 - 0.5)];
}

export const key = (c: readonly [number, number] | number[]) => `${c[0]},${c[1]}`;

/** Heading (rotation.y) of a robot whose nose points along +Z when rotation is 0. */
export const headingOf = (dx: number, dz: number) => Math.atan2(dx, dz);

/** Deterministic pseudo-random numbers so the warehouse looks the same on every visit. */
export function rng(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Distinct, mid-lightness accent colours that read on a light robot body. */
export const ROBOT_ACCENTS = [
  '#2f7ae5', '#e0782b', '#1f9e74', '#c2455e', '#7d5bd6', '#d4a417', '#1d98b8', '#9a5b2f', '#5e8f2d', '#c25aa8',
  '#3c5fb0', '#d95f3a', '#2a8f8f', '#a23d4b', '#6a6fd1', '#b88c12', '#2f86c9', '#7f6a3a', '#43a05a', '#b0478f',
];
