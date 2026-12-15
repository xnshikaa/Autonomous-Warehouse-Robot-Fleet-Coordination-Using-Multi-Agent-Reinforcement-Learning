import * as THREE from 'three';
import { rng } from './coords';

/** Procedural canvas textures: no downloaded assets. */

function canvas(w: number, h: number) {
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  return [c, c.getContext('2d')!] as const;
}

function toTexture(c: HTMLCanvasElement, repeat?: [number, number]) {
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 4;
  if (repeat) { t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(...repeat); }
  return t;
}

/** Polished concrete with subtle speckle and saw-cut joints. */
export function concreteTexture(repeat: [number, number]) {
  const [c, g] = canvas(512, 512);
  g.fillStyle = '#465264'; g.fillRect(0, 0, 512, 512);           // cool blue-grey sealed concrete
  const r = rng(7);
  for (let i = 0; i < 9000; i++) {
    const v = 60 + Math.floor(r() * 45);
    g.fillStyle = `rgba(${v},${v + 10},${v + 24},${0.1 + r() * 0.12})`;
    g.fillRect(r() * 512, r() * 512, 1 + r() * 2, 1 + r() * 2);
  }
  for (let i = 0; i < 18; i++) {
    const grd = g.createRadialGradient(r() * 512, r() * 512, 0, r() * 512, r() * 512, 60 + r() * 120);
    grd.addColorStop(0, 'rgba(170,200,240,0.05)'); grd.addColorStop(1, 'rgba(170,200,240,0)');
    g.fillStyle = grd; g.fillRect(0, 0, 512, 512);
  }
  g.strokeStyle = 'rgba(20,28,40,0.45)'; g.lineWidth = 2;
  g.strokeRect(0, 0, 512, 512);
  return toTexture(c, repeat);
}

/** Corrugated cardboard: brown base, fibre noise and a tape strip. */
export function cardboardTexture() {
  const [c, g] = canvas(128, 128);
  g.fillStyle = '#c49a62'; g.fillRect(0, 0, 128, 128);
  const r = rng(11);
  for (let i = 0; i < 1400; i++) {
    g.fillStyle = `rgba(${90 + r() * 60},${60 + r() * 40},${30 + r() * 20},${0.06 + r() * 0.08})`;
    g.fillRect(r() * 128, r() * 128, 1, 1 + r() * 3);
  }
  g.fillStyle = 'rgba(214,190,140,0.75)'; g.fillRect(56, 0, 16, 128);       // packing tape
  g.fillStyle = 'rgba(255,255,255,0.85)'; g.fillRect(14, 84, 30, 22);       // shipping label
  g.fillStyle = 'rgba(30,30,30,0.7)';
  for (let i = 0; i < 4; i++) g.fillRect(17, 87 + i * 4, 14 + (i % 2) * 8, 1.5);
  return toTexture(c);
}

/** Text sign: light text on a dark panel (or the reverse). */
export function signTexture(text: string, opts: { bg?: string; fg?: string; w?: number; h?: number; font?: number; sub?: string } = {}) {
  const w = opts.w ?? 512, h = opts.h ?? 128;
  const [c, g] = canvas(w, h);
  g.fillStyle = opts.bg ?? '#1d2530'; g.fillRect(0, 0, w, h);
  g.fillStyle = opts.fg ?? '#f3f5f7';
  g.font = `600 ${opts.font ?? 64}px Inter, "Segoe UI", Arial, sans-serif`;
  g.textAlign = 'center'; g.textBaseline = 'middle';
  g.fillText(text, w / 2, opts.sub ? h * 0.4 : h / 2);
  if (opts.sub) {
    g.globalAlpha = 0.75; g.font = `500 ${Math.round((opts.font ?? 64) * 0.42)}px Inter, Arial, sans-serif`;
    g.fillText(opts.sub, w / 2, h * 0.76);
  }
  return toTexture(c);
}

/** Robot name plate used as a sprite above each robot. */
export function labelTexture(text: string, accent: string) {
  const [c, g] = canvas(128, 56);
  g.fillStyle = 'rgba(14,18,24,0.86)';
  g.beginPath(); g.roundRect(2, 2, 124, 52, 14); g.fill();
  g.fillStyle = accent; g.beginPath(); g.roundRect(10, 16, 8, 24, 3); g.fill();
  g.fillStyle = '#ffffff'; g.font = '700 30px Inter, "Segoe UI", Arial, sans-serif';
  g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(text, 70, 29);
  return toTexture(c);
}

/** Roller conveyor surface (static; nothing scrolls unless a real parcel is on it). */
export function rollerTexture() {
  const [c, g] = canvas(64, 64);
  g.fillStyle = '#3a3f46'; g.fillRect(0, 0, 64, 64);
  for (let i = 0; i < 4; i++) {
    const grd = g.createLinearGradient(0, i * 16, 0, i * 16 + 14);
    grd.addColorStop(0, '#9aa2ab'); grd.addColorStop(0.5, '#d9dee3'); grd.addColorStop(1, '#6d747c');
    g.fillStyle = grd; g.fillRect(0, i * 16 + 1, 64, 12);
  }
  return toTexture(c, [1, 1]);
}

/** Soft glowing ring (transparent centre) used for floor markers; tinted by the material colour. */
export function glowRingTexture() {
  const [c, g] = canvas(256, 256);
  const grd = g.createRadialGradient(128, 128, 0, 128, 128, 128);
  grd.addColorStop(0.0, 'rgba(255,255,255,0)');
  grd.addColorStop(0.52, 'rgba(255,255,255,0.05)');
  grd.addColorStop(0.72, 'rgba(255,255,255,0.55)');
  grd.addColorStop(0.78, 'rgba(255,255,255,1)');
  grd.addColorStop(0.84, 'rgba(255,255,255,0.5)');
  grd.addColorStop(1.0, 'rgba(255,255,255,0)');
  g.fillStyle = grd; g.fillRect(0, 0, 256, 256);
  const t = new THREE.CanvasTexture(c);
  return t;
}

/** Vertical fade for the low glowing "beacon" walls around active markers. */
export function beamTexture() {
  const [c, g] = canvas(4, 64);
  const grd = g.createLinearGradient(0, 64, 0, 0);
  grd.addColorStop(0, 'rgba(255,255,255,0.9)'); grd.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = grd; g.fillRect(0, 0, 4, 64);
  return new THREE.CanvasTexture(c);
}

/** Dark soft blob: contact shadow / ambient occlusion under racks, benches and robots. */
export function blobTexture() {
  const [c, g] = canvas(128, 128);
  const grd = g.createRadialGradient(64, 64, 10, 64, 64, 64);
  grd.addColorStop(0, 'rgba(0,0,0,0.75)'); grd.addColorStop(0.6, 'rgba(0,0,0,0.35)'); grd.addColorStop(1, 'rgba(0,0,0,0)');
  g.fillStyle = grd; g.fillRect(0, 0, 128, 128);
  return new THREE.CanvasTexture(c);
}
