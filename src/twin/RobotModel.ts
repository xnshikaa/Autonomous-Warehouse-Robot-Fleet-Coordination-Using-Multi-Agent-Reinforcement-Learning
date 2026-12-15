import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js';
import { cardboardTexture, labelTexture } from './textures';
import { ACCENT, GlowKit, disposeMarker, tintMarker } from './glow';

export type RobotLight = 'idle' | 'to_pickup' | 'carrying' | 'blocked' | 'stuck';

export const LIGHT_COLORS: Record<RobotLight, string> = {
  idle: '#9fb4c8', to_pickup: '#f0a020', carrying: '#22e6f2', blocked: '#ff4d5e', stuck: '#ff4d5e',
};

/** Geometry and materials shared by every robot (one copy per scene). */
export class RobotKit {
  readonly body = new RoundedBoxGeometry(1.08, 0.34, 1.36, 3, 0.1);
  readonly skirt = new RoundedBoxGeometry(1.12, 0.12, 1.4, 2, 0.05);
  readonly deck = new RoundedBoxGeometry(0.96, 0.05, 1.18, 2, 0.03);
  readonly band = new THREE.BoxGeometry(1.1, 0.045, 1.38);
  readonly wheel = new THREE.CylinderGeometry(0.13, 0.13, 0.1, 18);
  readonly bumper = new THREE.BoxGeometry(0.98, 0.1, 0.06);
  readonly sensor = new THREE.BoxGeometry(0.34, 0.06, 0.03);
  readonly mast = new THREE.CylinderGeometry(0.035, 0.035, 0.16, 8);
  readonly lidarBase = new THREE.CylinderGeometry(0.085, 0.095, 0.05, 20);
  readonly lidarHead = new THREE.CylinderGeometry(0.07, 0.07, 0.07, 20);
  readonly lidarWindow = new THREE.BoxGeometry(0.03, 0.03, 0.02);
  readonly cargo = new THREE.BoxGeometry(0.74, 0.5, 0.86);
  readonly ring = new THREE.RingGeometry(0.98, 1.1, 48);
  readonly pulse = new THREE.RingGeometry(0.85, 0.95, 40);
  readonly hit = new THREE.BoxGeometry(1.6, 1.4, 1.8);
  readonly warn = new THREE.ConeGeometry(0.16, 0.3, 3);

  readonly shell = new THREE.MeshStandardMaterial({ color: 0xe9ecef, roughness: 0.42, metalness: 0.1 });
  readonly dark = new THREE.MeshStandardMaterial({ color: 0x23272d, roughness: 0.75, metalness: 0.2 });
  readonly rubber = new THREE.MeshStandardMaterial({ color: 0x111316, roughness: 0.95 });
  readonly deckMat = new THREE.MeshStandardMaterial({ color: 0x3a4048, roughness: 0.6, metalness: 0.4 });
  readonly glass = new THREE.MeshStandardMaterial({ color: 0x0b0d10, roughness: 0.15, metalness: 0.3, emissive: 0x0b2840, emissiveIntensity: 0.6 });
  readonly lidarMat = new THREE.MeshStandardMaterial({ color: 0x1b1e22, roughness: 0.3, metalness: 0.6 });
  readonly lidarDot = new THREE.MeshBasicMaterial({ color: 0x46d1ff });
  readonly cargoMat = new THREE.MeshStandardMaterial({ map: cardboardTexture(), roughness: 0.88 });
  readonly hitMat = new THREE.MeshBasicMaterial({ visible: false });
  readonly warnMat = new THREE.MeshBasicMaterial({ color: 0xff8a3d });
  readonly glow = new GlowKit();

  dispose() {
    Object.values(this).forEach(v => {
      if (v instanceof THREE.BufferGeometry || v instanceof THREE.Material) v.dispose();
    });
    this.cargoMat.map?.dispose();
    this.glow.dispose();
  }
}

/**
 * An autonomous mobile robot: low chassis with wheels, front/rear sensor windows, a LiDAR puck,
 * a status light band, a cargo deck and a name plate. Nose points along +Z.
 */
export class RobotModel {
  readonly root = new THREE.Group();
  readonly cargo: THREE.Mesh;
  readonly hit: THREE.Mesh;
  private lidar = new THREE.Group();
  private bandMat: THREE.MeshStandardMaterial;
  private accentMat: THREE.MeshStandardMaterial;
  private ring: THREE.Group;          // bright cyan selection marker (ring + low glow wall)
  private statusRing: THREE.Group;    // glow ring under the robot: cyan while working, red when held back
  private pulse: THREE.Mesh;
  private selected = false;
  private warn: THREE.Mesh;
  private label: THREE.Sprite;
  private light: RobotLight = 'idle';
  private pulseT = -1;
  private time = Math.random() * 10;
  private own: { dispose(): void }[] = [];

  constructor(readonly name: string, readonly accent: string, kit: RobotKit) {
    this.root.name = `robot-${name}`;
    const add = (geo: THREE.BufferGeometry, mat: THREE.Material, x: number, y: number, z: number, parent: THREE.Object3D = this.root) => {
      const m = new THREE.Mesh(geo, mat); m.position.set(x, y, z); m.castShadow = true; parent.add(m); return m;
    };
    this.accentMat = new THREE.MeshStandardMaterial({ color: accent, roughness: 0.5, metalness: 0.15 });
    this.bandMat = new THREE.MeshStandardMaterial({ color: 0x111111, emissive: new THREE.Color(LIGHT_COLORS.idle), emissiveIntensity: 1.4 });
    this.own.push(this.accentMat, this.bandMat);

    add(kit.skirt, kit.dark, 0, 0.13, 0);
    add(kit.body, kit.shell, 0, 0.34, 0);
    add(kit.band, this.bandMat, 0, 0.23, 0).castShadow = false;
    add(kit.deck, kit.deckMat, 0, 0.535, 0);
    // accent side panels give every robot its own identity colour
    for (const sx of [-0.545, 0.545]) {
      const p = add(kit.sensor, this.accentMat, sx, 0.38, -0.1);
      p.scale.set(1.9, 2.6, 1); p.rotation.y = Math.PI / 2;
    }
    for (const sx of [-0.5, 0.5]) for (const sz of [-0.45, 0.45]) {
      const w = add(kit.wheel, kit.rubber, sx, 0.13, sz); w.rotation.z = Math.PI / 2;
    }
    add(kit.bumper, kit.rubber, 0, 0.12, 0.71);
    add(kit.bumper, kit.rubber, 0, 0.12, -0.71);
    add(kit.sensor, kit.glass, 0, 0.34, 0.685);              // front 3D camera / safety scanner window
    add(kit.sensor, kit.glass, 0, 0.34, -0.685).scale.x = 0.6;  // rear sensor
    // LiDAR on a short mast at the front-right corner, above deck level
    add(kit.mast, kit.dark, 0.38, 0.62, 0.5);
    this.lidar.position.set(0.38, 0.73, 0.5);
    add(kit.lidarBase, kit.lidarMat, 0, 0, 0, this.lidar);
    add(kit.lidarHead, kit.lidarMat, 0, 0.055, 0, this.lidar);
    add(kit.lidarWindow, kit.lidarDot, 0, 0.055, 0.07, this.lidar);
    this.root.add(this.lidar);

    this.cargo = add(kit.cargo, kit.cargoMat, 0, 0.81, -0.05);
    this.cargo.visible = false;

    this.root.add(kit.glow.blob(1.7, 2.0));                       // contact shadow
    this.statusRing = kit.glow.marker(ACCENT.cyan, 2.0, 0, 0.6);
    this.statusRing.visible = false;
    this.ring = kit.glow.marker(ACCENT.cyan, 2.7, 0.55, 1);
    this.ring.visible = false;
    this.pulse = new THREE.Mesh(kit.pulse, new THREE.MeshBasicMaterial({ color: ACCENT.red, transparent: true, opacity: 0, depthWrite: false,
      blending: THREE.AdditiveBlending, toneMapped: false }));
    this.pulse.rotation.x = -Math.PI / 2; this.pulse.position.y = 0.04; this.pulse.visible = false;
    this.own.push(this.pulse.material as THREE.Material, { dispose: () => { disposeMarker(this.ring); disposeMarker(this.statusRing); } });
    this.root.add(this.statusRing, this.ring, this.pulse);

    this.warn = new THREE.Mesh(kit.warn, kit.warnMat);
    this.warn.position.y = 2.05; this.warn.rotation.x = Math.PI; this.warn.visible = false;
    this.root.add(this.warn);

    const tex = labelTexture(name, accent);
    const sm = new THREE.SpriteMaterial({ map: tex, depthTest: true, transparent: true, sizeAttenuation: false });
    this.own.push(tex, sm);
    this.label = new THREE.Sprite(sm);
    this.label.scale.set(0.05, 0.022, 1);          // constant on-screen size
    this.label.position.y = 1.35;
    this.root.add(this.label);

    this.hit = new THREE.Mesh(kit.hit, kit.hitMat);
    this.hit.position.y = 0.6; this.hit.userData = { kind: 'robot', id: name };
    this.root.add(this.hit);
  }

  /** Status band colour comes straight from backend state. */
  setLight(light: RobotLight) {
    this.light = light;
    this.bandMat.emissive.set(LIGHT_COLORS[light]);
    // floor glow: none when idle, soft cyan going to pickup, bright cyan carrying, red when held back / stuck
    this.statusRing.visible = light !== 'idle';
    if (light === 'to_pickup') tintMarker(this.statusRing, ACCENT.cyanDim, 0.45);
    else if (light === 'carrying') tintMarker(this.statusRing, ACCENT.cyan, 0.8);
    else if (light !== 'idle') tintMarker(this.statusRing, ACCENT.red, 0.85);
    this.warn.visible = light === 'stuck';
  }

  setCarrying(on: boolean) { this.cargo.visible = on; }
  setSelected(on: boolean) { this.selected = on; this.ring.visible = on; }
  setLabelVisible(on: boolean) { this.label.visible = on; }

  /** One short red ring pulse: the safety layer held this robot back on this step. */
  safetyPulse() { this.pulseT = 0; this.pulse.visible = true; }

  /** spin: the LiDAR rotates only while the simulation is actually running. */
  update(dt: number, spin: boolean) {
    this.time += dt;
    if (spin) this.lidar.rotation.y += dt * 9;
    if (this.light === 'blocked' || this.light === 'stuck') {
      this.bandMat.emissiveIntensity = 0.8 + 0.8 * Math.max(0, Math.sin(this.time * 9));
    } else this.bandMat.emissiveIntensity = 1.4;
    if (this.selected) {
      const k = 0.5 + 0.5 * Math.sin(this.time * 3);
      tintMarker(this.ring, ACCENT.cyan, 0.75 + 0.25 * k, 0.22 + 0.15 * k);
    }
    if (this.light === 'blocked' || this.light === 'stuck') tintMarker(this.statusRing, ACCENT.red, 0.55 + 0.4 * Math.max(0, Math.sin(this.time * 9)));
    if (this.warn.visible) this.warn.position.y = 2.05 + Math.sin(this.time * 4) * 0.06;
    if (this.pulseT >= 0) {
      this.pulseT += dt;
      const k = this.pulseT / 0.7;
      const pm = this.pulse.material as THREE.MeshBasicMaterial;
      if (k >= 1) { this.pulseT = -1; this.pulse.visible = false; pm.opacity = 0; }
      else { this.pulse.scale.setScalar(1 + k * 0.6); pm.opacity = 0.9 * (1 - k); }
    }
  }

  dispose() { this.own.forEach(o => o.dispose()); }
}
