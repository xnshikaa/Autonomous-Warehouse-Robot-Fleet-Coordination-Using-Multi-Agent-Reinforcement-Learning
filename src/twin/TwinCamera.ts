import * as THREE from 'three';
import gsap from 'gsap';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';

export type CameraView = 'overview' | 'top' | 'follow' | 'inspect' | 'free';

/**
 * Orbit camera with presets. Limits: never below the floor, zoom range, and the orbit target stays inside the building.
 * follow / inspect track a robot; dragging still orbits around it. Any preset can be left with reset().
 */
export class TwinCamera {
  readonly camera: THREE.PerspectiveCamera;
  readonly controls: OrbitControls;
  private view: CameraView = 'overview';
  private tracked: THREE.Object3D | null = null;
  private transitioning = false;
  private tmp = new THREE.Vector3();
  private delta = new THREE.Vector3();
  onViewChange?: (view: CameraView) => void;

  constructor(dom: HTMLElement, private bounds: { minX: number; maxX: number; minZ: number; maxZ: number }) {
    this.camera = new THREE.PerspectiveCamera(42, dom.clientWidth / Math.max(1, dom.clientHeight), 0.3, 260);
    this.controls = new OrbitControls(this.camera, dom);
    Object.assign(this.controls, {
      enableDamping: true, dampingFactor: 0.08, maxPolarAngle: Math.PI / 2 - 0.08, minDistance: 3, maxDistance: 95,
      screenSpacePanning: false, zoomToCursor: false,
    });
    // a real drag/zoom (not a click) leaves the overview and top-down presets
    let interacting = false;
    this.controls.addEventListener('start', () => { interacting = true; });
    this.controls.addEventListener('end', () => { interacting = false; });
    this.controls.addEventListener('change', () => {
      if (interacting && !this.transitioning && (this.view === 'overview' || this.view === 'top')) this.setView('free');
    });
    this.preset('overview', false);
  }

  get current() { return this.view; }

  private setView(v: CameraView) {
    this.view = v;
    this.onViewChange?.(v);
  }

  /** Distance at which the whole hall fits the viewport. */
  private fitDistance(margin = 1.08) {
    const b = this.bounds;
    const halfV = Math.tan(THREE.MathUtils.degToRad(this.camera.fov / 2));
    const halfW = (b.maxX - b.minX) / 2, halfD = (b.maxZ - b.minZ) / 2;
    return (Math.max(halfD, halfW / Math.max(0.3, this.camera.aspect)) / halfV) * margin;
  }

  preset(view: 'overview' | 'top', animate = true) {
    this.tracked = null;
    this.setView(view);
    const cz = (this.bounds.minZ + this.bounds.maxZ) / 2;
    const target = new THREE.Vector3(0, 0, cz + (view === 'overview' ? 2 : 0));
    const dir = view === 'overview' ? new THREE.Vector3(0.5, 0.78, 0.82).normalize() : new THREE.Vector3(0, 1, 0.0002);
    const dist = this.fitDistance(view === 'overview' ? 1.02 : 1.12) + (view === 'top' ? 6 : 0);
    this.go(target.clone().addScaledVector(dir, dist), target, animate ? 1.1 : 0);
  }

  /** follow: high chase view; inspect: close, low view of the robot. */
  track(object: THREE.Object3D, view: 'follow' | 'inspect') {
    this.tracked = object;
    this.setView(view);
    const p = object.getWorldPosition(this.tmp).clone();
    const offset = view === 'follow' ? new THREE.Vector3(8, 11, 10) : new THREE.Vector3(2.6, 2.1, 3.4);
    this.go(p.clone().add(offset), new THREE.Vector3(p.x, view === 'follow' ? 0.4 : 0.55, p.z), 0.9);
  }

  focusPoint(p: THREE.Vector3) {
    this.tracked = null;
    this.setView('free');
    this.go(p.clone().add(new THREE.Vector3(6, 8, 9)), p.clone(), 0.9);
  }

  isTracking(object: THREE.Object3D | null) { return object != null && this.tracked === object; }

  stopTracking() {
    if (!this.tracked) return;
    this.tracked = null;
    this.setView('free');
  }

  reset() { this.preset('overview'); }

  private go(pos: THREE.Vector3, target: THREE.Vector3, dur: number) {
    gsap.killTweensOf(this.camera.position); gsap.killTweensOf(this.controls.target);
    if (dur <= 0) {
      this.camera.position.copy(pos); this.controls.target.copy(target); this.controls.update();
      return;
    }
    this.transitioning = true;
    gsap.to(this.camera.position, { x: pos.x, y: pos.y, z: pos.z, duration: dur, ease: 'power2.inOut' });
    gsap.to(this.controls.target, {
      x: target.x, y: target.y, z: target.z, duration: dur, ease: 'power2.inOut',
      onComplete: () => { this.transitioning = false; },
    });
  }

  resize(w: number, h: number) {
    this.camera.aspect = w / Math.max(1, h);
    this.camera.updateProjectionMatrix();
  }

  update(dt: number) {
    if (this.tracked && !this.transitioning) {
      if (!this.tracked.parent) this.stopTracking();
      else {
        this.tracked.getWorldPosition(this.tmp);
        this.tmp.y = this.controls.target.y;
        this.delta.copy(this.tmp).sub(this.controls.target).multiplyScalar(1 - Math.exp(-5 * Math.min(dt, 0.1)));
        this.controls.target.add(this.delta);
        this.camera.position.add(this.delta);
      }
    }
    // keep the orbit centre inside the building and the camera above the floor
    const t = this.controls.target, b = this.bounds;
    const cx = THREE.MathUtils.clamp(t.x, b.minX, b.maxX), cz = THREE.MathUtils.clamp(t.z, b.minZ, b.maxZ);
    if (cx !== t.x || cz !== t.z) {
      this.camera.position.x += cx - t.x; this.camera.position.z += cz - t.z;
      t.x = cx; t.z = cz;
    }
    t.y = THREE.MathUtils.clamp(t.y, 0, 4);
    this.controls.update();
    if (this.camera.position.y < 1.2) this.camera.position.y = 1.2;
  }

  dispose() {
    gsap.killTweensOf(this.camera.position); gsap.killTweensOf(this.controls.target);
    this.controls.dispose();
  }
}
