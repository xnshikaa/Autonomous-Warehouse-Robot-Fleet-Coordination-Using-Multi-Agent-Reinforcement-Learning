import * as THREE from 'three';
import type { FleetEvent, FleetFrame, FleetLayout } from '../api/fleetClient';
import { cellToWorld, key } from './coords';
import { WarehouseBuilding } from './WarehouseBuilding';
import { RackSystem } from './RackSystem';
import { DockState, PickupState, StationSystem } from './StationSystem';
import { FleetVisuals } from './FleetVisuals';
import { RouteMode, RouteSystem } from './RouteSystem';
import { CameraView, TwinCamera } from './TwinCamera';
import { GlowKit } from './glow';

export type Pick =
  | { kind: 'robot'; id: number }
  | { kind: 'pickup'; id: number; cell: [number, number] }
  | { kind: 'dock'; id: number; cell: [number, number] }
  | { kind: 'rack'; id: string }
  | { kind: 'packing'; id: number };

export interface Selection { robot: number | null; task: number | null; pickup: [number, number] | null; dock: [number, number] | null }

/** Detects a software renderer or a small touch device, where the light preset is the sensible default. */
export function preferLowQuality(): boolean {
  try {
    const nav = navigator as Navigator & { deviceMemory?: number };
    if (nav.deviceMemory != null && nav.deviceMemory <= 4) return true;
    if (window.matchMedia?.('(pointer: coarse)').matches && Math.min(window.innerWidth, window.innerHeight) < 700) return true;
    const gl = document.createElement('canvas').getContext('webgl');
    const info = gl?.getExtension('WEBGL_debug_renderer_info');
    const name = info && gl ? String(gl.getParameter(info.UNMASKED_RENDERER_WEBGL)) : '';
    return /swiftshader|llvmpipe|software/i.test(name);
  } catch { return false; }
}

/**
 * The digital twin. It renders what backend frames say and nothing else:
 * robot cells, carrying state, phases, safety blocks, task assignments, planned routes (if sent) and real events.
 */
export class TwinScene {
  readonly scene = new THREE.Scene();
  readonly renderer: THREE.WebGLRenderer;
  readonly cam: TwinCamera;
  readonly building: WarehouseBuilding;
  readonly racks: RackSystem;
  readonly stations: StationSystem;
  readonly fleet: FleetVisuals;
  readonly routes: RouteSystem;
  private sun: THREE.DirectionalLight;
  private glow = new GlowKit();
  private frameRef: FleetFrame | null = null;
  private streamKey = '';
  private lastT = -1;
  private raf = 0;
  private last = performance.now();
  private ro: ResizeObserver;
  private ray = new THREE.Raycaster();
  private ndc = new THREE.Vector2();
  private hoverQueued: PointerEvent | null = null;
  private downAt: { x: number; y: number } | null = null;
  private selection: Selection = { robot: null, task: null, pickup: null, dock: null };
  private fps = { frames: 0, since: performance.now(), value: 60, lowFor: 0 };
  quality: 'high' | 'low' = 'high';
  autoQuality = true;
  onHover?: (pick: Pick | null, x: number, y: number) => void;
  onPick?: (pick: Pick | null) => void;
  onQualityAutoLowered?: () => void;
  onViewChange?: (v: CameraView) => void;

  constructor(private mount: HTMLElement, readonly layout: FleetLayout, quality: 'high' | 'low') {
    this.renderer = new THREE.WebGLRenderer({ antialias: quality === 'high', powerPreference: 'high-performance' });
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.1;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.setSize(mount.clientWidth, mount.clientHeight);
    mount.appendChild(this.renderer.domElement);
    this.renderer.domElement.setAttribute('aria-label', '3D view of the warehouse');

    // deep navy surroundings; fog fades the far hall into the same tone
    this.scene.background = new THREE.Color('#0a1220');
    this.scene.fog = new THREE.Fog('#0a1220', 85, 190);

    this.building = new WarehouseBuilding(layout);
    this.cam = new TwinCamera(this.renderer.domElement, this.building.bounds);
    this.cam.onViewChange = v => this.onViewChange?.(v);
    this.racks = new RackSystem(layout, this.glow);
    this.stations = new StationSystem(layout, this.glow);
    this.fleet = new FleetVisuals(layout);
    this.fleet.conveyorFor = c => this.stations.conveyorFor(c);
    this.routes = new RouteSystem(layout, this.glow);
    this.scene.add(this.building.group, this.racks.group, this.stations.group, this.routes.group, this.fleet.group, this.fleet.effects);

    // lighting: sky/ground fill, one shadow-casting key light, soft high-bay fill
    // cool blue sky fill, a neutral-warm key (keeps cartons warm and readable) and blue rim lights
    this.scene.add(new THREE.HemisphereLight('#a9c4ec', '#141c28', 1.05));
    this.sun = new THREE.DirectionalLight('#fff3e2', 2.1);
    this.sun.position.set(-18, 42, 14);
    this.sun.target.position.set(0, 0, 2);
    const sc = this.sun.shadow.camera as THREE.OrthographicCamera;
    Object.assign(sc, { left: -30, right: 30, top: 30, bottom: -30, near: 5, far: 90 });
    this.sun.shadow.mapSize.set(2048, 2048);
    this.sun.shadow.bias = -0.0004; this.sun.shadow.normalBias = 0.03;
    this.scene.add(this.sun, this.sun.target);
    const fill = new THREE.DirectionalLight('#5f8fe0', 0.7);
    fill.position.set(22, 20, -24);
    this.scene.add(fill);
    for (const [x, z] of [[-12, -6], [12, -6], [0, 12]] as const) {      // high-bay lamps with a cool cast, no shadows
      const lamp = new THREE.PointLight('#9cc4ff', 30, 34, 1.6);
      lamp.position.set(x, 9, z);
      this.scene.add(lamp);
    }

    this.setQuality(quality);

    const el = this.renderer.domElement;
    el.addEventListener('pointermove', this.onMove);
    el.addEventListener('pointerdown', this.onDown);
    el.addEventListener('pointerup', this.onUp);
    el.addEventListener('pointerleave', this.onLeave);
    this.ro = new ResizeObserver(() => this.resize());
    this.ro.observe(mount);
    this.loop();
  }

  // ------------------------------------------------------------------ backend data

  /** Apply one backend frame plus the accumulated event log. */
  applyFrame(frame: FleetFrame, events: FleetEvent[]) {
    const prev = this.frameRef;
    const stream = `${frame.sessionId}:${frame.episode}:${frame.fleetSize}:${frame.algorithm}`;
    const t = frame.state.t;
    // anything but the next step of the same stream is re-synchronised (snap, no replay)
    const resync = stream !== this.streamKey || t < this.lastT || t > this.lastT + 1;
    if (stream !== this.streamKey) this.routes.reset();
    this.streamKey = stream;
    const tick = 1 / Math.max(0.5, frame.speed);
    this.fleet.applyFrame(frame.state.robots, t, tick, resync && !(prev && t === this.lastT));
    const tasks = new Map(frame.state.tasks.map(k => [k.id, k]));
    this.fleet.applyEvents(events, t, tick, resync, id => tasks.get(id)?.pickup ?? null, id => tasks.get(id)?.dock ?? null);
    this.routes.record(frame.state.robots);
    this.routes.update(frame.state.robots, frame.plannedRoutes ?? null, id => this.fleet.accent(id));
    this.frameRef = frame;
    this.lastT = t;
    this.refreshStations();
  }

  private refreshStations() {
    const f = this.frameRef;
    if (!f) return;
    const pickups = new Map<string, PickupState>(), docks = new Map<string, DockState>();
    for (const task of f.state.tasks) {
      if (task.status === 'pending') pickups.set(key(task.pickup), 'waiting');
      if (task.status === 'assigned') {
        if (pickups.get(key(task.pickup)) !== 'waiting') pickups.set(key(task.pickup), 'assigned');
        if (!docks.has(key(task.dock))) docks.set(key(task.dock), 'assigned');
      }
      if (task.status === 'picked_up') docks.set(key(task.dock), 'incoming');
    }
    let { pickup, dock } = this.selection;
    const sel = this.selection.task != null ? f.state.tasks.find(k => k.id === this.selection.task) : null;
    if (sel) { pickup = sel.pickup; dock = sel.dock; }
    this.stations.setActivity(pickups, docks, { pickup: pickup ? key(pickup) : undefined, dock: dock ? key(dock) : undefined });
  }

  // ------------------------------------------------------------------ view settings

  select(sel: Partial<Selection>) {
    this.selection = { ...this.selection, ...sel };
    this.fleet.setSelected(this.selection.robot);
    this.routes.setSelected(this.selection.robot);
    this.refreshStations();
  }

  setRouteMode(m: RouteMode) { this.routes.setMode(m); }
  setLabels(on: boolean) { this.fleet.setLabels(on); }
  setRacksVisible(on: boolean) { this.racks.group.visible = on; }
  setGridVisible(on: boolean) { this.building.grid.visible = on; }

  setQuality(q: 'high' | 'low') {
    this.quality = q;
    const high = q === 'high';
    this.renderer.setPixelRatio(high ? Math.min(window.devicePixelRatio, 2) : 1);
    this.renderer.shadowMap.enabled = high;
    this.sun.castShadow = high;
    this.racks.setQuality(high);
    this.scene.traverse(o => { const m = (o as THREE.Mesh).material as THREE.Material | undefined; if (m) m.needsUpdate = true; });
    this.fps = { frames: 0, since: performance.now(), value: 60, lowFor: 0 };
    this.resize();
  }

  view(v: 'overview' | 'top' | 'follow' | 'inspect' | 'reset') {
    if (v === 'reset' || v === 'overview') return this.cam.preset('overview');
    if (v === 'top') return this.cam.preset('top');
    const robot = this.selection.robot != null ? this.fleet.object(this.selection.robot) : null;
    if (robot) return this.cam.track(robot, v);
    const cell = this.selection.pickup ?? this.selection.dock;
    if (cell) this.cam.focusPoint(cellToWorld(cell[0], cell[1], this.layout));
  }

  stopFollowing() { this.cam.stopTracking(); }

  // ------------------------------------------------------------------ pointer

  pickAt(x: number, y: number): Pick | null {
    const r = this.renderer.domElement.getBoundingClientRect();
    this.ndc.set(((x - r.left) / r.width) * 2 - 1, -((y - r.top) / r.height) * 2 + 1);
    this.ray.setFromCamera(this.ndc, this.cam.camera);
    // robots first: they sit on top of stations and are what people click most
    for (const group of [this.fleet.hitTargets, this.stations.hitTargets, this.racks.group.visible ? this.racks.hitTargets : []]) {
      const hit = this.ray.intersectObjects(group, false)[0];
      if (hit) return hit.object.userData as Pick;
    }
    return null;
  }

  private onMove = (e: PointerEvent) => { if (e.buttons === 0) this.hoverQueued = e; };
  private onLeave = () => { this.hoverQueued = null; this.onHover?.(null, 0, 0); };
  private onDown = (e: PointerEvent) => { this.downAt = { x: e.clientX, y: e.clientY }; this.onHover?.(null, 0, 0); };
  private onUp = (e: PointerEvent) => {
    if (!this.downAt) return;
    const moved = Math.hypot(e.clientX - this.downAt.x, e.clientY - this.downAt.y);
    this.downAt = null;
    if (moved < 6) this.onPick?.(this.pickAt(e.clientX, e.clientY));    // a click, not a drag
  };

  // ------------------------------------------------------------------ loop

  private resize() {
    const w = this.mount.clientWidth, h = this.mount.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h);
    this.cam.resize(w, h);
  }

  private loop = () => {
    this.raf = requestAnimationFrame(this.loop);
    const now = performance.now();
    const dt = Math.min(0.1, (now - this.last) / 1000);
    this.last = now;
    if (this.hoverQueued) {
      const e = this.hoverQueued; this.hoverQueued = null;
      this.onHover?.(this.pickAt(e.clientX, e.clientY), e.clientX, e.clientY);
    }
    const running = this.frameRef?.status === 'running';
    this.fleet.update(dt, running);
    this.stations.update(dt);
    this.cam.update(dt);
    this.renderer.render(this.scene, this.cam.camera);
    this.trackFps(now);
  };

  /** If the high preset cannot hold ~24 fps for 4 s, drop to the light preset once and say so. */
  private trackFps(now: number) {
    this.fps.frames++;
    if (now - this.fps.since < 1000) return;
    this.fps.value = (this.fps.frames * 1000) / (now - this.fps.since);
    this.fps.frames = 0; this.fps.since = now;
    if (document.hidden || !this.autoQuality) return;
    if (this.quality === 'high' && this.fps.value < 24) {
      if (++this.fps.lowFor >= 4) { this.setQuality('low'); this.onQualityAutoLowered?.(); }
    } else this.fps.lowFor = 0;
  }

  get fpsValue() { return this.fps.value; }

  debugInfo() {
    const info = this.renderer.info;
    return {
      robots: this.fleet.debug(), routes: this.routes.stats(), camera: this.cam.current, quality: this.quality, fps: this.fps.value,
      geometries: info.memory.geometries, textures: info.memory.textures, calls: info.render.calls, triangles: info.render.triangles,
      effects: this.fleet.activeEffects, cartons: this.racks.cartonCount, played: this.fleet.played.slice(-200),
      racksVisible: this.racks.group.visible, gridVisible: this.building.grid.visible,
      cameraY: this.cam.camera.position.y, shadows: this.renderer.shadowMap.enabled,
    };
  }

  /**
   * Layout audit: every solid object of the building, racks and stations must stand on shelf/obstacle cells
   * or outside the grid. Floor decals (< 5 cm tall) and invisible hit boxes are ignored.
   */
  footprintAudit(tolerance = 0.08) {
    const L = this.layout, blocked = new Set([...L.shelves, ...L.obstacles].map(c => `${c[0]},${c[1]}`));
    const halfW = (L.width * 2) / 2, halfH = (L.height * 2) / 2;
    const bad: string[] = [];
    let checked = 0;
    const box = new THREE.Box3(), m = new THREE.Matrix4();
    const test = (b: THREE.Box3, name: string) => {
      if (b.max.y - b.min.y < 0.05 || b.min.y > 6) return;
      checked++;
      const x0 = Math.floor((b.min.x + tolerance + halfW) / 2), x1 = Math.floor((b.max.x - tolerance + halfW) / 2);
      const y0 = Math.floor((b.min.z + tolerance + halfH) / 2), y1 = Math.floor((b.max.z - tolerance + halfH) / 2);
      for (let x = x0; x <= x1; x++) for (let y = y0; y <= y1; y++) {
        if (x < 0 || y < 0 || x >= L.width || y >= L.height) continue;
        if (!blocked.has(`${x},${y}`)) { bad.push(`${name} on free cell (${x}, ${y})`); return; }
      }
    };
    for (const g of [this.building.group, this.racks.group, this.stations.group]) {
      g.updateMatrixWorld(true);
      g.traverse(o => {
        const mesh = o as THREE.Mesh;
        if (!mesh.isMesh || !mesh.visible) return;
        const mat = mesh.material as THREE.Material;
        if (!mat.visible || ['floor', 'floor-markings', 'glow-ring', 'glow-beam', 'contact-shadow'].includes(mesh.name)) return;   // light effects and decals are not solid
        if (!mesh.geometry.boundingBox) mesh.geometry.computeBoundingBox();
        const inst = mesh as THREE.InstancedMesh;
        if (inst.isInstancedMesh) {
          for (let i = 0; i < inst.count; i++) {
            inst.getMatrixAt(i, m);
            test(box.copy(mesh.geometry.boundingBox!).applyMatrix4(m.premultiply(mesh.matrixWorld)), mesh.name || 'instanced');
          }
        } else test(box.copy(mesh.geometry.boundingBox!).applyMatrix4(mesh.matrixWorld), mesh.name || mesh.parent?.name || 'mesh');
      });
    }
    return { checked, violations: bad.slice(0, 20), violationCount: bad.length };
  }

  /** Client (CSS pixel) coordinates of a robot's body, for tests that click robots in the canvas. */
  screenOf(robot: number) {
    const o = this.fleet.object(robot);
    if (!o) return null;
    const p = o.getWorldPosition(new THREE.Vector3()).setY(0.45).project(this.cam.camera);
    const r = this.renderer.domElement.getBoundingClientRect();
    return { x: r.left + ((p.x + 1) / 2) * r.width, y: r.top + ((1 - p.y) / 2) * r.height };
  }

  dispose() {
    cancelAnimationFrame(this.raf);
    this.ro.disconnect();
    const el = this.renderer.domElement;
    el.removeEventListener('pointermove', this.onMove);
    el.removeEventListener('pointerdown', this.onDown);
    el.removeEventListener('pointerup', this.onUp);
    el.removeEventListener('pointerleave', this.onLeave);
    this.cam.dispose();
    this.fleet.dispose(); this.routes.dispose(); this.glow.dispose(); this.stations.dispose(); this.racks.dispose(); this.building.dispose();
    this.scene.traverse(o => { if ((o as THREE.Mesh).geometry) (o as THREE.Mesh).geometry.dispose(); });
    this.renderer.dispose();
    this.renderer.forceContextLoss();
    el.remove();
  }
}
