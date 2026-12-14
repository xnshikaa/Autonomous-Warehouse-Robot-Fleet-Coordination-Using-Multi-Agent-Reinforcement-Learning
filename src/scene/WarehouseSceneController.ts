import * as THREE from 'three';
import { CameraManager } from '../camera/CameraManager';
import { IndustrialLighting } from './IndustrialLighting';
import { WarehouseFloor } from './WarehouseFloor';
import { ShelfSystem } from './ShelfSystem';
import { ZoneSystem } from './ZoneSystem';
import { RobotSystem } from './RobotSystem';
import { PathSystem, PathVisibilityMode } from './PathSystem';
import { TaskSystem } from './TaskSystem';
import { SafetySystem } from './SafetySystem';
import { WarehouseState } from '../types/warehouse';
import { disposeSceneObjects } from './disposeSceneObjects';

export class WarehouseSceneController {
  public scene: THREE.Scene;
  public renderer: THREE.WebGLRenderer;
  public cameraManager: CameraManager;
  public lighting: IndustrialLighting;
  public floor: WarehouseFloor;
  public shelfSystem: ShelfSystem;
  public zoneSystem: ZoneSystem;
  public robotSystem: RobotSystem;
  public pathSystem: PathSystem;
  public taskSystem: TaskSystem;
  public safetySystem: SafetySystem;

  private container: HTMLElement;
  private resizeObserver: ResizeObserver;
  private layoutSignature = '';
  private episode: number | undefined;
  private streamId: string | undefined;
  private timestep = 0;
  private animationFrameId: number | null = null;
  private lastTime: number = performance.now();
  private fpsCounter: number = 60;
  private frameCount: number = 0;
  private lastFpsUpdate: number = performance.now();

  private raycaster: THREE.Raycaster = new THREE.Raycaster();
  private mouse: THREE.Vector2 = new THREE.Vector2();

  public onRobotSelected?: (robotId: string | null) => void;
  public onFollowChanged?: (robotId: string | null) => void;
  private followedRobotId: string | null = null;
  public onTaskSelected?: (taskId: string | null) => void;

  constructor(container: HTMLElement) {
    this.container = container;

    // 1. Initialize Scene & Industrial Fog
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0b0f17);
    this.scene.fog = new THREE.FogExp2(0x0b0f17, 0.006);

    // 2. Initialize Camera Manager
    this.cameraManager = new CameraManager(container);

    // 3. Initialize WebGL Renderer
    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance'
    });
    this.renderer.setSize(container.clientWidth, container.clientHeight);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;

    container.appendChild(this.renderer.domElement);

    // 4. Initialize Core Scene Systems
    this.lighting = new IndustrialLighting(this.scene);
    this.floor = new WarehouseFloor(this.scene);
    this.shelfSystem = new ShelfSystem(this.scene);
    this.zoneSystem = new ZoneSystem(this.scene);
    this.robotSystem = new RobotSystem(this.scene);
    this.pathSystem = new PathSystem(this.scene);
    this.taskSystem = new TaskSystem(this.scene);
    this.safetySystem = new SafetySystem(this.scene);

    // Event Listeners
    this.resizeObserver = new ResizeObserver(this.onResize);
    this.resizeObserver.observe(container);
    this.renderer.domElement.addEventListener('pointerdown', this.onPointerDown);

    // Start Loop
    this.start();
  }

  public updateState(state: WarehouseState): void {
    const cells = state.layout?.human_corridors.cells ?? [];
    const stations = state.layout?.stations;
    const layoutSignature = JSON.stringify([state.shelves, cells, stations]);
    if (layoutSignature !== this.layoutSignature) {
      this.layoutSignature = layoutSignature;
      this.shelfSystem.updateLayout(state.shelves);
      this.zoneSystem.updateCorridor(cells);
      if (stations) this.zoneSystem.updateStations(stations);
    }
    const newEpisode = this.episode !== state.episode || this.streamId !== state.streamId;
    if (newEpisode) {
      if (this.followedRobotId) this.cameraManager.rebaseFollowView();
      this.episode = state.episode;
      this.streamId = state.streamId;
      this.timestep = state.timestep;
      this.taskSystem.updateTasks([]);
    }
    const interval = state.config.updateIntervalSeconds;
    const moveDuration = interval === undefined ? 0.4 : Math.max(0.02, interval * 0.9);
    const missedTick = state.timestep > this.timestep + 1;
    this.timestep = state.timestep;
    this.robotSystem.updateRobots(state.robots, moveDuration, newEpisode || missedTick);
    if (this.followedRobotId && !this.robotSystem.getRobotMesh(this.followedRobotId)) {
      this.stopFollowing();
    }
    this.pathSystem.updatePaths(state.robots);
    this.taskSystem.updateTasks(state.tasks);
    this.safetySystem.updateCollisions(state.recentCollisions);
    this.safetySystem.update(0.016, state.safetyOverrideActive);
  }

  public setPathVisibilityMode(mode: PathVisibilityMode): void {
    this.pathSystem.setVisibilityMode(mode);
  }

  public focusRobot(robotId: string): void {
    const mesh = this.robotSystem.getRobotMesh(robotId);
    if (mesh) {
      this.cameraManager.trackObject(mesh);
      this.pathSystem.setSelectedRobot(robotId);
      this.followedRobotId = robotId;
      this.onFollowChanged?.(robotId);
    }
  }

  public stopFollowing(): void {
    this.cameraManager.stopFollowing();
    this.followedRobotId = null;
    this.onFollowChanged?.(null);
  }

  public resetCamera(): void {
    this.cameraManager.resetView();
  }

  public showOverhead(): void {
    this.stopFollowing();
    this.cameraManager.setCameraMode('TOP_DOWN');
  }

  private onPointerDown = (event: MouseEvent): void => {
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.mouse.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    this.mouse.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;

    this.raycaster.setFromCamera(this.mouse, this.cameraManager.camera);
    const intersects = this.raycaster.intersectObjects(this.robotSystem.group.children, true);

    if (intersects.length > 0) {
      let current: THREE.Object3D | null = intersects[0].object;
      while (current && !current.name.startsWith('AMR_')) {
        current = current.parent;
      }
      if (current && current.name.startsWith('AMR_')) {
        const robotId = current.name.replace('AMR_', '');
        this.pathSystem.setSelectedRobot(robotId);
        if (this.onRobotSelected) {
          this.onRobotSelected(robotId);
        }
        return;
      }
    }

    if (this.onRobotSelected) this.onRobotSelected(null);
    this.pathSystem.setSelectedRobot(null);
  };

  public onResize = (): void => {
    if (!this.container) return;
    const width = this.container.clientWidth;
    const height = this.container.clientHeight;
    if (!width || !height) return;

    this.renderer.setSize(width, height);
    this.cameraManager.resize(width, height);
  };

  public getFPS(): number {
    return this.fpsCounter;
  }

  public start(): void {
    if (this.animationFrameId !== null) return;
    this.animate();
  }

  public stop(): void {
    if (this.animationFrameId !== null) {
      cancelAnimationFrame(this.animationFrameId);
      this.animationFrameId = null;
    }
  }

  public dispose(): void {
    this.stop();
    this.resizeObserver.disconnect();
    this.cameraManager.dispose();
    this.robotSystem.updateRobots([]);
    disposeSceneObjects(this.scene);
    if (this.renderer.domElement) {
      this.renderer.domElement.removeEventListener('pointerdown', this.onPointerDown);
      if (this.renderer.domElement.parentElement) {
        this.renderer.domElement.parentElement.removeChild(this.renderer.domElement);
      }
    }
    this.renderer.dispose();
    this.renderer.forceContextLoss();
  }

  private animate = (): void => {
    this.animationFrameId = requestAnimationFrame(this.animate);

    const now = performance.now();
    const delta = (now - this.lastTime) / 1000;
    this.lastTime = now;

    this.frameCount++;
    if (now - this.lastFpsUpdate >= 1000) {
      this.fpsCounter = Math.round((this.frameCount * 1000) / (now - this.lastFpsUpdate));
      this.frameCount = 0;
      this.lastFpsUpdate = now;
    }

    this.robotSystem.update(delta);
    this.pathSystem.update(delta);
    this.taskSystem.update(delta);
    this.cameraManager.update(delta);

    this.renderer.render(this.scene, this.cameraManager.camera);
  };
}
