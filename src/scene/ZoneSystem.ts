import * as THREE from 'three';
import { disposeSceneObjects } from './disposeSceneObjects';
import { GRID_SIZE, CELL_SIZE, gridToWorld } from './gridConfig';

export interface StationLayout {
  docks: [number, number][];
  pickup_stations: [number, number][];
  starts: [number, number][];
  obstacles: [number, number][];
}

/**
 * Floor zones driven entirely by the backend layout: delivery docks, pickup
 * stations, robot home/parking cells, packing tables and the worker corridor.
 */
export class ZoneSystem {
  public group: THREE.Group;
  private stations = new THREE.Group();

  constructor(scene: THREE.Scene) {
    this.group = new THREE.Group();
    this.group.name = 'ZoneSystem';
    this.stations.name = 'Stations';
    this.group.add(this.stations);
    scene.add(this.group);
  }

  public updateStations(layout: StationLayout): void {
    disposeSceneObjects(this.stations);
    this.stations.clear();
    const pad = (cell: [number, number], color: number, opacity: number, size = 0.9) => {
      const mesh = new THREE.Mesh(
        new THREE.PlaneGeometry(CELL_SIZE * size, CELL_SIZE * size),
        new THREE.MeshStandardMaterial({ color, emissive: color, emissiveIntensity: 0.25, transparent: true,
          opacity, roughness: 0.3, metalness: 0.4 }),
      );
      const p = gridToWorld(cell[0], cell[1]);
      mesh.rotation.x = -Math.PI / 2;
      mesh.position.set(p.x, 0.02, p.z);
      this.stations.add(mesh);
    };
    layout.docks.forEach((cell, i) => {
      pad(cell, 0x10b981, 0.85);
      const p = gridToWorld(cell[0], cell[1]);
      this.createZoneSign(`D${i + 1}`, new THREE.Vector3(p.x, 0.03, p.z), 0x10b981, this.stations);
      const conveyor = new THREE.Mesh(new THREE.BoxGeometry(CELL_SIZE * 0.85, 0.4, 0.8),
        new THREE.MeshStandardMaterial({ color: 0x334155, metalness: 0.8, roughness: 0.2 }));
      conveyor.position.set(p.x, 0.2, gridToWorld(cell[0], cell[1] + 1).z - CELL_SIZE * 0.3);
      conveyor.castShadow = true;
      this.stations.add(conveyor);
    });
    layout.pickup_stations.forEach(cell => pad(cell, 0xf59e0b, 0.35, 0.7));
    layout.starts.forEach(cell => {
      const ring = new THREE.Mesh(new THREE.RingGeometry(0.4, 0.7, 20),
        new THREE.MeshBasicMaterial({ color: 0x38bdf8, side: THREE.DoubleSide, transparent: true, opacity: 0.6 }));
      const p = gridToWorld(cell[0], cell[1]);
      ring.rotation.x = -Math.PI / 2;
      ring.position.set(p.x, 0.025, p.z);
      this.stations.add(ring);
    });
    const tableMat = new THREE.MeshStandardMaterial({ color: 0x475569, metalness: 0.5, roughness: 0.5 });
    layout.obstacles.forEach(cell => {
      const table = new THREE.Mesh(new THREE.BoxGeometry(CELL_SIZE * 0.95, 0.9, CELL_SIZE * 0.95), tableMat);
      const p = gridToWorld(cell[0], cell[1]);
      table.position.set(p.x, 0.45, p.z);
      table.castShadow = true;
      table.receiveShadow = true;
      this.stations.add(table);
    });
    const bay = gridToWorld(9, GRID_SIZE - 1);
    this.createHeaderSign('DELIVERY DOCKS', new THREE.Vector3(bay.x, 3.5, bay.z + 1.5), 0x10b981, this.stations);
  }

  /**
   * 3. Human-Worker Safety Zone (Hazard stripes, translucent cage, warning signs)
   */
  public updateCorridor(cells: [number, number][]): void {
    const previous = this.group.getObjectByName('HumanSafetyZone');
    if (previous) {
      disposeSceneObjects(previous);
      this.group.remove(previous);
    }
    if (!cells.length) return;
    const safetyGroup = new THREE.Group();
    safetyGroup.name = 'HumanSafetyZone';

    // Hazard Striped Floor Plane
    const canvas = document.createElement('canvas');
    canvas.width = 512;
    canvas.height = 512;
    const ctx = canvas.getContext('2d')!;

    // Yellow / Dark Grey hazard diagonal stripes
    ctx.fillStyle = '#F59E0B';
    ctx.fillRect(0, 0, 512, 512);

    ctx.fillStyle = '#1E293B';
    ctx.lineWidth = 40;
    for (let i = -512; i < 1024; i += 80) {
      ctx.beginPath();
      ctx.moveTo(i, 0);
      ctx.lineTo(i + 512, 512);
      ctx.lineTo(i + 550, 512);
      ctx.lineTo(i + 38, 0);
      ctx.fill();
    }

    const hazardTexture = new THREE.CanvasTexture(canvas);
    hazardTexture.wrapS = THREE.RepeatWrapping;
    hazardTexture.wrapT = THREE.RepeatWrapping;
    hazardTexture.repeat.set(2, 2);

    const floorMat = new THREE.MeshStandardMaterial({
      map: hazardTexture,
      roughness: 0.5,
      metalness: 0.2,
      transparent: true,
      opacity: 0.75
    });

    const geometry = new THREE.PlaneGeometry(CELL_SIZE, CELL_SIZE);
    for (const cell of cells) {
      const pad = new THREE.Mesh(geometry, floorMat);
      const position = gridToWorld(...cell);
      pad.rotation.x = -Math.PI / 2;
      pad.position.set(position.x, 0.06, position.z);
      safetyGroup.add(pad);
    }
    this.group.add(safetyGroup);
  }

  private createZoneSign(text: string, pos: THREE.Vector3, hexColor: number, parent: THREE.Group = this.group): void {
    const canvas = document.createElement('canvas');
    canvas.width = 128;
    canvas.height = 128;
    const ctx = canvas.getContext('2d')!;

    ctx.fillStyle = 'rgba(15, 23, 42, 0.95)';
    ctx.beginPath();
    ctx.arc(64, 64, 58, 0, Math.PI * 2);
    ctx.fill();

    const colorHexStr = `#${hexColor.toString(16).padStart(6, '0')}`;
    ctx.strokeStyle = colorHexStr;
    ctx.lineWidth = 6;
    ctx.stroke();

    ctx.font = 'bold 36px "JetBrains Mono", monospace';
    ctx.fillStyle = '#FFFFFF';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, 64, 64);

    const texture = new THREE.CanvasTexture(canvas);
    const mat = new THREE.MeshBasicMaterial({ map: texture, transparent: true });
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(1.2, 1.2), mat);
    mesh.rotation.x = -Math.PI / 2;
    mesh.position.copy(pos);
    parent.add(mesh);
  }

  private createHeaderSign(text: string, pos: THREE.Vector3, hexColor: number, parent: THREE.Group = this.group): void {
    const canvas = document.createElement('canvas');
    canvas.width = 512;
    canvas.height = 64;
    const ctx = canvas.getContext('2d')!;

    const colorHexStr = `#${hexColor.toString(16).padStart(6, '0')}`;
    ctx.fillStyle = 'rgba(15, 23, 42, 0.95)';
    ctx.fillRect(0, 0, 512, 64);
    ctx.strokeStyle = colorHexStr;
    ctx.lineWidth = 4;
    ctx.strokeRect(2, 2, 508, 60);

    ctx.font = 'bold 18px "JetBrains Mono", monospace';
    ctx.fillStyle = colorHexStr;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, 256, 32);

    const texture = new THREE.CanvasTexture(canvas);
    const mat = new THREE.MeshStandardMaterial({
      map: texture,
      emissive: hexColor,
      emissiveIntensity: 0.3,
      transparent: true,
      side: THREE.DoubleSide
    });

    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(7.0, 0.875), mat);
    mesh.position.copy(pos);
    parent.add(mesh);
  }
}
