import * as THREE from 'three';
import { beamTexture, blobTexture, glowRingTexture } from './textures';

/** The accent palette: cyan for live operations, red/orange for alerts and restricted areas. */
export const ACCENT = {
  cyan: new THREE.Color('#22e6f2'),
  cyanDim: new THREE.Color('#1aa9c4'),
  red: new THREE.Color('#ff4d5e'),
  orange: new THREE.Color('#ff8a3d'),
};

/**
 * Shared geometry/textures for glowing floor markers (additive, no depth write) and contact shadows.
 * A marker is a flat glowing ring plus an optional low vertical glow wall that lifts it off the floor.
 */
export class GlowKit {
  readonly ringTex = glowRingTexture();
  readonly beamTex = beamTexture();
  readonly blobTex = blobTexture();
  readonly ringGeo = new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2);
  readonly beamGeo = new THREE.CylinderGeometry(0.5, 0.5, 1, 40, 1, true).translate(0, 0.5, 0);
  readonly blobGeo = new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2);
  readonly blobMat = new THREE.MeshBasicMaterial({ map: this.blobTex, transparent: true, depthWrite: false, opacity: 0.55 });
  private owned: THREE.Material[] = [this.blobMat];

  ringMaterial(color: THREE.Color, opacity = 0.9) {
    const m = new THREE.MeshBasicMaterial({ map: this.ringTex, color, transparent: true, opacity, depthWrite: false,
      blending: THREE.AdditiveBlending, toneMapped: false });
    return m;                                   // owned by the marker: release with disposeMarker()
  }

  beamMaterial(color: THREE.Color, opacity = 0.35) {
    const m = new THREE.MeshBasicMaterial({ map: this.beamTex, color, transparent: true, opacity, depthWrite: false,
      blending: THREE.AdditiveBlending, side: THREE.DoubleSide, toneMapped: false });
    return m;
  }

  /** ring of the given diameter; beamHeight > 0 adds the low glow wall */
  marker(color: THREE.Color, diameter: number, beamHeight = 0, opacity = 0.9) {
    const g = new THREE.Group();
    const ring = new THREE.Mesh(this.ringGeo, this.ringMaterial(color, opacity));
    ring.scale.set(diameter, 1, diameter); ring.position.y = 0.035; ring.renderOrder = 3; ring.name = 'glow-ring';
    g.add(ring);
    if (beamHeight > 0) {
      const beam = new THREE.Mesh(this.beamGeo, this.beamMaterial(color));
      beam.scale.set(diameter * 0.78, beamHeight, diameter * 0.78); beam.renderOrder = 3; beam.name = 'glow-beam';
      g.add(beam);
    }
    return g;
  }

  /** soft dark blob on the floor (contact shadow / ambient occlusion) */
  blob(w: number, d: number, opacity = 0.55) {
    const m = new THREE.Mesh(this.blobGeo, opacity === 0.55 ? this.blobMat : this.own(this.blobMat.clone(), opacity));
    m.scale.set(w, 1, d); m.position.y = 0.006; m.renderOrder = 1; m.name = 'contact-shadow';
    return m;
  }

  private own(m: THREE.MeshBasicMaterial, opacity: number) { m.opacity = opacity; this.owned.push(m); return m; }

  dispose() {
    this.owned.forEach(m => m.dispose());
    [this.ringTex, this.beamTex, this.blobTex, this.ringGeo, this.beamGeo, this.blobGeo].forEach(x => x.dispose());
  }
}

/** Release the materials a marker owns (geometry and textures are shared by the kit). */
export function disposeMarker(marker: THREE.Object3D) {
  marker.traverse(o => { if (o.name === 'glow-ring' || o.name === 'glow-beam') ((o as THREE.Mesh).material as THREE.Material).dispose(); });
}

/** Set colour/opacity on every glowing part of a marker. */
export function tintMarker(marker: THREE.Object3D, color: THREE.Color, ringOpacity: number, beamOpacity = ringOpacity * 0.4) {
  marker.traverse(o => {
    const m = (o as THREE.Mesh).material as THREE.MeshBasicMaterial | undefined;
    if (!m) return;
    m.color.copy(color);
    m.opacity = o.name === 'glow-beam' ? beamOpacity : ringOpacity;
  });
}
