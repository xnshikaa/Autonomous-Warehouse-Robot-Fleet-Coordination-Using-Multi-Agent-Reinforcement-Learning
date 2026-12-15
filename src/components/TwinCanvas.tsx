import { useEffect, useRef, useState } from 'react';
import type { FleetClient, FleetEvent, FleetFrame, FleetLayout } from '../api/fleetClient';
import { Pick, TwinScene } from '../twin/TwinScene';
import type { CameraView } from '../twin/TwinCamera';

interface Props {
  layout: FleetLayout;
  client: FleetClient | null;
  frame: FleetFrame | null;
  events: FleetEvent[];
  quality: 'high' | 'low';
  autoQuality: boolean;
  onReady: (scene: TwinScene | null) => void;
  onHover: (pick: Pick | null, x: number, y: number) => void;
  onPick: (pick: Pick | null) => void;
  onView: (v: CameraView) => void;
  onAutoLow: () => void;
}

/** Hosts the Three.js twin. The scene is built once per layout and fed every backend frame. */
export function TwinCanvas(props: Props) {
  const mount = useRef<HTMLDivElement>(null);
  const scene = useRef<TwinScene | null>(null);
  const cb = useRef(props);
  cb.current = props;
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    if (!mount.current) return;
    let s: TwinScene;
    try {
      s = new TwinScene(mount.current, props.layout, cb.current.quality);
    } catch (e) {
      console.warn('WebGL unavailable', e);
      setFailed(true);
      return;
    }
    scene.current = s;
    s.onHover = (p, x, y) => cb.current.onHover(p, x, y);
    s.onPick = p => cb.current.onPick(p);
    s.onViewChange = v => cb.current.onView(v);
    s.autoQuality = cb.current.autoQuality;
    s.onQualityAutoLowered = () => cb.current.onAutoLow();
    // Read-only hooks for the end-to-end tests: rendered robots and renderer statistics.
    (window as unknown as { __warehouseDebug?: unknown }).__warehouseDebug = {
      robots: () => s.fleet.debug(),
      info: () => s.debugInfo(),
      screenOf: (robot: number) => s.screenOf(robot),
      pickAt: (x: number, y: number) => s.pickAt(x, y),
      footprintAudit: (tol?: number) => s.footprintAudit(tol),
    };
    cb.current.onReady(s);
    if (cb.current.frame) s.applyFrame(cb.current.frame, cb.current.events);
    return () => {
      cb.current.onReady(null);
      scene.current = null;
      s.dispose();
    };
  }, [props.layout.layout_id]);   // eslint-disable-line react-hooks/exhaustive-deps

  // every frame goes straight from the socket to the scene, so no step is skipped by React batching
  useEffect(() => props.client?.onFrame((f, ev) => scene.current?.applyFrame(f, ev)), [props.client]);

  useEffect(() => {
    if (scene.current && scene.current.quality !== props.quality) scene.current.setQuality(props.quality);
  }, [props.quality]);

  return <>
    <div ref={mount} className="twin-mount" />
    {failed && <div className="stale-overlay" role="alert">This browser could not start 3D graphics (WebGL). The live data panels still work.</div>}
  </>;
}
