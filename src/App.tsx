import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Boxes, Camera, Crosshair, Eye, Grid3x3, Layers, LocateFixed, Map as MapIcon, Pause, Play, RotateCcw, Tag, Wifi, WifiOff, X,
} from 'lucide-react';
import { TwinCanvas } from './components/TwinCanvas';
import { TasksPanel } from './components/TasksPanel';
import { EventTimeline } from './components/EventTimeline';
import { Algorithm, ClientSnapshot, FleetClient, FleetFrame, FleetLayout, FleetRobot, PolicyInfo } from './api/fleetClient';
import { robotLabel, taskLabel } from './api/eventText';
import { Pick, TwinScene, preferLowQuality } from './twin/TwinScene';
import type { CameraView } from './twin/TwinCamera';
import type { RouteMode } from './twin/RouteSystem';
import { ROBOT_ACCENTS } from './twin/coords';
import { rackBlocks } from './twin/RackSystem';
import { LIGHT_COLORS } from './twin/RobotModel';
import './twin.css';

const fmt = (v: number | null | undefined, d = 0) => (v == null ? '—' : v.toFixed(d));
const pct = (v: number | null | undefined) => (v == null ? '—' : `${(v * 100).toFixed(1)}%`);
const SPEEDS = [1, 2, 4, 8, 16];
const ALGORITHMS: Algorithm[] = ['QMIX', 'IQL', 'Rule-Based'];
const ALGORITHM_TEXT: Record<Algorithm, string> = {
  QMIX: 'QMIX (cooperative multi-agent RL)',
  IQL: 'IQL (independent RL agents, comparison)',
  'Rule-Based': 'Rule-based planner (reference baseline)',
};
const STATUS_LABEL: Record<FleetFrame['status'], string> = {
  ready: 'Ready', running: 'Running', paused: 'Paused', finished: 'Completed', error: 'Error',
};
const MOVES = ['Up', 'Down', 'Left', 'Right', 'Wait'];
const BLOCK_TEXT: Record<string, string> = {
  robot_conflict: 'yielded to another robot', swap: 'avoided a head-on swap', occupied: 'next cell occupied',
  corridor: 'kept out of the worker walkway', static: 'kept away from a rack or wall',
};
type Tab = 'tasks' | 'events' | 'inspect' | 'developer';

function policySummary(policy: PolicyInfo, fleetSize: number): string {
  if (policy.algorithm === 'Rule-Based') {
    return 'A hand-written centralised route planner (breadth-first search with reservations). It is a reference baseline, not a learned model.';
  }
  const val = policy.validation?.completion_rate;
  return `A trained ${policy.algorithm} model for exactly ${fleetSize} robots. Each robot decides from its own local view; `
    + `the model was chosen on validation scenarios${val != null ? `, where it completed ${(val * 100).toFixed(1)}% of tasks` : ''}.`;
}

function friendlyError(raw: string | null | undefined, connection: ClientSnapshot['connection'] | undefined): string | null {
  if (!raw) return null;
  if (/No backend URL configured/.test(raw)) return 'This deployment is not connected to a simulation server.';
  if (connection !== 'live') {
    return 'Connecting to the simulation server. The free server sleeps when idle and can take about a minute to wake up; this page keeps retrying.';
  }
  if (/episode finished/i.test(raw)) return 'This episode has finished. Press "New episode" to run another.';
  if (/error state/i.test(raw) || /simulation error/i.test(raw)) return 'The simulation stopped because of a server error. Press Reset to start a new episode.';
  if (/not connected/i.test(raw)) return 'Not connected to the server, so the command was not sent. Reconnecting…';
  return 'The server could not apply that command.';
}

/** Names for places on the floor, shared by the 3D labels, task cards and inspector. */
function useNames(layout: FleetLayout | null) {
  return useMemo(() => {
    const k = (c: readonly number[]) => `${c[0]},${c[1]}`;
    const pickups = new Map((layout?.pickup_stations ?? []).map((c, i) => [k(c), `Pickup P${i + 1}`]));
    const docks = new Map((layout?.docks ?? []).map((c, i) => [k(c), `Dock D${i + 1}`]));
    return {
      pickup: (c: readonly number[]) => pickups.get(k(c)) ?? `cell (${c[0]}, ${c[1]})`,
      dock: (c: readonly number[]) => docks.get(k(c)) ?? `cell (${c[0]}, ${c[1]})`,
      place: (c: readonly number[]) => pickups.get(k(c)) ?? docks.get(k(c)) ?? `cell (${c[0]}, ${c[1]})`,
    };
  }, [layout]);
}

function robotDoing(r: FleetRobot, frame: FleetFrame, names: ReturnType<typeof useNames>): string {
  const task = r.task != null ? frame.state.tasks.find(t => t.id === r.task) : null;
  if (r.phase === 'to_dock' && task) return `Carrying ${taskLabel(task.id)} to ${names.dock(task.dock)}`;
  if (r.phase === 'to_pickup' && task) return `Driving to ${names.pickup(task.pickup)} for ${taskLabel(task.id)}`;
  return 'Idle (no task)';
}

export default function App() {
  const client = useRef<FleetClient | null>(null);
  const scene = useRef<TwinScene | null>(null);
  const [snap, setSnap] = useState<ClientSnapshot | null>(null);
  const [pick, setPick] = useState<Pick | null>(null);
  const [task, setTask] = useState<number | null>(null);
  const [tab, setTab] = useState<Tab>('tasks');
  const [hover, setHover] = useState<{ pick: Pick; x: number; y: number } | null>(null);
  const [view, setView] = useState<CameraView>('overview');
  const [routeMode, setRouteMode] = useState<RouteMode>('selected');
  const [labels, setLabels] = useState(true);
  const [racks, setRacks] = useState(true);
  const [grid, setGrid] = useState(false);
  // ?quality=high|low pins the graphics preset (no automatic lowering); otherwise it is chosen from the device
  const pinnedQuality = useMemo(() => {
    const q = new URLSearchParams(window.location.search).get('quality');
    return q === 'high' || q === 'low' ? q : null;
  }, []);
  const [quality, setQuality] = useState<'high' | 'low'>(() => pinnedQuality ?? (preferLowQuality() ? 'low' : 'high'));
  const [autoLow, setAutoLow] = useState(false);
  const [layersOpen, setLayersOpen] = useState(false);
  const [legendOpen, setLegendOpen] = useState(() => window.innerHeight >= 980 && window.innerWidth >= 1100);
  const stageRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const c = new FleetClient(setSnap);
    client.current = c;
    return () => c.dispose();
  }, []);

  const frame = snap?.frame ?? null;
  const layout = snap?.config?.layout ?? null;
  const names = useNames(layout);
  const live = snap?.connection === 'live';
  const m = frame?.metrics;
  const availability = snap?.config?.availability ?? [];
  const isAvailable = (algorithm: Algorithm, n: number) =>
    availability.some(a => a.algorithm === algorithm && a.fleetSize === n && a.available);
  const reasonFor = (algorithm: Algorithm, n: number) =>
    availability.find(a => a.algorithm === algorithm && a.fleetSize === n)?.reason ?? undefined;
  const send = (cmd: Parameters<FleetClient['send']>[0]) => client.current?.send(cmd);

  const robotId = pick?.kind === 'robot' ? pick.id : null;
  const rawRobot = robotId != null ? frame?.state.robots.find(r => r.id === robotId) ?? null : null;
  const selectedTask = task != null ? frame?.state.tasks.find(t => t.id === task) ?? null : null;

  // selections drive the 3D highlights
  useEffect(() => {
    scene.current?.select({
      robot: robotId ?? (selectedTask?.robot ?? null),
      task,
      pickup: pick?.kind === 'pickup' ? pick.cell : null,
      dock: pick?.kind === 'dock' ? pick.cell : null,
    });
  }, [pick, task, robotId, selectedTask?.robot]);
  useEffect(() => { scene.current?.setRouteMode(routeMode); }, [routeMode]);
  useEffect(() => { scene.current?.setLabels(labels); }, [labels]);
  useEffect(() => { scene.current?.setRacksVisible(racks); }, [racks]);
  useEffect(() => { scene.current?.setGridVisible(grid); }, [grid]);
  // a new session or fleet size can remove the selected robot
  useEffect(() => {
    if (robotId != null && frame && !frame.state.robots.some(r => r.id === robotId)) setPick(null);
    if (task != null && frame && !frame.state.tasks.some(t => t.id === task)) setTask(null);
  }, [frame, robotId, task]);

  const onSceneReady = (s: TwinScene | null) => {
    scene.current = s;
    if (!s) return;
    s.setRouteMode(routeMode); s.setLabels(labels); s.setRacksVisible(racks); s.setGridVisible(grid);
  };
  const onPick = (p: Pick | null) => {
    setPick(p);
    if (p) { setTab('inspect'); if (p.kind !== 'robot') setTask(null); }
  };

  const connectionLabel = !snap ? 'Starting…'
    : { live: 'Connected', connecting: 'Connecting…', reconnecting: 'Reconnecting…', offline: 'Server unavailable' }[snap.connection];
  const rawError = frame?.error ?? snap?.error ?? null;
  const message = friendlyError(rawError, snap?.connection);
  const fleetSize = frame?.fleetSize ?? 5;
  const algorithm = frame?.algorithm ?? 'QMIX';
  const policy = frame?.policy;
  const t = frame?.state.t ?? 0;
  const horizon = frame?.state.horizon ?? 200;
  const learned = frame ? frame.plannedRoutes == null : true;

  const describe = (p: Pick): { title: string; lines: string[] } => {
    if (!frame || !layout) return { title: '', lines: [] };
    const tasks = frame.state.tasks;
    switch (p.kind) {
      case 'robot': {
        const r = frame.state.robots.find(x => x.id === p.id);
        if (!r) return { title: robotLabel(p.id), lines: [] };
        return { title: robotLabel(r.id), lines: [robotDoing(r, frame, names),
          r.blockedReason ? `Safety layer: ${BLOCK_TEXT[r.blockedReason] ?? 'held back'}` : '', r.stuck ? 'Stuck: no progress for 25 steps' : ''].filter(Boolean) };
      }
      case 'pickup': {
        const here = tasks.filter(k => k.pickup[0] === p.cell[0] && k.pickup[1] === p.cell[1]);
        const waiting = here.filter(k => k.status === 'pending').length, coming = here.filter(k => k.status === 'assigned').length;
        return { title: `Pickup P${p.id + 1}`, lines: [`${waiting} item${waiting === 1 ? '' : 's'} waiting for a robot`,
          `${coming} robot${coming === 1 ? '' : 's'} on the way`, `${here.filter(k => ['picked_up', 'delivered'].includes(k.status)).length} picked up this episode`] };
      }
      case 'dock': {
        const here = tasks.filter(k => k.dock[0] === p.cell[0] && k.dock[1] === p.cell[1]);
        const incoming = here.filter(k => k.status === 'picked_up').length;
        return { title: `Dock D${p.id + 1}`, lines: [`${incoming} item${incoming === 1 ? '' : 's'} on the way`,
          `${here.filter(k => k.status === 'delivered').length} delivered here this episode`] };
      }
      case 'rack': {
        const block = rackBlocks(layout).find(b => b.id === p.id);
        const served = layout.pickup_stations.map((c, i) => ({ c, i })).filter(({ c }) =>
          block?.cells.some(s => Math.abs(s[0] - c[0]) + Math.abs(s[1] - c[1]) === 1)).map(({ i }) => `P${i + 1}`);
        return { title: `Rack ${p.id}`, lines: [`Storage racking on ${block?.cells.length ?? 0} cells; robots cannot drive here`,
          served.length ? `Served by pickup stations ${served.join(', ')}` : ''].filter(Boolean) };
      }
      case 'packing':
        return { title: `Packing station ${p.id + 1}`, lines: ['A work area robots cannot enter.', 'The simulation does not model packing work itself.'] };
    }
  };

  const operations: [string, string, string][] = m ? [
    ['Delivered', `${m.delivered} / ${m.tasks}`, 'Items delivered out of all tasks in this episode'],
    ['Completion', pct(m.completion_rate), 'Share of this episode’s tasks delivered so far'],
    ['Avg. delivery', m.avg_delivery_time == null ? '—' : `${fmt(m.avg_delivery_time, 1)} steps`, 'From a task appearing to its delivery'],
    ['Throughput', `${fmt(m.throughput_per_100_steps, 1)} / 100`, 'Deliveries per 100 simulation steps'],
  ] : [];
  const safety: [string, string, string, boolean][] = m ? [
    ['Collisions', fmt(m.physical_collisions), 'Two robots actually in the same cell or passing through each other after a move. Checked on every step.', m.physical_collisions > 0],
    ['Interventions', fmt(m.safety_interventions), 'Unsafe moves the safety layer stopped before they happened (one per robot stopped)', false],
    ['Conflicts', fmt(m.conflict_events), 'Situations where robots wanted the same cell or to swap places', false],
    ['Walkway blocks', fmt(m.corridor_attempts_blocked), 'Attempts to enter the worker-only walkway that were stopped', false],
    ['Waiting steps', fmt(m.wait_steps), 'Steps a robot with a task stood still (chose to wait or was held back)', false],
    ['Stuck', fmt(m.stuck_events), 'A robot with a task made no progress for 25 steps', m.stuck_events > 0],
  ] : [];

  const hoverInfo = hover ? describe(hover.pick) : null;
  const stageRect = stageRef.current?.getBoundingClientRect();
  const inspected = pick ? describe(pick) : null;

  return (
    <main className="twin-app">
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true"><Boxes size={18} /></span>
          <div>
            <h1>Warehouse Fleet Digital Twin</h1>
            <p className="subtitle">Live server-side simulation · {algorithm === 'Rule-Based' ? 'rule-based planner (baseline)' : `robots driven by a trained ${algorithm} policy`}</p>
          </div>
        </div>

        <section className="o-controls" aria-label="Simulation controls">
          <div className="control-fields">
            <label><span>Robots</span>
              <select aria-label="Fleet size" disabled={!live} value={fleetSize}
                onChange={e => {
                  const n = Number(e.target.value);
                  const alg = isAvailable(algorithm, n) ? algorithm : ALGORITHMS.find(a => isAvailable(a, n)) ?? 'Rule-Based';
                  send({ type: 'configure', fleet_size: n, algorithm: alg });
                }}>
                {(snap?.config?.fleetSizes ?? [5, 10, 20]).map(n => <option key={n} value={n}>{n} robots</option>)}
              </select>
            </label>
            <label><span>Controller</span>
              <select aria-label="Algorithm" disabled={!live} value={algorithm}
                onChange={e => send({ type: 'configure', algorithm: e.target.value as Algorithm, fleet_size: fleetSize })}>
                {ALGORITHMS.map(a => (
                  <option key={a} value={a} disabled={!!snap?.config && !isAvailable(a, fleetSize)} title={reasonFor(a, fleetSize)}>
                    {a}{!snap?.config || isAvailable(a, fleetSize) ? '' : ' (unavailable)'}
                  </option>))}
              </select>
            </label>
            <label><span>Speed</span>
              <select aria-label="Speed" disabled={!live} value={frame?.speed ?? 4}
                onChange={e => send({ type: 'set_speed', speed: Number(e.target.value) })}>
                {SPEEDS.map(s => <option key={s} value={s}>{s} steps/s</option>)}
              </select>
            </label>
          </div>
          <div className="transport">
            {frame?.status === 'running'
              ? <button className="primary" disabled={!live} onClick={() => send({ type: 'pause' })}><Pause size={16} /> Pause</button>
              : <button className="primary" disabled={!live || frame?.status === 'finished' || frame?.status === 'error'}
                  onClick={() => send({ type: frame?.status === 'paused' ? 'resume' : 'start' })}>
                  <Play size={16} /> {frame?.status === 'paused' ? 'Resume' : 'Start'}
                </button>}
            <button disabled={!live} onClick={() => send({ type: 'reset' })}>
              <RotateCcw size={16} /> {frame?.status === 'finished' ? 'New episode' : 'Reset'}
            </button>
          </div>
          {frame && (
            <div className="progress-block" data-testid="episode-progress">
              <div className="progress-labels">
                <span>Episode {frame.episode} · <strong>{STATUS_LABEL[frame.status]}</strong></span>
                <span>Step {t} of {horizon}</span>
              </div>
              <div className="progress-track" role="progressbar" aria-valuemin={0} aria-valuemax={horizon} aria-valuenow={t}
                aria-label="Episode progress"><i style={{ width: `${(100 * t) / horizon}%` }} /></div>
            </div>
          )}
        </section>

        <div className="header-signals">
          <span className={`pill ${live ? 'ok' : 'warn'}`} title={snap?.backendUrl || 'no server configured'} data-testid="connection">
            {live ? <Wifi size={13} /> : <WifiOff size={13} />} {connectionLabel}
          </span>
          {frame && <span className={`pill status-${frame.status}`} data-testid="run-summary">
            {frame.algorithm} · {frame.fleetSize} robots · {STATUS_LABEL[frame.status]}
          </span>}
        </div>
      </header>

      {snap?.notice && (
        <div className="notice-banner" role="status">
          {snap.notice} <button type="button" onClick={() => client.current?.dismissNotice()}>Dismiss</button>
        </div>
      )}

      <div className="twin-body">
        <section className="stage o-stage" aria-label="3D warehouse" ref={stageRef}>
          {layout && <TwinCanvas layout={layout} client={client.current} frame={frame} events={snap?.eventLog ?? []} quality={quality}
            onReady={onSceneReady} onPick={onPick} onView={setView} autoQuality={!pinnedQuality} onAutoLow={() => { setQuality('low'); setAutoLow(true); }}
            onHover={(p, x, y) => setHover(p ? { pick: p, x, y } : null)} />}

          <div className="stage-toolbar" role="toolbar" aria-label="Camera">
            <button type="button" className={view === 'overview' ? 'on' : ''} onClick={() => scene.current?.view('overview')} title="Whole warehouse at an angle"><Camera size={15} /> Overview</button>
            <button type="button" className={view === 'top' ? 'on' : ''} onClick={() => scene.current?.view('top')} title="Straight down, like a floor plan"><MapIcon size={15} /> Top-down</button>
            <button type="button" className={view === 'follow' ? 'on' : ''} disabled={robotId == null} onClick={() => scene.current?.view('follow')}
              title={robotId == null ? 'Select a robot first' : 'Keep the selected robot in view'}><LocateFixed size={15} /> Follow</button>
            <button type="button" className={view === 'inspect' ? 'on' : ''} disabled={robotId == null} onClick={() => scene.current?.view('inspect')}
              title={robotId == null ? 'Select a robot first' : 'Close-up of the selected robot'}><Eye size={15} /> Inspect</button>
            <button type="button" onClick={() => scene.current?.view('reset')} title="Back to the overview"><Crosshair size={15} /> Reset view</button>
          </div>

          <div className="stage-layers">
            <button type="button" aria-expanded={layersOpen} onClick={() => setLayersOpen(o => !o)}><Layers size={15} /> Layers</button>
            {layersOpen && (
              <div className="layers-panel" role="group" aria-label="Display layers">
                <label>Routes
                  <select aria-label="Routes" value={routeMode} onChange={e => setRouteMode(e.target.value as RouteMode)}>
                    <option value="off">Hidden</option>
                    <option value="selected">Selected robot</option>
                    <option value="all">All robots</option>
                  </select>
                </label>
                <label className="check"><input type="checkbox" checked={labels} onChange={e => setLabels(e.target.checked)} /> <Tag size={14} /> Robot labels</label>
                <label className="check"><input type="checkbox" checked={racks} onChange={e => setRacks(e.target.checked)} /> <Boxes size={14} /> Racks and stock</label>
                <label className="check"><input type="checkbox" checked={grid} onChange={e => setGrid(e.target.checked)} /> <Grid3x3 size={14} /> Simulation grid</label>
                <label>Graphics
                  <select aria-label="Graphics quality" value={quality} onChange={e => { setQuality(e.target.value as 'high' | 'low'); setAutoLow(false); }}>
                    <option value="high">High (shadows, full stock)</option>
                    <option value="low">Light (faster)</option>
                  </select>
                </label>
                {autoLow && <p className="muted small">Switched to light graphics because the device could not keep motion smooth.</p>}
              </div>)}
          </div>

          <div className={`stage-legend ${legendOpen ? '' : 'closed'}`}>
            <button type="button" className="legend-toggle" aria-expanded={legendOpen} onClick={() => setLegendOpen(o => !o)}>Legend</button>
            {legendOpen && <ul>
              <li><i style={{ background: LIGHT_COLORS.to_pickup }} /> Going to pickup</li>
              <li><i style={{ background: LIGHT_COLORS.carrying }} /> Carrying to dock</li>
              <li><i style={{ background: LIGHT_COLORS.idle }} /> Idle</li>
              <li><i style={{ background: LIGHT_COLORS.blocked }} /> Held back / stuck</li>
              <li><i className="sq amber" /> Pickup with work</li>
              <li><i className="sq teal" /> Dock expecting item</li>
              <li><i className="sq green" /> Worker walkway (cross at stripes)</li>
              {routeMode !== 'off' && <>
                <li><i className="line" /> Driven trail</li>
                <li><i className="sq frame" /> Robot’s current target</li>
                {!learned ? <li><i className="chev" /> Planned route (from the planner)</li>
                  : <li className="note">{algorithm} decides one step at a time, so it has no planned route to show.</li>}
              </>}
            </ul>}
          </div>

          {hover && hoverInfo && stageRect && (
            <div className="hover-tip" role="tooltip" style={{
              left: Math.min(hover.x - stageRect.left + 14, stageRect.width - 230), top: Math.max(8, hover.y - stageRect.top - 10),
            }}>
              <strong>{hoverInfo.title}</strong>
              {hoverInfo.lines.map(l => <span key={l}>{l}</span>)}
            </div>)}

          {pick?.kind === 'robot' && rawRobot && frame && (
            <div className="selection-card" data-testid="selection-card">
              <i className="accent" style={{ background: ROBOT_ACCENTS[rawRobot.id % ROBOT_ACCENTS.length] }} />
              <div>
                <strong>{robotLabel(rawRobot.id)}</strong>
                <span>{robotDoing(rawRobot, frame, names)}</span>
              </div>
              <button type="button" onClick={() => scene.current?.view('follow')}>Follow</button>
              <button type="button" aria-label="Clear selection" onClick={() => { setPick(null); scene.current?.stopFollowing(); }}><X size={15} /></button>
            </div>)}

          {!frame && (
            <div className="stale-overlay" role="status" data-testid="no-state">
              <div><div className="spinner" aria-hidden="true" />{message ?? 'Connecting to the simulation server…'}</div>
            </div>)}
          {frame && !live && <div className="stale-overlay soft" role="status">
            {message ?? 'Reconnecting…'} The view shows the last state received and is not live.
          </div>}
        </section>

        <aside className="rail">
          {policy && (
            <div className="policy-card" data-testid="policy-info">
              <span className="eyebrow">Active controller</span>
              <strong>{ALGORITHM_TEXT[policy.algorithm]}</strong>
              <p>{policySummary(policy, fleetSize)}</p>
            </div>)}
          {message && live && <p role="alert" className="alert">{message}</p>}

          <section className="kpis" aria-label="Live statistics">
            {!m && <p className="muted">Live statistics appear once the page is connected to the simulation.</p>}
            <dl className="kpi-grid" data-testid="kpis">
              {operations.map(([label, value, help]) => <div key={label} title={help}><dt>{label}</dt><dd>{value}</dd></div>)}
            </dl>
            {m && <dl className="kpi-grid safety" data-testid="safety-kpis">
              {safety.map(([label, value, help, alarm]) => (
                <div key={label} className={alarm ? 'alarm' : ''} title={help}><dt>{label}</dt><dd>{value}</dd></div>))}
            </dl>}
          </section>

          <div className="rail-tabs" role="tablist" aria-label="Panels">
            {([['tasks', 'Tasks'], ['events', 'Events'], ['inspect', 'Inspect'], ['developer', 'Developer']] as [Tab, string][]).map(([k, label]) => (
              <button key={k} type="button" role="tab" aria-selected={tab === k} className={tab === k ? 'on' : ''} onClick={() => setTab(k)}>{label}</button>))}
          </div>

          <div className="rail-panel" hidden={tab !== 'tasks'}>
            <TasksPanel tasks={frame?.state.tasks ?? []} scheduled={frame?.state.scheduledTasks ?? 0} layout={layout} now={t}
              selected={task} onSelect={id => { setTask(id); if (id != null) setPick(null); }} />
          </div>
          <div className="rail-panel" hidden={tab !== 'events'}>
            <EventTimeline events={snap?.eventLog ?? []} />
          </div>
          <div className="rail-panel" hidden={tab !== 'inspect'}>
            <section className="inspect" aria-labelledby="inspect-heading">
              <h2 id="inspect-heading">Inspect</h2>
              <p className="muted">Click a robot, pickup station, dock, rack or packing station in the 3D view, or choose a robot here.</p>
              <select aria-label="Select robot" value={robotId ?? ''} onChange={e => setPick(e.target.value === '' ? null : { kind: 'robot', id: Number(e.target.value) })}>
                <option value="">Choose a robot</option>
                {frame?.state.robots.map(r => <option key={r.id} value={r.id}>{robotLabel(r.id)}</option>)}
              </select>
              {rawRobot && frame && <dl className="robot-details">
                <div><dt>Doing</dt><dd>{robotDoing(rawRobot, frame, names)}</dd></div>
                <div><dt>Task</dt><dd>{rawRobot.task == null ? 'none' : taskLabel(rawRobot.task)}{rawRobot.carrying ? ' (carrying)' : ''}</dd></div>
                <div><dt>Position</dt><dd>cell ({rawRobot.x}, {rawRobot.y})</dd></div>
                <div><dt>Heading to</dt><dd>{rawRobot.task == null ? '—' : names.place(rawRobot.target)}</dd></div>
                <div><dt>Last move</dt><dd>{rawRobot.lastExecuted == null ? '—' : MOVES[rawRobot.lastExecuted]}{rawRobot.lastAction != null && rawRobot.lastAction !== rawRobot.lastExecuted ? ` (asked: ${MOVES[rawRobot.lastAction]})` : ''}</dd></div>
                <div><dt>Safety layer</dt><dd>{rawRobot.blockedReason ? BLOCK_TEXT[rawRobot.blockedReason] ?? 'held back' : 'no intervention'}</dd></div>
                <div><dt>Stuck</dt><dd>{rawRobot.stuck ? 'yes' : 'no'}</dd></div>
              </dl>}
              {rawRobot && <div className="button-row">
                <button type="button" onClick={() => scene.current?.view('follow')}><LocateFixed size={15} /> Follow with camera</button>
                <button type="button" onClick={() => scene.current?.view('inspect')}><Eye size={15} /> Close-up</button>
                <button type="button" onClick={() => scene.current?.view('reset')}>Back to overview</button>
              </div>}
              {pick && pick.kind !== 'robot' && inspected && <div className="place-card">
                <strong>{inspected.title}</strong>
                <ul>{inspected.lines.map(l => <li key={l}>{l}</li>)}</ul>
              </div>}
            </section>
          </div>
          <div className="rail-panel" hidden={tab !== 'developer'} data-testid="technical-details">
            <section className="tech" aria-labelledby="dev-heading">
              <h2 id="dev-heading">Developer details</h2>
              <dl className="tech-list">
                <div><dt>Server</dt><dd>{snap?.backendUrl || 'not configured'} ({snap?.connection ?? '—'})</dd></div>
                {frame && <>
                  <div><dt>Session</dt><dd data-testid="session-id">{frame.sessionId}</dd></div>
                  <div><dt>Scenario</dt><dd>{frame.scenario.split} #{frame.scenario.index} · {frame.envVersion}</dd></div>
                  <div><dt>Decision time</dt><dd>{fmt(frame.decisionMs, 2)} ms per step</dd></div>
                  <div><dt>Planned routes</dt><dd>{frame.plannedRoutes == null ? 'none (learned policy)' : `${Object.values(frame.plannedRoutes).filter(r => r.length).length} robots`}</dd></div>
                </>}
                {policy?.checkpoint && <>
                  <div><dt>Checkpoint</dt><dd data-testid="checkpoint-file">{policy.checkpoint}</dd></div>
                  <div><dt>sha256</dt><dd>{policy.sha256}</dd></div>
                  <div><dt>Trained for</dt><dd>N={policy.trainedFleetSize ?? '?'} · {policy.envVersion ?? ''}</dd></div>
                  <div><dt>Training run</dt><dd>{policy.runId} · seed {policy.trainingSeed} · episode {policy.episode}</dd></div>
                </>}
                {m && <div><dt>Interventions</dt><dd>{Object.entries(m.interventions).map(([k, v]) => `${k.replace('_', ' ')} ${v}`).join(' · ')}</dd></div>}
                {m && <div><dt>Waiting split</dt><dd>chose to wait {m.voluntary_wait_steps} · held back {m.blocked_steps}</dd></div>}
                <div><dt>Graphics</dt><dd>{quality}{autoLow ? ' (lowered automatically)' : ''}</dd></div>
                {rawError && <div><dt>Last error</dt><dd>{rawError}</dd></div>}
              </dl>
              <h3 className="sub-heading">Raw event log ({snap?.eventLog.length ?? 0})</h3>
              <pre className="raw-log">{(snap?.eventLog ?? []).slice(-80).map(e => JSON.stringify(e)).join('\n')}</pre>
            </section>
          </div>
        </aside>
      </div>
    </main>
  );
}
