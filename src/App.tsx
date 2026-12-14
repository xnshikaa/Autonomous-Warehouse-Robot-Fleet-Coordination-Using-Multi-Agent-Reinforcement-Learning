import { useEffect, useMemo, useRef, useState } from 'react';
import { Camera, Pause, Play, RotateCcw, Wifi, WifiOff } from 'lucide-react';
import { WarehouseCanvas } from './components/WarehouseCanvas';
import { Algorithm, ClientSnapshot, FleetClient, FleetFrame } from './api/fleetClient';
import { frameToWarehouseState } from './api/fleetAdapter';
import { WarehouseSceneController } from './scene/WarehouseSceneController';
import { PathVisibilityMode } from './scene/PathSystem';
import './warehouse-dashboard.css';

const fmt = (v: number | null | undefined, d = 0) => (v == null ? '—' : v.toFixed(d));
const pct = (v: number | null | undefined) => (v == null ? '—' : `${(v * 100).toFixed(1)}%`);
const SPEEDS = [1, 2, 4, 8, 16];
const ALGORITHMS: Algorithm[] = ['QMIX', 'IQL', 'Rule-Based'];
const STATUS_LABEL: Record<FleetFrame['status'], string> = {
  ready: 'Ready', running: 'Running', paused: 'Paused', finished: 'Episode finished', error: 'Error',
};
const robotName = (id: number) => `R${String(id + 1).padStart(2, '0')}`;

export default function App() {
  const client = useRef<FleetClient | null>(null);
  const scene = useRef<WarehouseSceneController | null>(null);
  const [snap, setSnap] = useState<ClientSnapshot | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [following, setFollowing] = useState<string | null>(null);
  const [pathMode, setPathMode] = useState<PathVisibilityMode>('OFF');

  useEffect(() => {
    const c = new FleetClient(setSnap);
    client.current = c;
    return () => c.dispose();
  }, []);

  const frame = snap?.frame ?? null;
  const layout = snap?.config?.layout ?? null;
  const state = useMemo(
    () => (frame && layout ? frameToWarehouseState(frame, layout, 1 / frame.speed) : null),
    [frame, layout],
  );
  const live = snap?.connection === 'live';
  const m = frame?.metrics;
  const availability = snap?.config?.availability ?? [];
  const isAvailable = (algorithm: Algorithm, n: number) =>
    availability.some(a => a.algorithm === algorithm && a.fleetSize === n && a.available);
  const reasonFor = (algorithm: Algorithm, n: number) =>
    availability.find(a => a.algorithm === algorithm && a.fleetSize === n)?.reason ?? undefined;

  const selectedRobot = state?.robots.find(r => r.id === selected);
  const rawRobot = frame?.state.robots.find(r => robotName(r.id) === selected);
  const tasks = frame?.state.tasks ?? [];
  const byStatus = (s: string) => tasks.filter(t => t.status === s).length;
  const send = (cmd: Parameters<FleetClient['send']>[0]) => client.current?.send(cmd);

  const connectionLabel = !snap ? 'Starting…'
    : { live: 'Live backend', connecting: 'Connecting to backend…', reconnecting: 'Reconnecting…', offline: 'Backend offline' }[snap.connection];

  const kpis: [string, string][] = m ? [
    ['Delivered', `${m.delivered} / ${m.tasks}`],
    ['Completion', pct(m.completion_rate)],
    ['Picked up', fmt(m.picked_up)],
    ['Avg. delivery time', m.avg_delivery_time == null ? '—' : `${fmt(m.avg_delivery_time, 1)} steps`],
    ['Throughput / 100 steps', fmt(m.throughput_per_100_steps, 2)],
    ['Avg. path length', m.avg_path_length == null ? '—' : `${fmt(m.avg_path_length, 1)} cells`],
    ['Physical collisions', fmt(m.physical_collisions)],
    ['Safety interventions', fmt(m.safety_interventions)],
    ['Corridor entries blocked', fmt(m.corridor_attempts_blocked)],
    ['Robot conflicts', fmt(m.conflict_events)],
    ['Waiting robot-steps', fmt(m.wait_steps)],
    ['Stuck robot events', fmt(m.stuck_events)],
  ] : [];

  const fleetSize = frame?.fleetSize ?? 5;
  const algorithm = frame?.algorithm ?? 'QMIX';
  const policy = frame?.policy;

  return (
    <main className="control-room">
      <header className="control-header">
        <h1>Autonomous Warehouse Robot Fleet Coordination Using Multi-Agent Reinforcement Learning</h1>
        <div className="header-signals">
          <span className={live ? 'live-signal' : 'warning-signal'} title={snap?.backendUrl || 'no backend configured'} data-testid="connection">
            {live ? <Wifi size={12} style={{ display: 'inline', marginRight: 4 }} /> : <WifiOff size={12} style={{ display: 'inline', marginRight: 4 }} />}
            {connectionLabel}
          </span>
          {frame && <span data-testid="run-summary">{frame.algorithm} · {frame.fleetSize} robots · {STATUS_LABEL[frame.status]}</span>}
        </div>
      </header>

      {snap?.notice && (
        <div className="demo-banner" role="status">
          {snap.notice} <button type="button" onClick={() => client.current?.dismissNotice()}>Dismiss</button>
        </div>
      )}

      <div className="control-layout">
        <section className="warehouse-stage" aria-label="3D warehouse">
          <header className="panel-heading">
            <h2>Warehouse (live backend state)</h2>
            <div className="button-row">
              <button type="button" onClick={() => scene.current?.resetCamera()}><Camera size={16} /> Reset camera</button>
              <button type="button" onClick={() => scene.current?.showOverhead()}>Overhead</button>
              <select aria-label="Executed route visibility" value={pathMode} onChange={e => setPathMode(e.target.value as PathVisibilityMode)}>
                <option value="ALL">All routes</option>
                <option value="SELECTED_ONLY">Selected route</option>
                <option value="OFF">Routes off</option>
              </select>
            </div>
          </header>
          <div className="warehouse-viewport">
            {state && <WarehouseCanvas state={state} pathMode={pathMode} selectedRobot={selectedRobot?.id ?? null}
              onRobotSelect={setSelected} onControllerReady={controller => {
                scene.current = controller;
                if (controller) controller.onFollowChanged = setFollowing;
              }} />}
            {!state && (
              <div className="stale-overlay" role="status" data-testid="no-state">
                {snap?.error ?? 'Connecting to the simulation backend…'}
              </div>
            )}
            {state && !live && <div className="stale-overlay" role="status" style={{ pointerEvents: 'none' }}>
              {snap?.error ?? 'Reconnecting'}. Showing the last state received from the backend.
            </div>}
          </div>
          <div className="warehouse-legend">
            <span><i className="swatch pickup" /> Pickup station</span>
            <span><i className="swatch delivery" /> Delivery dock</span>
            <span><i className="swatch home" /> Robot home</span>
            <span><i className="swatch corridor" /> Worker corridor (robots forbidden)</span>
            <span>Grey blocks: shelves and packing tables</span>
            <span>Drag to orbit · scroll to zoom</span>
          </div>
        </section>

        <aside className="control-sidebar">
          <section className="side-panel">
            <h2>Simulation controls</h2>
            <div className="control-fields">
              <label>Fleet size
                <select aria-label="Fleet size" disabled={!live} value={fleetSize}
                  onChange={e => {
                    const n = Number(e.target.value);
                    const alg = isAvailable(algorithm, n) ? algorithm : ALGORITHMS.find(a => isAvailable(a, n)) ?? 'Rule-Based';
                    send({ type: 'configure', fleet_size: n, algorithm: alg });
                  }}>
                  {(snap?.config?.fleetSizes ?? [5, 10, 20]).map(n => <option key={n} value={n}>{n} robots</option>)}
                </select>
              </label>
              <label>Algorithm
                <select aria-label="Algorithm" disabled={!live} value={algorithm}
                  onChange={e => send({ type: 'configure', algorithm: e.target.value as Algorithm, fleet_size: fleetSize })}>
                  {ALGORITHMS.map(a => (
                    <option key={a} value={a} disabled={!isAvailable(a, fleetSize)} title={reasonFor(a, fleetSize)}>
                      {a}{isAvailable(a, fleetSize) ? '' : ' (unavailable)'}
                    </option>))}
                </select>
              </label>
              <label>Speed
                <select aria-label="Speed" disabled={!live} value={frame?.speed ?? 4}
                  onChange={e => send({ type: 'set_speed', speed: Number(e.target.value) })}>
                  {SPEEDS.map(s => <option key={s} value={s}>{s} steps/s</option>)}
                </select>
              </label>
            </div>
            <div className="button-row transport">
              {frame?.status === 'running'
                ? <button disabled={!live} onClick={() => send({ type: 'pause' })}><Pause size={16} /> Pause</button>
                : <button disabled={!live || frame?.status === 'finished' || frame?.status === 'error'}
                    onClick={() => send({ type: frame?.status === 'paused' ? 'resume' : 'start' })}>
                    <Play size={16} /> {frame?.status === 'paused' ? 'Resume' : 'Start'}
                  </button>}
              <button disabled={!live} onClick={() => send({ type: 'reset' })}>
                <RotateCcw size={16} /> {frame?.status === 'finished' ? 'New episode' : 'Reset'}
              </button>
            </div>
            {policy && (
              <div className="model-status" data-testid="policy-info">
                Active policy: <strong>{policy.algorithm}</strong>
                {policy.checkpoint
                  ? <span>Checkpoint <strong>{policy.checkpoint}</strong> sha256 {policy.sha256} · run {policy.runId} · trained {policy.episode} episodes</span>
                  : <span>{policy.note}</span>}
              </div>
            )}
            {frame && <p className="episode-line">Session {frame.sessionId} · episode {frame.episode} · live scenario #{frame.scenario.index} · step {frame.state.t} / {frame.state.horizon} · decision {fmt(frame.decisionMs, 2)} ms</p>}
            {frame?.error && <p role="alert" className="warning-signal">{frame.error}</p>}
            {snap?.error && live && <p role="alert" className="warning-signal">{snap.error}</p>}
          </section>

          <section className="side-panel">
            <h2>Episode telemetry (from the environment)</h2>
            <dl className="kpi-grid" data-testid="kpis">{kpis.map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}</dl>
            {m && <p className="episode-line">Interventions by type: {Object.entries(m.interventions).map(([k, v]) => `${k.replace('_', ' ')} ${v}`).join(' · ')}. Physical collisions are checked on committed positions; interventions are unsafe moves the safety layer blocked.</p>}
          </section>

          <section className="side-panel">
            <h2>Tasks</h2>
            <p className="episode-line" data-testid="task-counts">
              Scheduled {frame?.state.scheduledTasks ?? 0} · pending {byStatus('pending')} · assigned {byStatus('assigned')} · carrying {byStatus('picked_up')} · delivered {byStatus('delivered')} · failed {byStatus('failed')}
            </p>
            <div className="task-list">
              {tasks.filter(t => t.status !== 'delivered').slice(0, 40).map(t => (
                <div key={t.id} className={`task-row ${t.status}`}>
                  <span>T{t.id + 1}</span><span>{t.status.replace('_', ' ')}</span>
                  <span>{t.robot == null ? '—' : robotName(t.robot)}</span>
                  <span>({t.pickup.join(',')}) → ({t.dock.join(',')})</span>
                </div>))}
            </div>
            {!!frame?.events.length && <details>
              <summary>Recent events</summary>
              <ul className="event-list">{frame.events.slice().reverse().map((e, i) => (
                <li key={i}>step {e.t}: {robotName(e.robot)} {e.type}{e.reason ? ` (${e.reason})` : ''}</li>))}</ul>
            </details>}
          </section>

          <section className="side-panel">
            <h2>Robot inspection</h2>
            {following && <p className="episode-line" role="status">Following {following}</p>}
            <select aria-label="Select robot" value={selected ?? ''} onChange={e => setSelected(e.target.value || null)}>
              <option value="">Select a robot</option>
              {state?.robots.map(r => <option key={r.id}>{r.id}</option>)}
            </select>
            {rawRobot && <dl className="robot-details">
              <div><dt>Grid position</dt><dd>({rawRobot.x}, {rawRobot.y})</dd></div>
              <div><dt>Phase</dt><dd>{rawRobot.phase.replace('_', ' ')}</dd></div>
              <div><dt>Task</dt><dd>{rawRobot.task == null ? 'none' : `T${rawRobot.task + 1}`}</dd></div>
              <div><dt>Target</dt><dd>({rawRobot.target.join(', ')})</dd></div>
              <div><dt>Carrying</dt><dd>{rawRobot.carrying ? 'yes' : 'no'}</dd></div>
              <div><dt>Last action</dt><dd>{rawRobot.lastAction == null ? '—' : ['UP', 'DOWN', 'LEFT', 'RIGHT', 'WAIT'][rawRobot.lastAction]}</dd></div>
              <div><dt>Blocked by safety layer</dt><dd>{rawRobot.blockedReason?.replace('_', ' ') ?? 'no'}</dd></div>
              <div><dt>Stuck</dt><dd>{rawRobot.stuck ? 'yes' : 'no'}</dd></div>
            </dl>}
            {selectedRobot && <div className="button-row">
              <button type="button" onClick={() => scene.current?.focusRobot(selectedRobot.id)}>Follow robot</button>
              <button type="button" onClick={() => scene.current?.stopFollowing()}>Stop following</button>
            </div>}
          </section>
        </aside>
      </div>
    </main>
  );
}
