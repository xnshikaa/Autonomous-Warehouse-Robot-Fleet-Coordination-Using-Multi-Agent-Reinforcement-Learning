import { useEffect, useMemo, useRef, useState } from 'react';
import { Camera, Pause, Play, RotateCcw, Wifi, WifiOff } from 'lucide-react';
import { WarehouseCanvas } from './components/WarehouseCanvas';
import { TasksPanel } from './components/TasksPanel';
import { EventTimeline } from './components/EventTimeline';
import { Algorithm, ClientSnapshot, FleetClient, FleetFrame, PolicyInfo } from './api/fleetClient';
import { frameToWarehouseState } from './api/fleetAdapter';
import { robotLabel } from './api/eventText';
import { WarehouseSceneController } from './scene/WarehouseSceneController';
import { PathVisibilityMode } from './scene/PathSystem';
import './warehouse-dashboard.css';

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
const PHASE_TEXT = { idle: 'Idle, returning home', to_pickup: 'Driving to pickup', to_dock: 'Carrying item to dock' };
const BLOCK_TEXT: Record<string, string> = {
  robot_conflict: 'yielded to another robot', swap: 'avoided a head-on swap', occupied: 'next cell occupied',
  corridor: 'kept out of worker corridor', static: 'kept away from shelf/wall',
};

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
  const rawRobot = frame?.state.robots.find(r => robotLabel(r.id) === selected);
  const send = (cmd: Parameters<FleetClient['send']>[0]) => client.current?.send(cmd);

  const connectionLabel = !snap ? 'Starting…'
    : { live: 'Connected', connecting: 'Connecting…', reconnecting: 'Reconnecting…', offline: 'Server unavailable' }[snap.connection];
  const rawError = frame?.error ?? snap?.error ?? null;
  const message = friendlyError(rawError, snap?.connection);

  const fleetSize = frame?.fleetSize ?? 5;
  const algorithm = frame?.algorithm ?? 'QMIX';
  const policy = frame?.policy;
  const t = frame?.state.t ?? 0;
  const horizon = frame?.state.horizon ?? 200;

  const operations: [string, string, string][] = m ? [
    ['Delivered', `${m.delivered} / ${m.tasks}`, 'Items delivered out of all tasks in this episode'],
    ['Completion', pct(m.completion_rate), 'Share of this episode’s tasks delivered so far'],
    ['Avg. delivery time', m.avg_delivery_time == null ? '—' : `${fmt(m.avg_delivery_time, 1)} steps`, 'From a task appearing to its delivery'],
    ['Throughput', `${fmt(m.throughput_per_100_steps, 1)} / 100 steps`, 'Deliveries per 100 simulation steps'],
  ] : [];
  const safety: [string, string, string, boolean][] = m ? [
    ['Physical collisions', fmt(m.physical_collisions), 'Two robots actually in the same cell or passing through each other after a move. Checked on every step.', m.physical_collisions > 0],
    ['Safety interventions', fmt(m.safety_interventions), 'Unsafe moves the safety layer stopped before they happened (one per robot stopped)', false],
    ['Robot conflicts', fmt(m.conflict_events), 'Situations where robots wanted the same cell or to swap places', false],
    ['Corridor entries blocked', fmt(m.corridor_attempts_blocked), 'Attempts to enter the worker-only corridor that were stopped', false],
    ['Waiting robot-steps', fmt(m.wait_steps), 'Steps a robot with a task stood still (chose to wait or was held back)', false],
    ['Stuck robots', fmt(m.stuck_events), 'A robot with a task made no progress for 25 steps', m.stuck_events > 0],
  ] : [];

  return (
    <main className="control-room">
      <header className="control-header">
        <div>
          <h1>Warehouse Robot Fleet Coordination with Multi-Agent Reinforcement Learning</h1>
          <p className="subtitle">A live simulation: robots pick up items from shelves and deliver them to docks, controlled by a trained QMIX policy running on the server.</p>
        </div>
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

      <div className="control-layout">
        <div className="main-column">
          <section className="warehouse-stage o-stage" aria-label="3D warehouse">
            <header className="panel-heading">
              <h2>Warehouse floor</h2>
              <div className="button-row">
                <button type="button" onClick={() => scene.current?.resetCamera()}><Camera size={16} /> Reset view</button>
                <button type="button" onClick={() => scene.current?.showOverhead()}>Top-down</button>
                <select aria-label="Route display" value={pathMode} onChange={e => setPathMode(e.target.value as PathVisibilityMode)}>
                  <option value="ALL">Show all routes</option>
                  <option value="SELECTED_ONLY">Selected robot’s route</option>
                  <option value="OFF">Hide routes</option>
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
                  <div><div className="spinner" aria-hidden="true" />{message ?? 'Connecting to the simulation server…'}</div>
                </div>
              )}
              {state && !live && <div className="stale-overlay" role="status" style={{ pointerEvents: 'none' }}>
                {message ?? 'Reconnecting…'} The view shows the last state received and is not live.
              </div>}
            </div>
            <div className="warehouse-legend">
              <span><i className="swatch pickup" /> Pickup station</span>
              <span><i className="swatch delivery" /> Delivery dock</span>
              <span><i className="swatch home" /> Robot home</span>
              <span><i className="swatch corridor" /> Worker corridor (no robots)</span>
              <span><i className="swatch shelf" /> Shelves and packing tables</span>
              <span className="muted">Drag to rotate · scroll to zoom · click a robot to inspect it</span>
            </div>
          </section>

          <TasksPanel tasks={frame?.state.tasks ?? []} scheduled={frame?.state.scheduledTasks ?? 0} layout={layout} now={t} />
        </div>

        <aside className="control-sidebar">
          <section className="side-panel o-controls" aria-labelledby="controls-heading">
            <h2 id="controls-heading">Simulation</h2>
            <div className="control-fields">
              <label>Robots
                <select aria-label="Fleet size" disabled={!live} value={fleetSize}
                  onChange={e => {
                    const n = Number(e.target.value);
                    const alg = isAvailable(algorithm, n) ? algorithm : ALGORITHMS.find(a => isAvailable(a, n)) ?? 'Rule-Based';
                    send({ type: 'configure', fleet_size: n, algorithm: alg });
                  }}>
                  {(snap?.config?.fleetSizes ?? [5, 10, 20]).map(n => <option key={n} value={n}>{n} robots</option>)}
                </select>
              </label>
              <label>Controller
                <select aria-label="Algorithm" disabled={!live} value={algorithm}
                  onChange={e => send({ type: 'configure', algorithm: e.target.value as Algorithm, fleet_size: fleetSize })}>
                  {ALGORITHMS.map(a => (
                    <option key={a} value={a} disabled={!!snap?.config && !isAvailable(a, fleetSize)} title={reasonFor(a, fleetSize)}>
                      {a}{!snap?.config || isAvailable(a, fleetSize) ? '' : ' (unavailable)'}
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
            {policy && (
              <div className="policy-card" data-testid="policy-info">
                <span className="eyebrow">Active controller</span>
                <strong>{ALGORITHM_TEXT[policy.algorithm]}</strong>
                <p>{policySummary(policy, fleetSize)}</p>
              </div>
            )}
            {message && live && <p role="alert" className="alert">{message}</p>}
          </section>

          <section className="side-panel" aria-labelledby="ops-heading">
            <h2 id="ops-heading">Operations</h2>
            {!m && <p className="muted">Live statistics appear once the page is connected to the simulation.</p>}
            <dl className="kpi-grid two" data-testid="kpis">
              {operations.map(([label, value, help]) => <div key={label} title={help}><dt>{label}</dt><dd>{value}</dd></div>)}
            </dl>
            {m && <h3 className="sub-heading">Safety</h3>}
            {m && <dl className="kpi-grid two safety" data-testid="safety-kpis">
              {safety.map(([label, value, help, alarm]) => (
                <div key={label} className={alarm ? 'alarm' : ''}><dt>{label}</dt><dd>{value}</dd><p>{help}</p></div>))}
            </dl>}
            {m && <p className="muted small">A safety layer checks every proposed move before it is executed. Interventions mean it stopped an
              unsafe move; physical collisions are counted separately from the robots’ actual positions after each step.</p>}
          </section>

          <EventTimeline events={snap?.eventLog ?? []} />

          <section className="side-panel" aria-labelledby="robot-heading">
            <h2 id="robot-heading">Inspect a robot</h2>
            {following && <p className="muted" role="status">Camera following {following}</p>}
            <select aria-label="Select robot" value={selected ?? ''} onChange={e => setSelected(e.target.value || null)}>
              <option value="">Choose a robot</option>
              {state?.robots.map(r => <option key={r.id}>{r.id}</option>)}
            </select>
            {rawRobot && <dl className="robot-details">
              <div><dt>Doing</dt><dd>{PHASE_TEXT[rawRobot.phase]}</dd></div>
              <div><dt>Task</dt><dd>{rawRobot.task == null ? 'none' : `T${rawRobot.task + 1}`}{rawRobot.carrying ? ' (carrying)' : ''}</dd></div>
              <div><dt>Position</dt><dd>({rawRobot.x}, {rawRobot.y}) → ({rawRobot.target.join(', ')})</dd></div>
              <div><dt>Last move</dt><dd>{rawRobot.lastAction == null ? '—' : ['Up', 'Down', 'Left', 'Right', 'Wait'][rawRobot.lastAction]}</dd></div>
              <div><dt>Safety layer</dt><dd>{rawRobot.blockedReason ? BLOCK_TEXT[rawRobot.blockedReason] ?? 'held back' : 'no intervention'}</dd></div>
              <div><dt>Stuck</dt><dd>{rawRobot.stuck ? 'yes' : 'no'}</dd></div>
            </dl>}
            {selectedRobot && <div className="button-row">
              <button type="button" onClick={() => scene.current?.focusRobot(selectedRobot.id)}>Follow with camera</button>
              <button type="button" onClick={() => scene.current?.stopFollowing()}>Stop following</button>
            </div>}
          </section>

          <details className="side-panel tech" data-testid="technical-details">
            <summary>Technical details</summary>
            <dl className="tech-list">
              <div><dt>Server</dt><dd>{snap?.backendUrl || 'not configured'} ({snap?.connection ?? '—'})</dd></div>
              {frame && <>
                <div><dt>Session</dt><dd data-testid="session-id">{frame.sessionId}</dd></div>
                <div><dt>Scenario</dt><dd>{frame.scenario.split} #{frame.scenario.index} · {frame.envVersion}</dd></div>
                <div><dt>Decision time</dt><dd>{fmt(frame.decisionMs, 2)} ms per step</dd></div>
              </>}
              {policy?.checkpoint && <>
                <div><dt>Checkpoint</dt><dd data-testid="checkpoint-file">{policy.checkpoint}</dd></div>
                <div><dt>sha256</dt><dd>{policy.sha256}</dd></div>
                <div><dt>Trained for</dt><dd>N={policy.trainedFleetSize ?? '?'} · {policy.envVersion ?? ''}</dd></div>
                <div><dt>Training run</dt><dd>{policy.runId} · seed {policy.trainingSeed} · episode {policy.episode}</dd></div>
              </>}
              {m && <div><dt>Interventions by type</dt><dd>{Object.entries(m.interventions).map(([k, v]) => `${k.replace('_', ' ')} ${v}`).join(' · ')}</dd></div>}
              {m && <div><dt>Waiting split</dt><dd>chose to wait {m.voluntary_wait_steps} · held back {m.blocked_steps}</dd></div>}
              {rawError && <div><dt>Last error</dt><dd>{rawError}</dd></div>}
            </dl>
            <details>
              <summary>Raw event log ({snap?.eventLog.length ?? 0})</summary>
              <pre className="raw-log">{(snap?.eventLog ?? []).slice(-80).map(e => JSON.stringify(e)).join('\n')}</pre>
            </details>
          </details>
        </aside>
      </div>
    </main>
  );
}
