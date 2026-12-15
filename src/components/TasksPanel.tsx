import { useMemo, useState } from 'react';
import { CheckCircle2, CircleAlert, Clock3, PackageCheck, Truck } from 'lucide-react';
import type { FleetLayout, FleetTask } from '../api/fleetClient';
import { robotLabel, taskLabel } from '../api/eventText';

type Group = 'active' | 'waiting' | 'completed' | 'failed';

const STATUS_TEXT: Record<FleetTask['status'], string> = {
  pending: 'Waiting for robot', assigned: 'To pickup', picked_up: 'Carrying', delivered: 'Delivered', failed: 'Failed',
};
const STAGES = ['Queued', 'Assigned', 'Picked up', 'Delivered'] as const;
const stageIndex = (t: FleetTask) =>
  ({ pending: 0, assigned: 1, picked_up: 2, delivered: 3, failed: t.pickupStep != null ? 2 : t.assignedStep != null ? 1 : 0 })[t.status];

const GROUPS: { key: Group; label: string; empty: string }[] = [
  { key: 'active', label: 'Active', empty: 'No robot is working on a task right now.' },
  { key: 'waiting', label: 'Waiting', empty: 'No task is waiting for a robot.' },
  { key: 'completed', label: 'Completed', empty: 'Nothing delivered yet.' },
  { key: 'failed', label: 'Failed', empty: 'No failed tasks.' },
];

const groupOf = (t: FleetTask): Group =>
  t.status === 'assigned' || t.status === 'picked_up' ? 'active'
    : t.status === 'pending' ? 'waiting' : t.status === 'delivered' ? 'completed' : 'failed';

interface Props {
  tasks: FleetTask[]; scheduled: number; layout: FleetLayout | null; now: number;
  selected?: number | null; onSelect?: (task: number | null) => void;
}

export function TasksPanel({ tasks, scheduled, layout, now, selected = null, onSelect }: Props) {
  const [group, setGroup] = useState<Group>('active');
  const names = useMemo(() => {
    const key = (c: [number, number]) => `${c[0]},${c[1]}`;
    const pickups = new Map((layout?.pickup_stations ?? []).map((c, i) => [key(c), `Pickup P${i + 1}`]));
    const docks = new Map((layout?.docks ?? []).map((c, i) => [key(c), `Dock D${i + 1}`]));
    return {
      pickup: (c: [number, number]) => pickups.get(key(c)) ?? `Pickup (${c.join(', ')})`,
      dock: (c: [number, number]) => docks.get(key(c)) ?? `Dock (${c.join(', ')})`,
    };
  }, [layout]);

  const counts = useMemo(() => {
    const c: Record<Group, number> = { active: 0, waiting: 0, completed: 0, failed: 0 };
    tasks.forEach(t => { c[groupOf(t)] += 1; });
    return c;
  }, [tasks]);
  const carrying = tasks.filter(t => t.status === 'picked_up').length;
  const total = tasks.length + scheduled;

  const shown = tasks
    .filter(t => groupOf(t) === group)
    .sort((a, b) => group === 'completed'
      ? (b.deliveredStep ?? 0) - (a.deliveredStep ?? 0)
      : (a.status === 'picked_up' ? 0 : 1) - (b.status === 'picked_up' ? 0 : 1) || a.id - b.id);

  return (
    <section className="tasks-panel o-tasks" aria-labelledby="tasks-heading" data-testid="tasks-panel">
      <header className="tasks-header">
        <div>
          <h2 id="tasks-heading">Delivery tasks</h2>
          <p className="muted">Each task is one item to carry from a pickup station to a dock. A shared dispatcher assigns the
            nearest free robot; the selected controller drives it. Select a task to light up its stations in 3D.</p>
        </div>
        <dl className="task-totals" data-testid="task-counts">
          <div><dt>Delivered</dt><dd>{counts.completed}<small> / {total}</small></dd></div>
          <div><dt>Carrying</dt><dd>{carrying}</dd></div>
          <div><dt>Waiting</dt><dd>{counts.waiting}</dd></div>
          <div><dt>Upcoming</dt><dd>{scheduled}</dd></div>
        </dl>
      </header>

      <div className="task-tabs" role="tablist" aria-label="Task groups">
        {GROUPS.map(g => (
          <button key={g.key} role="tab" type="button" aria-selected={group === g.key}
            className={`task-tab ${g.key} ${group === g.key ? 'selected' : ''}`} onClick={() => setGroup(g.key)}>
            {g.label} <span className="count">{counts[g.key]}</span>
          </button>))}
      </div>

      <ul className="task-cards" role="tabpanel">
        {shown.length === 0 && (
          <li className="task-empty">{GROUPS.find(g => g.key === group)!.empty}
            {group === 'waiting' && scheduled > 0 && ` ${scheduled} more will arrive during the episode.`}
          </li>)}
        {shown.map(t => {
          const stage = stageIndex(t);
          const age = (t.deliveredStep ?? now) - t.releaseStep;
          return (
            <li key={t.id} className={`task-card ${t.status} ${selected === t.id ? 'selected' : ''}`} data-testid="task-card"
              tabIndex={0} aria-pressed={selected === t.id} role="button" aria-label={`${taskLabel(t.id)}: ${STATUS_TEXT[t.status]}`}
              onClick={() => onSelect?.(selected === t.id ? null : t.id)}
              onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onSelect?.(selected === t.id ? null : t.id); } }}>
              <div className="task-card-top">
                <span className="task-id">{taskLabel(t.id)}</span>
                <span className={`badge ${t.status}`}>
                  {t.status === 'picked_up' ? <Truck size={13} /> : t.status === 'delivered' ? <CheckCircle2 size={13} />
                    : t.status === 'failed' ? <CircleAlert size={13} /> : <Clock3 size={13} />}
                  {STATUS_TEXT[t.status]}
                </span>
                <span className="task-robot">{t.robot == null ? 'No robot yet' : robotLabel(t.robot)}</span>
              </div>
              <div className="task-route">
                <span title={`grid cell (${t.pickup.join(', ')})`}>{names.pickup(t.pickup)}</span>
                <span className="route-line" aria-hidden="true"><i style={{ width: `${(stage / 3) * 100}%` }} /></span>
                <span title={`grid cell (${t.dock.join(', ')})`}><PackageCheck size={13} /> {names.dock(t.dock)}</span>
              </div>
              <ol className="task-stages" aria-label={`Progress: ${STAGES[stage]}`}>
                {STAGES.map((s, i) => (
                  <li key={s} className={i < stage || (i === stage && t.status === 'delivered') ? 'done'
                    : i === stage ? (t.status === 'failed' ? 'failed' : 'current') : ''}>{s}</li>))}
              </ol>
              <p className="task-meta">
                {t.status === 'delivered' ? `Delivered ${age} steps after it was released`
                  : t.status === 'failed' ? `Not delivered before the episode ended`
                  : `Open for ${age} steps`}
              </p>
            </li>);
        })}
      </ul>
    </section>
  );
}
