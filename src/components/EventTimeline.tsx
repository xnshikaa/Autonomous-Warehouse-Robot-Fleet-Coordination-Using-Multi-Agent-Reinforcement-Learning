import { useMemo, useState } from 'react';
import type { FleetEvent } from '../api/fleetClient';
import { describeEvent, EventCategory } from '../api/eventText';

const FILTERS: { key: 'all' | EventCategory; label: string }[] = [
  { key: 'all', label: 'All' }, { key: 'task', label: 'Tasks' }, { key: 'robot', label: 'Robots' }, { key: 'safety', label: 'Safety' },
];
const PAGE = 12;

export function EventTimeline({ events }: { events: FleetEvent[] }) {
  const [filter, setFilter] = useState<'all' | EventCategory>('all');
  const [limit, setLimit] = useState(PAGE);
  const entries = useMemo(() => events.map(describeEvent).filter((e): e is NonNullable<typeof e> => e !== null), [events]);
  const filtered = entries.filter(e => filter === 'all' || e.category === filter || (filter === 'task' && e.category === 'episode'));
  const visible = filtered.slice(-limit).reverse();          // newest first, real order preserved

  return (
    <section className="side-panel" aria-labelledby="events-heading" data-testid="event-timeline">
      <div className="panel-title-row">
        <h2 id="events-heading">What just happened</h2>
        <div className="chip-row" role="group" aria-label="Filter events">
          {FILTERS.map(f => (
            <button key={f.key} type="button" className={`chip ${filter === f.key ? 'selected' : ''}`}
              aria-pressed={filter === f.key} onClick={() => { setFilter(f.key); setLimit(PAGE); }}>{f.label}</button>))}
        </div>
      </div>
      {visible.length === 0
        ? <p className="muted">{events.length === 0 ? 'Events appear here once the simulation starts.' : 'No events of this kind yet.'}</p>
        : <ol className="timeline" aria-live="polite">
            {visible.map(e => (
              <li key={e.id} className={`timeline-item ${e.category} ${e.tone}`}>
                <span className="timeline-step" title={`simulation step ${e.t}`}>Step {e.t}</span>
                <span>{e.text}</span>
              </li>))}
          </ol>}
      {filtered.length > limit && (
        <button type="button" className="link-button" onClick={() => setLimit(l => l + 40)}>
          Show older events ({filtered.length - limit} more)
        </button>)}
    </section>
  );
}
