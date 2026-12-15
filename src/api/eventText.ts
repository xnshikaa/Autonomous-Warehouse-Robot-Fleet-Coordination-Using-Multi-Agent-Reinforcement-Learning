/**
 * Turns real environment events into plain-language timeline entries.
 * Nothing is invented: every entry maps 1:1 to an event the backend emitted.
 * Events that cannot be described reliably return null (they stay in the technical log).
 */
import type { FleetEvent } from './fleetClient';

export type EventCategory = 'task' | 'robot' | 'safety' | 'episode';
export type EventTone = 'normal' | 'success' | 'warning' | 'danger';

export interface TimelineEntry {
  id: number;
  t: number;
  category: EventCategory;
  tone: EventTone;
  text: string;
}

export const robotLabel = (id: number) => `R${String(id + 1).padStart(2, '0')}`;
export const taskLabel = (id: number) => `T${id + 1}`;

const BLOCK_REASON: Record<string, (other?: string) => string> = {
  robot_conflict: other => `held back so ${other ?? 'another robot'} could enter the same cell first`,
  swap: other => `stopped instead of swapping places with ${other ?? 'another robot'}`,
  occupied: other => `waited because ${other ?? 'another robot'} was still in the next cell`,
  corridor: () => 'was stopped from entering the worker-only corridor',
  static: () => 'was stopped from driving into a shelf or wall',
};

const FAILED_STAGE: Record<string, string> = {
  pending: 'no robot became free in time',
  assigned: 'the robot did not reach the pickup in time',
  picked_up: 'the item was not delivered in time',
};

export function describeEvent(e: FleetEvent): TimelineEntry | null {
  const robot = e.robot != null ? `Robot ${robotLabel(e.robot)}` : null;
  const task = e.task != null ? `task ${taskLabel(e.task)}` : null;
  const base = { id: e.id, t: e.t };
  switch (e.type) {
    case 'task_released':
      return task ? { ...base, category: 'task', tone: 'normal', text: `New delivery ${task} entered the queue.` } : null;
    case 'task_assigned':
      return robot && task ? { ...base, category: 'task', tone: 'normal', text: `${robot} was assigned ${task} and is heading to its pickup.` } : null;
    case 'picked_up':
      return robot && task ? { ...base, category: 'robot', tone: 'normal', text: `${robot} picked up ${task} and is delivering it.` } : null;
    case 'delivered':
      return robot && task ? { ...base, category: 'task', tone: 'success', text: `${robot} delivered ${task}.` } : null;
    case 'blocked': {
      if (!robot || !e.reason || !BLOCK_REASON[e.reason]) return null;
      const other = e.other != null ? robotLabel(e.other) : undefined;
      return { ...base, category: 'safety', tone: 'warning', text: `Safety layer: ${robot} ${BLOCK_REASON[e.reason](other)}.` };
    }
    case 'stuck':
      return robot ? { ...base, category: 'robot', tone: 'danger', text: `${robot} has made no progress${task ? ` on ${task}` : ''} for 25 steps (stuck).` } : null;
    case 'stalled':
      return { ...base, category: 'episode', tone: 'danger', text: 'No pickups or deliveries for 40 steps while work is waiting (fleet stalled).' };
    case 'task_failed': {
      if (!task) return null;
      const why = e.stage ? FAILED_STAGE[e.stage] : undefined;
      return { ...base, category: 'task', tone: 'danger', text: `${task[0].toUpperCase()}${task.slice(1)} failed${why ? `: ${why}` : ''}.` };
    }
    case 'episode_finished':
      if (e.delivered == null || e.tasks == null) return null;
      return {
        ...base, category: 'episode', tone: e.delivered === e.tasks ? 'success' : 'warning',
        text: e.reason === 'all_delivered'
          ? `Episode complete: all ${e.tasks} deliveries done.`
          : `Episode ended at the time limit: ${e.delivered} of ${e.tasks} deliveries done.`,
      };
    default:
      return null;
  }
}
