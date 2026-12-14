/**
 * Converts a backend frame into the WarehouseState consumed by the existing Three.js systems.
 * Pure mapping: every position, status and metric comes from the backend frame.
 */
import type { FleetFrame, FleetLayout } from './fleetClient';
import type { RobotState, RobotStatus, ShelfState, TaskState, WarehouseState, Action } from '../types/warehouse';

const robotId = (id: number) => `R${String(id + 1).padStart(2, '0')}`;
const taskId = (id: number) => `T${String(id + 1).padStart(3, '0')}`;
const HEADINGS: Record<number, number> = { 0: Math.PI, 1: 0, 2: -Math.PI / 2, 3: Math.PI / 2 };

export function shelvesFromLayout(layout: FleetLayout): ShelfState[] {
  return layout.shelves.map(([x, y]) => ({ id: `S${x}-${y}`, gridPos: [x, y], levels: 3, aisleId: `A${x}` }));
}

function robotStatus(r: FleetFrame['state']['robots'][number]): RobotStatus {
  if (r.blockedReason) return 'WARNING';
  if (r.phase === 'idle') return 'IDLE';
  if (r.phase === 'to_dock') return 'DELIVERING';
  return 'MOVING';
}

function taskStatus(s: FleetFrame['state']['tasks'][number]['status']): TaskState['status'] {
  return ({ pending: 'UNASSIGNED', assigned: 'ASSIGNED', picked_up: 'IN_PROGRESS', delivered: 'COMPLETED',
    failed: 'COMPLETED' } as const)[s];
}

export function frameToWarehouseState(frame: FleetFrame, layout: FleetLayout, tickSeconds: number): WarehouseState {
  const s = frame.state;
  const robots: RobotState[] = s.robots.map(r => ({
    id: robotId(r.id),
    position: [r.x, r.y],
    targetPosition: r.target,
    rotation: r.lastExecuted != null && r.lastExecuted in HEADINGS ? HEADINGS[r.lastExecuted] : null,
    status: robotStatus(r),
    taskId: r.task == null ? undefined : taskId(r.task),
    hasCargo: r.carrying,
    battery: null,
    path: [],
    pathSource: 'UNKNOWN',
    safetyAlert: r.blockedReason === 'corridor',
    lastRequestedAction: (r.lastAction != null && r.lastAction < 4 ? r.lastAction : undefined) as Action | undefined,
    lastExecutedAction: r.lastExecuted == null ? 'NO_OP' : (r.lastExecuted as Action),
    actionOverridden: Boolean(r.blockedReason),
    blockedReason: r.blockedReason,
    lastSuccessfulMove: null,
  }));
  const tasks: TaskState[] = s.tasks
    .filter(t => t.status !== 'delivered' && t.status !== 'failed')
    .map(t => ({
      id: taskId(t.id), pickupPos: t.pickup, deliveryPos: t.dock,
      assignedRobotId: t.robot == null ? undefined : robotId(t.robot), status: taskStatus(t.status),
      createdTimestep: t.releaseStep, pickupTimestep: t.pickupStep,
      completedTimestep: t.deliveredStep ?? undefined,
    }));
  const m = frame.metrics;
  return {
    timestep: s.t,
    episode: frame.episode,
    streamId: frame.sessionId,
    simulationPaused: frame.status !== 'running',
    simulationFinished: frame.status === 'finished',
    algorithm: frame.algorithm,
    controllerType: frame.algorithm === 'Rule-Based' ? 'RULE_BASED' : 'RL_BACKEND',
    config: { gridWidth: layout.width, gridHeight: layout.height, cellSize: 2, updateIntervalSeconds: tickSeconds,
      speedMultiplier: frame.speed },
    layout: {
      human_corridors: { cells: layout.corridor },
      stations: { docks: layout.docks, pickup_stations: layout.pickup_stations, starts: layout.starts, obstacles: layout.obstacles },
    },
    robots,
    shelves: shelvesFromLayout(layout),
    tasks,
    safetyZones: [],
    recentCollisions: [],
    metrics: {
      activeRobots: s.robots.filter(r => r.phase !== 'idle').length, totalRobots: s.robots.length,
      activeTasks: tasks.length, completedTasks: m.delivered, throughputPerHour: null, averageDeliveryTimeSec: null,
      collisionAttempts: m.conflict_events, conflictingProposals: m.conflict_events,
      safetyOverrides: m.safety_interventions, physicalCollisions: m.physical_collisions,
      totalCollisions: m.physical_collisions, collisionCount: m.physical_collisions, blockedConflictGroups: m.conflict_events,
      blockedActionCount: m.blocked_steps, overrideCount: m.safety_interventions, movementSteps: 0,
      idleRobotSteps: m.wait_steps, timestep: s.t, episode: frame.episode, fps: null,
    },
    isDemoMode: false,
    safetyOverrideActive: s.robots.some(r => r.blockedReason === 'corridor'),
    isConnectedToBackend: true,
  };
}
