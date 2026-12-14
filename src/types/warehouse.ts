/**
 * WAREHOUSE STATE & TELEMETRY BACKEND CONTRACT (MARL / QMIX READY)
 * 
 * Policy Action Space: Discrete(4)
 * 0 = UP    (dx = 0, dy = -1)
 * 1 = DOWN  (dx = 0, dy = +1)
 * 2 = LEFT  (dx = -1, dy = 0)
 * 3 = RIGHT (dx = +1, dy = 0)
 * 
 * NO_OP is an environment execution result when an action is overridden,
 * NOT a 5th neural-network policy action.
 */

export type AlgorithmType = 'QMIX' | 'IQL' | 'Rule-Based' | 'GREEDY_ASTAR' | 'DEMO';

export type ControllerType = 'TEST_CONTROLLER' | 'DEMO_CONTROLLER' | 'RL_BACKEND' | 'RULE_BASED';

export enum Action {
  UP = 0,
  DOWN = 1,
  LEFT = 2,
  RIGHT = 3,
}

export type ExecutedAction = Action | 'NO_OP';

export type ActionDict = Record<string, Action>;

export interface WarehouseConfig {
  gridWidth: number;
  gridHeight: number;
  cellSize: number;
  /** Backend simulation tick interval; absent for local-only simulation state. */
  updateIntervalSeconds?: number;
  /** Current speed multiplier reported by the backend. */
  speedMultiplier?: number;
}

export type RobotStatus = 
  | 'IDLE' 
  | 'MOVING' 
  | 'PICKUP' 
  | 'DELIVERING' 
  | 'CHARGING' 
  | 'WARNING' 
  | 'COLLISION';

export type TaskStatus = 
  | 'UNASSIGNED' 
  | 'ASSIGNED' 
  | 'IN_PROGRESS' 
  | 'COMPLETED';

export type CameraMode = 
  | 'OVERVIEW' 
  | 'TOP_DOWN' 
  | 'ROBOT_FOLLOW' 
  | 'TASK_FOLLOW' 
  | 'FREE_ORBIT';

export interface RobotState {
  id: string; // e.g. "R01", "R02"
  position: [number, number]; // [gridX, gridY]
  targetPosition?: [number, number] | null; // [gridX, gridY]
  rotation: number | null; // angle in radians; null when not measured
  status: RobotStatus;
  taskId?: string;
  hasCargo: boolean;
  battery: number | null; // 0-100; null when not measured
  path: [number, number][]; // array of grid coordinates
  pathSource?: 'BFS_ESTIMATE' | 'POLICY_TRAJECTORY' | 'UNKNOWN';
  safetyAlert: boolean;
  lastRequestedAction?: Action;
  lastExecutedAction?: ExecutedAction;
  actionOverridden?: boolean;
  plannedPath?: [number, number][];
  lastSuccessfulMove?: { from: [number, number]; to: [number, number]; step: number } | null;
  blockedReason?: string | null;
  replanning?: boolean;
  oscillating?: boolean;
}

export interface TaskState {
  id: string;
  pickupPos: [number, number];
  pickupShelfId?: string;
  deliveryPos: [number, number];
  deliveryZoneId?: string;
  assignedRobotId?: string;
  status: TaskStatus;
  createdTimestep?: number;
  completedTimestep?: number;
  pickupTimestep?: number | null;
}

export interface SafetyZoneState {
  id: string;
  name: string;
  bounds: { minX: number; maxX: number; minY: number; maxY: number };
  activeWarning: boolean;
}

export type ConflictEventType = 
  | 'ROBOT_ROBOT_CONFLICT'
  | 'ROBOT_ROBOT_SWAP'
  | 'MULTI_ROBOT_CONFLICT'
  | 'OBSTACLE_BLOCK'
  | 'BOUNDARY_BLOCK';

export interface ConflictEvent {
  id: string;
  type: ConflictEventType;
  robots: string[];
  position: [number, number];
  timestamp: number;
}

export type CollisionEvent = ConflictEvent;

export interface ActionEventTrace {
  robotId: string;
  timestep: number;
  requestedAction: Action;
  executedAction: ExecutedAction;
  wasOverridden: boolean;
  reason?: string;
}

export interface SafetyEvent {
  robotId: string;
  currentCell: [number, number];
  proposedAction: Action | null;
  targetCell: [number, number] | null;
  finalAction: ExecutedAction;
  overridden: boolean;
  reason: string | null;
  episode: number;
  timestep: number;
}

export interface WarehouseMetrics {
  activeRobots: number;
  totalRobots: number;
  activeTasks: number;
  completedTasks: number;
  throughputPerHour: number | null;
  averageDeliveryTimeSec: number | null;
  collisionAttempts: number | null;
  conflictingProposals: number | null;
  safetyOverrides: number;
  physicalCollisions: number;
  totalCollisions: number;
  collisionCount: number;
  blockedConflictGroups: number;
  blockedActionCount: number;
  overrideCount: number;
  movementSteps: number;
  idleRobotSteps: number;
  timestep: number;
  episode: number;
  reward?: number | null;
  fps: number | null;
  pickups?: number;
  blockedMoves?: number;
  completionRate?: number | null;
  averageDeliveryTimeSteps?: number | null;
  throughputPer100Steps?: number | null;
  safetyConflictEvents?: number;
  idleRobots?: number;
}

export interface PolicyTelemetry {
  source: 'QMIX' | 'IQL' | 'Rule-Based' | 'DEMO';
  checkpointLoaded: boolean;
  trained: boolean;
  checkpointPath?: string | null;
  trainingProgress: { episode: number; reward: number | null; loss: number | null } | null;
}

export interface ShelfState {
  id: string;
  gridPos: [number, number];
  levels: number;
  aisleId: string;
}

export interface WarehouseState {
  timestep: number;
  episode: number;
  streamId?: string;
  missionSeed?: number;
  referenceSeed?: number;
  /** Present for backend state; local providers may omit it. */
  simulationPaused?: boolean;
  simulationFinished?: boolean;
  startupWarning?: string | null;
  algorithm: AlgorithmType;
  controllerType: ControllerType;
  config: WarehouseConfig;
  layout?: {
    human_corridors: { cells: [number, number][] };
    stations?: { docks: [number, number][]; pickup_stations: [number, number][]; starts: [number, number][]; obstacles: [number, number][] };
  };
  robots: RobotState[];
  shelves: ShelfState[];
  tasks: TaskState[];
  safetyZones: SafetyZoneState[];
  recentCollisions: ConflictEvent[];
  safetyEvents?: SafetyEvent[];
  lastActionTraces?: ActionEventTrace[];
  metrics: WarehouseMetrics;
  policy?: PolicyTelemetry;
  isDemoMode: boolean;
  safetyOverrideActive: boolean;
  isConnectedToBackend: boolean;
}

export interface StateProvider {
  getState(): WarehouseState;
  subscribe(callback: (state: WarehouseState) => void): () => void;
  setSpeed(multiplier: number): void;
  pause(): void;
  resume(): void;
  reset(): void;
  selectRobot(robotId: string | null): void;
  selectTask(taskId: string | null): void;
}
