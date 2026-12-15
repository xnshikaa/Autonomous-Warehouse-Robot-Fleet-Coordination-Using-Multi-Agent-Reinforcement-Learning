/**
 * Client for the fleet backend: one isolated server-side session per browser tab.
 *
 * - creates the session over REST, then streams state over WebSocket;
 * - reconnects with backoff after network drops;
 * - if the backend restarted (session unknown), creates a fresh session and says so;
 * - never generates simulation state itself.
 */

export type Algorithm = 'QMIX' | 'IQL' | 'Rule-Based';
export type Connection = 'connecting' | 'live' | 'reconnecting' | 'offline';

export interface PolicyInfo {
  algorithm: Algorithm;
  checkpoint: string | null;
  checkpointPath?: string;
  sha256?: string;
  runId?: string;
  episode?: number;
  trainingSeed?: number;
  validation?: Record<string, number> | null;
  trainedFleetSize?: number;
  envVersion?: string;
  note?: string;
}

export interface FleetRobot {
  id: number; x: number; y: number; home: [number, number]; task: number | null; carrying: boolean;
  phase: 'idle' | 'to_pickup' | 'to_dock'; target: [number, number]; lastAction: number | null;
  lastExecuted: number | null; blockedReason: string | null; stuck: boolean;
}

export interface FleetTask {
  id: number; status: 'pending' | 'assigned' | 'picked_up' | 'delivered' | 'failed';
  pickup: [number, number]; dock: [number, number]; robot: number | null; releaseStep: number;
  assignedStep: number | null; pickupStep: number | null; deliveredStep: number | null;
}

export interface FleetMetrics {
  steps: number; tasks: number; delivered: number; completion_rate: number; picked_up: number; failed: number;
  avg_delivery_time: number | null; avg_service_time: number | null; avg_path_length: number | null;
  throughput_per_100_steps: number; physical_collisions: number; safety_interventions: number;
  interventions: Record<string, number>; conflict_events: number; corridor_attempts_blocked: number;
  corridor_violations: number; wait_steps: number; voluntary_wait_steps: number; blocked_steps: number;
  stuck_events: number; stalled: boolean; max_quiet_steps: number;
}

export interface FleetFrame {
  type: 'state'; sessionId: string; seq: number; episode: number;
  status: 'ready' | 'running' | 'paused' | 'finished' | 'error'; error: string | null; speed: number;
  fleetSize: number; algorithm: Algorithm; policy: PolicyInfo; decisionMs: number;
  scenario: { split: string; index: number; horizon: number }; envVersion: string;
  state: { t: number; horizon: number; done: boolean; robots: FleetRobot[]; tasks: FleetTask[]; scheduledTasks: number };
  metrics: FleetMetrics; events: FleetEvent[];
  /** routes the controller actually planned (Rule-Based only); null for learned policies, which plan no route */
  plannedRoutes?: Record<string, [number, number][]> | null;
}

/** A real environment event (src/fleet/env.py `_emit`). ids are per episode, in order. */
export interface FleetEvent {
  id: number; t: number;
  type: 'task_released' | 'task_assigned' | 'picked_up' | 'delivered' | 'blocked' | 'stuck' | 'stalled'
    | 'task_failed' | 'episode_finished' | string;
  task?: number; robot?: number; reason?: string; other?: number; stage?: string;
  delivered?: number; tasks?: number; quiet_steps?: number;
}

export interface Availability { algorithm: Algorithm; fleetSize: number; available: boolean; reason?: string | null;
  checkpoint: Record<string, unknown> | null }

export interface FleetLayout {
  layout_id: string; width: number; height: number; shelves: [number, number][]; obstacles: [number, number][];
  corridor: [number, number][]; pickup_stations: [number, number][]; docks: [number, number][]; starts: [number, number][];
}

export interface BackendConfig {
  envVersion: string; layout: FleetLayout; fleetSizes: number[]; algorithms: Algorithm[];
  availability: Availability[]; horizon: number;
}

export interface ClientSnapshot {
  connection: Connection;
  config: BackendConfig | null;
  frame: FleetFrame | null;
  error: string | null;
  notice: string | null;
  backendUrl: string;
  /** events of the current episode accumulated across frames (deduplicated by id) */
  eventLog: FleetEvent[];
}

export type Command =
  | { type: 'start' | 'pause' | 'resume' | 'reset' }
  | { type: 'set_speed'; speed: number }
  | { type: 'configure'; fleet_size?: number; algorithm?: Algorithm; speed?: number };

const MAX_EVENT_LOG = 600;

export function defaultBackendUrl(): string {
  const configured = import.meta.env.VITE_BACKEND_URL as string | undefined;
  if (configured) return configured.replace(/\/$/, '');
  if (typeof window !== 'undefined' && ['localhost', '127.0.0.1'].includes(window.location.hostname)) {
    return 'http://127.0.0.1:8000';
  }
  return '';   // production build without a configured backend: shown as an explicit error
}

export function wsUrlFor(backendUrl: string, sessionId: string): string {
  return backendUrl.replace(/^http/, 'ws') + `/ws/sessions/${sessionId}`;
}

export class FleetClient {
  private socket: WebSocket | null = null;
  private retry: ReturnType<typeof setTimeout> | undefined;
  private attempts = 0;
  private disposed = false;
  private wanted: { fleet_size: number; algorithm: Algorithm } = { fleet_size: 5, algorithm: 'QMIX' };
  private snap: ClientSnapshot;
  private frameListeners = new Set<(frame: FleetFrame, events: FleetEvent[]) => void>();

  constructor(private notify: (s: ClientSnapshot) => void, private backendUrl = defaultBackendUrl()) {
    this.snap = { connection: 'connecting', config: null, frame: null, error: null, notice: null, backendUrl, eventLog: [] };
    void this.bootstrap();
  }

  private update(changes: Partial<ClientSnapshot>) {
    if (changes.frame) changes = { ...changes, eventLog: this.mergeEvents(changes.frame) };
    this.snap = { ...this.snap, ...changes };
    if (this.disposed) return;
    // frame listeners (the 3D view) get every frame in order, even when React batches several into one render
    if (changes.frame) this.frameListeners.forEach(fn => fn(changes.frame!, this.snap.eventLog));
    this.notify(this.snap);
  }

  /** Keep the full event history of the current episode; a new session or episode starts a new log. */
  private mergeEvents(frame: FleetFrame): FleetEvent[] {
    const prev = this.snap.frame;
    const sameEpisode = prev && prev.sessionId === frame.sessionId && prev.episode === frame.episode;
    const log = sameEpisode ? this.snap.eventLog : [];
    const last = log.length ? log[log.length - 1].id : -1;
    const fresh = (frame.events ?? []).filter(e => e.id > last);
    const merged = fresh.length ? [...log, ...fresh] : log;
    return merged.length > MAX_EVENT_LOG ? merged.slice(-MAX_EVENT_LOG) : merged;
  }

  private async http<T>(path: string, init?: RequestInit): Promise<T> {
    const res = await fetch(this.backendUrl + path, {
      ...init, headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
    });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) {
      const err = new Error(typeof body.detail === 'string' ? body.detail : `HTTP ${res.status}`);
      (err as Error & { status?: number }).status = res.status;
      throw err;
    }
    return body as T;
  }

  private async bootstrap() {
    if (!this.backendUrl) {
      this.update({ connection: 'offline', error: 'No backend URL configured for this deployment (VITE_BACKEND_URL).' });
      return;
    }
    try {
      const config = await this.http<BackendConfig>('/api/config');
      this.update({ config, error: null });
      const preferred = config.availability.find(a => a.algorithm === 'QMIX' && a.fleetSize === 5 && a.available)
        ?? config.availability.find(a => a.available);
      if (preferred) this.wanted = { fleet_size: preferred.fleetSize, algorithm: preferred.algorithm };
      await this.createSession();
    } catch (e) {
      this.scheduleReconnect(`Backend unreachable (${(e as Error).message}). The free backend sleeps when idle and can take about a minute to wake up; retrying…`);
    }
  }

  private async createSession(notice: string | null = null) {
    const frame = await this.http<FleetFrame>('/api/sessions', {
      method: 'POST', body: JSON.stringify({ ...this.wanted, speed: this.snap.frame?.speed ?? 4 }),
    });
    this.update({ frame, notice, error: null });
    this.openSocket(frame.sessionId);
  }

  private openSocket(sessionId: string) {
    this.socket?.close();
    const socket = new WebSocket(wsUrlFor(this.backendUrl, sessionId));
    this.socket = socket;
    this.update({ connection: this.snap.frame ? 'reconnecting' : 'connecting' });
    socket.onopen = () => { this.attempts = 0; this.update({ connection: 'live', error: null }); };
    socket.onmessage = event => {
      const msg = JSON.parse(event.data);
      if (msg.type === 'state') {
        const prev = this.snap.frame;
        // drop out-of-order frames from the same session
        if (prev && prev.sessionId === msg.sessionId && msg.seq <= prev.seq) return;
        this.update({ frame: msg });
      } else if (msg.type === 'error') {
        if (msg.code === 'session_not_found') return;   // handled on close
        this.update({ error: msg.message });
      }
    };
    socket.onclose = event => {
      if (this.disposed || socket !== this.socket) return;
      if (event.code === 4404) {
        // backend restarted or session expired: start a fresh isolated session
        this.createSession('The backend restarted or your session expired, so a new simulation was started.')
          .catch(e => this.scheduleReconnect(`Could not create a session: ${(e as Error).message}`));
        return;
      }
      this.scheduleReconnect('Connection lost. Reconnecting…');
    };
  }

  private scheduleReconnect(message: string) {
    if (this.disposed) return;
    this.update({ connection: this.attempts > 6 ? 'offline' : 'reconnecting', error: message });
    const delay = Math.min(15000, 1000 * 2 ** this.attempts);
    this.attempts += 1;
    clearTimeout(this.retry);
    this.retry = setTimeout(() => {
      const sid = this.snap.frame?.sessionId;
      if (sid && this.snap.config) this.openSocket(sid);
      else void this.bootstrap();
    }, delay);
  }

  send(command: Command) {
    if (command.type === 'configure') {
      this.wanted = {
        fleet_size: command.fleet_size ?? this.wanted.fleet_size,
        algorithm: command.algorithm ?? this.wanted.algorithm,
      };
    }
    if (this.socket?.readyState === WebSocket.OPEN) {
      this.socket.send(JSON.stringify(command));
      this.update({ error: null });
    } else {
      this.update({ error: 'Not connected to the backend; command not sent.' });
    }
  }

  /** Receive every frame synchronously, in arrival order. Returns an unsubscribe function. */
  onFrame(fn: (frame: FleetFrame, events: FleetEvent[]) => void) {
    this.frameListeners.add(fn);
    return () => { this.frameListeners.delete(fn); };
  }

  dismissNotice() { this.update({ notice: null }); }

  dispose() {
    this.disposed = true;
    clearTimeout(this.retry);
    this.socket?.close();
  }
}
