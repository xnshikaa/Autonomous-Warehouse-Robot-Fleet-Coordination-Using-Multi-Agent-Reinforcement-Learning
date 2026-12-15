// Public-visitor end-to-end test against a running backend + built frontend.
//
//   FRONTEND_URL=http://127.0.0.1:4173 BACKEND_URL=http://127.0.0.1:8000 \
//   STOP_CMD="..." START_CMD="..." node tests/e2e/e2e.mjs
//
// Every check reads real behaviour: the backend session (REST) is compared with what the page
// shows and with where Three.js actually renders each robot. STOP_CMD / START_CMD (optional)
// stop and start the backend to exercise outages, cold starts and restarts.
import { chromium } from 'playwright';
import { mkdirSync, writeFileSync } from 'node:fs';
import { execSync } from 'node:child_process';

const FRONTEND = process.env.FRONTEND_URL ?? 'http://127.0.0.1:4173';
const BACKEND = process.env.BACKEND_URL ?? 'http://127.0.0.1:8000';
const OUT = process.env.E2E_OUT ?? 'results/fleet_v2/e2e';
const STOP = process.env.STOP_CMD;
const START = process.env.START_CMD;
const ALGORITHM = process.env.E2E_ALGORITHM ?? 'QMIX';
mkdirSync(OUT, { recursive: true });

const results = [];
const check = (name, ok, detail = '') => {
  results.push({ name, ok: Boolean(ok), detail: String(detail ?? '') });
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? '  — ' + detail : ''}`);
};
const note = (name, detail) => { results.push({ name, ok: true, note: true, detail }); console.log(`NOTE  ${name} — ${detail}`); };
const sleep = ms => new Promise(r => setTimeout(r, ms));

const sessionId = page => page.getByTestId('session-id').textContent().catch(() => null);
async function backendFrame(sid) {
  const r = await fetch(`${BACKEND}/api/sessions/${sid}`).catch(() => null);
  return r?.ok ? r.json() : null;
}
const waitLive = (page, timeout = 30000) => page.waitForFunction(
  () => document.querySelector('[data-testid=connection]')?.textContent?.includes('Connected'), null, { timeout });
async function waitFor(fn, timeout = 30000, every = 250) {
  const t0 = Date.now();
  while (Date.now() - t0 < timeout) {
    const v = await fn().catch(() => null);
    if (v) return v;
    await sleep(every);
  }
  return null;
}
const pressStart = page => page.getByRole('button', { name: /^(Start|Resume)$/ }).click();
const pressPause = page => page.getByRole('button', { name: /^Pause$/ }).click();
async function rawEvents(page) {
  const text = await page.locator('.raw-log').textContent();
  return text.split('\n').filter(Boolean).map(l => JSON.parse(l));
}
const noHorizontalOverflow = page => page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth + 1);

async function renderedMatchesBackend(page, sid, label) {
  const frame = await backendFrame(sid);
  await sleep(1500);
  const debug = await page.evaluate(() => window.__warehouseDebug?.robots());
  const mismatches = [];
  for (const r of frame.state.robots) {
    const id = `R${String(r.id + 1).padStart(2, '0')}`;
    const d = debug?.[id];
    if (!d || d.rendered[0] !== r.x || d.rendered[1] !== r.y || !d.settled) mismatches.push({ id, backend: [r.x, r.y], d });
  }
  check(`${label}: all ${frame.state.robots.length} robots rendered at backend cells`, debug && mismatches.length === 0,
    mismatches.length ? JSON.stringify(mismatches.slice(0, 3)) : `step ${frame.state.t}`);
  const cargo = frame.state.robots.filter(r => {
    const d = debug?.[`R${String(r.id + 1).padStart(2, '0')}`];
    return !d || d.cargoVisible !== r.carrying;
  });
  const carrying = frame.state.robots.filter(r => r.carrying).length;
  const HEAD = { 0: [0, -1], 1: [0, 1], 2: [-1, 0], 3: [1, 0] };
  const wrong = frame.state.robots.filter(r => {
    const d = debug?.[`R${String(r.id + 1).padStart(2, '0')}`];
    if (!d || !(r.lastExecuted in HEAD)) return false;
    const [dx, dz] = HEAD[r.lastExecuted];
    const want = Math.atan2(dx, dz), diff = Math.atan2(Math.sin(d.heading - want), Math.cos(d.heading - want));
    return Math.abs(diff) > 0.02;
  });
  check(`${label}: robots that just moved face their direction of travel`, debug && wrong.length === 0,
    wrong.length ? JSON.stringify(wrong.slice(0, 3).map(r => [r.id, r.lastExecuted])) : '');
  check(`${label}: a parcel is shown on exactly the robots the backend says are carrying`, debug && cargo.length === 0,
    cargo.length ? JSON.stringify(cargo.slice(0, 3).map(r => [r.id, r.carrying])) : `${carrying} carrying`);
}

const browser = await chromium.launch({ executablePath: process.env.CHROME ?? '/usr/bin/google-chrome', args: ['--use-gl=swiftshader', '--enable-unsafe-swiftshader', '--no-proxy-server'] });
const consoleErrors = [];
const watch = (page, tag) => page.on('console', m => { if (m.type() === 'error') consoleErrors.push(`${tag}: ${m.text()}`); });
try {
  const ctxA = await browser.newContext({ viewport: { width: 1440, height: 950 } });
  const page = await ctxA.newPage();
  watch(page, 'A');

  // ---------------------------------------------------------------- first visit
  await page.goto(FRONTEND);
  await waitLive(page);
  check('first visit connects to the live backend', true);
  const sid = await sessionId(page);
  check('visitor gets a server-side session', Boolean(sid), sid);
  let frame = await backendFrame(sid);
  check(`default controller is ${ALGORITHM} with 5 robots`, frame.algorithm === ALGORITHM && frame.fleetSize === 5);
  const policyText = await page.getByTestId('policy-info').textContent();
  check('public policy card names the controller in plain language', policyText.includes(ALGORITHM) && /5 robots|planner/.test(policyText), policyText.slice(0, 90));
  check('public policy card hides hashes and run ids', !/sha256|_s\d|\.npz/.test(policyText));
  const shownCkpt = await page.getByTestId('checkpoint-file').textContent().catch(() => null);
  check('technical details show the checkpoint the backend loaded', ALGORITHM === 'Rule-Based' || shownCkpt === frame.policy.checkpoint,
    `${shownCkpt} (trained for N=${frame.policy.trainedFleetSize})`);
  check('developer details are hidden by default', await page.getByTestId('technical-details').evaluate(e => e.hidden));
  check('tasks panel shows the released tasks before the start', (await page.getByTestId('task-card').count()) > 0);

  // ---------------------------------------------------------------- run
  await page.getByLabel('Speed').selectOption('16');
  await sleep(300);
  await pressStart(page);
  const moved = await waitFor(async () => { const f = await backendFrame(sid); return f.state.t >= 20 ? f : null; });
  check('Start runs the backend simulation', moved, moved && `t=${moved.state.t}`);
  check('progress shows the backend step', /Step \d+ of 200/.test(await page.getByTestId('episode-progress').textContent()));
  const deliv = await waitFor(async () => { const f = await backendFrame(sid); return f.metrics.delivered > 0 ? f : null; }, 60000);
  check('pickup → delivery happens in the backend', deliv && deliv.metrics.picked_up >= deliv.metrics.delivered,
    deliv && `picked ${deliv.metrics.picked_up}, delivered ${deliv.metrics.delivered}`);

  // ---------------------------------------------------------------- pause: page == backend
  await pressPause(page);
  await waitFor(async () => (await backendFrame(sid)).status === 'paused');
  await sleep(600);
  frame = await backendFrame(sid);
  const kpis = await page.getByTestId('kpis').textContent();
  check('Operations: delivered count equals backend', kpis.includes(`${frame.metrics.delivered} / ${frame.metrics.tasks}`));
  const safety = await page.getByTestId('safety-kpis').textContent();
  const num = label => Number(new RegExp(`${label}\\s*(\\d+)`).exec(safety)?.[1]);
  check('Safety: collisions, interventions, conflicts equal backend and are separate numbers',
    num('Collisions') === frame.metrics.physical_collisions && num('Interventions') === frame.metrics.safety_interventions
    && num('Conflicts') === frame.metrics.conflict_events,
    `collisions ${frame.metrics.physical_collisions}, interventions ${frame.metrics.safety_interventions}, conflicts ${frame.metrics.conflict_events}`);
  const tasks = frame.state.tasks;
  const nDelivered = tasks.filter(t => t.status === 'delivered').length;
  const active = tasks.filter(t => t.status === 'assigned' || t.status === 'picked_up').length;
  const counts = (await page.getByTestId('task-counts').textContent()).replace(/\s/g, '');
  check('Tasks: delivered total equals backend', counts.includes(`Delivered${nDelivered}/${frame.metrics.tasks}`), counts);
  check('Tasks: Active tab lists every active backend task', (await page.getByTestId('task-card').count()) === active, `active ${active}`);
  await page.getByRole('tab', { name: /Completed/ }).click();
  check('Tasks: Completed tab lists every delivered task', (await page.getByTestId('task-card').count()) === nDelivered);
  await page.getByRole('tab', { name: /Active/ }).click();
  const events = await rawEvents(page);
  const ids = events.map(e => e.id);
  check('Events: no duplicates, real order', new Set(ids).size === ids.length && ids.every((v, i) => i === 0 || v === ids[i - 1] + 1),
    `${ids.length} shown in raw log, ids ${ids[0]}..${ids.at(-1)}`);
  check('Events: page log ends with the backend’s latest event', ids.at(-1) === frame.events.at(-1)?.id);
  const timeline = await page.getByTestId('event-timeline').textContent();
  check('Events: timeline is plain language (no raw event types, JSON or stack traces)',
    /delivered task T\d+|picked up task T\d+/.test(timeline) && !/task_assigned|picked_up|Traceback|\{"/.test(timeline));
  await renderedMatchesBackend(page, sid, 'N=5 paused');
  const t1 = frame.state.t; await sleep(1500);
  check('Pause stops the backend clock', (await backendFrame(sid)).state.t === t1);
  const still = await page.evaluate(() => window.__warehouseDebug.robots());
  await sleep(800);
  check('Pause: rendered robots stay still', JSON.stringify(still) === JSON.stringify(await page.evaluate(() => window.__warehouseDebug.robots())));

  // ---------------------------------------------------------------- 3D twin: events, routes, picking, cameras, layers
  {
    const audit = await page.evaluate(() => window.__warehouseDebug.footprintAudit());
    check('layout: every rack, carton, station and wall stands on a shelf/obstacle cell or outside the grid',
      audit.checked > 500 && audit.violationCount === 0, `${audit.checked} solid objects checked; ${audit.violations.join('; ')}`);
    const info = await page.evaluate(() => window.__warehouseDebug.info());
    const log = await rawEvents(page);
    const byId = new Map(log.map(e => [e.id, e]));
    const fake = info.played.filter(p => { const e = byId.get(p.event); return !e || e.type !== p.type || e.robot !== p.robot || e.task !== p.task; });
    const realLoads = log.filter(e => (e.type === 'picked_up' || e.type === 'delivered') && e.t > 0).length;
    check('Load/unload animations played only for real pickup/delivery events', info.played.length > 0 && fake.length === 0,
      `${info.played.length} animations for ${realLoads} pickup/delivery events after step 0; unmatched ${fake.length}`);
    check(`${ALGORITHM === 'Rule-Based' ? 'planner' : 'learned policy'}: planned routes drawn only if the backend sent them`,
      ALGORITHM === 'Rule-Based' ? info.routes.plannedMarks > 0 : info.routes.plannedMarks === 0 && frame.plannedRoutes == null,
      JSON.stringify(info.routes));
    const legend = await page.locator('.stage-legend').textContent();
    if (!/Driven trail/.test(legend)) { await page.getByRole('button', { name: 'Legend' }).click(); }
    check('legend explains that a learned policy has no planned route', ALGORITHM === 'Rule-Based'
      || /no planned route/.test(await page.locator('.stage-legend').textContent()));
    if (/Driven trail/.test(await page.locator('.stage-legend').textContent())) await page.getByRole('button', { name: 'Legend' }).click();

    // click a robot in the canvas -> it is selected and inspected
    const target = frame.state.robots[0];
    await page.getByRole('button', { name: /Top-down/ }).click();
    await sleep(1600);
    const pt = await page.evaluate(id => window.__warehouseDebug.screenOf(id), target.id);
    await page.mouse.click(pt.x, pt.y);
    await sleep(400);
    const card = await page.getByTestId('selection-card').textContent().catch(() => '');
    check('clicking a robot in 3D selects it and shows its real state', card.includes(`R${String(target.id + 1).padStart(2, '0')}`), card.slice(0, 80));
    const inspectText = await page.locator('.robot-details').textContent().catch(() => '');
    check('inspector shows the backend cell of the clicked robot', inspectText.includes(`cell (${target.x}, ${target.y})`), inspectText.slice(0, 120));
    await page.mouse.move(pt.x, pt.y + 1); await page.mouse.move(pt.x, pt.y);
    await sleep(500);
    check('hovering a robot shows a tooltip', /R\d\d/.test(await page.locator('.hover-tip').textContent().catch(() => '')));

    const views = {};
    for (const [button, expect] of [[/^Follow$/, 'follow'], [/^Inspect$/, 'inspect'], [/Reset view/, 'overview'], [/Top-down/, 'top'], [/Overview/, 'overview']]) {
      await page.locator('.stage-toolbar').getByRole('button', { name: button }).click();
      await sleep(1500);
      const i = await page.evaluate(() => window.__warehouseDebug.info());
      views[expect] = i.camera === expect && i.cameraY >= 1.2;
    }
    check('camera presets: follow, inspect, reset, top-down, overview (camera stays above the floor)', Object.values(views).every(Boolean), JSON.stringify(views));
    await page.screenshot({ path: `${OUT}/07-desktop-overview-selected.png` });

    // motion: sample rendered positions while running at 2 steps/s
    await page.getByLabel('Speed').selectOption('2');
    await sleep(300);
    await pressStart(page);
    const samples = [];
    const t0 = Date.now();
    while (Date.now() - t0 < 4000) { samples.push(await page.evaluate(() => window.__warehouseDebug.robots())); await sleep(40); }
    await pressPause(page);
    await waitFor(async () => (await backendFrame(sid)).status === 'paused');
    let maxJump = 0, between = 0;
    for (let k = 1; k < samples.length; k++) {
      for (const id of Object.keys(samples[k])) {
        const a = samples[k - 1][id]?.world, b = samples[k][id].world;
        if (!a) continue;
        maxJump = Math.max(maxJump, Math.hypot(b[0] - a[0], b[1] - a[1]));
        const off = v => Math.abs(((v / 2) % 1 + 1) % 1 - 0.5);   // 0.5 at a cell centre
        if (off(b[0]) < 0.45 || off(b[1]) < 0.45) between++;
      }
    }
    check('motion is interpolated between cells (no teleporting)', between > 0 && maxJump < 1.9,
      `${samples.length} samples, ${between} in-between positions, largest step between samples ${maxJump.toFixed(2)} m (a cell is 2 m)`);
    await renderedMatchesBackend(page, sid, 'after smooth motion, paused');
    await page.getByLabel('Speed').selectOption('16');

    // layer toggles change the scene
    await page.getByRole('button', { name: 'Layers' }).click();
    await page.getByLabel('Routes').selectOption('all');
    await page.getByText('Racks and stock').click();
    await page.getByText('Simulation grid').click();
    await sleep(300);
    const l = await page.evaluate(() => window.__warehouseDebug.info());
    check('layers: all-robot routes, hide racks, show grid', l.routes.mode === 'all' && l.routes.trailSegments > 0 && !l.racksVisible && l.gridVisible,
      `trail segments ${l.routes.trailSegments}, targets ${l.routes.targets}`);
    await page.getByText('Racks and stock').click();
    await page.getByText('Simulation grid').click();
    await page.getByRole('button', { name: 'Layers' }).click();
    await page.getByRole('tab', { name: 'Tasks' }).click();
  }
  await page.screenshot({ path: `${OUT}/01-desktop-paused-n5.png`, fullPage: true });

  // ---------------------------------------------------------------- run to completion
  await pressStart(page);
  const done = await waitFor(async () => { const f = await backendFrame(sid); return f.status === 'finished' ? f : null; }, 60000);
  await sleep(600);
  const summary = await page.getByTestId('run-summary').textContent();
  check('episode completes and the page says Completed', done && summary.includes('Completed'),
    done && `delivered ${done.metrics.delivered}/${done.metrics.tasks} at step ${done.state.t}`);
  check('timeline reports the episode end', /Episode complete|Episode ended/.test(await page.getByTestId('event-timeline').textContent()));
  check('Start is disabled and "New episode" is offered', await page.getByRole('button', { name: /^Start$/ }).isDisabled()
    && await page.getByRole('button', { name: 'New episode' }).isVisible());
  if (done && done.metrics.failed > 0) {
    await page.getByRole('tab', { name: /Failed/ }).click();
    check('failed tasks are listed in the Failed tab', (await page.getByTestId('task-card').count()) === done.metrics.failed);
    await page.getByRole('tab', { name: /Active/ }).click();
  } else note('failed tasks', 'none occurred in this run (all delivered); the Failed tab shows its empty state');
  await page.screenshot({ path: `${OUT}/02-desktop-completed.png`, fullPage: true });

  // ---------------------------------------------------------------- reset
  await page.getByRole('button', { name: /^(Reset|New episode)$/ }).click();
  const reset = await waitFor(async () => { const f = await backendFrame(sid); return f.state.t === 0 && f.status === 'ready' ? f : null; }, 10000);
  await sleep(600);
  check('Reset starts a new backend episode at step 0', reset && reset.episode >= 2);
  check('Reset clears the event timeline', (await rawEvents(page)).every(e => e.t === 0));

  // ---------------------------------------------------------------- fleet sizes
  for (const n of [10, 20]) {
    await page.getByLabel('Fleet size').selectOption(String(n));
    const f = await waitFor(async () => { const x = await backendFrame(sid); return x.fleetSize === n ? x : null; }, 15000);
    check(`switch to ${n} robots reconfigures the backend`, f && f.state.robots.length === n);
    if (f && f.algorithm !== 'Rule-Based') {
      check(`N=${n} runs a checkpoint trained for ${n} robots`, f.policy.trainedFleetSize === n && f.policy.checkpoint.includes(`n${n}`), f.policy.checkpoint);
    }
    await pressStart(page);
    await waitFor(async () => (await backendFrame(sid)).state.t >= 15, 20000);
    await pressPause(page);
    await waitFor(async () => (await backendFrame(sid)).status === 'paused');
    await renderedMatchesBackend(page, sid, `N=${n} paused`);
    await page.screenshot({ path: `${OUT}/03-desktop-n${n}.png` });
  }

  // ---------------------------------------------------------------- GPU memory: switching fleets does not leak
  {
    const before = await page.evaluate(() => window.__warehouseDebug.info());
    for (const n of [5, 20, 10, 5, 20]) {
      await page.getByLabel('Fleet size').selectOption(String(n));
      await waitFor(async () => (await backendFrame(sid)).fleetSize === n, 15000);
      await sleep(700);
    }
    await sleep(3000);
    const after = await page.evaluate(() => window.__warehouseDebug.info());
    check('no GPU resource leak across fleet switches (geometries/textures stable)',
      after.geometries <= before.geometries + 2 && after.textures <= before.textures + 2 && after.effects === 0,
      `geometries ${before.geometries}→${after.geometries}, textures ${before.textures}→${after.textures}, live effects ${after.effects}`);
  }

  // ---------------------------------------------------------------- planner routes (Rule-Based) match the backend
  {
    await page.getByLabel('Fleet size').selectOption('5');
    await waitFor(async () => (await backendFrame(sid)).fleetSize === 5, 15000);
    await page.getByLabel('Algorithm').selectOption('Rule-Based');
    await waitFor(async () => (await backendFrame(sid)).algorithm === 'Rule-Based', 15000);
    await pressStart(page);
    await waitFor(async () => (await backendFrame(sid)).state.t >= 12, 20000);
    await pressPause(page);
    await waitFor(async () => (await backendFrame(sid)).status === 'paused');
    await sleep(800);
    const f = await backendFrame(sid);
    const i = await page.evaluate(() => window.__warehouseDebug.info());
    const expected = Object.values(f.plannedRoutes ?? {}).reduce((a, r) => a + 2 * Math.max(0, r.length - 1), 0);
    check('Rule-Based: drawn route marks equal the backend planner routes', expected > 0 && i.routes.plannedMarks === expected,
      `expected ${expected}, drawn ${i.routes.plannedMarks}`);
    await page.screenshot({ path: `${OUT}/08-rule-based-routes.png` });
    await page.getByLabel('Algorithm').selectOption(ALGORITHM);
    await waitFor(async () => (await backendFrame(sid)).algorithm === ALGORITHM, 15000);
  }

  // ---------------------------------------------------------------- second visitor (mobile)
  const ctxB = await browser.newContext({ viewport: { width: 390, height: 844 }, isMobile: true, hasTouch: true });
  const pageB = await ctxB.newPage();
  watch(pageB, 'B');
  await pageB.goto(FRONTEND);
  await waitLive(pageB);
  const sidB = await sessionId(pageB);
  check('second visitor gets a different session', sidB && sidB !== sid, `${sid} vs ${sidB}`);
  const beforeA = await backendFrame(sid);
  await pageB.getByLabel('Speed').selectOption('16');
  await sleep(300);
  await pressStart(pageB);
  await waitFor(async () => (await backendFrame(sidB)).state.t >= 20, 20000);
  const afterA = await backendFrame(sid);
  const frameB = await backendFrame(sidB);
  check('visitor B running does not change visitor A', afterA.state.t === beforeA.state.t && afterA.fleetSize === beforeA.fleetSize && afterA.algorithm === beforeA.algorithm && frameB.fleetSize === 5,
    `A t=${afterA.state.t} N=${afterA.fleetSize}; B t=${frameB.state.t} N=${frameB.fleetSize}`);
  check('mobile: no horizontal scrolling', await noHorizontalOverflow(pageB));
  const yControls = (await pageB.locator('.o-controls').boundingBox()).y;
  const yTasks = (await pageB.getByTestId('tasks-panel').boundingBox()).y;
  check('mobile: controls come right after the warehouse view, before tasks', yControls < yTasks);
  await pageB.screenshot({ path: `${OUT}/04-mobile-visitor-b.png`, fullPage: true });
  check('desktop: no horizontal scrolling', await noHorizontalOverflow(page));

  // ---------------------------------------------------------------- refresh
  await page.reload();
  await waitLive(page);
  const sidAfterReload = await sessionId(page);
  check('refresh opens a fresh session', sidAfterReload && sidAfterReload !== sid);

  // ---------------------------------------------------------------- outage, cold start, restart
  if (STOP && START) {
    execSync(STOP, { stdio: 'inherit' });
    const offline = await waitFor(async () => {
      const c = await page.getByTestId('connection').textContent();
      return /Reconnecting|unavailable|Connecting/.test(c) ? c : null;
    }, 30000, 500);
    check('backend outage is shown clearly', offline, offline);
    check('controls are disabled while disconnected', await page.getByRole('button', { name: /^(Start|Resume|Pause)$/ }).isDisabled());
    const stale = await page.locator('.stale-overlay').textContent().catch(() => '');
    check('the last state is marked as not live', /not live/.test(stale), stale.slice(0, 90));

    const pageC = await (await browser.newContext({ viewport: { width: 1280, height: 800 } })).newPage();
    watch(pageC, 'C');
    await pageC.goto(FRONTEND);                         // visitor arrives while the server is asleep
    await sleep(3000);
    const waiting = await pageC.getByTestId('no-state').textContent();
    check('cold start: a new visitor sees a clear waiting message, not a fake simulation', /wake up|Connecting/.test(waiting), waiting.slice(0, 100));
    await pageC.screenshot({ path: `${OUT}/05-cold-start-waiting.png` });

    await sleep(15000);
    execSync(START, { stdio: 'inherit' });
    const cOk = await waitLive(pageC, 90000).then(() => true).catch(() => false);
    check('cold start: the waiting visitor connects once the server is up', cOk);
    await waitLive(page, 90000).catch(() => null);
    const recovered = await sessionId(page);
    const banner = await page.locator('.notice-banner').textContent().catch(() => '');
    check('existing visitor reconnects with a new session and is told why', recovered && recovered !== sidAfterReload && /restarted|expired/.test(banner), `${sidAfterReload} → ${recovered}`);
    await page.screenshot({ path: `${OUT}/06-after-restart.png` });
  } else note('outage tests', 'skipped (STOP_CMD / START_CMD not set)');

  const unexpected = consoleErrors.filter(e => !/WebSocket|Failed to load resource|ERR_CONNECTION_REFUSED|net::/.test(e));
  check('no unexpected browser console errors', unexpected.length === 0, unexpected.slice(0, 3).join(' | '));
} catch (err) {
  check('test script ran to completion', false, err.message);
} finally {
  await browser.close();
  writeFileSync(`${OUT}/results.json`, JSON.stringify({ frontend: FRONTEND, backend: BACKEND, at: new Date().toISOString(), results }, null, 2));
  const failed = results.filter(r => !r.ok).length;
  console.log(`\n${results.length - failed}/${results.length} checks passed`);
  process.exitCode = failed ? 1 : 0;
}
