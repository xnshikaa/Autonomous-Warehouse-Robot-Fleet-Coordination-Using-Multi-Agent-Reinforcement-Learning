// End-to-end browser test against a running backend + built frontend.
//
//   FRONTEND_URL=http://127.0.0.1:4173 BACKEND_URL=http://127.0.0.1:8000 node tests/e2e/e2e.mjs [--restart-cmd "..."]
//
// Every check reads real behaviour: backend session state over REST is compared with
// what the page shows and with where Three.js actually renders each robot.
import { chromium } from 'playwright';
import { mkdirSync, writeFileSync } from 'node:fs';
import { execSync } from 'node:child_process';

const FRONTEND = process.env.FRONTEND_URL ?? 'http://127.0.0.1:4173';
const BACKEND = process.env.BACKEND_URL ?? 'http://127.0.0.1:8000';
const OUT = process.env.E2E_OUT ?? 'results/fleet_v2/e2e';
const RESTART = process.env.RESTART_CMD;        // optional shell command that restarts the backend
const ALGORITHM = process.env.E2E_ALGORITHM ?? 'QMIX';
mkdirSync(OUT, { recursive: true });

const results = [];
const check = (name, ok, detail = '') => {
  results.push({ name, ok: Boolean(ok), detail });
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? '  — ' + detail : ''}`);
};
const sleep = ms => new Promise(r => setTimeout(r, ms));

async function sessionId(page) {
  const text = await page.locator('.episode-line').first().textContent();
  return /Session (\w+)/.exec(text ?? '')?.[1];
}
async function backendFrame(sid) {
  const r = await fetch(`${BACKEND}/api/sessions/${sid}`);
  return r.ok ? r.json() : null;
}
async function waitLive(page) {
  await page.waitForFunction(() => document.querySelector('[data-testid=connection]')?.textContent?.includes('Live backend'), null, { timeout: 30000 });
}
async function selectOption(page, label, value) {
  await page.getByLabel(label).selectOption(String(value));
}
async function waitFor(fn, timeout = 30000, every = 250) {
  const t0 = Date.now();
  while (Date.now() - t0 < timeout) {
    const v = await fn();
    if (v) return v;
    await sleep(every);
  }
  return null;
}

async function renderedMatchesBackend(page, sid, label) {
  // pause, let tweens settle, then compare every rendered robot with the backend's committed cell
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
}

const browser = await chromium.launch({ executablePath: process.env.CHROME ?? '/usr/bin/google-chrome', args: ['--use-gl=swiftshader', '--enable-unsafe-swiftshader'] });
try {
  const ctxA = await browser.newContext({ viewport: { width: 1500, height: 950 } });
  const page = await ctxA.newPage();
  const consoleErrors = [];
  page.on('console', m => { if (m.type() === 'error') consoleErrors.push(m.text()); });

  // 1. load + connect
  await page.goto(FRONTEND);
  await waitLive(page);
  check('website loads and connects to the live backend', true);
  const sid = await sessionId(page);
  check('page received a server-side session id', Boolean(sid), sid);
  const policyText = await page.getByTestId('policy-info').textContent();
  check('active algorithm and checkpoint are displayed', policyText.includes(ALGORITHM) && (ALGORITHM === 'Rule-Based' || policyText.includes('sha256')), policyText);
  let frame = await backendFrame(sid);
  check(`default session is ${ALGORITHM} with 5 robots`, frame.algorithm === ALGORITHM && frame.fleetSize === 5);

  // 2. start: robots move from real backend decisions
  await selectOption(page, 'Speed', 16);
  await sleep(300);
  await page.getByRole('button', { name: /Start/ }).click();
  const moved = await waitFor(async () => { const f = await backendFrame(sid); return f.state.t >= 20 ? f : null; });
  check('simulation starts and the backend clock advances', moved, moved ? `t=${moved.state.t}` : '');
  const shownStep = await page.locator('.episode-line').first().textContent();
  check('page shows the backend step counter', /step \d+ \/ 200/.test(shownStep), shownStep);
  await page.screenshot({ path: `${OUT}/01-running-n5.png` });

  // 3. pickups and deliveries happen in the environment and appear in the HUD
  const deliv = await waitFor(async () => { const f = await backendFrame(sid); return f.metrics.delivered > 0 ? f : null; }, 60000);
  check('pickup → delivery transitions occur in the backend', deliv && deliv.metrics.picked_up >= deliv.metrics.delivered,
    deliv ? `picked ${deliv.metrics.picked_up}, delivered ${deliv.metrics.delivered}` : 'no delivery within 60 s');

  // 4. pause; HUD telemetry equals backend metrics; rendering equals backend positions
  await page.getByRole('button', { name: /Pause/ }).click();
  await waitFor(async () => (await backendFrame(sid)).status === 'paused');
  await sleep(500);
  frame = await backendFrame(sid);
  const kpiText = await page.getByTestId('kpis').textContent();
  check('HUD delivered count equals backend metric', kpiText.includes(`${frame.metrics.delivered} / ${frame.metrics.tasks}`), kpiText.slice(0, 80));
  check('HUD physical collisions and interventions shown separately',
    kpiText.includes('Physical collisions') && kpiText.includes('Safety interventions'));
  await renderedMatchesBackend(page, sid, 'N=5 paused');
  const t1 = frame.state.t; await sleep(1500);
  check('pause stops the backend clock', (await backendFrame(sid)).state.t === t1);
  await page.screenshot({ path: `${OUT}/02-paused-n5.png` });

  // 5. resume then reset
  await page.getByRole('button', { name: /Resume/ }).click();
  check('resume restarts the clock', await waitFor(async () => (await backendFrame(sid)).state.t > t1, 10000));
  await page.getByRole('button', { name: /^(Reset|New episode)$/ }).click();
  const reset = await waitFor(async () => { const f = await backendFrame(sid); return f.state.t === 0 && f.status === 'ready' ? f : null; }, 10000);
  check('reset returns to step 0 with a new episode', reset && reset.episode >= 2);

  // 6. fleet switching (10, 20) with the matching policy
  for (const n of [10, 20]) {
    await selectOption(page, 'Fleet size', n);
    const f = await waitFor(async () => { const x = await backendFrame(sid); return x.fleetSize === n ? x : null; }, 15000);
    check(`fleet switch to N=${n} reconfigures the backend`, f && f.state.robots.length === n, f ? `${f.algorithm}, ${f.policy.checkpoint ?? 'planner'}` : '');
    if (f && f.algorithm !== 'Rule-Based') check(`N=${n} uses a checkpoint trained for N=${n}`, f.policy.checkpoint.includes(`n${n}`), f.policy.checkpoint);
    await page.getByRole('button', { name: /Start/ }).click();
    await waitFor(async () => (await backendFrame(sid)).state.t >= 15, 20000);
    await page.getByRole('button', { name: /Pause/ }).click();
    await waitFor(async () => (await backendFrame(sid)).status === 'paused');
    await renderedMatchesBackend(page, sid, `N=${n} paused`);
    await page.screenshot({ path: `${OUT}/03-n${n}.png` });
  }

  // 7. two visitors: isolated sessions
  const ctxB = await browser.newContext({ viewport: { width: 1200, height: 800 } });
  const pageB = await ctxB.newPage();
  await pageB.goto(FRONTEND);
  await waitLive(pageB);
  const sidB = await sessionId(pageB);
  check('second visitor gets a different session', sidB && sidB !== sid, `${sid} vs ${sidB}`);
  const before = await backendFrame(sid);
  await selectOption(pageB, 'Speed', 16);
  await sleep(300);
  await pageB.getByRole('button', { name: /Start/ }).click();
  await waitFor(async () => (await backendFrame(sidB)).state.t >= 20, 20000);
  const after = await backendFrame(sid);
  const bFrame = await backendFrame(sidB);
  check('visitor B running does not move visitor A', after.state.t === before.state.t && after.fleetSize === 20 && bFrame.fleetSize === 5,
    `A t=${after.state.t} N=${after.fleetSize}; B t=${bFrame.state.t} N=${bFrame.fleetSize}`);
  await pageB.screenshot({ path: `${OUT}/04-second-visitor.png` });

  // 8. backend restart: client recovers with a fresh session and says so
  if (RESTART) {
    execSync(RESTART, { stdio: 'inherit' });
    const notice = await waitFor(async () => {
      const t = await page.locator('.demo-banner').textContent().catch(() => null);
      return t && t.includes('backend restarted') ? t : null;
    }, 60000, 1000);
    const newSid = await sessionId(page);
    check('after a backend restart the page reconnects with a new session', notice && newSid && newSid !== sid, `${sid} → ${newSid}`);
    await page.screenshot({ path: `${OUT}/05-after-restart.png` });
  }
  check('no browser console errors', consoleErrors.filter(e => !e.includes('WebSocket')).length === 0, consoleErrors.slice(0, 3).join(' | '));
} finally {
  await browser.close();
  writeFileSync(`${OUT}/results.json`, JSON.stringify({ frontend: FRONTEND, backend: BACKEND, at: new Date().toISOString(), results }, null, 2));
  const failed = results.filter(r => !r.ok).length;
  console.log(`\n${results.length - failed}/${results.length} checks passed`);
  process.exitCode = failed ? 1 : 0;
}
