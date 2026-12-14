# Deployment (fleet-v2)

Status: **not deployed yet.** Deploying needs the repository owner's approval to push
the `rebuild/qmix-end-to-end` branch and a choice of hosting plan. Everything below
was tested locally (Docker image + Vite production build + Playwright E2E).

## Architecture

```
Browser (Vercel static site, Vite build)
   │  HTTPS  REST  /api/sessions, /api/config, /health
   │  WSS    /ws/sessions/{id}
   ▼
Backend (Render web service, Dockerfile.backend)
   FastAPI + uvicorn, 1 worker, numpy-only policy inference
   models/registry.json + models/*.npz baked into the image
```

* Each visitor gets an isolated session (own env, own scenario, own policy instance).
  Sessions are in memory; a backend restart drops them and the frontend creates a new
  one and tells the visitor.
* No silent fallback: a model that fails verification (env version, fleet size,
  dimensions, weight shapes) is listed as unavailable with a reason, and the UI
  disables it.

## Backend (Render)

`render.yaml` is a Blueprint that builds `Dockerfile.backend`.

| Variable | Required | Meaning |
|---|---|---|
| `ALLOWED_ORIGINS` | yes | Comma-separated browser origins, e.g. `https://<app>.vercel.app`. Set in the Render dashboard (marked `sync: false`, not committed). |
| `MAX_SESSIONS` | no (30) | Session cap. When full, the least recently seen session without a live socket is evicted (or the oldest overall if every session is connected); that visitor reconnects into a fresh session. |
| `SESSION_IDLE_SECONDS` | no (900) | Idle sessions without a socket are evicted after this. |
| `MODEL_REGISTRY` | no | Alternative path to a registry JSON. |
| `PORT` | set by Render | Port uvicorn binds to. |

No secrets are needed: the backend has no credentials or databases.

Plans: `free` sleeps after 15 minutes idle with roughly a one-minute cold start
(render.com/docs/free). `starter` is always on and paid. The Blueprint ships with
`free`; switch only once the owner approves the cost.

Steps (owner's account):
1. Render dashboard → New → Blueprint → select the repo and branch.
2. Set `ALLOWED_ORIGINS` to the Vercel URL (add it after step 3 if needed, then redeploy).
3. Check `https://<service>.onrender.com/health` returns `status: ok` and the models.

## Frontend (Vercel)

`vercel.json` builds with `npm run build` into `dist/`.

| Variable | Required | Meaning |
|---|---|---|
| `VITE_BACKEND_URL` | yes | Backend base URL, e.g. `https://fleet-v2-backend.onrender.com`. The WebSocket URL is derived from it (`https` → `wss`). |

Without `VITE_BACKEND_URL` a non-localhost build shows an explicit
"No backend URL configured" error instead of any demo data.

## Local equivalent

```bash
# backend in Docker
docker build -f Dockerfile.backend -t fleet-backend .
docker run --rm -p 8000:8000 -e ALLOWED_ORIGINS=http://127.0.0.1:4173 fleet-backend
# frontend
VITE_BACKEND_URL=http://127.0.0.1:8000 npm run build && npx vite preview --host 127.0.0.1
# browser E2E
FRONTEND_URL=http://127.0.0.1:4173 BACKEND_URL=http://127.0.0.1:8000 npm run test:e2e
```
