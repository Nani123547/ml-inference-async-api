# ML Inference API with Async Job Queue

Submit an ML prediction, get a job ID without waiting for inference, and follow its progress through a background worker.

**By Koteswararao Kanaparthi** · Software Engineer — ML, data and cloud systems

**Live API demo:** https://ml-inference-async-api.onrender.com/ · [Swagger UI](https://ml-inference-async-api.onrender.com/docs) · [Interactive form](https://ml-inference-async-api.onrender.com/)

First open after idle can take about a minute (free host cold start). Demo job history may reset after sleep or redeploy. No signup and no API keys.

**Screenshot/GIF:** SCREENSHOT_TODO — add a recording of submit → queued/running → done.

## Features
- `POST /jobs` → HTTP 202, UUID job ID and `Location` header.
- `GET /jobs/{id}` → `queued`, `running`, `done` or `failed`, attempts and result.
- `GET /jobs?limit=20` → recent jobs; `GET /health` → database access and worker liveness.
- In-process FIFO queue, one background thread, SQLite state and three total prediction attempts.
- Restores interrupted work on restart **when the SQLite file survives**.
- Admission cap of 100 outstanding jobs; overload returns 503 with `Retry-After`.
- Finite, positive measurements up to 20 cm; missing and unexpected fields are rejected.
- Automatic-polling demo at `/`; Swagger UI at `/docs` with a prefilled example.
- Bundled Swagger assets and model: no runtime downloads or inference API keys.
- Tests cover API validation, inference, retries, terminal failure, concurrency and restart recovery.
- Docker runs as a non-root user. GitHub Actions lints, tests and builds before triggering deployment.

## Stack and model
Python 3.12, FastAPI/Pydantic, Uvicorn, standard-library `queue`/`threading`, SQLite,
scikit-learn, joblib, plain HTML/CSS/JavaScript, pytest/httpx and Ruff.

A StandardScaler + logistic-regression pipeline classifies the three Iris species.
The [public Iris dataset](https://archive.ics.uci.edu/dataset/53/iris) is bundled with
scikit-learn; no employer or private data is used.
`scripts/train_model.py` trains on 120 rows and evaluates on a separate stratified
30-row holdout, seed 42. The measured accuracy is **28/30 (93.33%)**;
see `models/metrics.json`. This tiny educational holdout is not a production benchmark.
`models/iris.joblib` is the committed pretrained artifact.

The **3-second processing delay is simulated**, not model inference time.
Returned probability is a model score, not calibrated certainty.

## Architecture
```mermaid
flowchart LR
    User["Browser / Swagger / curl"] --> API["FastAPI"]
    API --> DB[("SQLite job state")]
    API --> Queue["In-process FIFO queue"]
    Queue --> Worker["Single worker thread"]
    Worker --> Model["Local Iris model"]
    Worker --> DB
    User --> Poll["GET /jobs/{id}"]
    Poll --> DB
```
The queue is a waiting line; SQLite is the job ledger. Submission stores a job
before queuing its ID. The worker updates status and records a result or a safe
failure message. Retries happen inside that worker with a 0.5-second fixed wait.
An interrupted attempt consumes its retry budget. This is **not exactly-once execution**.
Use exactly **one Uvicorn process**: multiple processes would have separate queues
and could recover the same jobs.

## Run locally
From this repository directory, with Python 3.12 installed:

Windows PowerShell — two commands:
```powershell
python -m venv .venv; .\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```
macOS/Linux:
```bash
python3.12 -m venv .venv && .venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```
Open http://127.0.0.1:8000 or http://127.0.0.1:8000/docs. Stop with Ctrl+C.
After dependency installation, the app, model, training and tests work offline.
Optional env: `JOB_DELAY_SECONDS` (artificial delay), `DATABASE_PATH` (SQLite path; local default `data/jobs.db`), `JOB_CAPACITY` (active-job cap), `JOB_HISTORY_LIMIT` (finished history bound).

Test, lint and optionally retrain (PowerShell):
```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe scripts/train_model.py
```
Retraining intentionally replaces the model and metrics; review and commit both together.
Load only the repository's trusted joblib artifact. Pickle-based files can execute code.

Or use Docker (Docker Desktop must be running):
```bash
docker build -t ml-inference-api .
docker run --rm -p 8000:8000 -v iris-jobs:/app/data ml-inference-api
```
The named volume preserves local Docker history. Omit it for disposable data.

## Tiny curl demo
```bash
curl -i http://127.0.0.1:8000/jobs -H "Content-Type: application/json" -d '{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}'
curl http://127.0.0.1:8000/jobs/JOB_ID_FROM_RESPONSE
```
In PowerShell, use `Invoke-RestMethod` or the prefilled `/docs` form to avoid shell quoting differences.

## How it is deployed
**Live service:** https://ml-inference-async-api.onrender.com/

The deployment configuration targets a **Render Free Web Service**, using the Dockerfile,
`main` branch and `/health` health-check path. Render's native automatic deploys must be
**Off** so they cannot bypass CI. The GitHub Actions workflow runs on every push and
pull request. After successful lint, tests and Docker build, **pushes to `main`**
trigger the Render deploy hook for that tested commit. Store the hook URL in the
repository Actions secret `RENDER_DEPLOY_HOOK_URL`. With no secret, deployment
is explicitly skipped; local development and tests still work with no account or keys.
A successful hook means deployment was requested, not that the site is healthy:
check Render's deploy logs and the live `/health` afterward.

Render suits a continuously running Python worker; GitHub Pages and typical
serverless functions do not. Hugging Face Spaces Docker is viable, but would add
GitHub-to-Hub repository syncing and a write token to this GitHub-first CI workflow.

**Free-tier caveats:** Render sleeps after 15 minutes without traffic and typically
takes about a minute to wake. Render may show its own wake-up page before our page
loads; our page also retries health checks and displays a waking message.
Its filesystem is ephemeral: SQLite history and unfinished jobs are lost on sleep,
restart or redeploy. Local SQLite recovery does not fix that.
Free workspaces receive 750 instance hours/month shared across services, plus build
and bandwidth limits; check [current limits](https://render.com/docs/free).
This is a portfolio demo, not durable production infrastructure.

## Project structure
```text
app/
  main.py               API, lifecycle, health and offline Swagger
  queue.py              SQLite state, queue, worker, retries and recovery
  schemas.py            Validated request and response models
  model.py              Trusted local artifact loading and prediction
  static/               Demo page, favicon and licensed Swagger assets
models/                 Pretrained model and measured holdout metrics
scripts/train_model.py  Reproducible offline training
tests/test_app.py       API and worker tests
.github/workflows/      Test-gated Render deployment
Dockerfile              Single-process, non-root container
requirements*.txt       Pinned direct dependencies
```

## Honest boundaries
No login, per-user privacy, distributed workers, idempotency keys, cancellation,
rate limiting or history retention policy. Recent sample jobs are public.
The active-job cap is not a substitute for rate limiting, and completed history can
grow until disk space runs out. Retries delay later jobs; SQLite and one worker
limit throughput. Use only demonstration measurements.
No uptime, throughput or business-impact claims are made.

## License and attribution
Project code: MIT. Public Iris dataset: UCI Iris (CC BY 4.0); see the
[dataset citation and license](https://archive.ics.uci.edu/dataset/53/iris).
Swagger UI 5.17.14 is vendored from `swagger-ui-dist`, under Apache-2.0;
its LICENSE and NOTICE are retained in `app/static/vendor/`.

