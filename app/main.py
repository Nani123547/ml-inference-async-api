import os
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import UUID

from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.exceptions import RequestValidationError
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.model import IrisPredictor
from app.queue import JobQueue, QueueFullError
from app.schemas import JobView, PredictionInput


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


def create_app(
    db_path: Path | None = None,
    predict=None,
    delay: float | None = None,
    retry_delay: float = 0.5,
    capacity: int | None = None,
    history_limit: int | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(api: FastAPI):
        jobs = JobQueue(
            db_path=db_path or Path(os.getenv("DATABASE_PATH", "data/jobs.db")),
            predict=predict if predict is not None else IrisPredictor(),
            delay=delay if delay is not None else float(os.getenv("JOB_DELAY_SECONDS", "3")),
            retry_delay=retry_delay,
            capacity=capacity if capacity is not None else _env_int("JOB_CAPACITY", 100),
            history_limit=(
                history_limit if history_limit is not None else _env_int("JOB_HISTORY_LIMIT", 200)
            ),
        )
        jobs.start()
        api.state.jobs = jobs
        try:
            yield
        finally:
            jobs.stop()

    api = FastAPI(
        title="ML Inference API with Async Job Queue",
        version="1.0.0",
        description=(
            "Submit four Iris flower measurements in centimetres. Receive a job ID "
            "without waiting for inference, then poll for its result. "
            "A three-second artificial delay makes background processing visible. "
            "Public educational data only; not a production service."
        ),
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        swagger_ui_parameters={"defaultModelsExpandDepth": -1, "validatorUrl": None},
    )
    api.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")

    @api.exception_handler(RequestValidationError)
    async def validation_error(_request, error: RequestValidationError):
        # Do not echo input/ctx: non-finite JSON numbers cannot be serialized safely.
        detail = [
            {"type": item["type"], "loc": item["loc"], "msg": item["msg"]}
            for item in error.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": detail})

    @api.get("/docs", include_in_schema=False)
    def docs():
        return get_swagger_ui_html(
            openapi_url="/openapi.json",
            title=f"{api.title} - Swagger UI",
            swagger_js_url="/static/vendor/swagger-ui-bundle.js",
            swagger_css_url="/static/vendor/swagger-ui.css",
            swagger_favicon_url="/static/favicon.svg",
            swagger_ui_parameters=api.swagger_ui_parameters,
        )

    @api.get("/", include_in_schema=False)
    def home():
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    @api.get("/health", tags=["Operations"])
    def health(response: Response):
        response.headers["Cache-Control"] = "no-store"
        api.state.jobs.recent(1)
        if not api.state.jobs.thread.is_alive():
            raise HTTPException(503, "Worker is unavailable")
        return {
            "status": "ok",
            "worker": "alive",
            "model": "iris-logreg-v1",
            "queue_capacity": api.state.jobs.capacity,
        }

    @api.post("/jobs", response_model=JobView, status_code=202, tags=["Jobs"])
    def submit(payload: PredictionInput, response: Response):
        try:
            job = api.state.jobs.submit(payload)
        except QueueFullError:
            raise HTTPException(
                503, "Queue is full. Try again later.", headers={"Retry-After": "5"}
            ) from None
        response.headers["Location"] = f"/jobs/{job['id']}"
        response.headers["Cache-Control"] = "no-store"
        return job

    @api.get("/jobs", response_model=list[JobView], tags=["Jobs"])
    def list_jobs(response: Response, limit: int = Query(20, ge=1, le=100)):
        response.headers["Cache-Control"] = "no-store"
        return api.state.jobs.recent(limit)

    @api.get("/jobs/{job_id}", response_model=JobView, tags=["Jobs"])
    def get_job(job_id: UUID, response: Response):
        response.headers["Cache-Control"] = "no-store"
        job = api.state.jobs.get(str(job_id))
        if job is None:
            raise HTTPException(404, "Job not found; a free-host restart may have cleared history.")
        return job

    return api


app = create_app()
