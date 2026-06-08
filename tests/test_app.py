import time
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.model import IrisPredictor
from app.queue import JobQueue, QueueFullError
from app.schemas import PredictionInput

SAMPLE = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}


def poll(client, job_id, wanted="done"):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        job = client.get(f"/jobs/{job_id}").json()
        if job["status"] == wanted:
            return job
        time.sleep(0.01)
    pytest.fail(f"Job did not reach {wanted}: {job}")


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(db_path=tmp_path / "jobs.db", delay=0.05)) as client:
        yield client


def test_submit_is_queued_and_returns_location(client):
    response = client.post("/jobs", json=SAMPLE)
    assert response.status_code == 202
    job = response.json()
    assert job["status"] == "queued"
    assert job["attempts"] == 0
    assert response.headers["location"] == f"/jobs/{job['id']}"
    assert job["result"] is None
    assert poll(client, job["id"])["result"]["species"] == "setosa"


def test_running_visible_and_submit_does_not_wait(tmp_path):
    with TestClient(create_app(db_path=tmp_path / "jobs.db", delay=1)) as client:
        started = time.monotonic()
        job = client.post("/jobs", json=SAMPLE).json()
        assert time.monotonic() - started < 0.8
        assert poll(client, job["id"], "running")["result"] is None
        assert poll(client, job["id"])["attempts"] == 1


def test_health_docs_and_home(client):
    assert client.get("/health").json()["worker"] == "alive"
    assert client.get("/docs").status_code == 200
    assert "Server is waking up" in client.get("/").text
    schema = client.get("/openapi.json").json()
    assert schema["components"]["schemas"]["PredictionInput"]["examples"][0] == SAMPLE


def test_recent_jobs_and_limit(client):
    first = client.post("/jobs", json=SAMPLE).json()
    second = client.post("/jobs", json=SAMPLE).json()
    assert client.get("/jobs?limit=1").json()[0]["id"] == second["id"]
    assert {j["id"] for j in client.get("/jobs").json()} == {first["id"], second["id"]}
    assert client.get("/jobs?limit=101").status_code == 422
    assert client.get("/jobs?limit=0").status_code == 422


@pytest.mark.parametrize("patch", [
    {"sepal_length": -1}, {"sepal_width": 0}, {"petal_length": 21},
    {"petal_width": "NaN"}, {"petal_width": "Infinity"}, {"extra": 2},
])
def test_invalid_input(client, patch):
    assert client.post("/jobs", json={**SAMPLE, **patch}).status_code == 422


def test_missing_input_and_unknown_id(client):
    assert client.post("/jobs", json={}).status_code == 422
    response = client.post("/jobs", content="{", headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert client.get("/jobs/not-a-uuid").status_code == 422
    assert client.get(f"/jobs/{uuid4()}").status_code == 404


def test_transient_failure_retries(tmp_path):
    calls = []
    real_predict = IrisPredictor()

    def flaky(features):
        calls.append(features)
        if len(calls) < 2:
            raise RuntimeError("Transient internal error")
        return real_predict(features)

    with TestClient(create_app(
        db_path=tmp_path / "jobs.db", predict=flaky, delay=0, retry_delay=0
    )) as client:
        job = client.post("/jobs", json=SAMPLE).json()
        done = poll(client, job["id"])
        assert done["attempts"] == 2
        assert done["error"] is None


def test_failure_budget_and_worker_survives(tmp_path):
    calls = []
    real_predict = IrisPredictor()

    def failing_then_healthy(features):
        calls.append(features)
        if len(calls) <= 3:
            raise RuntimeError("Private implementation detail")
        return real_predict(features)

    with TestClient(create_app(
        db_path=tmp_path / "jobs.db", predict=failing_then_healthy, delay=0, retry_delay=0
    )) as client:
        first = client.post("/jobs", json=SAMPLE).json()
        failed = poll(client, first["id"], "failed")
        assert failed["attempts"] == 3
        assert "Private" not in failed["error"]
        assert failed["result"] is None
        second = client.post("/jobs", json=SAMPLE).json()
        assert poll(client, second["id"])["result"]["species"] == "setosa"


def test_capacity_returns_retry_after(tmp_path):
    with TestClient(create_app(db_path=tmp_path / "jobs.db", delay=10, capacity=1)) as client:
        assert client.post("/jobs", json=SAMPLE).status_code == 202
        response = client.post("/jobs", json=SAMPLE)
        assert response.status_code == 503
        assert response.headers["retry-after"] == "5"


def test_concurrent_admission_is_bounded(tmp_path):
    jobs = JobQueue(tmp_path / "jobs.db", IrisPredictor(), delay=10, capacity=3)
    jobs.start()

    def submit(_):
        try:
            return jobs.submit(PredictionInput(**SAMPLE))["id"]
        except QueueFullError:
            return None

    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            accepted = [j for j in pool.map(submit, range(12)) if j]
        assert len(accepted) == 3
        assert len(set(accepted)) == 3
    finally:
        jobs.stop()


def test_restart_recovers_running_and_queued(tmp_path):
    db_path = tmp_path / "jobs.db"
    app = create_app(db_path=db_path, delay=10)
    with TestClient(app) as client:
        first = client.post("/jobs", json=SAMPLE).json()
        poll(client, first["id"], "running")
        second = client.post("/jobs", json=SAMPLE).json()
    with TestClient(create_app(db_path=db_path, delay=0)) as client:
        assert poll(client, first["id"])["attempts"] == 2
        assert poll(client, second["id"])["attempts"] == 1
    with TestClient(create_app(db_path=db_path, delay=0)) as client:
        assert client.get(f"/jobs/{first['id']}").json()["status"] == "done"


def test_restart_respects_exhausted_budget(tmp_path):
    db_path = tmp_path / "jobs.db"
    app = create_app(db_path=db_path, delay=10)
    with TestClient(app) as client:
        job = client.post("/jobs", json=SAMPLE).json()
        poll(client, job["id"], "running")
    with app.state.jobs.connection() as db:
        db.execute("UPDATE jobs SET attempts=3 WHERE id=?", (job["id"],))
    with TestClient(create_app(db_path=db_path, delay=0)) as client:
        failed = client.get(f"/jobs/{job['id']}").json()
        assert failed["status"] == "failed"
        assert failed["attempts"] == 3


def test_model_artifact():
    result = IrisPredictor()(list(SAMPLE.values()))
    assert result["species"] == "setosa"
    assert 0 <= result["probability"] <= 1
    assert result["model_version"] == "iris-logreg-v1"


def test_nonfinite_json_number_is_rejected_cleanly(client):
    response = client.post(
        "/jobs",
        content='{"sepal_length":1e309,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}',
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "sepal_length"]


def test_swagger_assets_are_local(client):
    docs = client.get("/docs").text
    assert 'src="/static/vendor/swagger-ui-bundle.js"' in docs
    assert '"validatorUrl": null' in docs
    for asset in ("swagger-ui-bundle.js", "swagger-ui.css"):
        response = client.get(f"/static/vendor/{asset}")
        assert response.status_code == 200
        assert len(response.content) > 1000
