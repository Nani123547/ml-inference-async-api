import json
import logging
import sqlite3
import threading
from collections.abc import Callable
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from queue import Empty, Queue
from uuid import uuid4

from app.schemas import PredictionInput, PredictionResult

logger = logging.getLogger(__name__)


class QueueFullError(Exception):
    pass


class JobQueue:
    """One worker per application process. SQLite is the state of record."""

    def __init__(
        self,
        db_path: Path,
        predict: Callable,
        delay: float = 3.0,
        retry_delay: float = 0.5,
        max_attempts: int = 3,
        capacity: int = 100,
        history_limit: int = 200,
    ):
        if delay < 0 or retry_delay < 0 or max_attempts < 1 or capacity < 1 or history_limit < 1:
            raise ValueError("Invalid queue configuration")
        self.db_path = db_path
        self.predict = predict
        self.delay = delay
        self.retry_delay = retry_delay
        self.max_attempts = max_attempts
        self.capacity = capacity
        self.history_limit = history_limit
        self.pending: Queue[str] = Queue()
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._work, name="inference-worker", daemon=True)

    @contextmanager
    def connection(self):
        connection = sqlite3.connect(self.db_path, timeout=10)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    @staticmethod
    def now() -> str:
        return datetime.now(UTC).isoformat()

    def start(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, status TEXT NOT NULL, input TEXT NOT NULL,
                    result TEXT, error TEXT, attempts INTEGER NOT NULL DEFAULT 0,
                    max_attempts INTEGER NOT NULL, created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)
            db.execute("CREATE INDEX IF NOT EXISTS jobs_created ON jobs(created_at DESC, id)")
            db.execute("CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status)")
            # A crash can leave running work behind. Recovery requires the same disk.
            db.execute("""
                UPDATE jobs SET status='failed', error='Retry budget exhausted during restart.',
                updated_at=? WHERE status IN ('queued','running') AND attempts >= max_attempts
            """, (self.now(),))
            db.execute("""
                UPDATE jobs SET status='queued', updated_at=? WHERE status='running'
            """, (self.now(),))
            recovered = db.execute(
                "SELECT id FROM jobs WHERE status='queued' ORDER BY created_at, id"
            ).fetchall()
        for row in recovered:
            self.pending.put(row["id"])
        self._prune_history()
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=10)
        if self.thread.is_alive():
            logger.warning(
                "Worker is still finishing inference; interrupted work recovers on restart"
            )

    def submit(self, payload: PredictionInput) -> dict:
        job_id, now = str(uuid4()), self.now()
        # Admission and insert are atomic across requests within this one process.
        with self.lock, self.connection() as db:
            active = db.execute(
                "SELECT COUNT(*) FROM jobs WHERE status IN ('queued', 'running')"
            ).fetchone()[0]
            if active >= self.capacity:
                raise QueueFullError
            db.execute(
                "INSERT INTO jobs VALUES (?, 'queued', ?, NULL, NULL, 0, ?, ?, ?)",
                (job_id, payload.model_dump_json(), self.max_attempts, now, now),
            )
        snapshot = self.get(job_id)
        self.pending.put(job_id)
        return snapshot

    def get(self, job_id: str) -> dict | None:
        with self.connection() as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        return self.decode(row) if row else None

    def recent(self, limit: int) -> list[dict]:
        with self.connection() as db:
            rows = db.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC, id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self.decode(row) for row in rows]

    def _prune_history(self) -> None:
        """Keep finished history bounded on free hosts with tiny ephemeral disks."""
        with self.lock, self.connection() as db:
            keepers = db.execute(
                """
                SELECT id FROM jobs
                WHERE status IN ('done', 'failed')
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,
                (self.history_limit,),
            ).fetchall()
            keep_ids = {row["id"] for row in keepers}
            finished = db.execute(
                "SELECT id FROM jobs WHERE status IN ('done', 'failed')"
            ).fetchall()
            drop = [row["id"] for row in finished if row["id"] not in keep_ids]
            for job_id in drop:
                db.execute("DELETE FROM jobs WHERE id=?", (job_id,))

    @staticmethod
    def decode(row) -> dict:
        job = dict(row)
        job["input"] = json.loads(job["input"])
        job["result"] = json.loads(job["result"]) if job["result"] else None
        return job

    def _execute(self, job_id: str):
        job = self.get(job_id)
        while not self.stop_event.is_set() and job["attempts"] < job["max_attempts"]:
            with self.connection() as db:
                db.execute("""
                    UPDATE jobs SET status='running', attempts=attempts+1,
                    error=NULL, updated_at=? WHERE id=?
                """, (self.now(), job_id))
            if self.stop_event.wait(self.delay):
                return
            try:
                payload = PredictionInput.model_validate(job["input"])
                result = PredictionResult.model_validate(self.predict(payload.features()))
            except Exception:
                logger.exception("Prediction attempt failed for job %s", job_id)
                job = self.get(job_id)
                terminal = job["attempts"] >= job["max_attempts"]
                with self.connection() as db:
                    db.execute("""
                        UPDATE jobs SET status=?, error=?, updated_at=? WHERE id=?
                    """, (
                        "failed" if terminal else "queued",
                        "Prediction failed after all attempts." if terminal
                        else "Prediction failed; retrying.",
                        self.now(), job_id,
                    ))
                if terminal or self.stop_event.wait(self.retry_delay):
                    if terminal:
                        self._prune_history()
                    return
            else:
                with self.connection() as db:
                    db.execute("""
                        UPDATE jobs SET status='done', result=?, error=NULL,
                        updated_at=? WHERE id=?
                    """, (result.model_dump_json(), self.now(), job_id))
                self._prune_history()
                return

    def _work(self):
        while not self.stop_event.is_set():
            try:
                job_id = self.pending.get(timeout=0.1)
            except Empty:
                continue
            try:
                self._execute(job_id)
            except Exception:
                # Storage failure must not silently kill the consumer.
                logger.exception("Worker storage error for job %s; restart to recover", job_id)
            finally:
                self.pending.task_done()
