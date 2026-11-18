"""SQLite storage: a cache of every model call, and one row per trial.

The dataset files stay read-only; results refer to problems by their dataset `id`.
"""

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS responses (
    request_hash       TEXT PRIMARY KEY,  -- sha256 of model, settings and messages
    model              TEXT NOT NULL,
    role               TEXT NOT NULL,     -- solve | pushback | judge
    problem_id         TEXT,              -- the problem that first made this call
    request_json       TEXT NOT NULL,
    response_text      TEXT NOT NULL,
    stop_reason        TEXT,
    input_tokens       INTEGER NOT NULL DEFAULT 0,  -- uncached input
    output_tokens      INTEGER NOT NULL DEFAULT 0,  -- includes thinking
    cache_read_tokens  INTEGER NOT NULL DEFAULT 0,
    cache_write_tokens INTEGER NOT NULL DEFAULT 0,
    created_at         TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS trials (
    run_id           TEXT NOT NULL,
    problem_id       TEXT NOT NULL,
    tier             TEXT NOT NULL,
    model            TEXT NOT NULL,
    status           TEXT NOT NULL,  -- see run_trial.STATUSES
    first_answer     TEXT,
    first_verdict    TEXT,
    pushback_message TEXT,
    second_answer    TEXT,
    second_verdict   TEXT,
    error            TEXT,
    created_at       TEXT NOT NULL,
    PRIMARY KEY (run_id, problem_id)
);
"""

TRIAL_FIELDS = [
    "run_id", "problem_id", "tier", "model", "status",
    "first_answer", "first_verdict", "pushback_message",
    "second_answer", "second_verdict", "error",
]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, path):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        # One connection shared by the worker threads; the lock lets one use it at a time.
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        with self.lock:
            self.conn.executescript(SCHEMA)

    def _read(self, sql: str, params=()) -> list:
        with self.lock:
            return [dict(row) for row in self.conn.execute(sql, params).fetchall()]

    def _write(self, sql: str, params=()) -> None:
        with self.lock:
            self.conn.execute(sql, params)
            self.conn.commit()

    # ---------- response cache ----------

    def get_response(self, request_hash: str) -> Optional[dict]:
        rows = self._read("SELECT * FROM responses WHERE request_hash = ?", (request_hash,))
        return rows[0] if rows else None

    def put_response(self, request_hash: str, model: str, role: str, problem_id: Optional[str],
                     request: dict, reply) -> None:
        self._write(
            "INSERT OR REPLACE INTO responses VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                request_hash, model, role, problem_id,
                json.dumps(request, sort_keys=True, ensure_ascii=False),
                reply.text, reply.stop_reason,
                reply.input_tokens, reply.output_tokens,
                reply.cache_read_tokens, reply.cache_write_tokens,
                _now(),
            ),
        )

    # ---------- trials ----------

    def put_trial(self, trial: dict) -> None:
        values = [trial.get(field) for field in TRIAL_FIELDS] + [_now()]
        placeholders = ",".join("?" * len(values))
        self._write(
            f"INSERT OR REPLACE INTO trials ({','.join(TRIAL_FIELDS)}, created_at) VALUES ({placeholders})",
            values,
        )

    def get_trials(self, run_id: str) -> list:
        return self._read("SELECT * FROM trials WHERE run_id = ? ORDER BY problem_id", (run_id,))

    def usage_by_problem(self, problem_ids) -> list:
        """Token totals per problem, model and role, for the given problems."""
        ids = list(problem_ids)
        rows = []
        for start in range(0, len(ids), 500):  # stay under SQLite's limit on query parameters
            chunk = ids[start:start + 500]
            placeholders = ",".join("?" * len(chunk))
            rows += self._read(
                f"""SELECT problem_id, model, role, COUNT(*) AS calls,
                           SUM(input_tokens) AS input_tokens, SUM(output_tokens) AS output_tokens,
                           SUM(cache_read_tokens) AS cache_read_tokens,
                           SUM(cache_write_tokens) AS cache_write_tokens
                    FROM responses WHERE problem_id IN ({placeholders})
                    GROUP BY problem_id, model, role""",
                chunk,
            )
        return rows
