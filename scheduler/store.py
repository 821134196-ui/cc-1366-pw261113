"""Durable scheduler state.

SQLite is the single source of truth so that a restart, a crash between
"trigger computed" and "trigger delivered", or a wall-clock jump can all
be reconciled from disk rather than from memory.

``jobs``
    Static definition: ``interval`` (every N seconds) or ``calendar``
    (cron expression + timezone).  ``coalesce`` overrides the scheduler's
    catch-up policy per job when set.

``job_state``
    Mutable per-job state: ``cursor`` (last calendar instant *processed*),
    ``last_enqueued`` (last trigger handed to the queue), ``last_elapsed``
    (elapsed reading at the last interval tick, used to tell process
    suspension from wall jumps), ``interval_acc`` (elapsed seconds
    carried toward the next interval fire) and ``interval_seq`` (a
    restart-safe fire counter so interval runs never collide when the
    wall clock repeats a timestamp).

``runs``
    One row per scheduled occurrence, written before delivery.  The
    unique ``(job_id, occurrence_key)`` is the idempotency fence: a
    restart or a backwards wall step that recomputes the same occurrence
    cannot enqueue it twice.  ``occurrence_key`` is the UTC instant for
    calendar jobs and ``seq:<n>`` for interval jobs.  For a coalesced
    catch-up the most recent occurrence is the delivered lead row and
    every skipped instant keeps its own ``status='coalesced'`` row with
    the lead's ``coalesced_for`` JSON, so a single delivery can still be
    audited back to all N missed instants.

``meta``
    ``last_wall`` / ``last_elapsed`` as last persisted by :meth:`tick`,
    plus ``last_jump`` diagnostics.  On startup this separates a clock
    jump that happened while the service was down from a normal restart.

Every scheduling cycle commits its run rows, cursor update and meta
together, so a process killed mid-cycle sees either the whole step or
none of it.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Optional

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id           TEXT PRIMARY KEY,
    kind             TEXT NOT NULL CHECK (kind IN ('interval', 'calendar')),
    interval_seconds REAL,
    calendar_expr    TEXT,
    timezone         TEXT,
    interval_anchor  TEXT,
    coalesce         INTEGER,
    created_at       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS job_state (
    job_id        TEXT PRIMARY KEY REFERENCES jobs(job_id),
    cursor        TEXT,
    last_enqueued TEXT,
    last_elapsed  REAL,
    interval_acc  REAL NOT NULL DEFAULT 0,
    interval_seq  INTEGER NOT NULL DEFAULT 0,
    updated_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    run_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id          TEXT NOT NULL REFERENCES jobs(job_id),
    occurrence_key  TEXT NOT NULL,
    scheduled_for   TEXT NOT NULL,
    enqueued_at     TEXT,
    delivered_at    TEXT,
    status          TEXT NOT NULL DEFAULT 'pending',
    catch_up        INTEGER NOT NULL DEFAULT 0,
    coalesced_for   TEXT,
    UNIQUE (job_id, occurrence_key)
);

CREATE INDEX IF NOT EXISTS runs_job_time ON runs (job_id, scheduled_for);
CREATE INDEX IF NOT EXISTS runs_status ON runs (status);

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


@dataclass(frozen=True)
class Job:
    job_id: str
    kind: str  # "interval" | "calendar"
    interval_seconds: Optional[float] = None
    calendar_expr: Optional[str] = None
    timezone: Optional[str] = None
    interval_anchor: Optional[str] = None
    coalesce: Optional[bool] = None


@dataclass
class JobState:
    cursor: Optional[str] = None
    last_enqueued: Optional[str] = None
    last_elapsed: Optional[float] = None
    interval_acc: float = 0.0
    interval_seq: int = 0


class Store:
    def __init__(self, path: str = ":memory:") -> None:
        self._conn = sqlite3.connect(path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        try:
            yield self._conn
        except BaseException:
            self._conn.rollback()
            raise
        else:
            self._conn.commit()

    # -- jobs -----------------------------------------------------------
    def add_job(self, job: Job, created_at: str) -> None:
        with self.transaction() as c:
            c.execute(
                "INSERT OR IGNORE INTO jobs "
                "(job_id, kind, interval_seconds, calendar_expr, timezone, "
                " interval_anchor, coalesce, created_at) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (
                    job.job_id,
                    job.kind,
                    job.interval_seconds,
                    job.calendar_expr,
                    job.timezone,
                    job.interval_anchor,
                    None if job.coalesce is None else int(job.coalesce),
                    created_at,
                ),
            )
            c.execute(
                "INSERT OR IGNORE INTO job_state (job_id, cursor, updated_at) "
                "VALUES (?,?,?)",
                (
                    job.job_id,
                    created_at if job.kind == "calendar" else None,
                    created_at,
                ),
            )

    def jobs(self) -> list[Job]:
        rows = self._conn.execute("SELECT * FROM jobs ORDER BY job_id").fetchall()
        return [
            Job(
                job_id=r["job_id"],
                kind=r["kind"],
                interval_seconds=r["interval_seconds"],
                calendar_expr=r["calendar_expr"],
                timezone=r["timezone"],
                interval_anchor=r["interval_anchor"],
                coalesce=None if r["coalesce"] is None else bool(r["coalesce"]),
            )
            for r in rows
        ]

    def get_job(self, job_id: str) -> Optional[Job]:
        for j in self.jobs():
            if j.job_id == job_id:
                return j
        return None

    # -- state ----------------------------------------------------------
    def state(self, job_id: str) -> JobState:
        row = self._conn.execute(
            "SELECT * FROM job_state WHERE job_id=?", (job_id,)
        ).fetchone()
        if row is None:
            return JobState()
        return JobState(
            cursor=row["cursor"],
            last_enqueued=row["last_enqueued"],
            last_elapsed=row["last_elapsed"],
            interval_acc=row["interval_acc"] or 0.0,
            interval_seq=row["interval_seq"] or 0,
        )

    def save_job_state(
        self,
        job_id: str,
        *,
        cursor: Optional[str],
        last_enqueued: Optional[str],
        last_elapsed: Optional[float],
        interval_acc: float,
        interval_seq: int,
        updated_at: str,
        conn: Optional[sqlite3.Connection] = None,
    ) -> None:
        c = conn or self._conn
        c.execute(
            "UPDATE job_state SET cursor=?, last_enqueued=?, last_elapsed=?, "
            "interval_acc=?, interval_seq=?, updated_at=? WHERE job_id=?",
            (
                cursor,
                last_enqueued,
                last_elapsed,
                interval_acc,
                interval_seq,
                updated_at,
                job_id,
            ),
        )

    # -- runs -----------------------------------------------------------
    def record_run(
        self,
        job_id: str,
        occurrence_key: str,
        scheduled_for: str,
        enqueued_at: str,
        *,
        status: str = "pending",
        catch_up: bool = False,
        coalesced_for: Optional[list[str]] = None,
        conn: Optional[sqlite3.Connection] = None,
    ) -> bool:
        """Insert a scheduled occurrence.  Returns False if it existed."""
        c = conn or self._conn
        cur = c.execute(
            "INSERT OR IGNORE INTO runs "
            "(job_id, occurrence_key, scheduled_for, enqueued_at, status, "
            " catch_up, coalesced_for) VALUES (?,?,?,?,?,?,?)",
            (
                job_id,
                occurrence_key,
                scheduled_for,
                enqueued_at,
                status,
                int(catch_up),
                json.dumps(coalesced_for) if coalesced_for else None,
            ),
        )
        return cur.rowcount == 1

    def mark_delivered(
        self,
        job_id: str,
        occurrence_key: str,
        delivered_at: str,
        *,
        conn: Optional[sqlite3.Connection] = None,
    ) -> None:
        c = conn or self._conn
        c.execute(
            "UPDATE runs SET delivered_at=?, status='delivered' "
            "WHERE job_id=? AND occurrence_key=?",
            (delivered_at, job_id, occurrence_key),
        )

    def pending_runs(self) -> list[dict]:
        rows = self._conn.execute(
            "SELECT * FROM runs WHERE status='pending' ORDER BY scheduled_for, run_id"
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["coalesced_for"] = (
                json.loads(d["coalesced_for"]) if d["coalesced_for"] else []
            )
            d["catch_up"] = bool(d["catch_up"])
            out.append(d)
        return out

    def runs(self, job_id: Optional[str] = None) -> list[dict]:
        sql = "SELECT * FROM runs"
        args: tuple = ()
        if job_id is not None:
            sql += " WHERE job_id=?"
            args = (job_id,)
        sql += " ORDER BY scheduled_for, run_id"
        out = []
        for r in self._conn.execute(sql, args).fetchall():
            d = dict(r)
            d["coalesced_for"] = (
                json.loads(d["coalesced_for"]) if d["coalesced_for"] else []
            )
            d["catch_up"] = bool(d["catch_up"])
            out.append(d)
        return out

    # -- meta -----------------------------------------------------------
    def get_meta(self, key: str) -> Optional[str]:
        row = self._conn.execute(
            "SELECT value FROM meta WHERE key=?", (key,)
        ).fetchone()
        return None if row is None else row["value"]

    def set_meta(
        self,
        key: str,
        value: str,
        conn: Optional[sqlite3.Connection] = None,
    ) -> None:
        c = conn or self._conn
        c.execute(
            "INSERT INTO meta (key, value) VALUES (?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )
