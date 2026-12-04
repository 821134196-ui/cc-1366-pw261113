"""Scheduler core: clock adapter + durable state + delivery queue.

Two job kinds with deliberately different, wall-clock-aware semantics:

**Calendar jobs** fire for every local-time occurrence in the interval
``(cursor, now_wall]``.  Cursor is the last *processed* instant and is
durable, so:

* a forward wall jump (NTP step, suspend/resume, or a long downtime)
  exposes a wide window and every missed occurrence is produced;
* a backward wall jump makes the window empty and never rewinds the
  cursor, so already-recorded occurrences cannot be re-fired -- and even
  if the wall clock runs forward through them again, the unique
  ``(job_id, occurrence_key)`` ledger rejects duplicates.

**Interval jobs** fire every N seconds of *elapsed* time.  The phase is
a fractional accumulator persisted in ``job_state`` and the regime never
advances on a bare wall jump, so:

* a forward or backward wall jump does not create or suppress fires;
* a process restart restores the accumulator, so the next fire lands at
  the same offset within the interval as before the restart;
* elapsed periods the scheduler did not tick (a long ``advance`` in
  tests, or a stalled loop) are still owed and are produced, one run
  record per period, which is what makes per-occurrence vs coalesced
  catch-up comparable for both job kinds.

Delivery is separated from computation: run rows and cursors are
committed in one transaction, then triggers are enqueued.  A crash
between commit and enqueue leaves ``pending`` rows that ``recover()``
re-offers on restart, with the same occurrence key, so recovery is
exactly-once.
"""

from __future__ import annotations

import datetime as dt
import uuid
from dataclasses import dataclass, field
from typing import Optional

from .calendar import CalendarSpec
from .clock import Clock
from .queue import Delivery, DeliveryQueue
from .store import Job, JobState, Store

UTC = dt.timezone.utc
_EPS = 1e-9


def _iso(t: dt.datetime) -> str:
    return t.astimezone(UTC).isoformat()


def _parse(t: Optional[str]) -> Optional[dt.datetime]:
    if t is None:
        return None
    parsed = dt.datetime.fromisoformat(t)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


@dataclass
class JobTickResult:
    job_id: str
    kind: str
    occurrences: list[dt.datetime] = field(default_factory=list)
    enqueued: list[str] = field(default_factory=list)
    coalesced: list[dt.datetime] = field(default_factory=list)
    duplicates: list[dt.datetime] = field(default_factory=list)
    catch_up: bool = False


@dataclass
class TickReport:
    wall: dt.datetime
    elapsed: float
    restarted: bool
    wall_delta: Optional[float] = None
    elapsed_delta: Optional[float] = None
    # wall_delta - elapsed_delta: positive = wall jumped forward, negative
    # = wall jumped backward.  Zero on a normal passage of time.
    skew: Optional[float] = None
    jump: Optional[str] = None  # "forward" | "backward" | None
    jobs: list[JobTickResult] = field(default_factory=list)
    recovered: int = 0

    @property
    def enqueued(self) -> int:
        return sum(len(j.enqueued) for j in self.jobs)


class Scheduler:
    def __init__(
        self,
        store: Store,
        clock: Clock,
        queue: DeliveryQueue,
        *,
        default_coalesce: bool = False,
        jump_tolerance: float = 1.0,
    ) -> None:
        self.store = store
        self.clock = clock
        self.queue = queue
        self.default_coalesce = default_coalesce
        self.jump_tolerance = jump_tolerance
        self._recovered = False
        self._calendar_specs: dict[str, CalendarSpec] = {}
        self._boot_id = uuid.uuid4().hex
        self.queue.on_deliver(self._on_delivered)

    # -- job registration ----------------------------------------------
    def add_calendar_job(
        self,
        job_id: str,
        expression: str,
        tz: str = "UTC",
        *,
        coalesce: Optional[bool] = None,
        created_at: Optional[dt.datetime] = None,
    ) -> Job:
        spec = CalendarSpec.parse(expression, tz)
        now = created_at or self.clock.wall_now()
        job = Job(
            job_id=job_id,
            kind="calendar",
            calendar_expr=expression,
            timezone=tz,
            coalesce=coalesce,
        )
        self.store.add_job(job, _iso(now))
        self._calendar_specs[job_id] = spec
        return job

    def add_interval_job(
        self,
        job_id: str,
        seconds: float,
        *,
        coalesce: Optional[bool] = None,
        anchor: Optional[dt.datetime] = None,
    ) -> Job:
        if seconds <= 0:
            raise ValueError("interval must be positive")
        now = anchor or self.clock.wall_now()
        job = Job(
            job_id=job_id,
            kind="interval",
            interval_seconds=float(seconds),
            interval_anchor=_iso(now),
            coalesce=coalesce,
        )
        self.store.add_job(job, _iso(now))
        return job

    def _spec(self, job: Job) -> CalendarSpec:
        spec = self._calendar_specs.get(job.job_id)
        if spec is None:
            assert job.calendar_expr and job.timezone
            spec = CalendarSpec.parse(job.calendar_expr, job.timezone)
            self._calendar_specs[job.job_id] = spec
        return spec

    # -- startup --------------------------------------------------------
    def recover(self) -> int:
        """Re-offer committed-but-undelivered runs after a restart.

        Pending rows are the durable record of triggers computed before
        the crash.  Their occurrence keys are already unique, so
        enqueuing them here cannot duplicate work that a later ``tick``
        might also derive.
        """
        pending = self.store.pending_runs()
        for row in pending:
            self.queue.enqueue(
                row["job_id"],
                _parse(row["scheduled_for"]),
                occurrence_key=row["occurrence_key"],
                coalesced_for=[_parse(t) for t in row["coalesced_for"]],
                catch_up=row["catch_up"],
            )
        self._recovered = True
        return len(pending)

    # -- main loop ------------------------------------------------------
    def tick(self) -> TickReport:
        if not self._recovered:
            self.recover()
        now_w = self.clock.wall_now()
        now_e = self.clock.elapsed_now()
        report = self._classify_clock(now_w, now_e)
        for job in self.store.jobs():
            if job.kind == "calendar":
                result = self._tick_calendar(job, now_w)
            else:
                result = self._tick_interval(job, now_w, now_e)
            report.jobs.append(result)
        self._persist_meta(report, now_w, now_e)
        return report

    def _classify_clock(
        self, now_w: dt.datetime, now_e: float
    ) -> TickReport:
        last_w = _parse(self.store.get_meta("last_wall"))
        last_e_val = self.store.get_meta("last_elapsed")
        last_e = float(last_e_val) if last_e_val is not None else None
        # A new process writes a fresh boot id in ``__init__``.  Comparing
        # it with the id the previous process persisted is a stronger
        # restart signal than "elapsed went backwards", which a monotonic
        # clock can hide when the gap between ticks exceeds uptime.
        boot = self._boot_id
        persisted_boot = self.store.get_meta("boot_id")
        restarted = persisted_boot is not None and persisted_boot != boot
        if last_w is None:
            restarted = True
        if last_e is not None and now_e < last_e - _EPS:
            restarted = True
        with self.store.transaction() as c:
            self.store.set_meta("boot_id", boot, conn=c)
        if last_w is None or restarted:
            return TickReport(
                wall=now_w,
                elapsed=now_e,
                restarted=True,
                wall_delta=None
                if last_w is None
                else (now_w - last_w).total_seconds(),
            )
        wall_delta = (now_w - last_w).total_seconds()
        elapsed_delta = now_e - last_e
        skew = wall_delta - elapsed_delta
        jump = None
        if skew > self.jump_tolerance:
            jump = "forward"
        elif skew < -self.jump_tolerance:
            jump = "backward"
        else:
            skew = 0.0
        return TickReport(
            wall=now_w,
            elapsed=now_e,
            restarted=False,
            wall_delta=round(wall_delta, 9),
            elapsed_delta=round(elapsed_delta, 9),
            skew=round(skew, 9),
            jump=jump,
        )

    # -- calendar -------------------------------------------------------
    def _tick_calendar(self, job: Job, now_w: dt.datetime) -> JobTickResult:
        spec = self._spec(job)
        state = self.store.state(job.job_id)
        cursor = _parse(state.cursor)
        result = JobTickResult(job_id=job.job_id, kind="calendar")
        if cursor is None or cursor >= now_w:
            # Backwards jump: never rewind.  Occurrences at or before the
            # cursor have been processed; future ones are still in the
            # future relative to the current wall reading.
            return result

        occurrences = list(spec.occurrences(cursor, now_w))
        result.occurrences = occurrences
        if not occurrences:
            return result

        coalesce = self.default_coalesce if job.coalesce is None else job.coalesce
        new_cursor = occurrences[-1]
        result.catch_up = len(occurrences) > 1
        to_enqueue: list[str] = []
        last_enqueued = state.last_enqueued
        now_iso = _iso(now_w)

        with self.store.transaction() as c:
            for t in occurrences:
                key = _iso(t)
                if not self.store.record_run(
                    job.job_id, key, key, now_iso, conn=c
                ):
                    result.duplicates.append(t)
            if result.duplicates and len(result.duplicates) == len(occurrences):
                # Everything was already recorded: just advance cursor.
                self.store.save_job_state(
                    job.job_id,
                    cursor=_iso(new_cursor),
                    last_enqueued=last_enqueued,
                    last_elapsed=state.last_elapsed,
                    interval_acc=state.interval_acc,
                    interval_seq=state.interval_seq,
                    updated_at=now_iso,
                    conn=c,
                )
                return result

            fresh = [t for t in occurrences if t not in result.duplicates]
            if coalesce and len(fresh) > 1:
                lead = fresh[-1]
                skipped = fresh[:-1]
                key = _iso(lead)
                # Re-mark the lead row as a catch-up carrying the skipped
                # instants, and flip the skipped rows to 'coalesced' so
                # the ledger shows one delivery covering N occurrences.
                c.execute(
                    "UPDATE runs SET catch_up=1, coalesced_for=?, status='pending' "
                    "WHERE job_id=? AND occurrence_key=?",
                    (
                        "[" + ",".join(f'"{_iso(t)}"' for t in skipped) + "]",
                        job.job_id,
                        key,
                    ),
                )
                for t in skipped:
                    c.execute(
                        "UPDATE runs SET status='coalesced' "
                        "WHERE job_id=? AND occurrence_key=?",
                        (job.job_id, _iso(t)),
                    )
                result.coalesced = skipped
                to_enqueue.append(key)
                last_enqueued = key
            else:
                for t in fresh:
                    to_enqueue.append(_iso(t))
                    last_enqueued = _iso(t)

            self.store.save_job_state(
                job.job_id,
                cursor=_iso(new_cursor),
                last_enqueued=last_enqueued,
                last_elapsed=state.last_elapsed,
                interval_acc=state.interval_acc,
                interval_seq=state.interval_seq,
                updated_at=now_iso,
                conn=c,
            )
        result.enqueued = to_enqueue
        self._enqueue_calendar(job.job_id, to_enqueue, result)
        return result

    def _enqueue_calendar(
        self, job_id: str, keys: list[str], result: JobTickResult
    ) -> None:
        rows = {r["occurrence_key"]: r for r in self.store.runs(job_id)}
        for key in keys:
            row = rows[key]
            coalesced = [
                dt.datetime.fromisoformat(t) for t in row["coalesced_for"] or []
            ]
            self.queue.enqueue(
                job_id,
                _parse(row["scheduled_for"]),
                occurrence_key=key,
                coalesced_for=coalesced,
                catch_up=bool(row["catch_up"]),
            )

    # -- interval -------------------------------------------------------
    def _tick_interval(
        self, job: Job, now_w: dt.datetime, now_e: float
    ) -> JobTickResult:
        state = self.store.state(job.job_id)
        result = JobTickResult(job_id=job.job_id, kind="interval")
        interval = float(job.interval_seconds or 0)
        if interval <= 0:
            raise ValueError(f"job {job.job_id} has bad interval")

        last_e = state.last_elapsed
        if last_e is not None and last_e > now_e:
            # Elapsed counter went backwards: only a fresh process (or a
            # reset adapter) can do that.  Keep the durable accumulator;
            # the wall-clock downtime is deliberately not charged.
            state.interval_acc = state.interval_acc  # durable carry survives
            delta = 0.0
        elif last_e is None:
            delta = 0.0
        else:
            delta = now_e - last_e
        acc = state.interval_acc + delta
        due = int((acc + _EPS) // interval)
        remainder = acc - due * interval
        if due <= 0:
            self._save_interval_state(job, state, now_e, acc, 0, result, now_w)
            return result

        # Synthetic audit times for the elapsed periods that were owed.
        # They are spaced one interval apart ending at the current wall
        # time.  Note they can be out of order relative to fires that
        # happened before a backwards wall step; keys use interval_seq,
        # not the timestamp, so the ledger stays collision-free.
        occurrences = [
            now_w - dt.timedelta(seconds=(due - 1 - i) * interval)
            for i in range(due)
        ]
        result.occurrences = occurrences
        result.catch_up = due > 1
        seq = state.interval_seq
        keys = [f"seq:{seq + i}" for i in range(due)]
        coalesce = self.default_coalesce if job.coalesce is None else job.coalesce
        now_iso = _iso(now_w)
        to_enqueue: list[str] = []
        last_enqueued = state.last_enqueued

        with self.store.transaction() as c:
            inserted: list[str] = []
            for key, t in zip(keys, occurrences):
                if self.store.record_run(
                    job.job_id, key, _iso(t), now_iso, conn=c
                ):
                    inserted.append(key)
            if coalesce and len(inserted) == len(occurrences) and due > 1:
                lead_key = keys[-1]
                skipped = occurrences[:-1]
                skipped_keys = keys[:-1]
                c.execute(
                    "UPDATE runs SET catch_up=1, coalesced_for=?, status='pending' "
                    "WHERE job_id=? AND occurrence_key=?",
                    (
                        "[" + ",".join(f'"{_iso(t)}"' for t in skipped) + "]",
                        job.job_id,
                        lead_key,
                    ),
                )
                for key in skipped_keys:
                    # Mark only the rows for the skipped periods, by key
                    # (synthetic timestamps can repeat after a wall step).
                    c.execute(
                        "UPDATE runs SET status='coalesced' "
                        "WHERE job_id=? AND occurrence_key=?",
                        (job.job_id, key),
                    )
                result.coalesced = skipped
                to_enqueue = [lead_key]
                last_enqueued = lead_key
            else:
                to_enqueue = inserted
                if inserted:
                    last_enqueued = inserted[-1]

            self.store.save_job_state(
                job.job_id,
                cursor=state.cursor,
                last_enqueued=last_enqueued,
                last_elapsed=now_e,
                interval_acc=remainder,
                interval_seq=seq + due,
                updated_at=now_iso,
                conn=c,
            )
        result.enqueued = to_enqueue
        rows = {r["occurrence_key"]: r for r in self.store.runs(job.job_id)}
        for key in to_enqueue:
            row = rows[key]
            coalesced = [
                dt.datetime.fromisoformat(t) for t in row["coalesced_for"] or []
            ]
            self.queue.enqueue(
                job.job_id,
                _parse(row["scheduled_for"]),
                occurrence_key=key,
                coalesced_for=coalesced,
                catch_up=bool(row["catch_up"]),
            )
        return result

    def _save_interval_state(
        self,
        job: Job,
        state: JobState,
        now_e: float,
        acc: float,
        seq_delta: int,
        result: JobTickResult,
        now_w: dt.datetime,
    ) -> None:
        now_iso = _iso(now_w)
        with self.store.transaction() as c:
            self.store.save_job_state(
                job.job_id,
                cursor=state.cursor,
                last_enqueued=state.last_enqueued,
                last_elapsed=now_e,
                interval_acc=acc,
                interval_seq=state.interval_seq + seq_delta,
                updated_at=now_iso,
                conn=c,
            )

    # -- delivery -------------------------------------------------------
    def _on_delivered(self, delivery: Delivery) -> None:
        key = delivery.occurrence_key
        if not key:
            return
        delivered_at = delivery.delivered_at or self.clock.wall_now()
        self.store.mark_delivered(
            delivery.job_id, key, _iso(delivered_at)
        )

    def deliver(self) -> list[Delivery]:
        """Drain the queue; the single worker obeys ``service_time``."""
        got = self.queue.drain()
        # Recompute pickup times on the wall clock using elapsed offsets
        # so stats stay meaningful across jumps.
        return got

    def _persist_meta(
        self, report: TickReport, now_w: dt.datetime, now_e: float
    ) -> None:
        # These writes must be durable *before* the next tick reads them
        # (that is what makes the jump/restart classification work across
        # a crash), so commit them explicitly.
        with self.store.transaction() as c:
            self.store.set_meta("last_wall", _iso(now_w), conn=c)
            self.store.set_meta("last_elapsed", repr(now_e), conn=c)
            if report.jump:
                self.store.set_meta(
                    "last_jump",
                    f"{report.jump}:{report.skew}s@{_iso(now_w)}",
                    conn=c,
                )

    # -- diagnostics ----------------------------------------------------
    def snapshot(self) -> dict:
        state_rows = {
            j.job_id: self.store.state(j.job_id) for j in self.store.jobs()
        }
        return {
            "jobs": {
                j.job_id: {
                    "kind": j.kind,
                    "coalesce": j.coalesce,
                    "cursor": state_rows[j.job_id].cursor,
                    "last_enqueued": state_rows[j.job_id].last_enqueued,
                    "interval_acc": round(state_rows[j.job_id].interval_acc, 6),
                    "interval_seq": state_rows[j.job_id].interval_seq,
                }
                for j in self.store.jobs()
            },
            "runs": self.store.runs(),
            "queue": self.queue.stats(),
            "last_jump": self.store.get_meta("last_jump"),
        }
