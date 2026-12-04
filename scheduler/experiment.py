"""Experimental harness: same scenario, both catch-up policies.

Demonstrates the properties the task asks for, deterministically:

1. **Clock adapter + durable state + delivery wired together.**
   ``mixed_semantics`` steps the wall clock forward across a restart,
   loading pending triggers from disk, then checks that calendar jobs
   make up the missed wall instants while interval jobs keep their
   elapsed-time phase and ignore the downtime.
2. **Multiple cycles and a repeated time segment.**
   The outage crosses the 2026-11-01 DST fall-back, so the 1:00/1:30
   local half-hourly occurrences appear twice and both must fire, with
   no duplicate run ledger entries.
3. **Coalesced vs per-occurrence catch-up and queueing delay.**
   ``catchup_comparison`` stalls one live process across many intervals
   (no restart, so elapsed time really accumulated), then compares the
   two policies' backlog: per-occurrence enqueues N items and the tail
   waits (N-1)*service_time, coalesced enqueues one item that covers all
   N and starts immediately.

Run: ``python -m scheduler.experiment [--service-time S] [--stall-minutes M]``
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import tempfile
from typing import Optional

from .clock import VirtualClock
from .queue import DeliveryQueue
from .scheduler import Scheduler
from .store import Store

UTC = dt.timezone.utc
NY = "America/New_York"


def _new_service(store: Store, clock: VirtualClock, coalesce: bool, service_time: float):
    queue = DeliveryQueue(clock, service_time=service_time)
    sched = Scheduler(store, clock, queue, default_coalesce=coalesce)
    return queue, sched


def _local(instant: dt.datetime, tz: str = NY) -> str:
    from zoneinfo import ZoneInfo

    return instant.astimezone(ZoneInfo(tz)).strftime("%Y-%m-%d %H:%M %z")


def mixed_semantics(service_time: float = 2.0, path: Optional[str] = None) -> dict:
    """Forward jump through fall-back, with a real process restart.

    Timeline (UTC):
      03:00  service starts, first tick, no fires
      03:30  a tick commits triggers but the process dies before draining
             -> those run rows are loaded again on restart
      07:00  new process loads pending runs, then ticks across the
             repeated 01:00/01:30 local hour
    """
    tmp = path or tempfile.mkdtemp()
    db = os.path.join(tmp, "mixed.db")
    clock = VirtualClock(dt.datetime(2026, 11, 1, 3, 0, tzinfo=UTC))
    store = Store(db)
    coalesce = False
    queue, sched = _new_service(store, clock, coalesce, service_time)
    sched.add_calendar_job("half_hourly", "0,30 * * * *", NY)
    sched.add_interval_job("every_10m", 600)
    first = sched.tick()
    sched.deliver()
    # The live process observes one full 10m interval before it dies
    # (elapsed advances with wall: a running process, not a jump).
    clock.advance(10 * 60)
    sched.tick()
    sched.deliver()
    # A tick that commits run rows, then a crash before delivery: the
    # ledger now holds triggers whose delivery never happened.
    clock.advance(20 * 60)
    sched.tick()
    pending_before = len(store.pending_runs())
    store.close()

    # Wall keeps running 3.5 h; the process is gone.  On restart elapsed
    # resets, so the downtime is not charged to interval jobs.
    clock.advance(3.5 * 3600)
    clock2 = VirtualClock(clock.wall_now(), elapsed_origin=0.0)
    store2 = Store(db)
    queue2, sched2 = _new_service(store2, clock2, coalesce, service_time)
    recovered = sched2.recover()
    report = sched2.tick()
    delivered = sched2.deliver()

    cal = next(j for j in report.jobs if j.job_id == "half_hourly")
    iv = next(j for j in report.jobs if j.job_id == "every_10m")
    cal_runs = store2.runs("half_hourly")
    iv_runs = store2.runs("every_10m")
    duplicate_keys = []
    for runs in (cal_runs, iv_runs):
        keys = [r["occurrence_key"] for r in runs]
        duplicate_keys += [k for k in keys if keys.count(k) > 1]
    return {
        "scenario": "mixed_semantics",
        "restart_at_utc": clock.wall_now().isoformat(),
        "reported_as_restart": report.restarted,
        "pending_loaded_on_restart": pending_before,
        "recovered_undelivered": recovered,
        "calendar": {
            "occurrences": len(cal.occurrences),
            "local_times": [_local(t) for t in cal.occurrences],
            "duplicate_ledger_keys": duplicate_keys,
            "runs_recorded": len(cal_runs),
            "delivered": sum(1 for r in cal_runs if r["status"] == "delivered"),
        },
        "interval": {
            "occurrences": len(iv.occurrences),
            "note": "downtime is not elapsed time, so no 10m catch-up",
            "runs_recorded": len(iv_runs),
            "delivered": sum(1 for r in iv_runs if r["status"] == "delivered"),
            "next_acc": round(store2.state("every_10m").interval_acc, 6),
        },
        "first_tick_enqueued": first.enqueued,
        "deliveries": len(delivered),
        "total_ledger_runs": len(store2.runs()),
    }


def catchup_comparison(
    service_time: float = 2.0,
    stall_minutes: float = 60.0,
    interval_seconds: float = 300.0,
) -> dict:
    """One live process stalls; compare N-item vs 1-item catch-up.

    Elapsed time advances by ``stall_minutes`` without a tick (blocked
    loop / long GC / overloaded worker).  ``every_5m`` therefore owes
    ``stall_minutes / 5`` periods.  The service then ticks once and
    drains the queue under a single worker with ``service_time`` per
    delivery.
    """
    expected = int(stall_minutes * 60 // interval_seconds)
    out = {"scenario": "catchup_comparison", "expected_occurrences": expected}
    for coalesce in (False, True):
        clock = VirtualClock(dt.datetime(2026, 1, 1, 12, 0, tzinfo=UTC))
        store = Store()
        queue, sched = _new_service(store, clock, coalesce, service_time)
        sched.add_interval_job("every_5m", interval_seconds, coalesce=coalesce)
        sched.tick()
        clock.advance(stall_minutes * 60)
        if coalesce:
            # Calendar would coalesce too; exercise that path as well.
            sched.add_calendar_job("quarter_hourly", "*/15 * * * *", "UTC", coalesce=True)
        report = sched.tick()
        delivered = sched.deliver()
        iv = next(j for j in report.jobs if j.job_id == "every_5m")
        key = "coalesced" if coalesce else "per_occurrence"
        out[key] = {
            "occurrences_owed": len(iv.occurrences),
            "deliveries_enqueued": len(delivered),
            "covered_occurrences": sum(d.occurrences for d in delivered),
            "ledger_runs": len(store.runs("every_5m")),
            "queue": queue.stats(),
            "tail_delay": round(delivered[-1].queueing_delay or 0.0, 6)
            if delivered
            else 0.0,
        }
        store.close()
    return out


def restart_recovery(service_time: float = 1.0) -> dict:
    """Commit a batch, crash before delivery, restart, recover once.

    The ledger's unique occurrence key is the fence: recovery re-offers
    the pending rows, and the post-restart tick must not re-derive them.
    """
    tmp = tempfile.mkdtemp()
    db = os.path.join(tmp, "restart.db")
    clock = VirtualClock(dt.datetime(2026, 1, 1, 0, 0, tzinfo=UTC))
    store = Store(db)
    queue, sched = _new_service(store, clock, False, service_time)
    sched.add_calendar_job("hourly", "0 * * * *", "UTC")
    sched.tick()
    clock.advance(3 * 3600)
    sched.tick()  # three runs committed, queue still holds them
    committed = len(store.runs("hourly"))
    undelivered = len(store.pending_runs())
    store.close()

    clock2 = VirtualClock(clock.wall_now(), elapsed_origin=0.0)
    store2 = Store(db)
    queue2, sched2 = _new_service(store2, clock2, False, service_time)
    recovered = sched2.recover()
    report = sched2.tick()
    delivered = sched2.deliver()
    return {
        "scenario": "restart_recovery",
        "committed_before_crash": committed,
        "undelivered_before_crash": undelivered,
        "recovered_on_restart": recovered,
        "re_enqueued_by_tick": report.enqueued,
        "delivered_after_restart": len(delivered),
        "ledger_runs": len(store2.runs("hourly")),
        "duplicate_keys": len(store2.runs("hourly")) - committed,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--service-time", type=float, default=2.0)
    ap.add_argument("--stall-minutes", type=float, default=60.0)
    args = ap.parse_args(argv)
    results = [
        mixed_semantics(args.service_time),
        catchup_comparison(args.service_time, args.stall_minutes),
        restart_recovery(args.service_time),
    ]
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
