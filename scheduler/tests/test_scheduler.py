"""Behavioural tests: clock adapter, calendar, interval, state, queue.

Run with: ``python -m unittest discover -s scheduler/tests -t .``
"""

from __future__ import annotations

import datetime as dt
import os
import tempfile
import unittest
from zoneinfo import ZoneInfo

from scheduler import (
    CalendarSpec,
    DeliveryQueue,
    Job,
    Scheduler,
    Store,
    VirtualClock,
)

UTC = dt.timezone.utc
NY = ZoneInfo("America/New_York")


def _at(*args) -> dt.datetime:
    return dt.datetime(*args, tzinfo=UTC)


class CalendarSpecTest(unittest.TestCase):
    def test_next_after_respects_zone_and_seconds(self):
        spec = CalendarSpec.parse("30 2 * * *", "America/New_York")
        after = _at(2026, 6, 1, 0, 0)
        nxt = spec.next_after(after)
        self.assertEqual(nxt.astimezone(NY).strftime("%H:%M %z"), "02:30 -0400")
        self.assertEqual(nxt.second, 0)

    def test_spring_forward_skips_nonexistent_local_time(self):
        spec = CalendarSpec.parse("30 2 * * *", "America/New_York")
        # 2026-03-08: 02:00-03:00 EST does not exist -> 02:30 never occurs.
        after = _at(2026, 3, 8, 5, 0)  # 00:00 EST
        until = _at(2026, 3, 8, 8, 0)  # 04:00 EDT
        self.assertEqual(list(spec.occurrences(after, until)), [])
        nxt = spec.next_after(after)
        self.assertEqual(nxt.astimezone(NY).strftime("%Y-%m-%d %H:%M"), "2026-03-09 02:30")

    def test_fall_back_emits_both_folds(self):
        spec = CalendarSpec.parse("30 1 * * *", "America/New_York")
        after = _at(2026, 11, 1, 4, 0)   # 00:00 EDT
        until = _at(2026, 11, 1, 7, 0)   # 02:00 EST
        occ = list(spec.occurrences(after, until))
        self.assertEqual(len(occ), 2)
        self.assertEqual(
            [(t.astimezone(NY).hour, t.astimezone(NY).fold) for t in occ],
            [(1, 0), (1, 1)],
        )
        self.assertEqual(occ[2 - 1] - occ[0], dt.timedelta(hours=1))

    def test_dom_and_dow_use_cron_or_semantics(self):
        # First of month OR Monday.  The cursor is June 1 12:00, so the
        # June 1 00:00 occurrence is already behind it; only June 8
        # remains (both rules would match it if it were a first).
        spec = CalendarSpec.parse("0 0 1 * 1", "UTC")
        after = _at(2026, 6, 1, 12, 0)
        until = _at(2026, 6, 9, 0, 0)
        days = sorted({t.day for t in spec.occurrences(after, until)})
        self.assertEqual(days, [8])
        # And OR-semantics: a Monday that is not the first still fires.
        spec2 = CalendarSpec.parse("0 0 1 7 1", "UTC")  # July, first OR Monday
        occ = sorted(
            t.day
            for t in spec2.occurrences(
                _at(2026, 6, 30, 23, 0), _at(2026, 7, 14, 0, 0)
            )
        )
        self.assertEqual(occ, [1, 6, 13])

    def test_invalid_spec_rejected(self):
        with self.assertRaises(ValueError):
            CalendarSpec.parse("0 0 * * *", "Mars/Olympus")
        with self.assertRaises(ValueError):
            CalendarSpec.parse("61 * * * *", "UTC")


class VirtualClockTest(unittest.TestCase):
    def test_advance_moves_both(self):
        c = VirtualClock(_at(2026, 1, 1))
        c.advance(120)
        self.assertEqual(c.elapsed_now(), 120)
        self.assertEqual(c.wall_now(), _at(2026, 1, 1, 0, 2))

    def test_jump_moves_only_wall(self):
        c = VirtualClock(_at(2026, 1, 1))
        jump = c.jump_by(3600)
        self.assertEqual(jump.direction, "forward")
        self.assertEqual(c.elapsed_now(), 0)
        back = c.jump_by(-1800)
        self.assertEqual(back.direction, "backward")
        self.assertEqual(c.elapsed_now(), 0)

    def test_suspend_and_restart(self):
        c = VirtualClock(_at(2026, 1, 1))
        c.advance(10)
        c.sleep_across_suspend(300)
        self.assertEqual(c.elapsed_now(), 10)
        c2 = c.fork_after_downtime(600)
        self.assertEqual(c2.elapsed_now(), 0)
        self.assertEqual(c2.wall_now(), c.wall_now() + dt.timedelta(seconds=600))


class _Fixture(unittest.TestCase):
    def make(self, *, coalesce=False, service_time=0.0, path=":memory:"):
        clock = VirtualClock(_at(2026, 1, 1))
        store = Store(path)
        queue = DeliveryQueue(clock, service_time=service_time)
        sched = Scheduler(store, clock, queue, default_coalesce=coalesce)
        self.addCleanup(store.close)
        return clock, store, queue, sched


class CalendarSchedulerTest(_Fixture):
    def test_forward_jump_catches_up_every_occurrence(self):
        clock, store, queue, sched = self.make()
        sched.add_calendar_job("hourly", "0 * * * *", "UTC")
        sched.tick()
        clock.advance(5 * 3600)
        report = sched.tick()
        job = report.jobs[0]
        self.assertEqual(len(job.occurrences), 5)
        self.assertEqual(
            [t.isoformat() for t in job.occurrences],
            [f"2026-01-01T0{h}:00:00+00:00" for h in (1, 2, 3, 4, 5)],
        )
        self.assertTrue(job.catch_up)
        self.assertEqual(len(store.runs("hourly")), 5)

    def test_backward_jump_never_refires_and_refeadvance_dedupes(self):
        clock, store, queue, sched = self.make()
        sched.add_calendar_job("hourly", "0 * * * *", "UTC")
        sched.tick()
        clock.advance(3 * 3600)
        sched.tick()
        before = len(store.runs("hourly"))
        clock.jump_by(-2 * 3600)
        r = sched.tick()
        self.assertEqual(r.jump, "backward")
        self.assertEqual(r.jobs[0].occurrences, [])
        clock.advance(2 * 3600)
        r = sched.tick()
        self.assertEqual(r.jobs[0].occurrences, [])
        self.assertEqual(r.jobs[0].duplicates, [])
        clock.advance(3600)
        r = sched.tick()
        self.assertEqual(len(r.jobs[0].occurrences), 1)
        self.assertEqual(len(store.runs("hourly")), before + 1)

    def test_repeated_ledger_key_blocks_duplicate(self):
        _, store, _, _ = self.make()
        store.add_job(
            Job(
                job_id="j", kind="calendar", calendar_expr="0 * * * *", timezone="UTC"
            ),
            "2026-01-01T00:00:00+00:00",
        )
        self.assertTrue(store.record_run("j", "2026-01-01T01:00:00+00:00", "k", "n"))
        self.assertFalse(store.record_run("j", "2026-01-01T01:00:00+00:00", "k", "n"))

    def test_fall_back_across_dst_fires_twice_no_dupes(self):
        clock, store, queue, sched = self.make()
        sched.add_calendar_job("half", "0,30 * * * *", "America/New_York")
        clock.set_wall(_at(2026, 11, 1, 4, 30))  # 00:30 EDT
        sched.tick()
        clock.advance(3 * 3600)  # -> 02:30 EST, crossing the repeat
        report = sched.tick()
        occ = report.jobs[0].occurrences
        local = {t.astimezone(NY).strftime("%H:%M") for t in occ}
        # 00:30 is behind the cursor at creation; the repeated hour is
        # fully covered.
        self.assertEqual(local, {"01:00", "01:30", "02:00", "02:30"})
        keys = [r["occurrence_key"] for r in store.runs("half")]
        self.assertEqual(len(keys), len(set(keys)))
        # Both repeated-hour 01:00 occurrences present, folds 0 and 1.
        folds = [
            t.astimezone(NY).fold
            for t in occ
            if t.astimezone(NY).strftime("%H:%M") == "01:00"
        ]
        self.assertEqual(folds, [0, 1])

    def test_calendar_after_multiple_cycles(self):
        clock, store, queue, sched = self.make()
        sched.add_calendar_job("q", "*/15 * * * *", "UTC")
        sched.tick()
        for _ in range(4):
            clock.advance(3600)
            sched.tick()
            sched.deliver()
        self.assertEqual(len(store.runs("q")), 16)  # 4 per hour x 4 hours
        self.assertTrue(all(r["status"] == "delivered" for r in store.runs("q")))


class IntervalSchedulerTest(_Fixture):
    def test_interval_phase_survives_walls_jumps(self):
        clock, store, queue, sched = self.make()
        sched.add_interval_job("iv", 60)
        sched.tick()
        clock.advance(60)
        sched.tick()
        self.assertEqual(len(store.runs("iv")), 1)
        clock.jump_by(10 * 3600)   # forward wall jump, no elapsed
        report = sched.tick()
        self.assertEqual(report.jobs[0].occurrences, [])
        clock.jump_by(-10 * 3600)  # back to where we were
        clock.advance(60)
        report = sched.tick()
        self.assertEqual(len(report.jobs[0].occurrences), 1)
        self.assertEqual(len(store.runs("iv")), 2)

    def test_interval_accrues_partial_and_keeps_subsecond_phase(self):
        clock, store, queue, sched = self.make()
        sched.add_interval_job("iv", 60)
        sched.tick()
        for _ in range(4):
            clock.advance(15)
            sched.tick()
        self.assertEqual(len(store.runs("iv")), 1)
        self.assertAlmostEqual(store.state("iv").interval_acc, 0.0)
        clock.advance(5)
        sched.tick()
        self.assertAlmostEqual(store.state("iv").interval_acc, 5.0)
        self.assertEqual(len(store.runs("iv")), 1)

    def test_stall_produces_one_run_per_period(self):
        clock, store, queue, sched = self.make()
        sched.add_interval_job("iv", 300)
        sched.tick()
        clock.advance(1800)  # 6 periods
        report = sched.tick()
        self.assertEqual(len(report.jobs[0].occurrences), 6)
        self.assertEqual(len(store.runs("iv")), 6)

    def test_restart_restores_phase_and_does_not_charge_downtime(self):
        tmp = tempfile.mkdtemp()
        db = os.path.join(tmp, "phase.db")
        clock = VirtualClock(_at(2026, 1, 1))
        store = Store(db)
        queue = DeliveryQueue(clock)
        sched = Scheduler(store, clock, queue)
        sched.add_interval_job("iv", 60)
        sched.tick()
        clock.advance(30)
        sched.tick()
        self.assertAlmostEqual(store.state("iv").interval_acc, 30.0)
        store.close()

        clock2 = VirtualClock(_at(2026, 1, 1, 5, 0), elapsed_origin=0.0)
        store2 = Store(db)
        queue2 = DeliveryQueue(clock2)
        sched2 = Scheduler(store2, clock2, queue2)
        self.addCleanup(store2.close)
        report = sched2.tick()
        self.assertTrue(report.restarted)
        self.assertEqual(report.jobs[0].occurrences, [])
        # Durable carry is intact, so the next fire needs 30s more.
        self.assertAlmostEqual(store2.state("iv").interval_acc, 30.0)
        clock2.advance(30)
        report = sched2.tick()
        self.assertEqual(len(report.jobs[0].occurrences), 1)


class RecoveryAndCoalescingTest(_Fixture):
    def test_recovery_redelivers_committed_runs_once(self):
        clock, store, queue, sched = self.make(service_time=1.0)
        sched.add_calendar_job("hourly", "0 * * * *", "UTC")
        sched.tick()
        clock.advance(3 * 3600)
        sched.tick()  # committed, queue holds them
        pending = len(store.pending_runs())
        self.assertEqual(pending, 3)
        # Simulate crash: drop in-memory queue and reopen from same store.
        queue._pending.clear()
        recovered = sched.recover()
        self.assertEqual(recovered, 3)
        report = sched.tick()
        self.assertEqual(report.enqueued, 0)
        delivered = sched.deliver()
        self.assertEqual(len(delivered), 3)
        self.assertEqual(len(store.runs("hourly")), 3)
        self.assertTrue(all(r["status"] == "delivered" for r in store.runs("hourly")))

    def test_coalesced_catchup_covers_all_and_keeps_ledger(self):
        clock, store, queue, sched = self.make(coalesce=True, service_time=1.0)
        sched.add_interval_job("iv", 300)
        sched.tick()
        clock.advance(3600)  # 12 periods
        report = sched.tick()
        job = report.jobs[0]
        self.assertEqual(len(job.occurrences), 12)
        self.assertEqual(len(job.coalesced), 11)
        delivered = sched.deliver()
        self.assertEqual(len(delivered), 1)
        self.assertEqual(delivered[0].occurrences, 12)
        self.assertEqual(len(store.runs("iv")), 12)
        statuses = {r["status"] for r in store.runs("iv")}
        self.assertEqual(statuses, {"delivered", "coalesced"})
        self.assertEqual(delivered[0].queueing_delay, 0.0)

    def test_per_occurrence_catchup_tail_delay_is_linear(self):
        clock, store, queue, sched = self.make(coalesce=False, service_time=2.0)
        sched.add_interval_job("iv", 300)
        sched.tick()
        clock.advance(3600)  # 12 periods
        sched.tick()
        delivered = sched.deliver()
        self.assertEqual(len(delivered), 12)
        self.assertEqual(delivered[-1].queueing_delay, 22.0)  # (12-1)*2s
        stats = queue.stats()
        self.assertEqual(stats["max_queueing_delay"], 22.0)
        self.assertEqual(stats["total_backlog_seconds"], 132.0)

    def test_coalescing_reduces_queue_delay_vs_per_occurrence(self):
        results = {}
        for coalesce in (False, True):
            clock, store, queue, sched = self.make(
                coalesce=coalesce, service_time=2.0
            )
            sched.add_interval_job("iv", 60)
            sched.tick()
            clock.advance(30 * 60)  # 30 periods
            sched.tick()
            sched.deliver()
            results[coalesce] = queue.stats()["max_queueing_delay"]
        self.assertEqual(results[False], 58.0)  # (30-1)*2s
        self.assertEqual(results[True], 0.0)

    def test_clock_jump_flag_isolates_wall_from_elapsed(self):
        clock, store, queue, sched = self.make()
        sched.tick()
        clock.advance(10)
        r = sched.tick()
        self.assertIsNone(r.jump)
        self.assertEqual(r.skew, 0.0)
        clock.jump_by(3600)
        r = sched.tick()
        self.assertEqual(r.jump, "forward")
        self.assertEqual(r.skew, 3600.0)
        clock.jump_by(-7200)
        r = sched.tick()
        self.assertEqual(r.jump, "backward")
        self.assertEqual(r.skew, -7200.0)


if __name__ == "__main__":
    unittest.main()
