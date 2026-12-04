"""Delivery queue with observable backlog.

Triggers are produced by the scheduler and handed to this queue; the
queue is the boundary the task explicitly asks to reason about, because
*catch-up policy* changes what lands here, and therefore how long a
trigger waits before it is actually delivered.

The queue is deliberately simple and single-worker so the comparison is
unambiguous: ``service_time`` is the time one delivery occupies the
worker.  With ``N`` catch-up occurrences:

* per-occurrence catch-up enqueues ``N`` items at the same instant, so
  the last one waits ``(N-1) * service_time`` before it is even started
  -- the tail grows linearly in the missed count.
* coalesced catch-up enqueues one item carrying ``N`` skipped
  occurrences; it starts immediately, so queueing delay is one service
  time regardless of ``N``.  The skipped instants are still preserved on
  the item (and in the run ledger) for auditing.

Queue latency is measured in *elapsed* seconds (``clock.elapsed_now``),
not wall seconds, so a wall-clock jump during a catch-up cannot make a
delivery appear to have waited a negative or absurd amount.
"""

from __future__ import annotations

import datetime as dt
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Optional

from .clock import Clock

UTC = dt.timezone.utc


@dataclass
class Delivery:
    job_id: str
    scheduled_for: dt.datetime          # first fired instant
    enqueued_at: dt.datetime
    enqueued_elapsed: float
    occurrence_key: str = ""
    delivered_at: Optional[dt.datetime] = None
    coalesced_for: list[dt.datetime] = field(default_factory=list)
    catch_up: bool = False
    queueing_delay: Optional[float] = None

    @property
    def occurrences(self) -> int:
        return 1 + len(self.coalesced_for)

    def as_dict(self) -> dict:
        return {
            "job_id": self.job_id,
            "scheduled_for": self.scheduled_for.isoformat(),
            "occurrence_key": self.occurrence_key,
            "enqueued_at": self.enqueued_at.isoformat(),
            "delivered_at": self.delivered_at.isoformat()
            if self.delivered_at
            else None,
            "queueing_delay": None
            if self.queueing_delay is None
            else round(self.queueing_delay, 6),
            "coalesced_for": [t.isoformat() for t in self.coalesced_for],
            "catch_up": self.catch_up,
        }


class DeliveryQueue:
    def __init__(self, clock: Clock, service_time: float = 0.0) -> None:
        if service_time < 0:
            raise ValueError("service_time must be >= 0")
        self._clock = clock
        self.service_time = service_time
        self._pending: deque[Delivery] = deque()
        self._delivered: list[Delivery] = []
        self._on_deliver: Optional[Callable[[Delivery], None]] = None
        # Elapsed time at which the single worker next becomes free.
        self._worker_free_elapsed = 0.0

    def on_deliver(self, cb: Callable[[Delivery], None]) -> None:
        self._on_deliver = cb

    def enqueue(
        self,
        job_id: str,
        scheduled_for: dt.datetime,
        *,
        occurrence_key: str = "",
        coalesced_for: Optional[list[dt.datetime]] = None,
        catch_up: bool = False,
    ) -> Delivery:
        d = Delivery(
            job_id=job_id,
            scheduled_for=scheduled_for,
            enqueued_at=self._clock.wall_now(),
            enqueued_elapsed=self._clock.elapsed_now(),
            occurrence_key=occurrence_key,
            coalesced_for=list(coalesced_for or []),
            catch_up=catch_up,
        )
        self._pending.append(d)
        return d

    def __len__(self) -> int:
        return len(self._pending)

    @property
    def delivered(self) -> list[Delivery]:
        return list(self._delivered)

    # -- draining -------------------------------------------------------
    def drain(self) -> list[Delivery]:
        """Deliver everything pending, honouring a single worker.

        ``delivered_at`` is the wall time at which the worker would pick
        the item up: current wall time plus the wait computed from the
        elapsed timeline.  Callers that model a real worker advance the
        clock between drains; callers that just want the comparison can
        drain after a batch and read the synthetic pickup times.
        """
        now_el = self._clock.elapsed_now()
        out: list[Delivery] = []
        while self._pending:
            d = self._pending.popleft()
            start_el = max(now_el, self._worker_free_elapsed, d.enqueued_elapsed)
            d.queueing_delay = start_el - d.enqueued_elapsed
            d.delivered_at = self._clock.wall_now() + dt.timedelta(
                seconds=start_el - now_el
            )
            self._worker_free_elapsed = start_el + self.service_time
            if self._on_deliver is not None:
                self._on_deliver(d)
            self._delivered.append(d)
            out.append(d)
        return out

    # -- metrics --------------------------------------------------------
    def stats(self) -> dict:
        ds = self._delivered
        if not ds:
            return {
                "deliveries": 0,
                "occurrences": 0,
                "max_queueing_delay": 0.0,
                "mean_queueing_delay": 0.0,
                "p95_queueing_delay": 0.0,
                "total_backlog_seconds": 0.0,
            }
        delays = sorted(d.queueing_delay or 0.0 for d in ds)
        n = len(delays)
        idx = min(n - 1, int(round(0.95 * (n - 1))))
        p95 = delays[idx]
        return {
            "deliveries": n,
            "occurrences": sum(d.occurrences for d in ds),
            "max_queueing_delay": round(delays[-1], 6),
            "mean_queueing_delay": round(sum(delays) / n, 6),
            "p95_queueing_delay": round(p95, 6),
            "total_backlog_seconds": round(sum(delays), 6),
        }
