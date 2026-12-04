"""Wall-clock adapter.

The scheduler never reads the host clock directly.  It talks to a
:class:`Clock` that exposes one wall time instant (timezone aware) and
reports every discontinuity explicitly.  That makes it possible to
simulate NTP steps, manual clock changes and suspend/resume in tests,
and it lets the service persist what it last saw so a restart can tell
"time moved while we were down" from "we simply were not scheduled".

Two notions of time are deliberately kept apart:

* ``wall`` -- what calendars and humans call "now".  It can jump.
* ``elapsed`` -- what fixed-rate schedules use to detect that their
  process was suspended.  It only ever moves forward.

``VirtualClock`` is the adapter used by tests and the demo.  A real
deployment would provide a ``SystemClock`` implementing the same two
methods; only ``advance``/``set_wall`` need to be removed.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Optional

UTC = dt.timezone.utc


@dataclass(frozen=True)
class ClockJump:
    """A discontinuity observed by the service between two readings."""

    previous_wall: dt.datetime
    current_wall: dt.datetime

    @property
    def delta_seconds(self) -> float:
        return (self.current_wall - self.previous_wall).total_seconds()

    @property
    def direction(self) -> str:
        return "forward" if self.delta_seconds > 0 else "backward"

    def as_dict(self) -> dict:
        return {
            "previous_wall": self.previous_wall.isoformat(),
            "current_wall": self.current_wall.isoformat(),
            "delta_seconds": self.delta_seconds,
            "direction": self.direction,
        }


class Clock:
    """Interface: ``wall_now`` and ``elapsed_now``."""

    def wall_now(self) -> dt.datetime:  # pragma: no cover - interface
        raise NotImplementedError

    def elapsed_now(self) -> float:  # pragma: no cover - interface
        raise NotImplementedError


class WallClock(Clock):
    """Production adapter: wall time from the OS, elapsed from a monotonic
    source.

    The two readings are what make the semantics separable.  Wall time
    follows NTP and manual changes; ``time.monotonic`` never jumps and,
    on Linux (CLOCK_MONOTONIC since boot) not even across a reboot --
    which is why a reboot is classified via the boot id persisted by the
    scheduler rather than inferred from elapsed going backwards.

    No simulation methods: only :class:`VirtualClock` can jump, so a test
    that forgot to inject a clock fails to construct instead of silently
    depending on the host clock.
    """

    def __init__(self, tz: dt.tzinfo = UTC) -> None:
        self._tz = tz

    def wall_now(self) -> dt.datetime:
        return dt.datetime.now(tz=self._tz)

    def elapsed_now(self) -> float:
        import time

        return time.monotonic()

    def wall_in(self, tz: dt.tzinfo) -> dt.datetime:
        return self.wall_now().astimezone(tz)


class VirtualClock(Clock):
    """Deterministic clock whose wall time can be stepped or jumped.

    ``elapsed`` is anchored to the instant the clock was created (or to
    an explicit ``elapsed_origin`` so tests can reconstruct a clock after
    a simulated restart).  Wall jumps never move it, which is what the
    interval scheduler needs to distinguish a true time step from its
    own execution latency.
    """

    def __init__(
        self,
        wall: dt.datetime,
        *,
        elapsed_origin: float = 0.0,
    ) -> None:
        if wall.tzinfo is None:
            raise ValueError("wall time must be timezone aware")
        self._wall = wall.astimezone(UTC)
        self._elapsed = elapsed_origin

    # -- Clock interface -------------------------------------------------
    def wall_now(self) -> dt.datetime:
        return self._wall

    def elapsed_now(self) -> float:
        return self._elapsed

    def wall_in(self, tz: dt.tzinfo) -> dt.datetime:
        return self._wall.astimezone(tz)

    # -- simulation controls --------------------------------------------
    def advance(self, seconds: float) -> dt.datetime:
        """Move both readings forward (normal passage of time)."""
        if seconds < 0:
            raise ValueError("advance() cannot move time backwards")
        self._wall += dt.timedelta(seconds=seconds)
        self._elapsed += seconds
        return self._wall

    def set_wall(self, when: dt.datetime) -> Optional[ClockJump]:
        """Step the wall clock, e.g. an NTP correction.

        Elapsed time is unaffected: a backwards wall step does not
        un-happen work, and a forwards step does not create suspension
        time.  Returns the jump if the wall time actually changed.
        """
        if when.tzinfo is None:
            raise ValueError("wall time must be timezone aware")
        when = when.astimezone(UTC)
        previous, self._wall = self._wall, when
        if previous == when:
            return None
        return ClockJump(previous_wall=previous, current_wall=when)

    def jump_by(self, seconds: float) -> Optional[ClockJump]:
        if seconds == 0:
            return None
        return self.set_wall(self._wall + dt.timedelta(seconds=seconds))

    def sleep_across_suspend(self, seconds: float) -> None:
        """Model a suspended process: wall moves, elapsed does not."""
        self._wall += dt.timedelta(seconds=seconds)

    def fork_after_downtime(self, seconds: float) -> "VirtualClock":
        """Rebuild the clock for a restarted process.

        The new process observes wall time advanced by ``seconds`` (real
        downtime) but has a fresh elapsed counter, exactly like a real
        service restart.  Persisted state, not this object, is what
        makes the schedule continuous.
        """
        return VirtualClock(self._wall + dt.timedelta(seconds=seconds))
