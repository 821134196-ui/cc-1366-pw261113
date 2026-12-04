"""Timezone-aware calendar matcher (cron-like, with DST folds preserved).

The matcher answers two questions that a cron library usually collapses:

* ``next_after(instant)`` -- the next instant strictly after ``instant``
  that satisfies the spec.  For zones with a repeated hour this returns
  *both* 01:30 occurrences (fold=0 and fold=1), because both are real
  wall times and a calendar trigger must fire twice.
* ``won_at(cursor, now)`` -- enumerate every occurrence in
  ``(cursor, now]``.  Iteration walks real UTC instants and converts to
  local time for each step, instead of stepping in naive local time,
  which is the bug that makes DST-shaped schedules skip or duplicate.

Specs support minute/hour/dom/month/dow fields in standard cron syntax
plus ``None`` for "every".  Only the calendar matcher uses local time;
elapsed/fixed schedules use elapsed seconds and never look at a zone.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import Iterable, Optional

UTC = dt.timezone.utc

_WILDCARD = "*"


def _parse_field(text: str, low: int, high: int) -> Optional[set[int]]:
    text = text.strip()
    if text == _WILDCARD:
        return None
    values: set[int] = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            raise ValueError(f"empty value in cron field {text!r}")
        if "/" in part:
            base, step = part.split("/", 1)
            step_i = int(step)
            if step_i <= 0:
                raise ValueError(f"bad step {part!r}")
            if base == _WILDCARD:
                start = low
            elif "-" in base:
                start = int(base.split("-", 1)[0])
            else:
                start = int(base)
            values.update(range(start, high + 1, step_i))
        elif "-" in part:
            a, b = part.split("-", 1)
            values.update(range(int(a), int(b) + 1))
        else:
            values.add(int(part))
    if not values:
        raise ValueError(f"empty cron field {text!r}")
    if min(values) < low or max(values) > high:
        raise ValueError(f"cron field {text!r} outside {low}-{high}")
    return values


@dataclass(frozen=True)
class CalendarSpec:
    """Cron subset: minute hour day-of-month month day-of-week.

    Day-of-week uses cron's numbering, 0=Sunday .. 6=Saturday, and
    matches either dom or dow when both are restricted (standard cron
    OR-semantics).  ``tz`` decides what local wall time means.
    """

    minute: str = _WILDCARD
    hour: str = _WILDCARD
    dom: str = _WILDCARD
    month: str = _WILDCARD
    dow: str = _WILDCARD
    tz: str = "UTC"

    _minutes: Optional[set[int]] = field(init=False, repr=False, compare=False)
    _hours: Optional[set[int]] = field(init=False, repr=False, compare=False)
    _doms: Optional[set[int]] = field(init=False, repr=False, compare=False)
    _months: Optional[set[int]] = field(init=False, repr=False, compare=False)
    _dows: Optional[set[int]] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_minutes", _parse_field(self.minute, 0, 59))
        object.__setattr__(self, "_hours", _parse_field(self.hour, 0, 23))
        object.__setattr__(self, "_doms", _parse_field(self.dom, 1, 31))
        object.__setattr__(self, "_months", _parse_field(self.month, 1, 12))
        # cron dow 0-6; accept 7 as Sunday alias.
        dows = _parse_field(self.dow, 0, 7)
        if dows is not None and 7 in dows:
            dows = (dows - {7}) | {0}
        object.__setattr__(self, "_dows", dows)
        # Validate the zone lazily-but-eagerly: fail at construction.
        from zoneinfo import ZoneInfo

        try:
            ZoneInfo(self.tz)
        except Exception as exc:  # noqa: BLE001 - re-raised with context
            raise ValueError(f"unknown timezone {self.tz!r}") from exc

    @property
    def zone(self) -> dt.tzinfo:
        from zoneinfo import ZoneInfo

        return ZoneInfo(self.tz)

    @classmethod
    def parse(cls, expression: str, tz: str) -> "CalendarSpec":
        parts = expression.split()
        if len(parts) != 5:
            raise ValueError("calendar expression needs 5 fields: m h dom mon dow")
        return cls(parts[0], parts[1], parts[2], parts[3], parts[4], tz=tz)

    def __str__(self) -> str:
        return " ".join(
            (self.minute, self.hour, self.dom, self.month, self.dow)
        )

    # -- matching -------------------------------------------------------
    def _local_matches(self, local: dt.datetime) -> bool:
        if self._minutes is not None and local.minute not in self._minutes:
            return False
        if self._hours is not None and local.hour not in self._hours:
            return False
        if self._months is not None and local.month not in self._months:
            return False
        dom_ok = self._doms is None or local.day in self._doms
        # cron: python weekday() is Monday=0, cron is Sunday=0.
        dow_ok = self._dows is None or ((local.weekday() + 1) % 7) in self._dows
        if self._doms is not None and self._dows is not None:
            return dom_ok or dow_ok
        return dom_ok and dow_ok

    def matches(self, instant: dt.datetime) -> bool:
        local = instant.astimezone(self.zone)
        if local.second != 0 or local.microsecond != 0:
            return False
        return self._local_matches(local)

    # -- enumeration ----------------------------------------------------
    def occurrences(
        self,
        after: dt.datetime,
        until: dt.datetime,
        *,
        inclusive_until: bool = True,
    ) -> Iterable[dt.datetime]:
        """All matching instants in ``(after, until]`` (UTC).

        Iteration walks *real* UTC minute ticks and converts each one to
        local time before matching.  Two consequences fall out for free:

        * in a repeated hour two different UTC ticks map to the same
          local reading (fold=0 and fold=1) and both match, so a calendar
          trigger fires twice, as it should;
        * in a skipped hour no UTC tick maps to the nonexistent local
          reading, so no phantom fire is produced for a time that never
          occurred on the wall clock.
        """
        if after > until:
            return
        # Specs have minute granularity, so iterate whole-minute ticks
        # strictly after ``after``.  A repeated local hour produces two
        # UTC ticks with the same local reading and both match.
        start = after.astimezone(UTC).replace(second=0, microsecond=0) + dt.timedelta(
            minutes=1
        )
        stop = until.astimezone(UTC)
        if not inclusive_until:
            stop -= dt.timedelta(seconds=1)
        stop = stop.replace(microsecond=0)
        if start > stop:
            return
        tick = start
        step = dt.timedelta(minutes=1)
        while tick <= stop:
            local = tick.astimezone(self.zone)
            if self._local_matches(local):
                yield tick
            tick += step

    def next_after(
        self, after: dt.datetime, horizon_days: int = 400
    ) -> Optional[dt.datetime]:
        limit = after.astimezone(UTC) + dt.timedelta(days=horizon_days)
        for hit in self.occurrences(after, limit):
            return hit
        return None

    def may_fire_between(self, after: dt.datetime, until: dt.datetime) -> bool:
        """Cheap guard used before enumerating a long gap."""
        if after >= until:
            return False
        return self.next_after(after, horizon_days=(until - after).days + 2) is not None
