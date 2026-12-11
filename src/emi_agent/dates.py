"""Resolve what the caller said about a date or time into a real date.

The LLM never does date maths. It fills a small slot ("coming Friday", "15th of
this month") and code works out the date against today in IST. Off-the-shelf
parsers were checked first: dateparser handles English but returns nothing for
"kal" or "agle shukravar" and reads "परसों" as two days ago.
"""

from __future__ import annotations

import calendar
import datetime as dt
from dataclasses import dataclass
from typing import Literal
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")

# RBI's recovery-call window: 8 am to 7 pm.
CALL_WINDOW_START = dt.time(8, 0)
CALL_WINDOW_END = dt.time(19, 0)

# A promise further out than this is recorded and noted, never argued with.
FAR_PROMISE_DAYS = 30

SlotKind = Literal["days_from_today", "weekday", "day_of_month", "month_end", "date", "unclear"]

WEEKDAYS = {
    "mon": 0, "monday": 0, "somvar": 0, "सोमवार": 0,
    "tue": 1, "tuesday": 1, "mangalvar": 1, "मंगलवार": 1,
    "wed": 2, "wednesday": 2, "budhvar": 2, "बुधवार": 2,
    "thu": 3, "thursday": 3, "guruvar": 3, "गुरुवार": 3,
    "fri": 4, "friday": 4, "shukravar": 4, "शुक्रवार": 4,
    "sat": 5, "saturday": 5, "shanivar": 5, "शनिवार": 5,
    "sun": 6, "sunday": 6, "ravivar": 6, "रविवार": 6,
}


def today_ist() -> dt.date:
    return dt.datetime.now(IST).date()


def now_ist() -> dt.datetime:
    return dt.datetime.now(IST)


@dataclass
class DateSlot:
    """What the LLM fills in. Only the fields that match ``kind`` are used."""

    kind: SlotKind
    days: int | None = None  # days_from_today
    weekday: str | None = None  # weekday
    which: Literal["coming", "next_week"] | None = None  # weekday
    day: int | None = None  # day_of_month
    month: Literal["this", "next"] | None = None  # day_of_month
    date: str | None = None  # date, as YYYY-MM-DD
    phrase: str | None = None  # unclear: what the caller actually said


@dataclass
class DateResult:
    date: dt.date | None
    problem: Literal["past", "unclear", "invalid"] | None = None
    far: bool = False
    note: str = ""

    @property
    def ok(self) -> bool:
        return self.date is not None and self.problem is None


def _add_months(year: int, month: int, n: int) -> tuple[int, int]:
    month0 = month - 1 + n
    return year + month0 // 12, month0 % 12 + 1


def _clamp_day(year: int, month: int, day: int) -> dt.date:
    last = calendar.monthrange(year, month)[1]
    return dt.date(year, month, min(day, last))


def resolve_date(slot: DateSlot, today: dt.date | None = None) -> DateResult:
    today = today or today_ist()

    if slot.kind == "unclear":
        return DateResult(None, "unclear", note=slot.phrase or "")

    if slot.kind == "days_from_today":
        if slot.days is None or slot.days < 0 or slot.days > 366:
            return DateResult(None, "invalid", note="days_from_today needs 0 to 366")
        date = today + dt.timedelta(days=slot.days)

    elif slot.kind == "weekday":
        key = (slot.weekday or "").strip().lower()
        if key not in WEEKDAYS:
            return DateResult(None, "invalid", note=f"unknown weekday {slot.weekday!r}")
        target = WEEKDAYS[key]
        ahead = (target - today.weekday()) % 7
        if ahead == 0:
            ahead = 7  # "Friday" said on a Friday means next Friday
        if slot.which == "next_week":
            # Friday of next calendar week (weeks start Monday).
            start_next_week = today + dt.timedelta(days=7 - today.weekday())
            date = start_next_week + dt.timedelta(days=target)
        else:
            date = today + dt.timedelta(days=ahead)

    elif slot.kind == "day_of_month":
        if slot.day is None or not 1 <= slot.day <= 31:
            return DateResult(None, "invalid", note="day_of_month needs 1 to 31")
        year, month = today.year, today.month
        if slot.month == "next":
            year, month = _add_months(year, month, 1)
        date = _clamp_day(year, month, slot.day)
        if slot.month != "next" and date < today:
            # "15 tareekh" said on the 20th means the 15th of next month.
            year, month = _add_months(year, month, 1)
            date = _clamp_day(year, month, slot.day)

    elif slot.kind == "month_end":
        date = _clamp_day(today.year, today.month, 31)

    elif slot.kind == "date":
        try:
            date = dt.date.fromisoformat(slot.date or "")
        except ValueError:
            return DateResult(None, "invalid", note=f"bad date {slot.date!r}")

    else:  # pragma: no cover - guarded by the Literal type
        return DateResult(None, "invalid", note=f"unknown kind {slot.kind!r}")

    if date < today:
        return DateResult(date, "past")
    return DateResult(date, far=(date - today).days > FAR_PROMISE_DAYS)


# --- Callback times --------------------------------------------------------


@dataclass
class TimeResult:
    when: dt.datetime | None
    problem: Literal["outside_window", "past", "invalid"] | None = None
    suggestion: dt.time | None = None

    @property
    def ok(self) -> bool:
        return self.when is not None and self.problem is None


def snap_to_quarter(t: dt.time) -> dt.time:
    """Round to the nearest 15 minutes, staying on the same day."""
    minutes = t.hour * 60 + t.minute
    snapped = min(round(minutes / 15) * 15, 23 * 60 + 45)
    return dt.time(snapped // 60, snapped % 60)


def resolve_callback(
    slot: DateSlot,
    time_hhmm: str,
    now: dt.datetime | None = None,
) -> tuple[DateResult, TimeResult]:
    """Resolve a callback day and time, inside the 8 am to 7 pm window."""
    now = now or now_ist()
    day = resolve_date(slot, today=now.date())
    if not day.ok:
        return day, TimeResult(None, "invalid")

    try:
        hour, minute = (int(x) for x in time_hhmm.split(":"))
        raw = dt.time(hour, minute)
    except (ValueError, TypeError):
        return day, TimeResult(None, "invalid")

    t = snap_to_quarter(raw)
    if t < CALL_WINDOW_START:
        return day, TimeResult(None, "outside_window", suggestion=dt.time(8, 30))
    if t >= CALL_WINDOW_END:
        return day, TimeResult(None, "outside_window", suggestion=dt.time(18, 30))

    assert day.date is not None
    when = dt.datetime.combine(day.date, t, tzinfo=IST)
    if when <= now:
        return day, TimeResult(None, "past")
    return day, TimeResult(when)


def days_overdue(due: dt.date, today: dt.date | None = None) -> int:
    today = today or today_ist()
    return max(0, (today - due).days)
