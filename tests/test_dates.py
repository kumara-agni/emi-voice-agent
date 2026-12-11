import datetime as dt

from emi_agent.dates import IST, DateSlot, resolve_callback, resolve_date, snap_to_quarter

FRI = dt.date(2026, 12, 11)
WED = dt.date(2026, 12, 9)


def test_days_from_today():
    assert resolve_date(DateSlot("days_from_today", days=1), FRI).date == dt.date(2026, 12, 12)
    assert resolve_date(DateSlot("days_from_today", days=2), FRI).date == dt.date(2026, 12, 13)


def test_year_rollover():
    r = resolve_date(DateSlot("days_from_today", days=1), dt.date(2026, 12, 31))
    assert r.date == dt.date(2027, 1, 1)


def test_coming_weekday():
    assert resolve_date(DateSlot("weekday", weekday="fri", which="coming"), WED).date == dt.date(2026, 12, 11)
    assert resolve_date(DateSlot("weekday", weekday="shukravar"), WED).date == dt.date(2026, 12, 11)


def test_weekday_that_is_today_means_next_week():
    assert resolve_date(DateSlot("weekday", weekday="Friday"), FRI).date == dt.date(2026, 12, 18)


def test_weekday_next_week():
    r = resolve_date(DateSlot("weekday", weekday="fri", which="next_week"), WED)
    assert r.date == dt.date(2026, 12, 18)


def test_day_of_month_rolls_over_when_passed():
    assert resolve_date(DateSlot("day_of_month", day=15), FRI).date == dt.date(2026, 12, 15)
    assert resolve_date(DateSlot("day_of_month", day=5), FRI).date == dt.date(2027, 1, 5)
    assert resolve_date(DateSlot("day_of_month", day=5, month="next"), FRI).date == dt.date(2027, 1, 5)


def test_day_of_month_clamps_short_months():
    r = resolve_date(DateSlot("day_of_month", day=31, month="next"), dt.date(2027, 1, 10))
    assert r.date == dt.date(2027, 2, 28)


def test_month_end():
    assert resolve_date(DateSlot("month_end"), FRI).date == dt.date(2026, 12, 31)


def test_absolute_date_in_past_is_rejected():
    r = resolve_date(DateSlot("date", date="2026-12-01"), FRI)
    assert r.problem == "past" and not r.ok


def test_far_promise_is_flagged_not_rejected():
    r = resolve_date(DateSlot("date", date="2027-02-20"), FRI)
    assert r.ok and r.far


def test_unclear_asks_back():
    r = resolve_date(DateSlot("unclear", phrase="salary day"), FRI)
    assert r.problem == "unclear" and r.note == "salary day"


def test_invalid_inputs():
    assert resolve_date(DateSlot("weekday", weekday="funday"), FRI).problem == "invalid"
    assert resolve_date(DateSlot("day_of_month", day=40), FRI).problem == "invalid"
    assert resolve_date(DateSlot("date", date="18/12"), FRI).problem == "invalid"


def test_snap_to_quarter():
    assert snap_to_quarter(dt.time(18, 22)) == dt.time(18, 15)
    assert snap_to_quarter(dt.time(18, 23)) == dt.time(18, 30)
    assert snap_to_quarter(dt.time(23, 59)) == dt.time(23, 45)


NOW = dt.datetime(2026, 12, 11, 11, 0, tzinfo=IST)


def test_callback_inside_window():
    day, t = resolve_callback(DateSlot("days_from_today", days=1), "18:00", NOW)
    assert t.ok and t.when == dt.datetime(2026, 12, 12, 18, 0, tzinfo=IST)


def test_callback_outside_window_suggests_a_time():
    _, late = resolve_callback(DateSlot("days_from_today", days=1), "21:00", NOW)
    assert late.problem == "outside_window" and late.suggestion == dt.time(18, 30)
    _, early = resolve_callback(DateSlot("days_from_today", days=1), "07:00", NOW)
    assert early.problem == "outside_window" and early.suggestion == dt.time(8, 30)
    _, edge = resolve_callback(DateSlot("days_from_today", days=1), "19:00", NOW)
    assert edge.problem == "outside_window"


def test_callback_earlier_today_is_past():
    _, t = resolve_callback(DateSlot("days_from_today", days=0), "09:00", NOW)
    assert t.problem == "past"


def test_callback_bad_time():
    _, t = resolve_callback(DateSlot("days_from_today", days=1), "six", NOW)
    assert t.problem == "invalid"
