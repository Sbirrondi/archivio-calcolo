"""New York Stock Exchange trading days (copied from edge-desk/market_calendar.py) and weekdays.

Regular full-day holidays come from the rules below; unscheduled closures (a storm, a national day of mourning)
are passed in as `closures` (config [calendar] closures), because they are not known in advance."""
from __future__ import annotations

from datetime import date, timedelta
from functools import lru_cache


def _easter(year: int) -> date:
    """Western Easter Sunday (anonymous Gregorian algorithm, Meeus/Jones/Butcher)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    m = (32 + 2 * e + 2 * i - h - k) % 7
    n = (a + 11 * h + 22 * m) // 451
    month = (h + m - 7 * n + 114) // 31
    day = (h + m - 7 * n + 114) % 31 + 1
    return date(year, month, day)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    last = (date(year, month + 1, 1) if month < 12 else date(year + 1, 1, 1)) - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def _observed(d: date) -> date | None:
    """Saturday -> Friday, Sunday -> Monday."""
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


@lru_cache(maxsize=None)
def nyse_holidays(year: int) -> frozenset[date]:
    mon, thu = 0, 3
    days = {
        _nth_weekday(year, 1, mon, 3),               # Martin Luther King Jr. Day
        _nth_weekday(year, 2, mon, 3),               # Washington's Birthday
        _easter(year) - timedelta(days=2),           # Good Friday
        _last_weekday(year, 5, mon),                 # Memorial Day
        _observed(date(year, 7, 4)),                 # Independence Day
        _nth_weekday(year, 9, mon, 1),               # Labor Day
        _nth_weekday(year, 11, thu, 4),              # Thanksgiving
        _observed(date(year, 12, 25)),               # Christmas
    }
    new_year = date(year, 1, 1)
    if new_year.weekday() != 5:                      # on a Saturday the NYSE does not close the Friday before
        days.add(_observed(new_year))
    if year >= 2022:
        days.add(_observed(date(year, 6, 19)))       # Juneteenth
    return frozenset(days)


def is_session(d: date, closures: frozenset[date] = frozenset()) -> bool:
    return d.weekday() < 5 and d not in nyse_holidays(d.year) and d not in closures


def next_session(d: date, closures: frozenset[date] = frozenset()) -> date:
    """The first trading day after d."""
    d += timedelta(days=1)
    while not is_session(d, closures):
        d += timedelta(days=1)
    return d


def previous_session(d: date, closures: frozenset[date] = frozenset()) -> date:
    """The last trading day before d."""
    d -= timedelta(days=1)
    while not is_session(d, closures):
        d -= timedelta(days=1)
    return d


def sessions_in(a: date, b: date, closures: frozenset[date] = frozenset()) -> list[date]:
    """Trading days from a to b, both included."""
    out, d = [], a
    while d <= b:
        if is_session(d, closures):
            out.append(d)
        d += timedelta(days=1)
    return out


def weekdays_in(a: date, b: date) -> list[date]:
    """Monday to Friday from a to b, both included."""
    out, d = [], a
    while d <= b:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out
