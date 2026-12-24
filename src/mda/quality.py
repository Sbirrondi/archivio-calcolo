"""Quality checks of the archive (design §12). They flag, they never remove data."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from mda import calendar, exclusions

KINDS = ("freschezza", "buchi", "salto", "valore", "conflitto", "avviso_fonte", "revisione", "ritirati", "controllo",
         "validazione")
GLOBAL_CLOSED = ((1, 1), (12, 25))      # days MSCI-style weekday calendars do not calculate


@dataclass(frozen=True)
class Issue:
    series_id: str
    kind: str
    severity: str           # "avviso" or "errore"
    detail: str


def _days(current: pd.Series) -> list[date]:
    return sorted(pd.Timestamp(x).date() for x in current.index)


def check_freshness(spec, current: pd.Series, today: date) -> Issue | None:
    """Stale when the last period is more than max_age_days calendar days old (monthly periods are the 1st)."""
    if current is None or current.empty:
        return Issue(spec.id, "freschezza", "avviso", "nessun dato nell'archivio")
    last = pd.Timestamp(current.index.max()).date()
    age = (today - last).days
    if age > spec.max_age_days:
        return Issue(spec.id, "freschezza", "avviso",
                     f"ultimo dato del {last.isoformat()}: {age} giorni fa (limite {spec.max_age_days})")
    return None


def check_gaps(spec, current: pd.Series, *, closures: frozenset[date] = frozenset(),
               window_days: int | None = None) -> list[Issue]:
    """Expected days missing between the first and last date, for exchange calendars only (nyse, weekday)."""
    if spec.calendar not in ("nyse", "weekday") or current is None or len(current) < 2:
        return []
    days = _days(current)
    have = set(days)
    lo, hi = days[0], days[-1]
    if window_days:
        lo = max(lo, hi - timedelta(days=window_days))
    if spec.calendar == "nyse":
        expected = calendar.sessions_in(lo, hi, closures)
    else:
        expected = [d for d in calendar.weekdays_in(lo, hi) if (d.month, d.day) not in GLOBAL_CLOSED and d not in closures]
    missing = [d for d in expected if d not in have]
    if not missing:
        return []
    return [Issue(spec.id, "buchi", "avviso", f"{len(missing)} giorni attesi mancanti (il primo: {missing[0].isoformat()})")]


def check_jumps(spec, current: pd.Series, z: float, *, recent: int | None = None) -> list[Issue]:
    """Robust z-score of daily changes (log returns for levels, differences otherwise) above z; with `recent`,
    only the last `recent` observations are judged (against the whole history's distribution)."""
    if current is None or len(current) < 30:
        return []
    s = current.sort_index().astype("float64")
    x = np.log(s.where(s > 0)).diff() if spec.value_kind == "livello" else s.diff()
    x = x[np.isfinite(x)]
    if x.empty:
        return []
    med = x.median()
    mad = (x - med).abs().median()
    if not mad > 0:
        return []
    zs = (x - med).abs() / (1.4826 * mad)
    flagged = zs[zs > z]
    if recent:
        flagged = flagged[flagged.index >= s.index[-recent]]
    if flagged.empty:
        return []
    last_day, last_z = flagged.index[-1], flagged.iloc[-1]
    return [Issue(spec.id, "salto", "avviso", f"{len(flagged)} variazioni anomale (la più recente il "
                                              f"{pd.Timestamp(last_day).date().isoformat()}, z robusto {last_z:.1f})")]


def check_values(spec, current: pd.Series, today: date) -> list[Issue]:
    issues = []
    if current is None or current.empty:
        return issues
    if spec.value_kind == "livello" and (current <= 0).any():
        first = pd.Timestamp(current[current <= 0].index[0]).date()
        issues.append(Issue(spec.id, "valore", "errore", f"livelli nulli o negativi (il primo il {first.isoformat()})"))
    future = [d for d in _days(current) if d > today]
    if future:
        issues.append(Issue(spec.id, "valore", "errore", f"date nel futuro (la prima: {future[0].isoformat()})"))
    return issues


def check_old_revisions(spec, appended: pd.DataFrame, log_before: pd.DataFrame, today: date,
                        years: int) -> list[Issue]:
    """Rows appended tonight that revise periods older than `years`, for series that rarely revise the past
    (market and observed data; ALFRED series revise the past by nature)."""
    if spec.pit_mode not in ("mercato", "osservato") or appended is None or appended.empty \
            or log_before is None or log_before.empty:
        return []
    revised = appended[appended["period"].isin(set(log_before["period"]))]
    cutoff = pd.Timestamp(today) - pd.DateOffset(years=years)
    old = revised[revised["period"] < cutoff]
    if old.empty:
        return []
    return [Issue(spec.id, "revisione", "avviso", f"{len(old)} periodi più vecchi di {years} anni rivisti "
                                                  f"(il primo: {pd.Timestamp(old['period'].min()).date().isoformat()})")]


def check_withdrawn(spec, appended: pd.DataFrame) -> list[Issue]:
    """Values that the source has taken back, as the log learned tonight (D70), save those that the views keep."""
    rows = exclusions.drop_log(appended, spec.exclude)
    gone = rows.loc[rows["value"].isna(), "period"]
    if gone.empty:
        return []
    return [Issue(spec.id, "ritirati", "avviso", f"{len(gone)} valori ritirati dalla fonte (il primo: "
                                                 f"{pd.Timestamp(gone.min()).date().isoformat()})")]
