"""Point-in-time (design §7.2): when each value became known, and the series as it was known on a given day.

Qualities: `vintage` (the source's own real-time data), `osservato` (first seen by our nightly run), `mercato`
(known at the close of its own day), `stimato` (estimated release: end of period plus a configured lag)."""
from __future__ import annotations

from datetime import date

import pandas as pd

CLOSE_ET = "16:00"


def period_end(period: pd.Timestamp, frequency: str) -> pd.Timestamp:
    """Last day the period covers: the period itself for daily and weekly data, the month's last day for monthly."""
    period = pd.Timestamp(period)
    return period + pd.offsets.MonthEnd(0) if frequency == "M" else period


def _period_ends(periods: pd.Series, frequency: str) -> pd.Series:
    periods = pd.to_datetime(periods).astype("datetime64[ns]")
    return (periods + pd.offsets.MonthEnd(0)).astype("datetime64[ns]") if frequency == "M" else periods


def _frame(rows: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({"period": pd.to_datetime(rows["period"]).astype("datetime64[ns]"),
                        "value": pd.to_numeric(rows["value"]).astype("float64")})
    out["known_from"] = (pd.to_datetime(rows["known_from"]).astype("datetime64[ns]") if "known_from" in rows
                         else pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns]"))
    out["pit"] = rows["pit"].astype("object") if "pit" in rows else pd.Series(None, index=out.index, dtype="object")
    return out


def assign_alfred_quality(rows: pd.DataFrame, frequency: str, release_lag_days: int) -> pd.DataFrame:
    """ALFRED rows (known_from = realtime_start) with the first-vintage rule of §7.2: V0 is the earliest known_from;
    a period whose first row is known from V0 but would have been released well before V0 (end of period plus the lag)
    becomes `stimato`, known from that estimated day. Every other row is `vintage`. Rows without a value (D70) do not
    count for V0 nor as a first row."""
    out = _frame(rows).sort_values(["period", "known_from"], kind="mergesort").reset_index(drop=True)
    out["pit"] = "vintage"
    if out.empty:
        return out
    valued = out["value"].notna()
    v0 = out.loc[valued, "known_from"].min()
    estimate = _period_ends(out["period"], frequency) + pd.Timedelta(days=release_lag_days)
    first_row = valued & ~out["period"].where(valued).duplicated(keep="first")
    old = first_row & (out["known_from"] == v0) & (estimate < v0)
    out.loc[old, "pit"] = "stimato"
    out.loc[old, "known_from"] = estimate[old]
    return out


def bootstrap_quality(rows: pd.DataFrame, frequency: str, release_lag_days: int,
                      fetch_day: pd.Timestamp) -> pd.DataFrame:
    """First download of a source without vintages: estimated release if it is not after the download day
    (`stimato`), otherwise the download day (`osservato`)."""
    out = _frame(rows)
    fetch_day = pd.Timestamp(fetch_day).normalize()
    estimate = _period_ends(out["period"], frequency) + pd.Timedelta(days=release_lag_days)
    estimated = estimate <= fetch_day
    out["known_from"] = estimate.where(estimated, fetch_day).astype("datetime64[ns]")
    out["pit"] = pd.Series(["stimato" if e else "osservato" for e in estimated], index=out.index, dtype="object")
    return out


def observed_candidates(rows: pd.DataFrame, log: pd.DataFrame, spec, fetch_day: pd.Timestamp) -> pd.DataFrame:
    """Candidate rows of a source without vintages: the bootstrap rule on the first download, then the download day."""
    if log is None or log.empty:
        return bootstrap_quality(rows, spec.frequency, spec.release_lag_days, fetch_day)
    out = _frame(rows)
    out["known_from"] = pd.Timestamp(fetch_day).normalize()
    out["pit"] = "osservato"
    return out


def market_candidates(rows: pd.DataFrame, log: pd.DataFrame, fetch_day: pd.Timestamp) -> pd.DataFrame:
    """Market data (design §7.3): days after the last one in the log are known at their own close (`mercato`);
    days already in the log carry the download day (`osservato`), so a changed value becomes a revision."""
    out = _frame(rows)
    out["known_from"] = out["period"]
    out["pit"] = "mercato"
    if log is not None and not log.empty:
        seen = out["period"] <= pd.to_datetime(log["period"]).max()
        out.loc[seen, "known_from"] = pd.Timestamp(fetch_day).normalize()
        out.loc[seen, "pit"] = "osservato"
    out["known_from"] = out["known_from"].astype("datetime64[ns]")
    return out


def as_of(log: pd.DataFrame, when: date | str | None, *, strict: bool = False,
          release_time_et: str | None = None) -> pd.Series:
    """The series as known on `when` (None: the latest version), indexed by period, without the values the source had
    taken back by then (D70). With `strict`, a value released on `when` itself counts only if its release time is
    known and before the 16:00 New York close."""
    if log is None or log.empty:
        return pd.Series(dtype="float64", name="value")
    log = log.sort_values(["period", "known_from"], kind="mergesort")
    if when is not None:
        day = pd.Timestamp(when).normalize()
        if strict and not (release_time_et and release_time_et < CLOSE_ET):
            log = log[log["known_from"] < day]
        else:
            log = log[log["known_from"] <= day]
    latest = log.groupby("period", sort=True).tail(1)
    latest = latest[latest["value"].notna()]
    return pd.Series(latest["value"].to_numpy(), index=pd.DatetimeIndex(latest["period"], name="period"), name="value")


def release_dates(log: pd.DataFrame) -> pd.DataFrame:
    """For each period: the day it was first known, the quality of that date and the first value."""
    if log is None or log.empty:
        return pd.DataFrame({"period": pd.Series(dtype="datetime64[ns]"), "release_date": pd.Series(dtype="datetime64[ns]"),
                             "pit": pd.Series(dtype="object"), "first_value": pd.Series(dtype="float64")})
    first = log.sort_values(["period", "known_from"], kind="mergesort").groupby("period", sort=True).head(1)
    return pd.DataFrame({"period": first["period"].to_numpy(), "release_date": first["known_from"].to_numpy(),
                         "pit": first["pit"].to_numpy(), "first_value": first["value"].to_numpy()})


def pit_true_from(log: pd.DataFrame) -> pd.Timestamp | None:
    """The first period whose first release is not an estimate: point-in-time is real from here on."""
    rd = release_dates(log)
    real = rd[rd["pit"] != "stimato"]
    return None if real.empty else pd.Timestamp(real["period"].min())
