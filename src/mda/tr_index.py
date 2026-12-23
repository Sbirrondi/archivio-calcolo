"""Total-return indices of ETFs and funds from closes and distributions (design §7.3).

The daily return (close + dividend + capital gain) / previous close - 1 does not change when Yahoo rescales a
history for a split, because closes and distributions are rescaled together. Levels already in the log are never
recomputed: the days it does not have are chained to the last stored level before them."""
from __future__ import annotations

import numpy as np
import pandas as pd


def daily_returns(bars: pd.DataFrame) -> pd.Series:
    bars = bars.sort_values("date", kind="mergesort")
    close = bars["close"].to_numpy(dtype="float64")
    paid = close + bars["dividend"].to_numpy(dtype="float64") + bars["capital_gain"].to_numpy(dtype="float64")
    r = np.full(len(close), np.nan)
    r[1:] = paid[1:] / close[:-1] - 1.0
    return pd.Series(r, index=pd.DatetimeIndex(bars["date"], name="date"))


def build_levels(bars: pd.DataFrame, base: float = 100.0) -> pd.Series:
    """Levels from `base` on the first day."""
    r = daily_returns(bars).fillna(0.0)
    return base * (1.0 + r).cumprod()


def extend(stored: pd.Series, bars: pd.DataFrame) -> pd.Series:
    """Levels of the days of `bars` that `stored` does not have: the new days, and those inside the history that the
    source gave late. Each is chained from the last stored level before it whose day is in `bars`; the days before the
    first one have no level."""
    rebuilt = build_levels(bars)
    scale = (stored.reindex(rebuilt.index) / rebuilt).ffill()
    if scale.isna().all():
        raise ValueError("nessuna sovrapposizione")
    return (rebuilt * scale)[~rebuilt.index.isin(stored.index)].dropna()


def compare(log_levels: pd.Series, recomputed: pd.Series, rtol: float) -> list[str]:
    """Warnings where the recomputed history, rescaled to the log on the first common day, differs from the log."""
    common = log_levels.index.intersection(recomputed.index).sort_values()
    if len(common) == 0:
        return ["ricalcolo di controllo: nessun giorno in comune con il registro"]
    scaled = recomputed.loc[common] * (log_levels.loc[common[0]] / recomputed.loc[common[0]])
    stored = log_levels.loc[common]
    off = (stored - scaled).abs() > rtol * stored.abs()
    if not off.any():
        return []
    first = common[off.to_numpy()][0]
    return [f"ricalcolo di controllo: {int(off.sum())} giorni diversi dal registro (il primo: {first.date().isoformat()})"]
