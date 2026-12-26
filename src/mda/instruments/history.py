"""The closes and the distributions per share of a listing (phase 5f), without the values wrong at the source (D55).

The logs keep every value Yahoo gave (rule 3). Every night find() looks for the wrong ones on the whole history and the
run writes them in strumenti/esclusi.parquet; the summary, the app and the exports leave them out:

- a close in another currency, or of a day gone wrong: out of line with the series the instrument follows;
- a distribution given twice: the same amount again a few days later;
- a distribution of a fund that accumulates: it pays nothing."""
from __future__ import annotations

import math
from datetime import date
from pathlib import Path
from statistics import median

import numpy as np
import pandas as pd

from mda.archive import store
from mda.instruments.registry import Instrument
from mda.instruments.update import DIST_DIR, PRICES_DIR, PROFILE_FILE, current_profile, normalize_profile
from mda.pit import as_of

EXCLUDED_FILE = "esclusi.parquet"
CLOSE, DISTRIBUTION = "chiusura", "distribuzione"
ACCUMULATING = "Accumulating"                                          # the word of the justETF profile


def read_profile(root: Path) -> dict[str, dict[str, str]]:
    """The profile in force of every instrument (empty without strumenti/anagrafica.parquet)."""
    path = Path(root) / PROFILE_FILE
    return current_profile(normalize_profile(pd.read_parquet(path))) if path.exists() else {}


def read(root: Path, isin: str, known_on: date | None = None) -> tuple[pd.Series, pd.Series]:
    """Every close and every distribution of the logs, as known today or on a day."""
    root = Path(root)
    closes = as_of(store.read_log(root / PRICES_DIR / f"{isin}.parquet"), known_on).astype("float64")
    paid = as_of(store.read_log(root / DIST_DIR / f"{isin}.parquet"), known_on).astype("float64")
    return closes, paid


def shown(root: Path, isin: str, known_on: date | None = None) -> tuple[pd.Series, pd.Series]:
    """The closes and the distributions without the values wrong at the source, as last night's run found them."""
    closes, paid = read(root, isin, known_on)
    path = Path(root) / EXCLUDED_FILE
    if not path.exists():                                    # an archive written before D55
        return closes, paid
    out = pd.read_parquet(path)
    out = out[out["isin"] == isin]
    return (closes[~closes.index.isin(out.loc[out["cosa"] == CLOSE, "data"])],
            paid[~paid.index.isin(out.loc[out["cosa"] == DISTRIBUTION, "data"])])


# --------------------------------------------------------------------------- the values wrong at the source

def wrong_closes(closes: pd.Series, series: pd.Series, *, gap_pct: float, level_days: int) -> pd.DatetimeIndex:
    """The days whose close is more than gap_pct out of line with the series. The markets close at different hours, so
    a close is compared with the lowest and the highest value of the series on the day before, the day and the day
    after. The usual ratio between the two is the median of the last level_days good days, so it follows a fund of
    another index or in another currency. The history is read backwards from the last close and forwards from the
    first: a wrong stretch at one end misleads one of the two readings, and the one that leaves out less counts."""
    closes = closes[closes > 0].sort_index()
    series = series[series > 0].dropna().sort_index()
    y = np.log(series.to_numpy(dtype="float64"))
    at = np.asarray(series.index.searchsorted(closes.index, side="right")) - 1
    days = np.flatnonzero(at >= 0)                           # a close before the series starts cannot be judged
    if len(days) < level_days:
        return closes.index[:0]
    near = np.stack([y[np.clip(at[days] + k, 0, len(y) - 1)] for k in (-1, 0, 1)])
    x = np.log(closes.to_numpy(dtype="float64"))[days]
    from_top, from_bottom = (x - near.max(axis=0)).tolist(), (x - near.min(axis=0)).tolist()
    gap = math.log1p(gap_pct / 100.0)

    def reading(order: list[int]) -> list[int]:
        good = [(from_top[i] + from_bottom[i]) / 2 for i in order[:level_days]]
        wrong = []
        for i in order:
            usual = median(good)
            if from_top[i] - usual > gap or from_bottom[i] - usual < -gap:
                wrong.append(i)
            else:
                good = [*good[1:], (from_top[i] + from_bottom[i]) / 2]
        return wrong

    order = list(range(len(days)))
    fewer = min(reading(order[::-1]), reading(order), key=len)
    return closes.index[days[sorted(fewer)]]


def repeated_distributions(paid: pd.Series, *, days: int) -> pd.DatetimeIndex:
    """The distributions with the same amount as the one before, at most `days` days after it."""
    paid = paid.sort_index()
    index = pd.DatetimeIndex(paid.index)
    again = (paid.diff() == 0).to_numpy() & np.asarray(index.to_series().diff() <= pd.Timedelta(days=days))
    return index[again]


def judged_on(instruments: list[Instrument]) -> dict[str, str]:
    """The series each instrument is judged on: the first row of the register on its own index, else its first row."""
    out: dict[str, str] = {}
    for inst in sorted(instruments, key=lambda i: not i.same_index):       # stable: the register's order
        out.setdefault(inst.isin, inst.series)
    return {inst.isin: out[inst.isin] for inst in instruments}


def find(instruments: list[Instrument], root: Path, currents: dict[str, pd.Series], settings) -> pd.DataFrame:
    """The values wrong at the source in the whole history of every instrument: isin, cosa, data, valore. `settings`
    is [instruments] of settings.toml."""
    rows, profile = [], read_profile(root)
    for isin, sid in judged_on(instruments).items():
        closes, paid = read(root, isin)
        series = currents.get(sid)
        if series is not None and len(closes):
            wrong = wrong_closes(closes, series.astype("float64"), gap_pct=settings.close_gap_pct,
                                 level_days=settings.close_level_days)
            rows += [(isin, CLOSE, day, closes[day]) for day in wrong]
        accumulates = profile.get(isin, {}).get("distribuzione") == ACCUMULATING
        rows += [(isin, DISTRIBUTION, day, paid[day]) for day in
                 (paid.index if accumulates else repeated_distributions(paid, days=settings.distribution_repeat_days))]
    out = pd.DataFrame(rows, columns=["isin", "cosa", "data", "valore"])
    return out.astype({"isin": "object", "cosa": "object", "data": "datetime64[ns]", "valore": "float64"})
