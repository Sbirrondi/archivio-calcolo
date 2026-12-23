"""How closely an instrument follows its series (phase 5f). The listing's total return is its closes with the
distributions reinvested on their ex-day; the comparison takes the last common day of each month, as the validation of
the reconstructions does (§9.4), among the days with a price of their own: annualized returns and their difference
(instrument − series), tracking error (standard deviation of the monthly differences · √12) and correlation of the
monthly returns."""
from __future__ import annotations

import math

import pandas as pd


def _number(x) -> float | None:
    return None if x is None or not math.isfinite(float(x)) else float(x)


def total_return(closes: pd.Series, distributions: pd.Series | None) -> pd.Series:
    """TR_t = TR_{t-1} · (P_t + D_t) / P_{t-1}, from the first close; a distribution whose day has no close goes to
    the next close."""
    closes = closes.astype("float64").sort_index()
    closes.index = pd.DatetimeIndex(closes.index)
    if distributions is None or distributions.empty or closes.empty:
        return closes.copy()
    paid = pd.Series(0.0, index=closes.index)
    for day, amount in distributions.astype("float64").items():
        pos = closes.index.searchsorted(pd.Timestamp(day))
        if pos < len(closes.index):
            paid.iloc[pos] += amount
    growth = ((closes + paid) / closes.shift(1)).fillna(1.0)
    return closes.iloc[0] * growth.cumprod()


def traded(closes: pd.Series) -> pd.Series:
    """The closes of the days with trades: on the others the source repeats the last close."""
    closes = closes.sort_index()
    return closes[closes.diff().ne(0)]


def compare(instrument: pd.Series, series: pd.Series) -> dict:
    """The numbers (see `numbers`) of an instrument against its series on the days they both have; the days without
    trades are left out for both."""
    both = pd.concat({"strumento": traded(instrument).astype("float64"), "indice": series.astype("float64")}, axis=1,
                     join="inner").dropna().sort_index()
    both.index = pd.DatetimeIndex(both.index)
    return numbers(both)


def numbers(both: pd.DataFrame) -> dict:
    """mesi, dal, al (the common days), rendimento_annuo_strumento_pct, rendimento_annuo_indice_pct,
    differenza_annua_pct, tracking_error_pct, correlazione of the columns strumento and indice, one row per common
    day; the numbers need at least two monthly returns."""
    ends = both.groupby(both.index.to_period("M")).tail(1)
    r = ends.pct_change().dropna()
    n = int(len(r))
    out = {"mesi": n, "dal": None, "al": None, "rendimento_annuo_strumento_pct": None,
           "rendimento_annuo_indice_pct": None, "differenza_annua_pct": None, "tracking_error_pct": None,
           "correlazione": None}
    if not both.empty:
        out["dal"], out["al"] = both.index[0].date().isoformat(), both.index[-1].date().isoformat()
    if n >= 2:
        def annual(x: pd.Series) -> float:
            return 100.0 * (float((1.0 + x).prod()) ** (12.0 / n) - 1.0)
        a, b = annual(r["strumento"]), annual(r["indice"])
        out["rendimento_annuo_strumento_pct"], out["rendimento_annuo_indice_pct"] = _number(a), _number(b)
        out["differenza_annua_pct"] = _number(a - b)
        out["tracking_error_pct"] = _number((r["strumento"] - r["indice"]).std(ddof=1) * math.sqrt(12.0) * 100.0)
        out["correlazione"] = _number(r["strumento"].corr(r["indice"]))
    return out
