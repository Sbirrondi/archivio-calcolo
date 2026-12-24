"""Derived series computed vintage by vintage (design §7.6): the year-over-year change of a base series, and the
difference of two base series, as they were known on each day a base changed."""
from __future__ import annotations

import math

import pandas as pd

COLUMNS = ["period", "value", "known_from", "pit"]


def _news(told: float | None, value: float) -> bool:
    """Whether a value says something new after the last one told for its period. A missing one, made with a base value
    that its source has taken back (D70), is news only after a value."""
    if math.isnan(value):
        return told is not None and not math.isnan(told)
    return told != value


def yoy_log(base_log: pd.DataFrame, *, periods: int = 12) -> pd.DataFrame:
    """Candidate rows of the year-over-year change, in percent: (x_t / x_{t-periods} - 1) x 100.

    The base log is replayed day by day (each distinct known_from K): the rows known from K update the series as it
    was known at K, and every change they cause (their own month, and the month `periods` later) becomes a row known
    from K. A row is `stimato` when K is before the first real vintage of the base (V0): before V0 the base values
    are themselves estimates; from V0 on they were really known at K."""
    if base_log is None or base_log.empty:
        return pd.DataFrame({"period": pd.Series(dtype="datetime64[ns]"), "value": pd.Series(dtype="float64"),
                             "known_from": pd.Series(dtype="datetime64[ns]"), "pit": pd.Series(dtype="object")})
    log = base_log.sort_values(["known_from", "period"], kind="mergesort")
    real = log.loc[log["pit"] != "stimato", "known_from"]
    v0 = real.min() if len(real) else None
    step = pd.DateOffset(months=periods)
    known: dict[pd.Timestamp, float] = {}
    emitted: dict[pd.Timestamp, float] = {}
    rows = []
    for k, group in log.groupby("known_from", sort=True):
        touched = set()
        for p, v in zip(group["period"], group["value"]):
            p = pd.Timestamp(p)
            known[p] = float(v)
            touched.update((p, p + step))
        pit = "stimato" if v0 is None or k < v0 else "vintage"
        for p in sorted(touched):
            q = p - step
            if p in known and q in known and known[q] != 0:
                y = (known[p] / known[q] - 1.0) * 100.0
                if _news(emitted.get(p), y):
                    emitted[p] = y
                    rows.append((p, y, pd.Timestamp(k), pit))
    out = pd.DataFrame(rows, columns=COLUMNS)
    out["period"] = pd.to_datetime(out["period"]).astype("datetime64[ns]")
    out["known_from"] = pd.to_datetime(out["known_from"]).astype("datetime64[ns]")
    out["value"] = out["value"].astype("float64")
    out["pit"] = out["pit"].astype("object")
    return out.sort_values(["period", "known_from"], kind="mergesort").reset_index(drop=True)


def _empty() -> pd.DataFrame:
    return pd.DataFrame({"period": pd.Series(dtype="datetime64[ns]"), "value": pd.Series(dtype="float64"),
                         "known_from": pd.Series(dtype="datetime64[ns]"), "pit": pd.Series(dtype="object")})


def diff_log(a_log: pd.DataFrame, b_log: pd.DataFrame) -> pd.DataFrame:
    """Candidate rows of a - b for the periods both bases know.

    The two logs are replayed together day by day (each distinct known_from K): the rows known from K update the
    values known at K, and every period they change becomes a row known from K. Its quality is `stimato` when either
    value used is an estimate, otherwise the quality of the value known later, which dates the row."""
    if a_log is None or b_log is None or a_log.empty or b_log.empty:
        return _empty()
    both = pd.concat([a_log.assign(_side=0), b_log.assign(_side=1)], ignore_index=True)
    both = both.sort_values(["known_from", "_side", "period"], kind="mergesort")
    known: tuple[dict, dict] = ({}, {})            # period -> (value, pit, known_from), one dict per base
    emitted: dict[pd.Timestamp, float] = {}
    rows = []
    for k, group in both.groupby("known_from", sort=True):
        touched = set()
        for side, p, v, q in zip(group["_side"], group["period"], group["value"], group["pit"]):
            p = pd.Timestamp(p)
            known[side][p] = (float(v), q, pd.Timestamp(k))
            touched.add(p)
        for p in sorted(touched):
            if p not in known[0] or p not in known[1]:
                continue
            (va, qa, ka), (vb, qb, kb) = known[0][p], known[1][p]
            y = va - vb
            if not _news(emitted.get(p), y):
                continue
            emitted[p] = y
            pit = "stimato" if "stimato" in (qa, qb) else (qb if kb > ka else qa)
            rows.append((p, y, pd.Timestamp(k), pit))
    if not rows:
        return _empty()
    out = pd.DataFrame(rows, columns=COLUMNS)
    out["period"] = pd.to_datetime(out["period"]).astype("datetime64[ns]")
    out["known_from"] = pd.to_datetime(out["known_from"]).astype("datetime64[ns]")
    out["value"] = out["value"].astype("float64")
    out["pit"] = out["pit"].astype("object")
    return out.sort_values(["period", "known_from"], kind="mergesort").reset_index(drop=True)
