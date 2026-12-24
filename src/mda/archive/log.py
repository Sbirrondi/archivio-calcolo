"""The observation log: the archive's source of truth, append-only (design §7.1).

A row says: for `period`, `value` is known from `known_from` on. Rows are never changed or removed; a revision
is a new row with a later `known_from`. A period missing from a download is not a deletion. A row without a value
(NaN) says that from `known_from` on the source no longer publishes the value it had published (D70)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from mda.model import LOG_COLUMNS

_DTYPES = {"period": "datetime64[ns]", "value": "float64", "known_from": "datetime64[ns]", "pit": "object",
           "source": "object", "fetched_at": "datetime64[ns, UTC]"}


@dataclass(frozen=True)
class MergeResult:
    log: pd.DataFrame
    appended: int
    conflicts: int


def empty_log() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype=t) for c, t in _DTYPES.items()})[LOG_COLUMNS]


def normalize_log(log: pd.DataFrame) -> pd.DataFrame:
    """The log with its canonical columns, types and order (period, known_from)."""
    if log is None or log.empty:
        return empty_log()
    out = pd.DataFrame({
        "period": pd.to_datetime(log["period"]).astype("datetime64[ns]"),
        "value": pd.to_numeric(log["value"]).astype("float64"),
        "known_from": pd.to_datetime(log["known_from"]).astype("datetime64[ns]"),
        "pit": log["pit"].astype("object"),
        "source": log["source"].astype("object"),
        "fetched_at": pd.to_datetime(log["fetched_at"], utc=True).astype("datetime64[ns, UTC]"),
    })
    return out.sort_values(["period", "known_from"], kind="mergesort").reset_index(drop=True)


def _clean(rows: pd.DataFrame, withdrawals: bool) -> pd.DataFrame:
    if rows is None or rows.empty:
        return pd.DataFrame(columns=["period", "value", "known_from", "pit"])
    df = pd.DataFrame({
        "period": pd.to_datetime(rows["period"]).astype("datetime64[ns]"),
        "value": pd.to_numeric(rows["value"], errors="coerce").astype("float64"),
        "known_from": pd.to_datetime(rows["known_from"]).astype("datetime64[ns]"),
        "pit": rows["pit"].astype("object"),
    })
    usable = np.isfinite(df["value"]) | (rows["value"].isna() if withdrawals else False)
    df = df[usable & df["period"].notna() & df["known_from"].notna()]
    df = df.drop_duplicates(["period", "known_from"], keep="last")
    return df.sort_values(["period", "known_from"], kind="mergesort").reset_index(drop=True)


def merge(old: pd.DataFrame, rows: pd.DataFrame, *, source: str, fetched_at: pd.Timestamp, exact: bool,
          rtol: float, withdrawals: bool = False) -> MergeResult:
    """Append the candidate rows that are new information (design §7.1): a first value for a period, or a value
    that differs from the last known one with a later known_from. A different value with a known_from that is not
    later is a conflict: skipped and counted.

    With `withdrawals` (D70) a candidate without a value says that the source has taken the value back: it is news
    only after a value and later than everything the log knows of the period. Without it, such rows are dropped: an
    empty cell or an unreadable number is not a withdrawal."""
    old = normalize_log(old)
    cand = _clean(rows, withdrawals)
    if cand.empty:
        return MergeResult(old, 0, 0)
    if len(old):
        # A row inside the known history (known_from not after the period's last known_from in the log) whose value
        # is the one in force in the log on that day carries no information: a full control download brings back
        # every revision, FRED cuts rows at the start of the requested real-time window and may repeat a value in a
        # separate row. Such rows are neither new rows nor conflicts. Rows after the known history go to the loop
        # below, which compares each with the one before it in the same batch (a revert must not be lost).
        left = cand[["period", "known_from", "value"]].reset_index().sort_values("known_from", kind="mergesort")
        right = old[["period", "known_from", "value"]].rename(columns={"value": "value_log"}) \
            .sort_values("known_from", kind="mergesort")
        in_force = pd.merge_asof(left, right, on="known_from", by="period", direction="backward") \
            .set_index("index").sort_index()
        last_known = cand["period"].map(old.groupby("period")["known_from"].max())
        inside = (cand["known_from"] <= last_known).to_numpy()
        v, w = in_force["value"].to_numpy(), in_force["value_log"].to_numpy()
        with np.errstate(invalid="ignore"):
            same = (v == w) if exact else np.abs(v - w) <= rtol * np.maximum(np.abs(v), np.abs(w))
        # A withdrawal inside the known history (the value came back before the log saw it) is not news either.
        cand = cand[~(inside & (same | np.isnan(v)))].reset_index(drop=True)
        if cand.empty:
            return MergeResult(old, 0, 0)

    last_value: dict[int, float] = {}
    last_known: dict[int, int] = {}
    if len(old):
        tail = old.groupby("period", sort=False).tail(1)              # old is sorted: the last row per period
        keys = tail["period"].to_numpy().astype("int64")
        last_value = dict(zip(keys, tail["value"].to_numpy()))
        last_known = dict(zip(keys, tail["known_from"].to_numpy().astype("int64")))

    periods = cand["period"].to_numpy().astype("int64")
    values = cand["value"].to_numpy()
    knowns = cand["known_from"].to_numpy().astype("int64")
    starts = np.flatnonzero(np.r_[True, periods[1:] != periods[:-1]])
    ends = np.r_[starts[1:], len(periods)]

    accepted: list[int] = []
    conflicts = 0
    for s, e in zip(starts, ends):
        p = periods[s]
        cur_v = last_value.get(p)
        cur_k = last_known.get(p)
        for i in range(s, e):
            v, k = values[i], knowns[i]
            if v != v and (cur_v is None or cur_v != cur_v):          # no value, and none to take back
                continue
            if cur_v is not None:
                same = (v == cur_v) if exact else abs(v - cur_v) <= rtol * max(abs(v), abs(cur_v))
                if same:
                    continue
                if k <= cur_k:
                    conflicts += 1
                    continue
            accepted.append(i)
            cur_v, cur_k = v, k

    if not accepted:
        return MergeResult(old, 0, conflicts)
    new = cand.iloc[accepted].copy()
    new["source"] = source
    new["fetched_at"] = pd.Timestamp(fetched_at)
    merged = normalize_log(pd.concat([old, new[LOG_COLUMNS]], ignore_index=True))
    return MergeResult(merged, len(accepted), conflicts)


def check_superset(old: pd.DataFrame, new: pd.DataFrame) -> list[str]:
    """Problems if `new` is not `old` plus rows: every old row must still be there, identical."""
    o, n = normalize_log(old), normalize_log(new)
    errors = []
    if len(n) < len(o):
        errors.append(f"il registro si è accorciato: {len(o)} righe prima, {len(n)} dopo")
    if len(o):
        joined = o.merge(n.drop_duplicates(), on=LOG_COLUMNS, how="left", indicator=True)
        lost = joined[joined["_merge"] == "left_only"]
        if len(lost):
            first = lost.iloc[0]
            errors.append(f"{len(lost)} righe del registro precedente mancano o sono cambiate "
                          f"(la prima: periodo {first['period'].date()}, noto dal {first['known_from'].date()})")
    return errors
