"""Periods wrong at the source (D39): the log keeps them (rule 3), every view leaves them out. A period is excluded
when start <= period <= end, both days included."""
from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd

from mda.config import Exclusion


def _mask(periods, rules) -> np.ndarray:
    periods = pd.DatetimeIndex(periods)
    hit = np.zeros(len(periods), dtype=bool)
    for rule in rules:
        hit |= np.asarray((periods >= pd.Timestamp(rule.start)) & (periods <= pd.Timestamp(rule.end)))
    return hit


def drop_log(log: pd.DataFrame, rules) -> pd.DataFrame:
    """The log without any version of the excluded periods; without rules, the same object."""
    if not rules:
        return log
    return log[~_mask(log["period"], rules)].reset_index(drop=True)


def drop(series: pd.Series, rules) -> pd.Series:
    """A series indexed by period, without the excluded periods; without rules, the same object."""
    if not rules:
        return series
    return series[~_mask(series.index, rules)]


def to_json(rules) -> str:
    """The rules as JSON for catalog.parquet, with the catalog's own keys (dal, al, motivo)."""
    return json.dumps([{"dal": r.start.isoformat(), "al": r.end.isoformat(), "motivo": r.reason} for r in rules],
                      ensure_ascii=False)


def from_json(text) -> tuple[Exclusion, ...]:
    """The rules read back from catalog.parquet; a missing or empty value (an archive written before D39) is none."""
    if not isinstance(text, str) or not text.strip():
        return ()
    return tuple(Exclusion(date.fromisoformat(r["dal"]), date.fromisoformat(r["al"]), r["motivo"])
                 for r in json.loads(text))
