"""Periods wrong at the source (D39): the log keeps them (rule 3), every view leaves them out. A period is excluded
when start <= period <= end, both days included. A rule on the withdrawals (D70) leaves out only the rows without a
value: the source blanked those days by mistake and the value it had published stays."""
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


def _split(rules) -> tuple[list, list]:
    return [r for r in rules if not r.withdrawals], [r for r in rules if r.withdrawals]


def drop_log(log: pd.DataFrame, rules) -> pd.DataFrame:
    """The log without any version of the excluded periods, and without the withdrawals that the rules call wrong;
    without rules, the same object."""
    if not rules:
        return log
    periods, withdrawals = _split(rules)
    out = _mask(log["period"], periods) | (_mask(log["period"], withdrawals) & log["value"].isna().to_numpy())
    return log[~out].reset_index(drop=True)


def drop(series: pd.Series, rules) -> pd.Series:
    """A series indexed by period, without the excluded periods; without rules, the same object."""
    if not rules:
        return series
    return series[~_mask(series.index, _split(rules)[0])]


def to_json(rules) -> str:
    """The rules as JSON for catalog.parquet, with the catalog's own keys (dal, al, motivo, solo_ritiri)."""
    return json.dumps([{"dal": r.start.isoformat(), "al": r.end.isoformat(), "motivo": r.reason,
                        **({"solo_ritiri": True} if r.withdrawals else {})} for r in rules], ensure_ascii=False)


def from_json(text) -> tuple[Exclusion, ...]:
    """The rules read back from catalog.parquet; a missing or empty value (an archive written before D39) is none."""
    if not isinstance(text, str) or not text.strip():
        return ()
    return tuple(Exclusion(date.fromisoformat(r["dal"]), date.fromisoformat(r["al"]), r["motivo"],
                           bool(r.get("solo_ritiri", False))) for r in json.loads(text))
