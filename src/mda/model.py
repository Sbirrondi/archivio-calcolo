"""Shared types: what a source module returns and what a run carries (design §7-§8)."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import TYPE_CHECKING, Callable

import pandas as pd

if TYPE_CHECKING:
    import requests

    from mda.config import Candidate, SeriesSpec, Settings

LOG_COLUMNS = ["period", "value", "known_from", "pit", "source", "fetched_at"]
PIT_VALUES = ("vintage", "osservato", "mercato", "stimato")


@dataclass(frozen=True)
class FetchResult:
    series_id: str
    rows: pd.DataFrame            # period, value, known_from, pit: candidate rows for the log
    source: str                   # "fred:WALCL", "yahoo:HYG", "msci:702789:NETR", "file:<url>#<col>"
    urls: list[str]
    exact: bool                   # True: compare values exactly (text sources)
    current: pd.DataFrame | None = None   # period, value: full current vintage (first-release policy)
    warnings: list[str] = field(default_factory=list)   # for health.json
    withdrawals: bool = False     # True: a row without a value is a value the source has taken back (D70)


@dataclass(frozen=True)
class FetchFailure:
    series_id: str
    source: str
    error: str                    # Italian message for health.json
    urls: list[str]


@dataclass
class RunContext:
    settings: "Settings"
    today: date                   # current day in New York
    fetched_at: pd.Timestamp      # UTC, the same for the whole run
    full: dict[str, bool]         # {"fred": bool, "market": bool}: full control download (design §8)
    session: "requests.Session"
    sleep: Callable[[float], None]
    api_keys: dict[str, str]      # {"fred": "..."}
    cache: dict[str, object] = field(default_factory=dict)  # downloaded in this run: file contents by URL, the
                                                            # synth inputs by "fred:<CODE>" (or their failure)


Fetcher = Callable[["SeriesSpec", "Candidate", pd.DataFrame, RunContext], "FetchResult | FetchFailure"]
