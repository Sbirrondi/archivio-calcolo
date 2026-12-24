"""coverage.json: depth, frequency, point-in-time and state of every series, and how the archive is updated and what
it costs. It is the generated answer to the first point of the request (design §17.9). Every number comes from the logs."""
from __future__ import annotations

from datetime import date

import pandas as pd

from mda.config import ITEMS
from mda.pit import as_of, pit_true_from
from mda.quality import check_freshness

UNBUILT_SOURCES = ("synth", "pending")


def _iso(value) -> str | None:
    return None if value is None or pd.isna(value) else pd.Timestamp(value).date().isoformat()


def build(specs, logs: dict[str, pd.DataFrame], status: dict[str, str], today: date, generated_at: str,
          settings, validations: dict[str, list[dict]] | None = None) -> dict:
    by_id = {s.id: s for s in specs}

    def state(spec) -> str:
        if spec.id in status:
            return status[spec.id]
        return "da costruire" if spec.candidates[0].source in UNBUILT_SOURCES else "fallita"

    series = {}
    for spec in specs:
        log = logs.get(spec.id)
        if log is None or log.empty:
            continue
        current = as_of(log, None)
        true_from = pit_true_from(log)
        series[spec.id] = {
            "first": _iso(current.index.min()), "last": _iso(current.index.max()), "rows": int(len(log)),
            "revisions": int(len(log) - log["period"].nunique()),
            "pit_true_from": _iso(true_from),
            "last_fetched": pd.Timestamp(log["fetched_at"].max()).isoformat(),
            "stale": check_freshness(spec, current, today) is not None,
        }
    owners = {item: s for s in specs if s.role == "voce" for item in s.items}
    items = []
    for item in ITEMS:
        spec = owners.get(item)
        if spec is None:
            continue
        cand = spec.candidates[0]
        items.append({"item": item, "name": spec.name, "series_id": spec.id, "type": spec.expected_type,
                      "source": f"{cand.source}:{cand.code}", "status": state(by_id[spec.id])})
    return {"generated_at": generated_at, "today": today.isoformat(), "schedule": settings.report.schedule,
            "cost": settings.report.cost, "items": items, "series": series,
            "validazione": validations or {}}
