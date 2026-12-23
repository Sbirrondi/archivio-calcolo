"""Live check of the archive against FRED (design §17): two independent roads to the same number.

The archive's view of a series on a day D (`load(..., as_of=D)`) is compared with FRED's own vintage of that day
(realtime_start = realtime_end = D); the YoY series are compared with FRED's `units=pc1` on their base series.

    python -m mda.verify_live [--archive work/archivio]     exit code 1 if anything differs
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests

from mda import api
from mda.http import HttpError, redact
from mda.sources import fred

SERIES = ["UNRATE", "CPIAUCNS", "WALCL"]
DATES = ["2010-06-15", "2020-05-20", "2025-01-15"]
YOY = [("M2_YOY", "M2SL"), ("CPI_YOY", "CPIAUCNS")]
MAX_LISTED = 5
NOT_IN_ALFRED = "does not exist in ALFRED"


def _fred_series(rows: pd.DataFrame) -> pd.Series:
    return pd.Series(rows["value"].to_numpy(dtype="float64"), index=pd.DatetimeIndex(rows["period"]))


def _listed(prefix: str, diffs: list[str]) -> list[str]:
    out = [f"{prefix}{d}" for d in diffs[:MAX_LISTED]]
    if len(diffs) > MAX_LISTED:
        out.append(f"{prefix}... e altre {len(diffs) - MAX_LISTED} differenze")
    return out


def compare(series_id: str, dates: list[str], archive_dir: Path, api_key: str, *, session=None,
            sleep=time.sleep) -> list[str]:
    """Differences between the archive as known on each date and FRED's vintage of that date: values that differ,
    periods the archive knows that day but FRED's vintage does not have (look-ahead) and periods FRED has but the
    archive lacks. Periods whose value on that date is an estimate (`stimato`) are left out. Empty: they coincide."""
    cat = api.catalog(archive_dir)
    code = cat.loc[cat["id"] == series_id, "code"].item()
    log = api.vintages(series_id, archive_dir)
    out = []
    for day in dates:
        ours = api.load(series_id, as_of=day, path=archive_dir)[series_id].dropna()
        known = log[log["known_from"] <= pd.Timestamp(day)].sort_values(["period", "known_from"], kind="mergesort")
        in_force = known.groupby("period", sort=False).tail(1)
        estimated = set(in_force.loc[in_force["pit"] == "stimato", "period"])
        try:
            theirs = _fred_series(fred.fetch_observations(code, api_key, realtime_start=day, realtime_end=day,
                                                          session=session, sleep=sleep))
        except fred.FredError as exc:
            if NOT_IN_ALFRED in str(exc):
                # the day comes before the series' first ALFRED vintage: nothing to compare, as long as the archive
                # too knows only estimates on that day
                if in_force["pit"].eq("stimato").all():
                    continue
                out.append(f"{series_id} al {day}: l'archivio ha vintage veri ma ALFRED non ha ancora la serie")
            else:
                out.append(f"{series_id} al {day}: FRED non risponde ({exc})")
            continue
        except HttpError as exc:
            out.append(f"{series_id} al {day}: FRED non risponde ({exc})")
            continue
        common = ours.index.intersection(theirs.index)
        if common.empty:
            out.append(f"{series_id} al {day}: nessun periodo in comune con il vintage FRED")
            continue
        diffs = [f"periodo {p.date().isoformat()}: archivio {ours[p]!r}, FRED {theirs[p]!r}" for p in common
                 if p not in estimated and not math.isclose(ours[p], theirs[p], rel_tol=1e-9, abs_tol=0.0)]
        # a period known on that day in the archive but not in FRED's vintage of the day is look-ahead
        diffs += [f"periodo {p.date().isoformat()}: noto nell'archivio ma assente dal vintage FRED (possibile "
                  f"look-ahead)" for p in ours.index.difference(theirs.index) if p not in estimated]
        diffs += [f"periodo {p.date().isoformat()}: nel vintage FRED ma assente dall'archivio"
                  for p in theirs.index.difference(ours.index)]
        out += _listed(f"{series_id} al {day}, ", diffs)
    return out


def compare_yoy(series_id: str, base_code: str, archive_dir: Path, api_key: str, *, tol: float = 1e-3, session=None,
                sleep=time.sleep) -> list[str]:
    """Differences, beyond `tol` percentage points, between the archive's current YoY series and FRED's units=pc1
    transformation of the base series, on the periods both have."""
    ours = api.load(series_id, path=archive_dir)[series_id].dropna()
    try:
        theirs = _fred_series(fred.fetch_observations(base_code, api_key, realtime_start=None, units="pc1",
                                                      session=session, sleep=sleep))
    except (fred.FredError, HttpError) as exc:
        return [f"{series_id}: FRED non risponde ({exc})"]
    common = ours.index.intersection(theirs.index)
    if common.empty:
        return [f"{series_id}: nessun periodo in comune con {base_code} (pc1) della FRED"]
    diffs = [f"periodo {p.date().isoformat()}: archivio {ours[p]:.6f}, FRED {theirs[p]:.6f}" for p in common
             if abs(ours[p] - theirs[p]) > tol]
    return _listed(f"{series_id}, ", diffs)


def main(argv: list[str] | None = None, *, session=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mda.verify_live",
                                     description="Confronta l'archivio con i vintage e le trasformazioni della FRED.")
    parser.add_argument("--archive", type=Path, default=Path("work") / "archivio", help="cartella dell'archivio")
    args = parser.parse_args(argv)
    if not (args.archive / "catalog.parquet").exists():
        print("Nessun archivio da verificare: la run non ha costruito l'archivio (saltata o fermata).", flush=True)
        return 0
    key = os.environ.get("FRED_API_KEY", "")
    session = session or requests.Session()
    problems = []
    for sid in SERIES:
        try:
            problems += compare(sid, DATES, args.archive, key, session=session)
        except Exception as e:              # noqa: BLE001 - a broken check is a difference, never a crash
            problems.append(f"{sid}: verifica non eseguita: {type(e).__name__}: {redact(str(e))}")
    for sid, base in YOY:
        try:
            problems += compare_yoy(sid, base, args.archive, key, session=session)
        except Exception as e:              # noqa: BLE001
            problems.append(f"{sid}: verifica non eseguita: {type(e).__name__}: {redact(str(e))}")
    for line in problems:
        print(line, flush=True)
    checked = f"{len(SERIES)} serie in {len(DATES)} date e {len(YOY)} variazioni YoY"
    print(f"Verifica dal vivo: {checked}; " + (f"{len(problems)} differenze." if problems else "nessuna differenza."),
          flush=True)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
