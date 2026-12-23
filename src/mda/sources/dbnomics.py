"""DBnomics (db.nomics.world): series of providers without a free API of their own, such as the ISM's PMI.
The whole series comes in one JSON answer: periods and values in two arrays ("NA" where a value is missing)."""
from __future__ import annotations

import pandas as pd

from mda.http import BROWSER_UA, HttpError, get
from mda.model import FetchFailure, FetchResult
from mda.pit import observed_candidates

DBNOMICS = "https://api.db.nomics.world/v22"


def _start(period: str) -> pd.Timestamp:
    return pd.Period(period).start_time.normalize()


def parse_series(payload: dict, code: str) -> pd.DataFrame:
    """period (first day of the period), value of the series with this code: rows without a number are dropped."""
    docs = ((payload.get("series") or {}).get("docs") or [])
    if not docs:
        raise ValueError("DBnomics: nessuna serie nella risposta")
    doc = next((d for d in docs if d.get("series_code") == code), None)
    if doc is None:
        raise ValueError(f"DBnomics: la serie {code} non è nella risposta")
    periods, values = doc.get("period") or [], doc.get("value") or []
    if len(periods) != len(values):
        raise ValueError("DBnomics: periodi e valori di lunghezza diversa")
    df = pd.DataFrame({"period": [_start(p) for p in periods],
                       "value": pd.to_numeric(pd.Series(values, dtype="object"), errors="coerce")})
    df = df.dropna()
    df["period"] = df["period"].astype("datetime64[ns]")
    return df.drop_duplicates("period", keep="last").sort_values("period", kind="mergesort").reset_index(drop=True)


def fetch(spec, cand, log: pd.DataFrame, ctx) -> FetchResult | FetchFailure:
    """Candidate rows of a DBnomics series; code = "provider/dataset/series" (e.g. "ISM/pmi/pm"). The series of the
    dataset come with their observations and the one with the code is kept: the request the probe read on 29/11/2026
    (the request of the single series, with format=json, did not answer in three runs on 01/12/2026)."""
    dataset, _, code = cand.code.rpartition("/")
    url = f"{DBNOMICS}/series/{dataset}"
    source = f"dbnomics:{cand.code}"
    try:
        resp = get(url, params={"observations": 1}, headers=BROWSER_UA, session=ctx.session,
                   sleep=ctx.sleep, retries=ctx.settings.http.retries, timeout=ctx.settings.http.timeout_seconds)
        if resp.status_code != 200:
            return FetchFailure(spec.id, source, f"DBnomics: HTTP {resp.status_code}", [url])
        series = parse_series(resp.json(), code)
    except HttpError as exc:
        return FetchFailure(spec.id, source, f"DBnomics non raggiungibile: {exc}", [url])
    except ValueError as exc:
        return FetchFailure(spec.id, source, str(exc), [url])
    if series.empty:
        return FetchFailure(spec.id, source, "DBnomics: la serie non ha valori", [url])
    rows = observed_candidates(series, log, spec, pd.Timestamp(ctx.today))
    return FetchResult(spec.id, rows, source, [url], exact=False)
