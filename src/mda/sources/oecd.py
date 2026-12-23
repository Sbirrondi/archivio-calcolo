"""OECD Data Explorer (SDMX-JSON): one series per request, such as the Composite Leading Indicator of the USA.
With dimensionAtObservation=AllDimensions every observation key holds one index per dimension; the request must
select exactly one series, so every dimension but the time has a single value."""
from __future__ import annotations

import pandas as pd

from mda.http import BROWSER_UA, HttpError, get
from mda.model import FetchFailure, FetchResult
from mda.pit import observed_candidates

ACCEPT = "application/vnd.sdmx.data+json"


def parse_sdmx(payload: dict) -> pd.DataFrame:
    """period (first day of the period), value of the single series in the answer."""
    data = payload.get("data") or payload
    structure = data.get("structure") or (data.get("structures") or [{}])[0]
    dims = (structure.get("dimensions") or {}).get("observation") or []
    pos = next((i for i, d in enumerate(dims) if d.get("id") == "TIME_PERIOD"), None)
    if pos is None:
        raise ValueError("SDMX: nessuna dimensione TIME_PERIOD nella risposta")
    if any(len(d.get("values") or []) != 1 for i, d in enumerate(dims) if i != pos):
        raise ValueError("SDMX: la richiesta deve selezionare una sola serie")
    periods = [v.get("id") for v in dims[pos].get("values") or []]
    observations = ((data.get("dataSets") or [{}])[0].get("observations") or {})
    rows = []
    for key, value in observations.items():
        k = int(key.split(":")[pos])
        if value and value[0] is not None:
            rows.append((pd.Period(periods[k]).start_time.normalize(), float(value[0])))
    df = pd.DataFrame(rows, columns=["period", "value"])
    df["period"] = df["period"].astype("datetime64[ns]")
    return df.drop_duplicates("period", keep="last").sort_values("period", kind="mergesort").reset_index(drop=True)


def fetch(spec, cand, log: pd.DataFrame, ctx) -> FetchResult | FetchFailure:
    """Candidate rows of an OECD series; options.url = the SDMX data query."""
    url = cand.options["url"]
    source = f"oecd:{cand.code}"
    try:
        resp = get(url, headers={**BROWSER_UA, "Accept": ACCEPT}, session=ctx.session, sleep=ctx.sleep,
                   retries=ctx.settings.http.retries, timeout=ctx.settings.http.timeout_seconds)
        if resp.status_code != 200:
            return FetchFailure(spec.id, source, f"OCSE: HTTP {resp.status_code}", [url])
        series = parse_sdmx(resp.json())
    except HttpError as exc:
        return FetchFailure(spec.id, source, f"OCSE non raggiungibile: {exc}", [url])
    except ValueError as exc:
        return FetchFailure(spec.id, source, str(exc), [url])
    if series.empty:
        return FetchFailure(spec.id, source, "OCSE: la serie non ha valori", [url])
    rows = observed_candidates(series, log, spec, pd.Timestamp(ctx.today))
    return FetchResult(spec.id, rows, source, [url], exact=False)
