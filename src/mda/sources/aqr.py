"""AQR's data sets: the time-series momentum factor, monthly from 1985 (Moskowitz, Ooi and Pedersen, 2012).
AQR publishes an Excel workbook whose first sheet has a few lines of text, a header row with "TSMOM" in the second
column, then one row per month: the date in the first column (a date or an Excel serial number), returns in decimals
(the same layout edge-desk reads). Periods are stored on the first day of the month, as FRED does."""
from __future__ import annotations

import io
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from mda.http import HttpError
from mda.model import FetchFailure, FetchResult
from mda.pit import observed_candidates
from mda.sources.files import download

EXCEL_EPOCH = date(1899, 12, 30)


def _month(value) -> pd.Timestamp | None:
    if isinstance(value, (datetime, pd.Timestamp)):
        day = value.date()
    elif isinstance(value, date):
        day = value
    elif isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool) and np.isfinite(value):
        day = EXCEL_EPOCH + timedelta(days=int(value))
    else:
        return None
    return pd.Timestamp(day.year, day.month, 1)


def parse_series(content: bytes, column: str) -> pd.DataFrame:
    """period (first day of the month), value of `column` (e.g. "TSMOM"), until the first row without a date."""
    sheet = pd.read_excel(io.BytesIO(content), sheet_name=0, header=None, engine="openpyxl")
    header = next((i for i in range(len(sheet)) if sheet.shape[1] > 1 and str(sheet.iat[i, 1]).strip() == "TSMOM"), None)
    if header is None:
        raise ValueError("file di AQR senza la riga d'intestazione con «TSMOM»")
    names = {str(sheet.iat[header, j]).strip(): j for j in range(1, sheet.shape[1])}
    if column not in names:
        raise ValueError(f"file di AQR senza la colonna «{column}»")
    rows = []
    for i in range(header + 1, len(sheet)):
        month = _month(sheet.iat[i, 0])
        if month is None:
            break
        rows.append((month, pd.to_numeric(sheet.iat[i, names[column]], errors="coerce")))
    df = pd.DataFrame(rows, columns=["period", "value"]).dropna()
    if df.empty:
        raise ValueError("file di AQR senza righe di dati")
    df["period"] = df["period"].astype("datetime64[ns]")
    df["value"] = df["value"].astype("float64")
    return df.drop_duplicates("period", keep="last").sort_values("period", kind="mergesort").reset_index(drop=True)


def fetch(spec, cand, log: pd.DataFrame, ctx) -> FetchResult | FetchFailure:
    """Candidate rows of an AQR series; code = the column (TSMOM), options.url = the workbook."""
    url = cand.options["url"]
    source = f"aqr:{cand.code}"
    try:
        series = parse_series(download(url, ctx), cand.code)
    except HttpError as exc:
        return FetchFailure(spec.id, source, f"file di AQR non scaricabile: {exc}", [url])
    except (ValueError, OSError) as exc:
        return FetchFailure(spec.id, source, str(exc), [url])
    rows = observed_candidates(series, log, spec, pd.Timestamp(ctx.today))
    return FetchResult(spec.id, rows, source, [url], exact=False)
