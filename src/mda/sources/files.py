"""Whole files (CSV or XLSX) with a date column and a value column: the OFR Financial Stress Index (design §8) and the
official files of the second request (ECB, Eurostat, ONS, Bank of England, Bundesbank, STOXX). The same URL is
downloaded once per run (ctx.cache): the FSI and its Funding component come from one file, Bank Rate and SONIA too."""
from __future__ import annotations

import io
import re

import pandas as pd

from mda.http import BROWSER_UA, HttpError, get
from mda.model import FetchFailure, FetchResult
from mda.pit import market_candidates, observed_candidates


FRED_TXT_ROW = re.compile(r"^(\d{4}-\d{2}-\d{2})\s+(\S+)\s*$", re.M)


def _fred_txt(content: bytes) -> pd.DataFrame:
    """The old FRED text format (research.stlouisfed.org/fred2/data/<ID>.txt): notes, a "DATE VALUE" line, then one
    "YYYY-MM-DD value" row per period; columns DATE and VALUE."""
    rows = FRED_TXT_ROW.findall(content.decode("utf-8", errors="replace"))
    if not rows:
        raise ValueError("file FRED di testo senza righe di dati")
    return pd.DataFrame(rows, columns=["DATE", "VALUE"])


def read_table(content: bytes, fmt: str, *, sheet: str | int | None = None, skiprows: int = 0, sep: str = ",",
               names: list[str] | None = None) -> pd.DataFrame:
    """The file as a table. names replaces the header row with names by position (files whose header carries a long
    title or a series key, like the ONS and the Bundesbank)."""
    if fmt == "fred_txt":
        return _fred_txt(content)
    if fmt == "csv":
        if names:
            return pd.read_csv(io.BytesIO(content), skiprows=skiprows, sep=sep, names=list(names), header=0,
                               low_memory=False)
        return pd.read_csv(io.BytesIO(content), skiprows=skiprows, sep=sep, low_memory=False)
    if fmt == "xlsx":
        return pd.read_excel(io.BytesIO(content), sheet_name=0 if sheet is None else sheet, skiprows=skiprows)
    raise ValueError(f"formato non gestito: {fmt}")


def extract_series(table: pd.DataFrame, date_column: str, value_column: str, date_format: str | None = None,
                   where: dict[str, str] | None = None) -> pd.DataFrame:
    """period, value from two columns, only the rows whose columns equal the values in where (a file with several
    series); rows without a readable date or value are dropped; one row per date."""
    for col in (date_column, value_column, *(where or {})):
        if col not in table.columns:
            raise KeyError(col)
    for col, wanted in (where or {}).items():
        table = table[table[col].astype(str) == str(wanted)]
    periods = pd.to_datetime(table[date_column].astype(str), format=date_format, errors="coerce") if date_format \
        else pd.to_datetime(table[date_column], errors="coerce")
    df = pd.DataFrame({"period": periods.astype("datetime64[ns]"),
                       "value": pd.to_numeric(table[value_column], errors="coerce").astype("float64")})
    df = df.dropna()
    return df.drop_duplicates("period", keep="last").sort_values("period", kind="mergesort").reset_index(drop=True)


def download(url: str, ctx) -> bytes:
    """The content of url, downloaded once per run (ctx.cache)."""
    if url not in ctx.cache:
        resp = get(url, headers=BROWSER_UA, session=ctx.session, sleep=ctx.sleep, retries=ctx.settings.http.retries,
                   timeout=ctx.settings.http.timeout_seconds)
        if resp.status_code != 200:
            raise HttpError(f"{url}: HTTP {resp.status_code}", resp.status_code)
        ctx.cache[url] = resp.content
    return ctx.cache[url]


def fetch(spec, cand, log: pd.DataFrame, ctx) -> FetchResult | FetchFailure:
    o = cand.options
    url = o["url"]
    source = f"file:{url}#{o['value_column']}" + "".join(f"[{k}={v}]" for k, v in (o.get("filter") or {}).items())
    try:
        table = read_table(download(url, ctx), o.get("format", "csv"), sheet=o.get("sheet"),
                           skiprows=int(o.get("skiprows", 0)), sep=o.get("sep", ","), names=o.get("names"))
        series = extract_series(table, o["date_column"], o["value_column"], o.get("date_format"), o.get("filter"))
    except HttpError as exc:
        return FetchFailure(spec.id, source, f"file non scaricabile: {exc}", [url])
    except KeyError as exc:
        return FetchFailure(spec.id, source, f"colonna attesa assente: {exc.args[0]}", [url])
    except (ValueError, OSError) as exc:
        return FetchFailure(spec.id, source, f"file non leggibile: {exc}", [url])
    if series.empty:
        return FetchFailure(spec.id, source, "il file non ha valori leggibili", [url])
    today = pd.Timestamp(ctx.today)
    rows = market_candidates(series, log, today) if spec.pit_mode == "mercato" else \
        observed_candidates(series, log, spec, today)
    return FetchResult(spec.id, rows, source, [url], exact=False)
