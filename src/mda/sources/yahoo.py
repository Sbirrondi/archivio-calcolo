"""Yahoo Finance chart API v8: daily closes, dividends and capital gains, dated in the exchange's day (design §7.3)."""
from __future__ import annotations

import calendar
import json
import time
import urllib.parse
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from mda import tr_index
from mda.http import BROWSER_UA, HttpError
from mda.model import FetchFailure, FetchResult
from mda.pit import as_of, market_candidates

NEW_YORK = "America/New_York"
BAR_COLUMNS = ["date", "close", "dividend", "capital_gain"]


def _days(stamps: list, zone: str) -> pd.Series:
    """Calendar day, in the exchange's time zone, of each unix timestamp (naive midnight)."""
    utc = pd.to_datetime(pd.Series(stamps, dtype="int64"), unit="s", utc=True)
    return utc.dt.tz_convert(zone).dt.normalize().dt.tz_localize(None).astype("datetime64[ns]")


def _meta(raw: dict) -> dict:
    zone = raw.get("exchangeTimezoneName")
    if zone:
        ZoneInfo(zone)                                   # an unknown zone is an unreadable answer, never a guess
    first = raw.get("firstTradeDate")
    first_day = None
    if isinstance(first, (int, float)) and not isinstance(first, bool):
        first_day = datetime.fromtimestamp(first, ZoneInfo(zone or NEW_YORK)).date().isoformat()
    return {"instrument_type": raw.get("instrumentType"), "exchange": raw.get("exchangeName"), "timezone": zone,
            "currency": raw.get("currency"), "first_trade_date": first_day}


def _attach(bars: pd.DataFrame, events: dict, zone: str, column: str) -> None:
    """Add each event's amount to the first bar on or after its day (a day without a usable close passes it on)."""
    if not events or bars.empty:
        return
    items = list(events.values())
    days = _days([int(e["date"]) for e in items], zone)
    amounts = [float(e.get("amount", 0.0)) for e in items]
    positions = bars["date"].searchsorted(days, side="left")
    for pos, amount in zip(positions, amounts):
        if pos < len(bars):
            bars.iloc[pos, bars.columns.get_loc(column)] += amount


def parse_chart(payload: dict) -> tuple[pd.DataFrame, dict]:
    """Bars (date, close, dividend, capital_gain) sorted by date, one per day (the last one wins), without
    missing, zero or negative closes; and the instrument's metadata."""
    result = ((payload.get("chart") or {}).get("result") or [{}])[0] or {}
    meta = _meta(result.get("meta") or {})
    zone = meta["timezone"] or NEW_YORK
    stamps = result.get("timestamp") or []
    empty = pd.DataFrame({"date": pd.Series(dtype="datetime64[ns]"), "close": pd.Series(dtype="float64"),
                          "dividend": pd.Series(dtype="float64"), "capital_gain": pd.Series(dtype="float64")})
    if not stamps:
        return empty, meta
    quote = ((result.get("indicators") or {}).get("quote") or [{}])[0] or {}
    closes = list(quote.get("close") or [])
    closes = (closes + [None] * len(stamps))[:len(stamps)]
    bars = pd.DataFrame({"date": _days(stamps, zone),
                         "close": pd.to_numeric(pd.Series(closes, dtype="object"), errors="coerce").astype("float64")})
    bars = bars[np.isfinite(bars["close"]) & (bars["close"] > 0)]
    bars = bars.drop_duplicates("date", keep="last").sort_values("date", kind="mergesort").reset_index(drop=True)
    bars["dividend"] = 0.0
    bars["capital_gain"] = 0.0
    events = result.get("events") or {}
    _attach(bars, events.get("dividends") or {}, zone, "dividend")
    _attach(bars, events.get("capitalGains") or {}, zone, "capital_gain")
    return bars[BAR_COLUMNS], meta


# --------------------------------------------------------------------------- download

CHART_URL = "https://{host}.finance.yahoo.com/v8/finance/chart/{symbol}"


def fetch_chart(symbol: str, start: date, *, session=None, sleep=time.sleep, retries: int = 6) -> dict | None:
    """Daily chart payload since `start` with dividends, splits and capital gains; None if Yahoo has no such
    symbol (404). query2 and query1 alternate; 429 waits longer. Raises HttpError when every attempt fails."""
    session = session or requests.Session()
    p1 = calendar.timegm(start.timetuple())
    p2 = int(time.time())
    quoted = urllib.parse.quote(symbol, safe="")
    status = None
    for attempt in range(retries):
        host = ("query2", "query1")[attempt % 2]
        url = (f"{CHART_URL.format(host=host, symbol=quoted)}?period1={p1}&period2={p2}&interval=1d"
               "&includePrePost=false&events=div%2Csplits%2CcapitalGains")
        wait = 2 * (attempt + 1)
        try:
            resp = session.get(url, headers=BROWSER_UA, timeout=30)
            status = resp.status_code
            if status == 200:
                return json.loads(resp.content)
            if status == 404:
                return None
            if status == 429:
                wait = min(12 * 2 ** attempt, 240)
        except Exception:  # noqa: BLE001 - network hiccups are retried
            status = None
        if attempt < retries - 1:
            sleep(wait)
    raise HttpError(f"Yahoo {symbol}: nessuna risposta valida dopo {retries} tentativi", status)


def fetch(spec, cand, log: pd.DataFrame, ctx) -> FetchResult | FetchFailure:
    """Candidate rows from Yahoo: the close of an index, or a total-return index for ETFs and funds (design §7.3)."""
    kind = cand.options.get("kind", "index")
    source = f"yahoo:{cand.code}"
    urls = [CHART_URL.format(host="query2", symbol=urllib.parse.quote(cand.code, safe=""))]
    market = ctx.settings.market
    full = bool(ctx.full.get("market", False))
    empty = log is None or log.empty
    start = date(1900, 1, 1) if (empty or full) else ctx.today - timedelta(days=market.recent_days)
    try:
        payload = fetch_chart(cand.code, start, session=ctx.session, sleep=ctx.sleep, retries=ctx.settings.http.retries)
    except HttpError as exc:
        return FetchFailure(spec.id, source, f"Yahoo non raggiungibile: {exc}", urls)
    finally:
        ctx.sleep(market.yahoo_pause_seconds)
    if payload is None:
        return FetchFailure(spec.id, source, "simbolo inesistente su Yahoo", urls)
    bars, _ = parse_chart(payload)
    bars = bars[bars["date"] < pd.Timestamp(ctx.today)].reset_index(drop=True)      # the day's bar may be forming
    if bars.empty:
        return FetchFailure(spec.id, source, "Yahoo non ha dato nessuna barra utilizzabile", urls)
    fetch_day = pd.Timestamp(ctx.today)
    if kind == "index":
        rows = market_candidates(bars.rename(columns={"date": "period", "close": "value"})[["period", "value"]],
                                 log, fetch_day)
        return FetchResult(spec.id, rows, source, urls, exact=False)
    warnings: list[str] = []
    if empty:
        levels = tr_index.build_levels(bars)
    else:
        stored = as_of(log, None)
        try:
            levels = tr_index.chain(stored.index.max(), stored.iloc[-1], bars)
        except ValueError:
            return FetchFailure(spec.id, source, "nessuna sovrapposizione con l'ultimo giorno del registro "
                                f"({stored.index.max().date().isoformat()}): serve uno scarico più lungo", urls)
        if full:
            warnings = tr_index.compare(stored, tr_index.build_levels(bars), ctx.settings.archive.value_rtol)
    rows = pd.DataFrame({"period": levels.index.astype("datetime64[ns]"), "value": levels.to_numpy(),
                         "known_from": levels.index.astype("datetime64[ns]"), "pit": "mercato"})
    return FetchResult(spec.id, rows, source, urls, exact=False, warnings=warnings)
