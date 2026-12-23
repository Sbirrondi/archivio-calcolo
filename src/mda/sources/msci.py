"""MSCI end-of-day index levels from the endpoint behind msci.com charts (design §8; undocumented)."""
from __future__ import annotations

import time
from datetime import date, timedelta

import numpy as np
import pandas as pd

from mda.http import BROWSER_UA, HttpError, get
from mda.model import FetchFailure, FetchResult
from mda.pit import market_candidates

LEVELS_URL = "https://app2.msci.com/products/service/index/indexmaster/getLevelDataForGraph"
HEADERS = {**BROWSER_UA, "Referer": "https://www.msci.com/"}


class MsciError(RuntimeError):
    """MSCI answered with an error, or with something that is not a list of levels."""


def parse_levels(payload: dict) -> pd.DataFrame:
    """period, value from indexes.INDEX_LEVELS[{calc_date: AAAAMMGG, level_eod}], sorted, one row per day."""
    if not isinstance(payload, dict):
        raise MsciError("risposta MSCI non leggibile")
    if payload.get("error_message"):
        raise MsciError(f"MSCI: {payload['error_message']}")
    try:
        levels = payload["indexes"]["INDEX_LEVELS"]
    except (KeyError, TypeError):
        raise MsciError("risposta MSCI senza indexes.INDEX_LEVELS") from None
    df = pd.DataFrame({
        "period": pd.to_datetime(pd.Series([str(x["calc_date"]) for x in levels], dtype="object"),
                                 format="%Y%m%d").astype("datetime64[ns]"),
        "value": pd.Series([float(x["level_eod"]) for x in levels], dtype="float64"),
    })
    df = df[np.isfinite(df["value"])]
    return df.drop_duplicates("period", keep="last").sort_values("period", kind="mergesort").reset_index(drop=True)


# --------------------------------------------------------------------------- download


def _windows(start: date, end: date, chunk_years: int) -> list[tuple[date, date]]:
    if chunk_years <= 0:
        return [(start, end)]
    out, lo = [], start
    while lo <= end:
        hi = min(end, date(lo.year + chunk_years, lo.month, lo.day) - timedelta(days=1))
        out.append((lo, hi))
        lo = hi + timedelta(days=1)
    return out


def fetch_levels(code: str, variant: str, start: date, end: date, *, currency: str = "USD", frequency: str = "DAILY",
                 chunk_years: int = 0,
                 session=None, sleep=time.sleep, pause: float = 0.4, retries: int = 4,
                 timeout: float = 60.0) -> pd.DataFrame:
    """Levels of one index in a currency (USD by default) between start and end, in one request or in windows of
    chunk_years."""
    frames = []
    for i, (lo, hi) in enumerate(_windows(start, end, chunk_years)):
        if i:
            sleep(pause)
        resp = get(LEVELS_URL, params={"currency_symbol": currency, "index_variant": variant,
                                       "start_date": lo.strftime("%Y%m%d"), "end_date": hi.strftime("%Y%m%d"),
                                       "data_frequency": frequency, "index_codes": code},
                   headers=HEADERS, session=session, sleep=sleep, retries=retries, timeout=timeout)
        if resp.status_code != 200:
            raise MsciError(f"MSCI: HTTP {resp.status_code}")
        try:
            payload = resp.json()
        except ValueError:
            raise MsciError("MSCI: risposta non JSON") from None
        frames.append(parse_levels(payload))
    df = pd.concat(frames, ignore_index=True)
    return df.drop_duplicates("period", keep="last").sort_values("period", kind="mergesort").reset_index(drop=True)


def fetch(spec, cand, log: pd.DataFrame, ctx) -> FetchResult | FetchFailure:
    """Candidate rows of an MSCI index (design §7.3): market data, the day of the run excluded."""
    variant = cand.options.get("variant", "NETR")
    frequency = cand.options.get("frequency", "DAILY")
    currency = cand.options.get("currency", "USD")
    source = f"msci:{cand.code}:{variant}" + ("" if currency == "USD" else f":{currency}")   # dollar names unchanged
    urls = [f"{LEVELS_URL}?index_codes={cand.code}&index_variant={variant}&currency_symbol={currency}"
            f"&data_frequency={frequency}"]
    market = ctx.settings.market
    empty = log is None or log.empty
    if empty or ctx.full.get("market", False):
        start = date.fromisoformat(market.msci_start)
    else:
        start = ctx.today - timedelta(days=market.recent_days)
    try:
        levels = fetch_levels(cand.code, variant, start, ctx.today, currency=currency, frequency=frequency,
                              chunk_years=market.msci_chunk_years, session=ctx.session, sleep=ctx.sleep,
                              pause=market.msci_pause_seconds, retries=ctx.settings.http.retries)
    except (MsciError, HttpError) as exc:
        return FetchFailure(spec.id, source, str(exc), urls)
    finally:
        ctx.sleep(market.msci_pause_seconds)
    levels = levels[levels["period"] < pd.Timestamp(ctx.today)]
    if levels.empty:
        return FetchFailure(spec.id, source, "MSCI non ha dato nessun livello", urls)
    return FetchResult(spec.id, market_candidates(levels, log, pd.Timestamp(ctx.today)), source, urls, exact=False)
