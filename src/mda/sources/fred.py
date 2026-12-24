"""FRED/ALFRED: observations with their real-time periods (design §8)."""
from __future__ import annotations

import time

import pandas as pd

from mda.http import HttpError, get
from mda.model import FetchFailure, FetchResult
from mda.pit import as_of, assign_alfred_quality, market_candidates

OPEN_END = "9999-12-31"     # FRED's "still valid"; it does not fit in datetime64[ns] and becomes NaT


def _dates(values: list) -> pd.Series:
    cleaned = [None if (v is None or v == OPEN_END) else v for v in values]
    return pd.to_datetime(pd.Series(cleaned, dtype="object"), format="%Y-%m-%d").astype("datetime64[ns]")


def _has_value(o: dict) -> bool:
    return str(o.get("value", "")).strip() not in (".", "")


def parse_observations(payload: dict, missing: bool = False) -> pd.DataFrame:
    """period, value, realtime_start, realtime_end; rows whose value is "." or empty are dropped, or kept as missing
    values with `missing`. The value is float(text), so equal texts give equal floats; attrs["count"] is FRED's total
    count."""
    obs = payload.get("observations") or []
    rows = obs if missing else [o for o in obs if _has_value(o)]
    df = pd.DataFrame({
        "period": _dates([o["date"] for o in rows]),
        "value": pd.Series([float(o["value"]) if _has_value(o) else float("nan") for o in rows], dtype="float64"),
        "realtime_start": _dates([o.get("realtime_start") for o in rows]),
        "realtime_end": _dates([o.get("realtime_end") for o in rows]),
    })
    df = df.sort_values(["period", "realtime_start"], kind="mergesort").reset_index(drop=True)
    df.attrs["count"] = int(payload.get("count", len(obs)))
    return df


# --------------------------------------------------------------------------- download (design §8)

FRED_BASE = "https://api.stlouisfed.org/fred"
ALL_START = "1776-07-04"


class FredError(RuntimeError):
    def __init__(self, message: str, status: int | None):
        super().__init__(message)
        self.status = status


def _error_message(resp) -> str:
    try:
        return f"HTTP {resp.status_code}: {resp.json().get('error_message', '')}".strip()
    except ValueError:
        return f"HTTP {resp.status_code}"


def fetch_observations(code: str, api_key: str, *, realtime_start: str | None, realtime_end: str = OPEN_END,
                       session=None, sleep=time.sleep, page_size: int = 100_000, pause: float = 0.6,
                       retries: int = 4, timeout: float = 30.0, units: str | None = None,
                       missing: bool = False) -> pd.DataFrame:
    """Every observation row of the series, page by page (offset) until FRED's count is reached.
    realtime_start=None asks for the current version only; units asks FRED for a transformation (e.g. pc1); missing
    keeps the rows without a value."""
    params = {"series_id": code, "api_key": api_key, "file_type": "json", "limit": page_size}
    if units is not None:
        params["units"] = units
    if realtime_start is not None:
        params.update(realtime_start=realtime_start, realtime_end=realtime_end)
    frames, offset = [], 0
    while True:
        resp = get(f"{FRED_BASE}/series/observations", params={**params, "offset": offset}, session=session,
                   sleep=sleep, retries=retries, timeout=timeout)
        if resp.status_code != 200:
            raise FredError(_error_message(resp), resp.status_code)
        payload = resp.json()
        frames.append(parse_observations(payload, missing))
        got = len(payload.get("observations") or [])
        offset += got
        if got == 0 or offset >= int(payload.get("count", 0)):
            break
        sleep(pause)
    out = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    return out.sort_values(["period", "realtime_start"], kind="mergesort").reset_index(drop=True)


def vintage_dates(code: str, api_key: str, *, session=None, sleep=time.sleep, retries: int = 4,
                  timeout: float = 30.0, page_size: int = 10_000) -> list[str]:
    """Every vintage date of the series (ALFRED), oldest first."""
    params = {"series_id": code, "api_key": api_key, "file_type": "json", "limit": page_size, "sort_order": "asc"}
    dates: list[str] = []
    while True:
        resp = get(f"{FRED_BASE}/series/vintagedates", params={**params, "offset": len(dates)}, session=session,
                   sleep=sleep, retries=retries, timeout=timeout)
        if resp.status_code != 200:
            raise FredError(_error_message(resp), resp.status_code)
        payload = resp.json()
        page = payload.get("vintage_dates") or []
        dates += page
        if not page or len(dates) >= int(payload.get("count", 0)):
            return dates


TOO_MANY_VINTAGES = "exceeds the maximum number of vintage dates"


def _groups(dates: list[str], max_per_request: int) -> list[list[str]]:
    return [dates[i:i + max_per_request] for i in range(0, len(dates), max_per_request)] or [[]]


def _bounds(groups: list[list[str]], k: int) -> tuple[str, str]:
    """The real-time window of group k: from its first vintage (the beginning of time for the first group) to the day
    before the next group's first vintage (still open for the last group)."""
    start = ALL_START if k == 0 else groups[k][0]
    end = OPEN_END if k + 1 == len(groups) else (pd.Timestamp(groups[k + 1][0]) - pd.Timedelta(days=1)).date().isoformat()
    return start, end


def realtime_windows(dates: list[str], max_per_request: int) -> list[tuple[str, str]]:
    """Real-time windows that each hold at most max_per_request vintages (FRED refuses more in one request, an
    undocumented limit); the first starts at the beginning of time, the last stays open."""
    groups = _groups(dates, max_per_request)
    return [_bounds(groups, k) for k in range(len(groups))]


def fetch_all_vintages(code: str, api_key: str, dates: list[str], max_per_request: int, **kwargs) -> pd.DataFrame:
    """Every vintage of the series, window by window. FRED counts the vintages of a window its own way and can find
    one more than vintagedates lists: a window refused for that is split at its middle vintage and asked again."""
    groups, parts, k = _groups(dates, max_per_request), [], 0
    while k < len(groups):
        start, end = _bounds(groups, k)
        try:
            parts.append(fetch_observations(code, api_key, realtime_start=start, realtime_end=end, **kwargs))
            k += 1
        except FredError as exc:
            if TOO_MANY_VINTAGES not in str(exc) or len(groups[k]) < 2:
                raise
            half = len(groups[k]) // 2
            groups[k:k + 1] = [groups[k][:half], groups[k][half:]]
    return pd.concat(parts, ignore_index=True)


def incremental_start(log: pd.DataFrame, overlap_days: int, full: bool) -> str:
    """Where the vintage download starts: everything on the first run or a full refresh, otherwise the last
    download minus the overlap (new vintages only; the merge skips what is already known)."""
    if full or log is None or log.empty:
        return ALL_START
    last = pd.to_datetime(log["fetched_at"], utc=True).max()
    return (last.tz_convert("UTC").date() - pd.Timedelta(days=overlap_days)).isoformat()


def _undated_withdrawals(raw: pd.DataFrame, start: str) -> pd.Series:
    """The rows of an incremental download already without a value at the start of its window: FRED cuts them there, so
    the day they lost it (if they ever had one) is not theirs."""
    return raw["value"].isna() & (raw["realtime_start"] <= pd.Timestamp(start))


def fetch(spec, cand, log: pd.DataFrame, ctx) -> FetchResult | FetchFailure:
    """Candidate rows of a FRED series: vintages from ALFRED (pit_mode alfred) or the current version dated as
    market data (pit_mode mercato). The API key never appears in the URLs that are kept.

    A period that FRED published and then blanked (DTWEXBGS on US holidays) comes as a row without a value, known from
    the day of the withdrawal (D70). An incremental window that finds it already blank does not say since when: when the
    log still has the value, the whole history is downloaded to date the withdrawal."""
    source = f"fred:{cand.code}"
    urls = [f"{FRED_BASE}/series/observations?series_id={cand.code}"]
    key = ctx.api_keys.get("fred")
    if not key:
        return FetchFailure(spec.id, source, "FRED_API_KEY mancante", urls)
    s = ctx.settings.fred
    # Not where FRED keeps only the last years (rolling_window: the archive keeps what leaves the window), nor for first
    # releases, which stay what they were.
    withdrawals = not cand.options.get("rolling_window") and spec.pit_policy != "prima_pubblicazione"
    kwargs = dict(session=ctx.session, sleep=ctx.sleep, page_size=s.page_size, pause=s.pause_seconds,
                  retries=ctx.settings.http.retries, timeout=ctx.settings.http.timeout_seconds, missing=withdrawals)
    fetch_day = pd.Timestamp(ctx.today)
    try:
        if spec.pit_mode == "mercato":
            current = fetch_observations(cand.code, key, realtime_start=None, **kwargs)
            rows = market_candidates(current[["period", "value"]], log, fetch_day)
            return FetchResult(spec.id, rows, source, urls, exact=True, withdrawals=withdrawals)
        start = incremental_start(log, s.overlap_days, ctx.full.get("fred", False))
        if start != ALL_START:
            raw = fetch_observations(cand.code, key, realtime_start=start, **kwargs)
            undated = _undated_withdrawals(raw, start)
            if undated.any() and raw.loc[undated, "period"].isin(as_of(log, None).index).any():
                start = ALL_START
                ctx.sleep(s.pause_seconds)
            raw = raw[~undated]
        if start == ALL_START:
            dates = vintage_dates(cand.code, key, session=ctx.session, sleep=ctx.sleep,
                                  retries=ctx.settings.http.retries, timeout=ctx.settings.http.timeout_seconds)
            raw = fetch_all_vintages(cand.code, key, dates, s.max_vintages_per_request, **kwargs)
            raw = raw.drop_duplicates(["period", "realtime_start"], keep="first")
            raw = raw.sort_values(["period", "realtime_start"], kind="mergesort").reset_index(drop=True)
        rows = pd.DataFrame({"period": raw["period"], "value": raw["value"], "known_from": raw["realtime_start"],
                             "pit": "vintage"})
        if start == ALL_START:
            rows = assign_alfred_quality(rows, spec.frequency, spec.release_lag_days)
        current = None
        if spec.pit_policy == "prima_pubblicazione":
            rows = rows.sort_values(["period", "known_from"], kind="mergesort").groupby("period", sort=True).head(1)
            if log is not None and not log.empty:
                rows = rows[~rows["period"].isin(pd.to_datetime(log["period"]))]
            current = fetch_observations(cand.code, key, realtime_start=None, **kwargs)[["period", "value"]]
        return FetchResult(spec.id, rows[["period", "value", "known_from", "pit"]].reset_index(drop=True), source,
                           urls, exact=True, current=current, withdrawals=withdrawals)
    except FredError as exc:
        return FetchFailure(spec.id, source, f"FRED: {exc}", urls)
    except HttpError as exc:
        return FetchFailure(spec.id, source, f"FRED non raggiungibile: {exc}", urls)
    finally:
        ctx.sleep(s.pause_seconds)
