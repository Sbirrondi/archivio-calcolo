"""Live checks of the candidate sources (design §15). Each measures one thing, none writes to the archive,
none raises: a failure is a result with ok=False and the error."""
from __future__ import annotations

import functools
import hashlib
import html
import io
import re
import urllib.parse
import zipfile
from dataclasses import asdict, dataclass, field, replace
from datetime import date, datetime
from pathlib import Path
from typing import Callable

import pandas as pd

from mda import validation
from mda.archive.log import empty_log
from mda.config import Candidate, Settings, load_catalog
from mda.http import BROWSER_UA, get, redact
from mda.instruments import justetf
from mda.model import FetchFailure, RunContext
from mda.sources import FETCHERS, fred, msci, pmi, synth, yahoo

FRED_BASE = "https://api.stlouisfed.org/fred"
ALL_REALTIME = {"realtime_start": "1776-07-04", "realtime_end": "9999-12-31"}
YAHOO_CHART = "https://query2.finance.yahoo.com/v8/finance/chart/{symbol}"
YAHOO_SEARCH = "https://query2.finance.yahoo.com/v1/finance/search"
MSCI_PAGE = "https://www.msci.com/indexes/index/{code}"
WAYBACK_CDX = "https://web.archive.org/cdx/search/cdx"
DBNOMICS = "https://api.db.nomics.world/v22"
TEXT_KINDS = ("csv", "txt", "json", "html")


@dataclass
class ProbeContext:
    session: object
    sleep: Callable[[float], None]
    today: date
    samples_dir: Path
    settings: Settings
    api_keys: dict[str, str]
    cache: dict[str, object] = field(default_factory=dict)   # inputs shared by the previews of the reconstructions


@dataclass
class ProbeResult:
    check: str
    target: str
    series_id: str | None = None
    ok: bool = False
    status: int | None = None
    rows: int | None = None
    first: str | None = None
    last: str | None = None
    lag_days: int | None = None
    detail: dict = field(default_factory=dict)
    sample: str | None = None
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _safe(check: str, series_arg: int | None = None):
    """A check that raises becomes a result with ok=False and the error."""
    def wrap(fn):
        @functools.wraps(fn)
        def inner(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001 - the probe reports, it never stops
                series_id = kwargs.get("series_id")
                if series_arg is not None and len(args) > series_arg and isinstance(args[series_arg], str):
                    series_id = args[series_arg]
                return ProbeResult(check, str(args[0]) if args else "", series_id,
                                   error=redact(f"{type(exc).__name__}: {exc}"))
        return inner
    return wrap


def _get(ctx: ProbeContext, url: str, params: dict | None = None, headers: dict | None = None):
    return get(url, params=params, headers=headers, session=ctx.session, timeout=ctx.settings.http.timeout_seconds,
               retries=ctx.settings.http.retries, sleep=ctx.sleep)


def _iso(value) -> str | None:
    return None if value is None or pd.isna(value) else pd.Timestamp(value).date().isoformat()


def _span(r: ProbeResult, periods: pd.Series, today: date) -> None:
    r.rows = int(len(periods))
    if len(periods):
        r.first, r.last = _iso(periods.min()), _iso(periods.max())
        r.lag_days = (today - pd.Timestamp(periods.max()).date()).days


def _title(content: bytes) -> str | None:
    m = re.search(rb"<title[^>]*>(.*?)</title>", content, re.S | re.I)
    if not m:
        return None
    return " ".join(html.unescape(m.group(1).decode("utf-8", errors="replace")).split())


def _title_name(title: str) -> str:
    return re.split(r"\s+[-|–]\s+", title, maxsplit=1)[0].strip()


def _fred_error(resp) -> str:
    try:
        return f"HTTP {resp.status_code}: {resp.json().get('error_message', '')}".strip()
    except ValueError:
        return f"HTTP {resp.status_code}"


@_safe("fred_series", series_arg=1)
def fred_series(code: str, series_id: str | None, ctx: ProbeContext) -> ProbeResult:
    r = ProbeResult("fred_series", code, series_id)
    key = ctx.api_keys.get("fred")
    if not key:
        r.error = "FRED_API_KEY mancante"
        return r
    base = {"series_id": code, "api_key": key, "file_type": "json"}
    pause = ctx.settings.fred.pause_seconds
    resp = _get(ctx, f"{FRED_BASE}/series", base)
    r.status = resp.status_code
    if resp.status_code != 200:
        r.error = _fred_error(resp)
        return r
    info = (resp.json().get("seriess") or [{}])[0]
    r.detail = {"title": info.get("title"), "units": info.get("units"), "frequency": info.get("frequency_short"),
                "seasonal_adjustment": info.get("seasonal_adjustment_short"),
                "observation_start": info.get("observation_start"), "observation_end": info.get("observation_end"),
                "last_updated": info.get("last_updated")}
    ctx.sleep(pause)
    vd = _get(ctx, f"{FRED_BASE}/series/vintagedates", base)
    if vd.status_code == 200:
        dates = vd.json().get("vintage_dates") or []
        r.detail["vintages"] = int(vd.json().get("count", len(dates)))
        r.detail["first_vintage"] = dates[0] if dates else None
    ctx.sleep(pause)
    allv = _get(ctx, f"{FRED_BASE}/series/observations", {**base, **ALL_REALTIME, "limit": 1})
    if allv.status_code == 200:
        r.detail["rows_all_vintages"] = int(allv.json().get("count", 0))
    else:
        r.detail["rows_all_vintages_error"] = _fred_error(allv)
    ctx.sleep(pause)
    cur = _get(ctx, f"{FRED_BASE}/series/observations", base)
    if cur.status_code == 200:
        _span(r, fred.parse_observations(cur.json())["period"], ctx.today)
    else:
        r.error = _fred_error(cur)
    r.ok = (r.rows or 0) > 0
    return r


@_safe("fred_vintage_at")
def fred_vintage_at(code: str, vintage_date: str, ctx: ProbeContext) -> ProbeResult:
    r = ProbeResult("fred_vintage_at", code, detail={"vintage_date": vintage_date})
    key = ctx.api_keys.get("fred")
    if not key:
        r.error = "FRED_API_KEY mancante"
        return r
    resp = _get(ctx, f"{FRED_BASE}/series/observations", {"series_id": code, "api_key": key, "file_type": "json",
                                                          "realtime_start": vintage_date, "realtime_end": vintage_date})
    r.status = resp.status_code
    if resp.status_code != 200:
        r.error = _fred_error(resp)
        return r
    _span(r, fred.parse_observations(resp.json())["period"], ctx.today)
    r.lag_days = None
    r.ok = (r.rows or 0) > 0
    return r


@_safe("yahoo_symbol", series_arg=1)
def yahoo_symbol(symbol: str, series_id: str | None, ctx: ProbeContext) -> ProbeResult:
    r = ProbeResult("yahoo_symbol", symbol, series_id)
    url = YAHOO_CHART.format(symbol=urllib.parse.quote(symbol, safe=""))
    resp = _get(ctx, url, {"range": "max", "interval": "1mo", "events": "div,splits,capitalGains"}, BROWSER_UA)
    r.status = resp.status_code
    if resp.status_code != 200:
        r.error = f"HTTP {resp.status_code}"
        return r
    payload = resp.json()
    bars, meta = yahoo.parse_chart(payload)
    events = ((((payload.get("chart") or {}).get("result") or [{}])[0] or {}).get("events")) or {}
    r.detail = {"meta": meta, "has_dividends": bool(events.get("dividends")),
                "has_capital_gains": bool(events.get("capitalGains"))}
    _span(r, bars["date"], ctx.today)
    r.ok = (r.rows or 0) > 0
    return r


@_safe("yahoo_search")
def yahoo_search(query: str, ctx: ProbeContext) -> ProbeResult:
    r = ProbeResult("yahoo_search", query)
    resp = _get(ctx, YAHOO_SEARCH, {"q": query, "quotesCount": 10, "newsCount": 0}, BROWSER_UA)
    r.status = resp.status_code
    if resp.status_code != 200:
        r.error = f"HTTP {resp.status_code}"
        return r
    quotes = [{"symbol": q.get("symbol"), "name": q.get("shortname") or q.get("longname"),
               "type": q.get("quoteType"), "exchange": q.get("exchange")} for q in resp.json().get("quotes") or []]
    r.detail = {"quotes": quotes}
    r.rows = len(quotes)
    r.ok = True
    return r


@_safe("msci_index", series_arg=2)
def msci_index(code: str, variant: str, series_id: str | None, ctx: ProbeContext) -> ProbeResult:
    r = ProbeResult("msci_index", code, series_id)
    start = pd.Timestamp(ctx.settings.market.msci_start).strftime("%Y%m%d")
    end = ctx.today.strftime("%Y%m%d")
    for label, frequency in (("daily", "DAILY"), ("monthly", "END_OF_MONTH")):
        resp = _get(ctx, msci.LEVELS_URL, {"currency_symbol": "USD", "index_variant": variant, "start_date": start,
                                           "end_date": end, "data_frequency": frequency, "index_codes": code},
                    msci.HEADERS)
        entry: dict = {"status": resp.status_code}
        try:
            levels = msci.parse_levels(resp.json())
            entry.update(rows=int(len(levels)), first=_iso(levels["period"].min()), last=_iso(levels["period"].max()))
            if label == "daily":
                _span(r, levels["period"], ctx.today)
        except Exception as exc:  # noqa: BLE001 - recorded, not raised
            entry["error"] = f"{type(exc).__name__}: {exc}"
        r.detail[label] = entry
        if label == "daily":
            r.status = resp.status_code
        ctx.sleep(ctx.settings.market.msci_pause_seconds)
    page = _get(ctx, MSCI_PAGE.format(code=code), headers=BROWSER_UA)
    r.detail["page_title"] = _title(page.content) if page.status_code == 200 else None
    r.ok = (r.rows or 0) > 0
    if not r.ok:
        r.error = r.detail["daily"].get("error", f"HTTP {r.status}")
    return r


@_safe("msci_combos")
def msci_combos(code: str, name: str, variants: list[str], currencies: list[str], ctx: ProbeContext) -> ProbeResult:
    """Which variants (NETR, GRTR, STRD…) and currencies the MSCI levels endpoint serves for one code, and from when
    (phase 5): the daily levels of every pair, without the msci.com page, which answers GitHub with a challenge."""
    r = ProbeResult("msci_combos", code)
    start = pd.Timestamp(ctx.settings.market.msci_start).strftime("%Y%m%d")
    end = ctx.today.strftime("%Y%m%d")
    combos: dict[str, dict] = {}
    best: tuple[str, pd.DataFrame] | None = None
    for variant in variants:
        for currency in currencies:
            label = f"{variant} {currency}"
            entry: dict = {}
            try:
                resp = _get(ctx, msci.LEVELS_URL, {"currency_symbol": currency, "index_variant": variant,
                                                   "start_date": start, "end_date": end, "data_frequency": "DAILY",
                                                   "index_codes": code}, msci.HEADERS)
                entry["status"] = resp.status_code
                if resp.status_code != 200:
                    entry["error"] = f"HTTP {resp.status_code}"
                else:
                    levels = msci.parse_levels(resp.json())
                    entry.update(rows=int(len(levels)), first=_iso(levels["period"].min()) if len(levels) else None,
                                 last=_iso(levels["period"].max()) if len(levels) else None)
                    if len(levels) and (best is None or len(levels) > len(best[1])):
                        best = (label, levels)
            except Exception as exc:  # noqa: BLE001 - one pair that fails is a finding, the others still count
                entry["error"] = redact(f"{type(exc).__name__}: {exc}")
            combos[label] = entry
            ctx.sleep(ctx.settings.market.msci_pause_seconds)
    r.detail = {"name": name, "combos": combos}
    if best is not None:
        r.detail["best"] = best[0]
        r.status = combos[best[0]]["status"]
        _span(r, best[1]["period"], ctx.today)
        r.ok = True
    else:
        r.error = f"{name}: " + "; ".join(f"{k}: {v.get('error', 'nessun livello')}" for k, v in combos.items())
    return r


@_safe("msci_scan")
def msci_scan(codes: range, wanted: list[str], ctx: ProbeContext) -> ProbeResult:
    r = ProbeResult("msci_scan", f"{codes.start}-{codes.stop - 1}")
    titles: dict[str, str] = {}
    for code in codes:
        try:
            resp = _get(ctx, MSCI_PAGE.format(code=code), headers=BROWSER_UA)
        except Exception:  # noqa: BLE001 - a page that does not answer is skipped
            continue
        if resp.status_code == 200:
            title = _title(resp.content)
            if title:
                titles[str(code)] = title
        ctx.sleep(ctx.settings.market.msci_pause_seconds)
    found = {name: code for code, title in titles.items() for name in wanted if _title_name(title) == name}
    r.detail = {"wanted": list(wanted), "found": found, "titles": titles}
    r.rows = len(titles)
    r.ok = bool(titles)
    return r


def _kind(url: str, content: bytes) -> str:
    if content[:2] == b"PK":
        try:
            names = zipfile.ZipFile(io.BytesIO(content)).namelist()
        except zipfile.BadZipFile:
            return "zip"
        return "xlsx" if any(n.startswith("xl/") for n in names) else "zip"
    if content[:8] == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
        return "xls"
    path = urllib.parse.urlparse(url).path.lower()
    head = content[:500].lstrip().lower()
    if head.startswith(b"<!doctype html") or head.startswith(b"<html"):
        return "html"
    if path.endswith(".json") or head[:1] in (b"{", b"["):
        return "json"
    if path.endswith(".csv") or b"," in content.split(b"\n", 1)[0]:
        return "csv"
    return "txt"


def _slug(url: str) -> str:
    parts = urllib.parse.urlparse(url)
    name = re.sub(r"[^A-Za-z0-9]+", "_", parts.netloc + parts.path).strip("_")[:80]
    return f"{name}_{hashlib.sha256(url.encode()).hexdigest()[:6]}"


def _date_span(table: pd.DataFrame) -> tuple[str | None, str | None]:
    """First and last date of the first column that reads as dates (numeric columns excluded)."""
    for col in table.columns:
        values = table[col]
        if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_datetime64_any_dtype(values):
            continue
        parsed = pd.to_datetime(values, errors="coerce", format="mixed") \
            if not pd.api.types.is_datetime64_any_dtype(values) else values
        if len(parsed) and parsed.notna().mean() >= 0.8:
            return _iso(parsed.min()), _iso(parsed.max())
    return None, None


@_safe("file_sample")
def file_sample(url: str, ctx: ProbeContext) -> ProbeResult:
    """A sample of a file: a text file's beginning and end (its most recent days), a binary file whole when it is not
    too big."""
    return _file_sample(url, ctx, whole=False)


@_safe("whole_sample")
def whole_sample(url: str, ctx: ProbeContext) -> ProbeResult:
    """Like file_sample, but a text file is kept entire within the binary limit (a web page for a reader's fixtures)."""
    return _file_sample(url, ctx, whole=True)


def _file_sample(url: str, ctx: ProbeContext, *, whole: bool) -> ProbeResult:
    r = ProbeResult("whole_sample" if whole else "file_sample", url)
    if urllib.parse.urlsplit(url).hostname == "web.archive.org":
        ctx.sleep(ctx.settings.probe.pdf_pause_seconds)     # it refuses who reads too fast
    resp = _get(ctx, url, headers=BROWSER_UA)
    r.status = resp.status_code
    if resp.status_code != 200:
        r.error = f"HTTP {resp.status_code}"
        return r
    content = resp.content
    kind = _kind(url, content)
    r.detail = {"bytes": len(content), "kind": kind}
    limit = ctx.settings.probe.sample_binary_max_bytes if whole else ctx.settings.probe.sample_text_bytes
    if kind in TEXT_KINDS:
        keep = content[:limit]
    else:
        keep = content if len(content) <= ctx.settings.probe.sample_binary_max_bytes else None
    if keep is not None:
        ctx.samples_dir.mkdir(parents=True, exist_ok=True)
        name = f"{_slug(url)}.{kind}"
        (ctx.samples_dir / name).write_bytes(keep)
        r.sample = f"{ctx.samples_dir.name}/{name}"
        if kind in TEXT_KINDS and len(content) > limit:
            # the end of a long text file holds its most recent days
            tail = f"{_slug(url)}.fine.{kind}"
            (ctx.samples_dir / tail).write_bytes(content[-limit:])
            r.detail["campione_fine"] = f"{ctx.samples_dir.name}/{tail}"
    r.detail["saved"] = keep is not None
    if kind in TEXT_KINDS:
        r.detail["righe"] = content.count(b"\n") + (0 if content.endswith(b"\n") else 1)
    table = None
    if kind == "csv":
        try:
            table = pd.read_csv(io.BytesIO(content))
        except (pd.errors.ParserError, ValueError) as exc:
            # not a plain table (notes before the header, as in the Fed's GSW files): the samples are what counts
            r.error = f"non è una tabella semplice: {exc}"
            return r
    elif kind == "xlsx":
        sheets = pd.read_excel(io.BytesIO(content), sheet_name=None)
        r.detail["sheets"] = list(sheets)
        table = next(iter(sheets.values())) if sheets else None
    if table is not None:
        r.detail["columns"] = [str(c) for c in table.columns]
        r.rows = int(len(table))
        r.first, r.last = _date_span(table)
    r.ok = True
    return r


@_safe("pdf_text")
def pdf_text(url: str, ctx: ProbeContext) -> ProbeResult:
    """The text of a PDF, as the readers of the press releases see it (one text file, every page)."""
    r = ProbeResult("pdf_text", url)
    ctx.sleep(ctx.settings.probe.pdf_pause_seconds)
    resp = _get(ctx, url, headers=BROWSER_UA)
    r.status = resp.status_code
    if resp.status_code != 200:
        r.error = f"HTTP {resp.status_code}"
        return r
    text = pmi.pdf_text(resp.content)
    ctx.samples_dir.mkdir(parents=True, exist_ok=True)
    name = f"{_slug(url)}.txt"
    (ctx.samples_dir / name).write_text(text, encoding="utf-8")
    r.sample = f"{ctx.samples_dir.name}/{name}"
    r.detail = {"bytes": len(resp.content), "caratteri": len(text)}
    r.ok = bool(text.strip())
    return r


@_safe("page_links")
def page_links(url: str, patterns: list[str], ctx: ProbeContext, sample_first: bool = True) -> ProbeResult:
    r = ProbeResult("page_links", url)
    resp = _get(ctx, url, headers=BROWSER_UA)
    r.status = resp.status_code
    if resp.status_code != 200:
        r.error = f"HTTP {resp.status_code}"
        return r
    links: list[str] = []
    for href in re.findall(r"""href\s*=\s*["']([^"']+)["']""", resp.text, re.I):
        full = urllib.parse.urljoin(url, html.unescape(href))
        if any(re.search(p, full, re.I) for p in patterns) and full not in links:
            links.append(full)
    r.detail = {"patterns": list(patterns), "links": links}
    r.rows = len(links)
    r.ok = bool(links)
    if sample_first and links:
        s = file_sample(links[0], ctx)
        r.sample = s.sample
        r.detail["sample"] = {**s.detail, "url": links[0], "ok": s.ok, "status": s.status, "rows": s.rows,
                              "first": s.first, "last": s.last, "error": s.error}
    return r


def _cdx_day(stamp: str) -> str:
    return datetime.strptime(stamp[:8], "%Y%m%d").date().isoformat()


@_safe("wayback")
def wayback(url: str, ctx: ProbeContext) -> ProbeResult:
    r = ProbeResult("wayback", url)
    resp = _get(ctx, WAYBACK_CDX, {"url": url, "output": "json", "filter": "statuscode:200", "limit": 200})
    r.status = resp.status_code
    if resp.status_code != 200:
        r.error = f"HTTP {resp.status_code}"
        return r
    rows = resp.json() if resp.content.strip() else []
    entries = rows[1:] if rows and rows[0] and rows[0][0] == "urlkey" else rows
    r.rows = len(entries)
    if entries:
        r.first, r.last = _cdx_day(entries[0][1]), _cdx_day(entries[-1][1])
        r.detail = {"snapshots": [e[1] for e in entries][:50],
                    "first_url": f"https://web.archive.org/web/{entries[0][1]}/{entries[0][2]}",
                    "last_url": f"https://web.archive.org/web/{entries[-1][1]}/{entries[-1][2]}"}
    r.ok = bool(entries)
    return r


@_safe("dbnomics_provider")
def dbnomics_provider(provider: str, ctx: ProbeContext) -> ProbeResult:
    r = ProbeResult("dbnomics_provider", provider)
    resp = _get(ctx, f"{DBNOMICS}/datasets/{provider}")
    r.status = resp.status_code
    if resp.status_code != 200:
        r.error = f"HTTP {resp.status_code}"
        return r
    datasets = []
    for doc in ((resp.json().get("datasets") or {}).get("docs") or []):
        code = doc.get("code")
        ctx.sleep(ctx.settings.probe.pause_seconds)
        s = _get(ctx, f"{DBNOMICS}/series/{provider}/{code}", {"observations": 1, "limit": 50})
        series = []
        if s.status_code == 200:
            for sd in ((s.json().get("series") or {}).get("docs") or []):
                periods = sd.get("period") or []
                series.append({"code": sd.get("series_code"), "name": sd.get("series_name"),
                               "first": periods[0] if periods else None, "last": periods[-1] if periods else None,
                               "n": len(periods)})
        datasets.append({"code": code, "name": doc.get("name"), "series": series})
    r.detail = {"datasets": datasets}
    r.rows = sum(len(d["series"]) for d in datasets)
    r.ok = bool(datasets)
    return r


@_safe("page_contains")
def page_contains(url: str, needles: list[str], ctx: ProbeContext) -> ProbeResult:
    r = ProbeResult("page_contains", url)
    resp = _get(ctx, url, headers=BROWSER_UA)
    r.status = resp.status_code
    text = resp.text.lower()
    found = [n for n in needles if n.lower() in text]
    r.detail = {"found": found, "missing": [n for n in needles if n not in found], "bytes": len(resp.content)}
    r.ok = resp.status_code == 200 and len(found) == len(needles)
    if resp.status_code != 200:
        r.error = f"HTTP {resp.status_code}"
    return r


@_safe("page_number")
def page_number(url: str, pattern: str, ctx: ProbeContext) -> ProbeResult:
    """Numbers a page shows after a label (an ETF's expense ratio on its issuer's page): every match of `pattern`
    (its first group) in the text of the page without tags, and the text around the first one, so whoever reads the
    report sees what was read."""
    r = ProbeResult("page_number", url)
    resp = _get(ctx, url, headers=BROWSER_UA)
    r.status = resp.status_code
    if resp.status_code != 200:
        r.error = f"HTTP {resp.status_code}"
        return r
    text = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", resp.text)))
    matches = list(re.finditer(pattern, text, re.I))
    r.detail = {"values": [m.group(1) for m in matches[:10]], "matches": len(matches), "bytes": len(resp.content)}
    if matches:
        first = matches[0]
        r.detail["context"] = text[max(0, first.start() - 80):first.end() + 80].strip()
        r.ok = True
    else:
        r.error = "nessun valore trovato"
    return r


def _levels(rows: pd.DataFrame) -> pd.Series:
    return pd.Series(rows["value"].to_numpy(dtype="float64"), index=pd.DatetimeIndex(rows["period"]), dtype="float64")


@_safe("synth_preview", series_arg=0)
def synth_preview(series_id: str, ctx: ProbeContext) -> ProbeResult:
    """A reconstruction as its first night would compute it (empty log), before [synth] enabled is switched on: first
    and last day, days, the longest gap between two days, the warnings, and the validation against each control ETF
    (§9.4). The inputs are downloaded once for all the previews (ctx.cache)."""
    r = ProbeResult("synth_preview", series_id, series_id)
    specs = load_catalog()
    spec = next(s for s in specs if s.id == series_id)
    return _preview(r, spec, validation.controls_of(spec, specs), ctx)


@_safe("synth_variant")
def synth_variant(label: str, series_id: str, code: str, options: dict, controls: list[str],
                  ctx: ProbeContext) -> ProbeResult:
    """A reconstruction that is not in the catalog yet (phase 5d): the catalog series with another candidate (curve,
    band), computed as its first night would and compared with the series' control ETFs and with the ETFs named here
    (Yahoo tickers, total return). Nothing reaches the archive: a band is chosen before a night writes it in the log."""
    r = ProbeResult("synth_variant", label, series_id)
    specs = load_catalog()
    base = next((s for s in specs if s.id == series_id), None)
    if base is None:
        r.error = f"la serie {series_id} non è nel catalogo"
        return r
    spec = replace(base, candidates=[Candidate("synth", code, dict(options))])
    extra = [_template_etf(specs, ticker, base.id, base.currency) for ticker in controls]
    return _preview(r, spec, validation.controls_of(base, specs) + extra, ctx)


def _template_etf(specs, ticker: str, of: str | None, currency: str | None):
    """A control ETF of the catalog with another Yahoo ticker: the series the nightly would build for it."""
    template = next(s for s in specs if s.role == "controllo")
    return replace(template, id=f"ETF_{ticker}", name=ticker, of=of, currency=currency,
                   candidates=[Candidate("yahoo", ticker, {"kind": "etf"})])


def _run(ctx: ProbeContext) -> RunContext:
    return RunContext(settings=ctx.settings, today=ctx.today, fetched_at=pd.Timestamp.now(tz="UTC"),
                      full={"fred": False, "market": False}, session=ctx.session, sleep=ctx.sleep,
                      api_keys=ctx.api_keys, cache=ctx.cache)


@_safe("etf_check")
def etf_check(ticker: str, ctx: ProbeContext) -> ProbeResult:
    """An ETF as the nightly would read it (total return from Yahoo's closes and distributions): days, first and last
    day, annual return and volatility, and the daily moves beyond [probe] etf_jump_pct, which show a price in the
    wrong unit (pence for pounds) or a distribution the closes do not reflect (phase 5d: the London listings)."""
    r = ProbeResult("etf_check", ticker)
    spec = _template_etf(load_catalog(), ticker, None, None)
    res = FETCHERS["yahoo"](spec, spec.candidates[0], empty_log(), _run(ctx))
    if isinstance(res, FetchFailure):
        r.error = res.error
        return r
    levels = _levels(res.rows)
    moves = levels.pct_change().dropna()
    threshold = float(ctx.settings.probe.etf_jump_pct)
    big = moves[moves.abs() * 100 > threshold]
    years = (levels.index[-1] - levels.index[0]).days / 365.25 if len(levels) > 1 else 0.0
    r.rows, r.first, r.last = int(len(levels)), _iso(levels.index[0]), _iso(levels.index[-1])
    r.detail = {"threshold_pct": threshold, "jumps_over": int(len(big)),
                "largest": [[_iso(d), round(100 * float(v), 2)] for d, v in
                            moves.reindex(moves.abs().sort_values(ascending=False).index[:5]).items()],
                "annual_return_pct": round(100 * ((levels.iloc[-1] / levels.iloc[0]) ** (1 / years) - 1), 2)
                if years > 0 else None,
                "volatility_pct": round(100 * float(moves.std(ddof=1)) * 252 ** 0.5, 2) if len(moves) > 1 else None}
    r.ok = True
    return r


def _preview(r: ProbeResult, spec, control_specs: list, ctx: ProbeContext) -> ProbeResult:
    run = _run(ctx)
    res = synth.fetch(spec, spec.candidates[0], empty_log(), run)
    if isinstance(res, FetchFailure):
        r.error = res.error
        return r
    levels = _levels(res.rows)
    gaps = levels.index.to_series().diff().dt.days
    longest = gaps.idxmax() if len(levels) > 1 else None
    r.rows, r.first, r.last = int(len(levels)), levels.index[0].date().isoformat(), levels.index[-1].date().isoformat()
    r.detail = {"source": res.source, "warnings": list(res.warnings),
                "pit": {str(k): int(v) for k, v in res.rows["pit"].value_counts().items()},
                "longest_gap_days": int(gaps.max()) if longest is not None else None,
                "longest_gap_to": longest.date().isoformat() if longest is not None else None,
                "last_level": float(levels.iloc[-1]), "validazione": []}
    fees = getattr(ctx.settings.validation, "etf_fees", None) or {}
    for etf_spec in control_specs:
        cand = etf_spec.candidates[0]
        etf = FETCHERS[cand.source](etf_spec, cand, empty_log(), run)
        if isinstance(etf, FetchFailure):
            r.detail["validazione"].append({"etf": etf_spec.id, "ticker": cand.code, "error": etf.error})
            continue
        fee = (fees.get(cand.code) or {}).get("pct")
        r.detail["validazione"].append({"etf": etf_spec.id, "ticker": cand.code,
                                        **validation.validate(levels, _levels(etf.rows), fee, ctx.settings.validation)})
    r.ok = True
    return r


def _row_triple(row) -> list:
    return [_iso(row.period), float(row.value), _iso(row.known_from)]


@_safe("series_fetch", series_arg=0)
def series_fetch(series_id: str, ctx: ProbeContext) -> ProbeResult:
    """A catalog series through the nightly's own fetcher on an empty log, as its first night would download it,
    with nothing written to the archive (phase 5: a new series is read live before a night writes it in the log).
    Every row goes to a sample; the first and the last ones also to the report."""
    r = ProbeResult("series_fetch", series_id, series_id)
    spec = next((s for s in load_catalog() if s.id == series_id), None)
    if spec is None:
        r.error = f"la serie {series_id} non è nel catalogo"
        return r
    cand = spec.candidates[0]
    fetcher = FETCHERS.get(cand.source)
    if fetcher is None:
        r.error = f"da costruire: nessun modulo per la fonte {cand.source}"
        return r
    run = RunContext(settings=ctx.settings, today=ctx.today, fetched_at=pd.Timestamp.now(tz="UTC"),
                     full={"fred": True, "market": True}, session=ctx.session, sleep=ctx.sleep,
                     api_keys=ctx.api_keys, cache=ctx.cache)
    res = fetcher(spec, cand, empty_log(), run)
    if isinstance(res, FetchFailure):
        r.error = res.error
        return r
    rows = res.rows.sort_values(["period", "known_from"]).reset_index(drop=True)
    _span(r, rows["period"], ctx.today)
    r.detail = {"source": res.source, "periods": int(rows["period"].nunique()),
                "pit": {str(k): int(v) for k, v in rows["pit"].value_counts().items()},
                "head": [_row_triple(x) for x in rows.head(3).itertuples()],
                "tail": [_row_triple(x) for x in rows.tail(3).itertuples()],
                "warnings": list(res.warnings)}
    out = rows[["period", "value", "known_from", "pit"]].copy()
    for col in ("period", "known_from"):
        out[col] = pd.to_datetime(out[col]).dt.strftime("%Y-%m-%d")
    ctx.samples_dir.mkdir(parents=True, exist_ok=True)
    name = f"serie_{series_id}.csv"
    out.to_csv(ctx.samples_dir / name, index=False)
    r.sample = f"{ctx.samples_dir.name}/{name}"
    r.ok = True
    return r


@_safe("sdmx_series")
def sdmx_series(url: str, ctx: ProbeContext) -> ProbeResult:
    r = ProbeResult("sdmx_series", url)
    resp = _get(ctx, url, headers={**BROWSER_UA, "Accept": "application/vnd.sdmx.data+json"})
    r.status = resp.status_code
    if resp.status_code != 200:
        r.error = f"HTTP {resp.status_code}"
        return r
    payload = resp.json()
    data = payload.get("data") or payload
    structure = data.get("structure") or (data.get("structures") or [{}])[0]
    dims = (structure.get("dimensions") or {}).get("observation") or []
    time = next((d for d in dims if d.get("id") == "TIME_PERIOD"), dims[0] if dims else {})
    periods = sorted(v.get("id") for v in time.get("values", []))
    r.rows = len(periods)
    if periods:
        r.first, r.last = periods[0], periods[-1]
    r.ok = bool(periods)
    return r


def _cell_value(v):
    return v.isoformat() if hasattr(v, "isoformat") else v


def _xlsx_peek(content: bytes, rows: int = 3, cols: int = 8, ends: int = 5) -> dict:
    """Layout of a (possibly huge) workbook, streamed: sheets, header length, first and last header cells, first rows."""
    import tempfile

    import openpyxl
    with tempfile.NamedTemporaryFile(suffix=".xlsx") as tmp:
        tmp.write(content)
        tmp.flush()
        wb = openpyxl.load_workbook(tmp.name, read_only=True, data_only=True)
        ws = wb.worksheets[0]
        it = ws.iter_rows(values_only=True)
        header = [_cell_value(v) for v in next(it, ())]
        head = [[_cell_value(v) for v in row[:cols]] for _, row in zip(range(rows), it)]
        out = {"sheets": wb.sheetnames, "dimensions": ws.calculate_dimension() if hasattr(ws, "calculate_dimension") else None,
               "header_length": len(header), "header_first": header[:ends], "header_last": header[-ends:],
               "rows_head": head}
        wb.close()
    return out


@_safe("zip_listing")
def zip_listing(url: str, ctx: ProbeContext, ends: int = 1) -> ProbeResult:
    """Names and sizes of the members of a zip (however large), with the first and last `ends` members saved."""
    r = ProbeResult("zip_listing", url)
    resp = _get(ctx, url, headers=BROWSER_UA)
    r.status = resp.status_code
    if resp.status_code != 200:
        r.error = f"HTTP {resp.status_code}"
        return r
    archive = zipfile.ZipFile(io.BytesIO(resp.content))
    members = [i for i in archive.infolist() if not i.is_dir()]
    names = [m.filename for m in members]
    r.detail = {"bytes": len(resp.content), "members": [{"name": m.filename, "size": m.file_size} for m in members]}
    r.rows = len(members)
    xlsx = next((m for m in members if m.filename.lower().endswith(".xlsx")), None)
    if xlsx is not None:
        r.detail["xlsx"] = _xlsx_peek(archive.read(xlsx))
    if names:
        r.first, r.last = names[0], names[-1]
        ctx.samples_dir.mkdir(parents=True, exist_ok=True)
        for m in members[:ends] + members[-ends:]:
            target = ctx.samples_dir / f"{_slug(url)}__{Path(m.filename).name}"
            target.write_bytes(archive.read(m)[:ctx.settings.probe.sample_binary_max_bytes])
        r.sample = f"{ctx.samples_dir.name}/{_slug(url)}__{Path(names[0]).name}"
    r.ok = bool(names)
    return r


@_safe("instrument", series_arg=1)
def instrument(isin: str, series_id: str | None, yahoo_symbol: str, ctx: ProbeContext) -> ProbeResult:
    """Phase 5f: an ETF as the register will hold it. Its justETF profile (the page must be of that very ISIN), the
    Yahoo symbols that carry the ISIN, and the chosen listing's currency and depth against the series' currency."""
    r = ProbeResult("instrument", isin, series_id)
    spec = next((s for s in load_catalog() if s.id == series_id), None)
    resp = _get(ctx, justetf.profile_url(isin), headers=BROWSER_UA)
    ctx.sleep(ctx.settings.instruments.justetf_pause_seconds)
    r.status = resp.status_code
    profile = justetf.parse_profile(resp.text) if resp.status_code == 200 else {}
    search = _get(ctx, YAHOO_SEARCH, {"q": isin, "quotesCount": 10, "newsCount": 0}, BROWSER_UA)
    quotes = [{"symbol": q.get("symbol"), "name": q.get("shortname") or q.get("longname"), "type": q.get("quoteType"),
               "exchange": q.get("exchange")} for q in (search.json().get("quotes") or [])] \
        if search.status_code == 200 else []
    chart = None
    if yahoo_symbol:
        c = _get(ctx, YAHOO_CHART.format(symbol=urllib.parse.quote(yahoo_symbol, safe="")),
                 {"range": "max", "interval": "1mo", "events": "div,splits,capitalGains"}, BROWSER_UA)
        if c.status_code == 200:
            bars, meta = yahoo.parse_chart(c.json())
            chart = {"symbol": yahoo_symbol, "meta": meta}
            _span(r, bars["date"], ctx.today)
        else:
            chart = {"symbol": yahoo_symbol, "error": f"HTTP {c.status_code}"}
    currency = ((chart or {}).get("meta") or {}).get("currency")
    r.detail = {"profilo": {k: v for k, v in profile.items() if k != "quotazioni"},
                "quotazioni": profile.get("quotazioni", []),
                "serie": {"nome": spec.name, "valuta": spec.currency} if spec is not None else None,
                "yahoo": chart, "yahoo_cerca": quotes,
                "stessa_valuta": None if not (currency and spec is not None and spec.currency)
                else currency.upper() == spec.currency.upper()}
    if not profile.get("nome") or not profile.get("isin"):
        r.error = "nessun profilo ETF nella pagina di justETF"
    elif profile["isin"] != isin:
        r.error = f"la pagina di justETF è di un altro strumento: {profile['isin']}"
    else:
        r.ok = True
    return r
