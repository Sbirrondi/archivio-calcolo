"""Source synth: the reconstructed total-return indices of design §9, computed every night from the official curves.

Bands of par Treasuries on the CMT curve (FRED nodes, converted bills before 1981) or on the Fed's GSW curve, the bills
ladder, the TIPS bands (real curve, then the Treasury's reference CPI), the euro area bands on the ECB's curve
(annual coupons) and the gilt bands on the Bank of England's nominal curve (semiannual coupons), whose yields at one
maturity are series of their own (code "point": the curve's value, no reconstruction). The whole history is recomputed
from the inputs every night (seconds); only the days after the last one in the log enter it, chained to its last level
(§7.3).
On the weekly control night the recomputed history is compared with the log: differences are warnings, never rewrites.
Every input is downloaded once per run (ctx.cache), and a missing or unreadable input is a FetchFailure."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from mda import bonds, curves, tr_index
from mda.http import HttpError
from mda.model import FetchFailure, FetchResult
from mda.pit import as_of, market_candidates, observed_candidates
from mda.sources.files import download
from mda.sources.fred import FRED_BASE, FredError, fetch_observations

FRED_URL = FRED_BASE + "/series/observations?series_id={code}"
SUPPORTED = {("bills", "cmt"), ("par_ladder", "cmt"), ("par_ladder", "gsw"), ("tips_ladder", "gsw_tips"),
             ("tips_ladder", "cmt_real"), ("par_ladder", "ecb"), ("bills", "ecb"), ("par_ladder", "boe"),
             ("bills", "boe"), ("point", "boe")}
BOE_SPOT = "boe:spot"                                   # ctx.cache key of the parsed curve (or of its failure)
GSW_YIELDS = {"gsw": "SVENY", "gsw_tips": "TIPSY"}      # zero-yield columns the Fed fills only where its bonds reach


class MissingInput(Exception):
    """An input of the reconstruction is missing or unreadable (Italian message for health.json)."""


def _band(code: str, options: dict) -> tuple[float, float]:
    if code == "bills":
        return float(options["min_months"]), float(options["max_months"])
    return float(options["min_years"]), float(options["max_years"])


def _nodes_up_to(nodes: dict[str, int], b_years: float) -> list[str]:
    """The nodes a band ending at b needs: all of them up to the first one from b on. The longer ones do not change the
    band (discount factors are bootstrapped from the short end), so their absence never stops it."""
    years = {code: m / 12 for code, m in nodes.items()}
    longer = [y for y in years.values() if y >= b_years - 1e-9]
    cap = min(longer) if longer else max(years.values())
    return [code for code, y in years.items() if y <= cap + 1e-9]


def _fred_codes(code: str, curve: str, b: float, settings) -> list[str]:
    s = settings.synth
    if curve == "cmt":
        codes = _nodes_up_to(s.nominal_nodes_months, b / 12 if code == "bills" else b)
        cap = max(s.nominal_nodes_months[c] for c in codes)
        return codes + [c for c, rule in s.bills_before.items() if rule["months"] <= cap]
    if curve == "cmt_real":
        return _nodes_up_to(s.real_nodes_months, b) + [s.cpi_code]
    return [s.cpi_code] if curve == "gsw_tips" else []


def _urls(code: str, curve: str, b: float, settings) -> list[str]:
    if curve == "ecb":
        return [settings.synth.ecb_yc_url]
    if curve == "boe":
        return list(settings.synth.boe_glc_urls)
    urls = [FRED_URL.format(code=c) for c in _fred_codes(code, curve, b, settings)]
    if curve in GSW_YIELDS:
        urls.append(settings.synth.gsw_nominal_url if curve == "gsw" else settings.synth.gsw_tips_url)
    return urls


def _download_fred(code: str, ctx) -> pd.Series | MissingInput:
    api_key = ctx.api_keys.get("fred")
    if not api_key:
        return MissingInput("FRED_API_KEY mancante")
    s = ctx.settings.fred
    try:
        raw = fetch_observations(code, api_key, realtime_start=None, session=ctx.session, sleep=ctx.sleep,
                                 page_size=s.page_size, pause=s.pause_seconds, retries=ctx.settings.http.retries,
                                 timeout=ctx.settings.http.timeout_seconds)
        series = pd.Series(raw["value"].to_numpy(dtype="float64"), index=pd.DatetimeIndex(raw["period"]),
                           dtype="float64")
    except FredError as exc:
        return MissingInput(f"{code}: FRED: {exc}")
    except HttpError as exc:
        return MissingInput(f"{code}: FRED non raggiungibile: {exc}")
    except Exception as exc:  # noqa: BLE001 - an unreadable answer is a missing input, not a crash
        return MissingInput(f"{code}: risposta della FRED illeggibile: {type(exc).__name__}: {exc}")
    finally:
        ctx.sleep(s.pause_seconds)
    series = series[~series.index.duplicated(keep="last")].dropna().sort_index()
    if series.empty:
        return MissingInput(f"{code}: la FRED non ha dato nessun valore")
    return series


def _fred(code: str, ctx) -> pd.Series:
    """FRED's current version of an input, downloaded once per run; a failure is kept too, so it is not retried."""
    key = f"fred:{code}"
    if key not in ctx.cache:
        ctx.cache[key] = _download_fred(code, ctx)
    got = ctx.cache[key]
    if isinstance(got, MissingInput):
        raise MissingInput(str(got))
    return got


def _gsw(curve: str, b: float, ctx) -> pd.DataFrame:
    """The GSW parameters of the days on which the Fed reports the zero yield of the band's longest maturity
    (SVENY30 for 20–30 years, TIPSY05 for 1–5): beyond the bonds of the day the file has no yield, and the parameters
    alone would only extrapolate (in 1961 the nominal file stops at 7 years)."""
    s = ctx.settings.synth
    url = s.gsw_nominal_url if curve == "gsw" else s.gsw_tips_url
    try:
        params = curves.read_gsw(download(url, ctx))
    except HttpError as exc:
        raise MissingInput(f"file GSW della Fed non scaricabile: {exc}") from None
    except (ValueError, UnicodeError) as exc:
        raise MissingInput(f"file GSW della Fed illeggibile: {exc}") from None
    column = f"{GSW_YIELDS[curve]}{math.ceil(b - 1e-9):02d}"
    if column not in params.columns:
        raise MissingInput(f"file GSW della Fed senza la colonna {column}")
    return params[params[column].notna()]


def _ecb(ctx) -> pd.DataFrame:
    """The ECB's daily Svensson parameters of all euro area government bonds, downloaded once per run."""
    try:
        return curves.read_ecb_yc(download(ctx.settings.synth.ecb_yc_url, ctx))
    except HttpError as exc:
        raise MissingInput(f"curva BCE non scaricabile: {exc}") from None
    except (ValueError, UnicodeError) as exc:
        raise MissingInput(f"curva BCE illeggibile: {exc}") from None


def _read_boe(ctx) -> pd.DataFrame | MissingInput:
    try:
        contents = [download(url, ctx) for url in ctx.settings.synth.boe_glc_urls]
    except HttpError as exc:
        return MissingInput(f"curva della Bank of England non scaricabile: {exc}")
    try:
        return curves.read_boe_glc(contents)
    except Exception as exc:  # noqa: BLE001 - an unreadable workbook is a missing input, not a crash
        return MissingInput(f"curva della Bank of England illeggibile: {type(exc).__name__}: {exc}")


def _boe(ctx) -> pd.DataFrame:
    """The Bank of England's nominal spot curve (history and current month), read once per run; a failure is kept
    too, so the other series of the night do not download it again."""
    if BOE_SPOT not in ctx.cache:
        ctx.cache[BOE_SPOT] = _read_boe(ctx)
    got = ctx.cache[BOE_SPOT]
    if isinstance(got, MissingInput):
        raise MissingInput(str(got))
    return got


def _reaching(spots: pd.DataFrame, years: float, max_gap_days: int) -> pd.DataFrame:
    """The days whose curve reaches the given maturity (beyond its last value the curve would only be extended flat:
    in 1979 the Bank of England's curve stops between 16 and 20 years), from the first day after the last gap longer
    than max_gap_days: across such a gap a ladder would be held for months without its bonds maturing."""
    far = spots.columns.to_numpy(dtype="float64") >= years - 1e-9
    days = spots[spots.notna().to_numpy()[:, far].any(axis=1)]
    gaps = np.flatnonzero(np.diff(days.index.to_numpy()) > np.timedelta64(int(max_gap_days), "D"))
    return days.iloc[gaps[-1] + 1:] if len(gaps) else days


def _gsw_lag(params: pd.DataFrame, ctx) -> list[str]:
    """A warning when the last GSW day is more than synth.gsw_warn_lag_days working days behind the CMT."""
    s = ctx.settings.synth
    if params.empty:
        return []
    last = params.index.max()
    try:
        reference = _fred(s.gsw_lag_reference, ctx)
    except MissingInput as exc:
        return [f"ritardo della curva GSW non controllato: {exc}"]
    ref_last = reference.index.max()
    lag = int(np.busday_count(last.date(), ref_last.date()))
    if lag <= s.gsw_warn_lag_days:
        return []
    return [f"curva GSW della Fed ferma: ultimo giorno {last.date().isoformat()}, {lag} giorni lavorativi prima "
            f"dell'ultimo giorno di {s.gsw_lag_reference} ({ref_last.date().isoformat()}); la serie riprende quando la "
            f"Fed aggiorna il file"]


def _returns(code: str, curve: str, a: float, b: float, ctx) -> tuple[pd.Series, list[str]]:
    """Daily returns of the reconstruction (attrs["first_day"]: the base day) and the warnings about its inputs."""
    s = ctx.settings.synth
    step = int(s.step_months)
    if curve == "cmt":
        nodes = {c: _fred(c, ctx) for c in _fred_codes(code, curve, b, ctx.settings)}
        cmt = curves.cmt_curve(nodes, ctx.settings)
        if code == "bills":
            return bonds.bill_ladder_returns(cmt, list(range(int(a), int(b) + 1, step))), []
        return bonds.par_ladder_returns(cmt, a, b, step), []
    if curve == "cmt_real":
        nodes = {c: _fred(c, ctx) for c in _fred_codes(code, curve, b, ctx.settings) if c != s.cpi_code}
        real = curves.real_curve(nodes, ctx.settings)
        refcpi = bonds.ref_cpi(_fred(s.cpi_code, ctx), real.index)
        return bonds.tips_ladder_returns(real, refcpi, a, b, step, zero=False), []
    if curve in ("ecb", "boe"):
        day_curves = bonds.svensson_curves(_ecb(ctx)) if curve == "ecb" else \
            bonds.grid_curves(_reaching(_boe(ctx), b / 12 if code == "bills" else b, int(s.max_gap_days)))
        if code == "bills":
            return bonds.zero_bill_returns(day_curves, list(range(int(a), int(b) + 1, step))), []
        return bonds.curve_ladder_returns(day_curves, a, b, step, int(s.coupons_per_year[curve])), []
    params = _gsw(curve, b, ctx)
    warnings = _gsw_lag(params, ctx)
    if curve == "gsw":
        return bonds.zero_ladder_returns(params, a, b, step), warnings
    refcpi = bonds.ref_cpi(_fred(s.cpi_code, ctx), params.index)
    return bonds.tips_ladder_returns(params, refcpi, a, b, step, zero=True), warnings


def fetch(spec, cand, log: pd.DataFrame, ctx) -> FetchResult | FetchFailure:
    """Candidate rows of a reconstruction: the whole history from 100 on the first night, then only the new days,
    chained to the last level of the log. Days from the run's day on are left out."""
    o = cand.options
    code, curve = cand.code, o.get("curve", "cmt")
    if code == "point":
        return _point(spec, o, curve, log, ctx)
    try:
        a, b = _band(code, o)
    except (KeyError, TypeError, ValueError) as exc:
        return FetchFailure(spec.id, f"synth:{code}:{curve}", f"fascia della ricostruzione non leggibile nel catalogo: "
                            f"{exc}", [])
    source = f"synth:{code}:{curve}:{a:g}-{b:g}"
    if (code, curve) not in SUPPORTED:
        return FetchFailure(spec.id, source, f"ricostruzione non gestita: {code} sulla curva {curve}", [])
    urls = _urls(code, curve, b, ctx.settings)
    try:
        returns, warnings = _returns(code, curve, a, b, ctx)
    except MissingInput as exc:
        return FetchFailure(spec.id, source, str(exc), urls)
    first = returns.attrs.get("first_day")
    if first is None:
        return FetchFailure(spec.id, source, "nessun giorno con tutti gli input della fascia", urls)
    today = pd.Timestamp(ctx.today)
    levels = bonds.index_levels(returns, first)
    levels = levels[levels.index < today]
    if levels.empty:
        return FetchFailure(spec.id, source, "nessun giorno prima di oggi con tutti gli input della fascia", urls)
    if log is None or log.empty:
        new = levels
    else:
        stored = as_of(log, None)
        last_day, last_level = stored.index.max(), float(stored.iloc[-1])
        if last_day not in levels.index:
            return FetchFailure(spec.id, source, f"nessuna sovrapposizione con l'ultimo giorno del registro "
                                f"({last_day.date().isoformat()}): gli input non hanno più quel giorno", urls)
        new = last_level * levels[levels.index > last_day] / float(levels.loc[last_day])
        if ctx.full.get("market", False):
            warnings = warnings + tr_index.compare(stored, levels, ctx.settings.archive.value_rtol)
    rows = pd.DataFrame({"period": pd.DatetimeIndex(new.index).astype("datetime64[ns]"),
                         "value": new.to_numpy(dtype="float64")})
    rows = market_candidates(rows, log, today) if spec.pit_mode == "mercato" else \
        observed_candidates(rows, log, spec, today)
    return FetchResult(spec.id, rows.reset_index(drop=True), source, urls, exact=False, warnings=warnings)


def _point(spec, options: dict, curve: str, log: pd.DataFrame, ctx) -> FetchResult | FetchFailure:
    """The curve's own yield at one maturity (the 2- and 10-year gilts on the Bank of England's curve): the value of
    the curve's column, never interpolated. Days from the run's day on are left out."""
    try:
        years = float(options["years"])
    except (KeyError, TypeError, ValueError) as exc:
        return FetchFailure(spec.id, f"synth:point:{curve}", f"scadenza del rendimento non leggibile nel catalogo: "
                            f"{exc}", [])
    source = f"synth:point:{curve}:{years:g}"
    if ("point", curve) not in SUPPORTED:
        return FetchFailure(spec.id, source, f"rendimento non gestito sulla curva {curve}", [])
    urls = _urls("point", curve, years, ctx.settings)
    try:
        spots = _boe(ctx)
    except MissingInput as exc:
        return FetchFailure(spec.id, source, str(exc), urls)
    column = next((c for c in spots.columns if abs(float(c) - years) < 1e-9), None)
    if column is None:
        return FetchFailure(spec.id, source, f"la curva della Bank of England non ha la scadenza di {years:g} anni",
                            urls)
    today = pd.Timestamp(ctx.today)
    values = spots[column].dropna()
    values = values[values.index < today]
    if values.empty:
        return FetchFailure(spec.id, source, f"nessun giorno prima di oggi con il rendimento a {years:g} anni", urls)
    rows = pd.DataFrame({"period": pd.DatetimeIndex(values.index).astype("datetime64[ns]"),
                         "value": values.to_numpy(dtype="float64")})
    rows = market_candidates(rows, log, today) if spec.pit_mode == "mercato" else \
        observed_candidates(rows, log, spec, today)
    return FetchResult(spec.id, rows.reset_index(drop=True), source, urls, exact=False)
