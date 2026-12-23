"""The nightly update of the operational instruments (phase 5f), under strumenti/ in the archive:

- anagrafica.parquet: the profile log (isin, field, value, known_from, source, fetched_at). The justETF page is read
  every [instruments] profile_every_days; a row is appended only when a field's value changes, never removed. The
  Yahoo listing's currency, exchange, type and first day come with the prices, from Yahoo.
- prezzi/<ISIN>.parquet and distribuzioni/<ISIN>.parquet: observation logs (design §7.1) of the listing's closes and
  of the distributions per share on their ex-day, with the market point-in-time of §7.3. The last [market] recent_days
  are read every night, the whole history every full_every_days, as for the series: what the source filled or corrected
  in the meantime, and a split, come in as new versions.

One instrument that fails is an error of that instrument (an «avviso» in health.json), never of the night; the logs
only grow, and an integrity problem leaves last night's files as they were."""
from __future__ import annotations

import json
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Callable

import pandas as pd

from mda.archive import store
from mda.archive.log import check_superset, merge
from mda.instruments import justetf
from mda.instruments.registry import Instrument
from mda.pit import market_candidates
from mda.quality import Issue
from mda.sources import yahoo

PROFILE_COLUMNS = ["isin", "field", "value", "known_from", "source", "fetched_at"]
PROFILE_FILE, PRICES_DIR, DIST_DIR = "anagrafica.parquet", "prezzi", "distribuzioni"
JUSTETF_FIELDS = ("nome", "emittente", "indice", "ter_pct", "replica", "metodo_replica", "struttura", "ucits",
                  "valuta_fondo", "copertura_valutaria", "data_lancio", "distribuzione", "frequenza_distribuzione",
                  "domicilio", "quotazioni")


class Refused(Exception):
    """A page or a listing refused for a reason said as it is, without the exception's name."""


# --------------------------------------------------------------------------- the profile log

def _empty_profile() -> pd.DataFrame:
    return pd.DataFrame({"isin": pd.Series(dtype="object"), "field": pd.Series(dtype="object"),
                         "value": pd.Series(dtype="object"), "known_from": pd.Series(dtype="datetime64[ns]"),
                         "source": pd.Series(dtype="object"), "fetched_at": pd.Series(dtype="datetime64[ns, UTC]")})


def normalize_profile(log: pd.DataFrame | None) -> pd.DataFrame:
    if log is None or log.empty:
        return _empty_profile()
    out = pd.DataFrame({"isin": log["isin"].astype("object"), "field": log["field"].astype("object"),
                        "value": log["value"].astype("object"),
                        "known_from": pd.to_datetime(log["known_from"]).astype("datetime64[ns]"),
                        "source": log["source"].astype("object"),
                        "fetched_at": pd.to_datetime(log["fetched_at"], utc=True).astype("datetime64[ns, UTC]")})
    return out.sort_values(["isin", "field", "known_from", "fetched_at"], kind="mergesort").reset_index(drop=True)


def _text(value) -> str | None:
    """The stored text of a field: numbers without trailing zeros, lists as JSON; None for nothing."""
    if value is None:
        return None
    if isinstance(value, float):
        return f"{value:.6f}".rstrip("0").rstrip(".")
    if isinstance(value, (list, tuple)):
        return json.dumps([list(x) if isinstance(x, tuple) else x for x in value], ensure_ascii=False)
    return str(value)


def current_profile(log: pd.DataFrame) -> dict[str, dict[str, str]]:
    """The value in force of every field of every instrument."""
    log = normalize_profile(log)
    out: dict[str, dict[str, str]] = {}
    for row in log.groupby(["isin", "field"], sort=True).tail(1).itertuples(index=False):
        out.setdefault(row.isin, {})[row.field] = row.value
    return out


def merge_profile(old: pd.DataFrame, isin: str, fields: dict, *, day: date, source: str,
                  fetched_at: pd.Timestamp) -> tuple[pd.DataFrame, int]:
    """Append a row for every field whose value differs from the one in force; empty fields are skipped."""
    old = normalize_profile(old)
    last = current_profile(old).get(isin, {})
    rows = []
    for field, value in fields.items():
        text = _text(value)
        if text is None or last.get(field) == text:
            continue
        rows.append({"isin": isin, "field": field, "value": text, "known_from": pd.Timestamp(day), "source": source,
                     "fetched_at": pd.Timestamp(fetched_at)})
    if not rows:
        return old, 0
    return normalize_profile(pd.concat([old, pd.DataFrame(rows)], ignore_index=True)), len(rows)


def profile_superset(old: pd.DataFrame, new: pd.DataFrame) -> list[str]:
    """Problems if `new` is not `old` plus rows."""
    o, n = normalize_profile(old), normalize_profile(new)
    errors = []
    if len(n) < len(o):
        errors.append(f"l'anagrafica si è accorciata: {len(o)} righe prima, {len(n)} dopo")
    if len(o):
        joined = o.merge(n.drop_duplicates(), on=PROFILE_COLUMNS, how="left", indicator=True)
        lost = int((joined["_merge"] == "left_only").sum())
        if lost:
            errors.append(f"{lost} righe dell'anagrafica precedente mancano o sono cambiate")
    return errors


def read_state(root: Path, isins: list[str]) -> tuple[pd.DataFrame, dict, dict]:
    """The profile log and, for each ISIN, its price and distribution logs (empty where there is no file)."""
    root = Path(root)
    path = root / PROFILE_FILE
    profile = normalize_profile(pd.read_parquet(path)) if path.exists() else _empty_profile()
    prices = {i: store.read_log(root / PRICES_DIR / f"{i}.parquet") for i in isins}
    dist = {i: store.read_log(root / DIST_DIR / f"{i}.parquet") for i in isins}
    return profile, prices, dist


# --------------------------------------------------------------------------- the night

def _due(last_read: str | None, today: date, every_days: int) -> bool:
    try:
        return last_read is None or (today - date.fromisoformat(last_read)).days >= every_days
    except ValueError:
        return True


def update(instruments: list[Instrument], specs, root: Path, *, today: date, fetched_at: pd.Timestamp, settings,
           prev_state: dict | None, get_page: Callable[[str], str], get_chart: Callable[[str, date], dict | None],
           sleep: Callable[[float], None], clock: Callable[[], float] = time.monotonic,
           budget_minutes: float | None = None) -> dict:
    """One night of the instruments. Returns {"state": the strumenti entry of health.json, "issues": [...],
    "written": [paths]}; writes the logs that grew, unless an integrity check fails. Once budget_minutes have gone
    the other instruments wait for the next night, where they go first."""
    root = Path(root)
    listing: dict[str, str] = {}
    for inst in instruments:
        listing.setdefault(inst.isin, inst.yahoo)
    prev = (prev_state or {}).get("per_isin", {})
    isins = sorted(listing, key=lambda i: not (prev.get(i) or {}).get("rinviato", False))   # stable: register order
    profile, prices, dist = read_state(root, isins)
    before_profile, before_prices, before_dist = profile, dict(prices), dict(dist)
    per, issues = {}, []
    started, postponed, priced = clock(), 0, 0
    for isin in isins:
        errors: list[str] = []
        read_on = (prev.get(isin) or {}).get("profilo_letto_il")
        whole_on = (prev.get(isin) or {}).get("storia_letta_il")
        if budget_minutes is not None and clock() - started >= budget_minutes * 60:
            postponed += 1
            last = prices[isin]["period"].max() if not prices[isin].empty else None
            per[isin] = {"ok": False, "rinviato": True, "errore": None, "profilo_letto_il": read_on,
                         "storia_letta_il": whole_on, "quotazione": listing[isin], "prezzi_aggiunti": 0,
                         "distribuzioni_aggiunte": 0,
                         "ultimo_prezzo": None if last is None else pd.Timestamp(last).date().isoformat()}
            continue
        if _due(read_on, today, int(settings.instruments.profile_every_days)):
            url = justetf.profile_url(isin)
            try:
                p = justetf.parse_profile(get_page(url))
                if not p.get("nome") or not p.get("isin"):
                    raise Refused("nessun profilo ETF nella pagina di justETF")
                if p["isin"] != isin:
                    raise Refused(f"la pagina di justETF è di un altro strumento: {p['isin']}")
                profile, _ = merge_profile(profile, isin, {k: p.get(k) for k in JUSTETF_FIELDS}, day=today,
                                           source=url, fetched_at=fetched_at)
                read_on = today.isoformat()
            except Refused as e:
                errors.append(f"anagrafica: {e}")
            except Exception as e:          # noqa: BLE001 - one page never stops the others
                errors.append(f"anagrafica: {type(e).__name__}: {e}")
            finally:
                sleep(settings.instruments.justetf_pause_seconds)

        symbol = listing[isin]
        source = f"yahoo:{symbol}"
        added_prices = added_dist = 0
        other = sorted({s for s in pd.concat([prices[isin]["source"], dist[isin]["source"]]).dropna()} - {source})
        if other:
            errors.append(f"prezzi: i prezzi dell'archivio sono di {other[0]}: un'altra quotazione vuole un registro "
                          f"nuovo")
        else:
            whole = prices[isin].empty or _due(whole_on, today, int(settings.market.full_every_days))
            start = date(1900, 1, 1) if whole else today - timedelta(days=settings.market.recent_days)
            try:
                payload = get_chart(symbol, start)
                if payload is None:
                    raise Refused(f"simbolo {symbol} inesistente su Yahoo")
                bars, meta = yahoo.parse_chart(payload)
                bars = bars[bars["date"] < pd.Timestamp(today)].reset_index(drop=True)   # the day's bar may be forming
                if bars.empty:
                    raise Refused("Yahoo non ha dato nessuna barra utilizzabile")
                fetch_day = pd.Timestamp(today)
                rows = market_candidates(bars.rename(columns={"date": "period", "close": "value"})[["period", "value"]],
                                         prices[isin], fetch_day)
                m = merge(prices[isin], rows, source=source, fetched_at=fetched_at, exact=False,
                          rtol=settings.archive.value_rtol)
                paid = bars[bars["dividend"] > 0].rename(columns={"date": "period", "dividend": "value"})
                drows = market_candidates(paid[["period", "value"]], dist[isin], fetch_day)
                md = merge(dist[isin], drows, source=source, fetched_at=fetched_at, exact=False,
                           rtol=settings.archive.value_rtol)
                prices[isin], added_prices = m.log, m.appended
                dist[isin], added_dist = md.log, md.appended
                priced += 1
                whole_on = today.isoformat() if whole else whole_on
                profile, _ = merge_profile(profile, isin, {"yahoo_valuta": meta.get("currency"),
                                                           "yahoo_borsa": meta.get("exchange"),
                                                           "yahoo_tipo": meta.get("instrument_type"),
                                                           "yahoo_primo_giorno": meta.get("first_trade_date")},
                                           day=today, source=source, fetched_at=fetched_at)
            except Refused as e:
                errors.append(f"prezzi: {e}")
            except Exception as e:          # noqa: BLE001
                errors.append(f"prezzi: {type(e).__name__}: {e}")
            finally:
                sleep(settings.market.yahoo_pause_seconds)

        last = prices[isin]["period"].max() if not prices[isin].empty else None
        per[isin] = {"ok": not errors, "rinviato": False, "errore": "; ".join(errors) or None,
                     "profilo_letto_il": read_on, "storia_letta_il": whole_on,
                     "quotazione": symbol, "prezzi_aggiunti": int(added_prices),
                     "distribuzioni_aggiunte": int(added_dist),
                     "ultimo_prezzo": None if last is None else pd.Timestamp(last).date().isoformat()}
        if errors:
            issues.append(Issue(isin, "strumento", "avviso", "; ".join(errors)))
    if postponed:
        issues.append(Issue("strumenti", "strumento", "avviso", f"tempo per gli strumenti esaurito dopo "
                                                                f"{budget_minutes:g} minuti: {postponed} rinviati alla "
                                                                f"notte dopo"))

    # Integrity (§11 step 4): every old row is still there, identical; nothing new is known after the run's day.
    problems = profile_superset(before_profile, profile)
    for isin in isins:
        for what, old, new in (("prezzi", before_prices[isin], prices[isin]),
                               ("distribuzioni", before_dist[isin], dist[isin])):
            problems += [f"{what} {isin}: {e}" for e in check_superset(old, new)]
            if len(new) and (pd.to_datetime(new["known_from"]) > pd.Timestamp(today)).any():
                problems.append(f"{what} {isin}: date di conoscenza dopo il giorno della run")
    written: list[str] = []
    if not problems:
        if len(profile) != len(before_profile) or (len(profile) and not (root / PROFILE_FILE).exists()):
            root.mkdir(parents=True, exist_ok=True)
            profile.to_parquet(root / PROFILE_FILE, compression="zstd", index=False)
            written.append(PROFILE_FILE)
        for isin in isins:
            for folder, old, new in ((PRICES_DIR, before_prices[isin], prices[isin]),
                                     (DIST_DIR, before_dist[isin], dist[isin])):
                if len(new) != len(old):
                    store.write_log(new, root / folder / f"{isin}.parquet")
                    written.append(f"{folder}/{isin}.parquet")
    state = {"strumenti": len(isins), "aggiornati": priced, "rinviati": postponed, "per_isin": per,
             "problemi": problems}
    return {"state": state, "issues": issues, "written": written}
