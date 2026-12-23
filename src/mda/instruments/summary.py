"""The summary of the operational instruments (phase 5f), from the files of strumenti/: one row per row of the
register with the justETF profile in Italian, the listing whose prices the archive keeps, and how closely the
instrument follows its series (mda.instruments.tracking). The app, strumenti.xlsx and the CSV show it; its words come
from config/testi_strumenti.toml [strumenti]."""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from mda.instruments import tracking
from mda.instruments.history import shown
from mda.instruments.registry import Instrument
from mda.instruments.update import PROFILE_FILE, current_profile, normalize_profile

COLUMNS = ["voce", "serie", "nome_serie", "valuta_serie",
           "isin", "nome", "emittente", "indice", "stesso_indice", "ter_pct", "replica", "metodo_replica", "struttura",
           "ucits", "valuta_fondo", "copertura_valutaria", "distribuzione", "frequenza_distribuzione", "domicilio",
           "data_lancio",
           "quotazione", "ticker", "borsa", "valuta_quotazione", "prezzi_dal", "prezzi_al", "prezzi", "distribuzioni",
           "confronto", "confronto_dal", "confronto_al", "mesi", "rendimento_annuo_strumento_pct",
           "rendimento_annuo_indice_pct", "differenza_annua_pct", "tracking_error_pct", "correlazione"]
TRANSLATED = ("replica", "metodo_replica", "struttura", "ucits", "copertura_valutaria", "distribuzione",
              "frequenza_distribuzione", "domicilio")
JUSTETF_CURRENCY = {"GBp": "GBX"}      # Yahoo writes pence GBp, justETF GBX
NUMBERS = ("rendimento_annuo_strumento_pct", "rendimento_annuo_indice_pct", "differenza_annua_pct",
           "tracking_error_pct", "correlazione")


def read_profile(root: Path) -> dict[str, dict[str, str]]:
    """The profile in force of every instrument (empty without strumenti/anagrafica.parquet)."""
    path = Path(root) / PROFILE_FILE
    return current_profile(normalize_profile(pd.read_parquet(path))) if path.exists() else {}


@dataclass(frozen=True)
class Listing:
    """The listing whose prices the archive keeps: its closes, the distributions per share on their ex-day and its
    total return (the distributions reinvested)."""
    closes: pd.Series
    paid: pd.Series
    total: pd.Series


def _reinvested(closes: pd.Series, paid: pd.Series) -> pd.Series:
    """The total return, for a fund that distributes from the first distribution known: before it the source has the
    closes and not what the fund paid (no European listing has any before 2013), and the return would be too low."""
    return tracking.total_return(closes[closes.index >= paid.index.min()] if len(paid) else closes, paid)


def _unique(isins) -> list[str]:
    return list(dict.fromkeys(isins))


def _between(s: pd.Series, start: date | None, end: date | None) -> pd.Series:
    if s.empty:                          # a fund that pays nothing: no days to compare
        return s
    if start is not None:
        s = s[s.index >= pd.Timestamp(start)]
    return s if end is None else s[s.index <= pd.Timestamp(end)]


def read(root: Path, isins, *, start: date | None = None, end: date | None = None,
         known_on: date | None = None) -> dict[str, Listing]:
    """Each listing once: the values of today, or as known on a day, in the days from start to end. The total return
    is the one of the whole history: a shorter period cuts it, it does not begin again."""
    out = {}
    for isin in _unique(isins):
        closes, paid = shown(root, isin, known_on)
        out[isin] = Listing(*(_between(s, start, end) for s in (closes, paid, _reinvested(closes, paid))))
    return out


def _float(text) -> float | None:
    try:
        return None if text is None else float(text)
    except ValueError:
        return None


def _day(ts) -> str | None:
    return None if ts is None or pd.isna(ts) else pd.Timestamp(ts).date().isoformat()


def _months(n: int) -> str:
    return "meno di un mese" if n == 0 else "1 mese" if n == 1 else f"{n} mesi"


def _ticker(symbol: str, venue: str | None, currency: str | None, quotes: str | None) -> str:
    """The ticker justETF gives for the listing (same market, same currency), else the symbol without its market."""
    try:
        entries = json.loads(quotes or "[]")
    except ValueError:
        entries = []
    wanted = JUSTETF_CURRENCY.get(currency, currency)
    found = [e[2] for e in entries if len(e) == 3 and e[0] == venue and e[1] == wanted and e[2]]
    return found[0] if found else symbol.split(".")[0]


def _is_source(inst: Instrument, spec) -> bool:
    return any(c.source == "yahoo" and c.code == inst.yahoo for c in spec.candidates)


def build(instruments: list[Instrument], specs, root: Path, currents: dict[str, pd.Series], *, texts: dict,
          min_months: int, quotes: dict[str, Listing] | None = None) -> pd.DataFrame:
    """One row per row of the register (COLUMNS). confronto says whether the comparison with the series was made
    («fatto») or why not; its numbers are there only when it was made. `quotes`: the listings already read."""
    by_id = {s.id: s for s in specs}
    words = texts.get("strumenti", {})
    values, exchanges = words.get("valori", {}), words.get("borse", {})
    profile = read_profile(root)
    quotes = read(root, [i.isin for i in instruments]) if quotes is None else quotes
    rows = []
    for inst in instruments:
        spec = by_id.get(inst.series)
        p = profile.get(inst.isin, {})
        closes, paid = quotes[inst.isin].closes, quotes[inst.isin].paid
        currency = p.get("yahoo_valuta")
        venue = exchanges.get(p.get("yahoo_borsa"), p.get("yahoo_borsa"))
        row = {"voce": ", ".join(spec.items) if spec else "", "serie": inst.series,
               "nome_serie": spec.name if spec else None, "valuta_serie": spec.currency if spec else None,
               "isin": inst.isin, "nome": p.get("nome"), "emittente": p.get("emittente"), "indice": p.get("indice"),
               "stesso_indice": bool(inst.same_index), "ter_pct": _float(p.get("ter_pct")),
               "valuta_fondo": p.get("valuta_fondo"), "data_lancio": p.get("data_lancio"),
               "quotazione": inst.yahoo, "borsa": venue,
               "ticker": _ticker(inst.yahoo, venue, currency, p.get("quotazioni")),
               "valuta_quotazione": values.get(currency, currency),
               "prezzi_dal": _day(closes.index.min()) if len(closes) else None,
               "prezzi_al": _day(closes.index.max()) if len(closes) else None,
               "prezzi": int(len(closes)), "distribuzioni": int(len(paid)),
               "confronto_dal": None, "confronto_al": None, "mesi": None, **{k: None for k in NUMBERS}}
        for field in TRANSLATED:
            row[field] = values.get(p.get(field), p.get(field))
        series = currents.get(inst.series)
        if spec is not None and _is_source(inst, spec):
            row["confronto"] = "fonte della serie"
        elif closes.empty:
            row["confronto"] = "senza prezzi"
        elif spec is None or series is None or series.dropna().empty:
            row["confronto"] = "serie senza dati"
        elif (currency or "").upper() != spec.currency.upper():
            row["confronto"] = f"valuta diversa ({currency or 'non nota'})"
        else:
            result = tracking.compare(quotes[inst.isin].total, series)
            row.update({"confronto_dal": result["dal"], "confronto_al": result["al"], "mesi": result["mesi"]})
            if result["mesi"] < min_months:
                row["confronto"] = f"storia breve ({_months(result['mesi'])})"
            else:
                row["confronto"] = "fatto"
                row.update({k: result[k] for k in NUMBERS})
        rows.append(row)
    out = pd.DataFrame(rows, columns=COLUMNS)
    out["mesi"] = out["mesi"].astype("Int64")
    for k in ("ter_pct", *NUMBERS):
        out[k] = out[k].astype("float64")
    return out


def listings(root: Path, isins) -> pd.DataFrame:
    """Every listing justETF gives for each instrument: isin, borsa, valuta, ticker."""
    profile = read_profile(root)
    rows = []
    for isin in _unique(isins):
        try:
            entries = json.loads(profile.get(isin, {}).get("quotazioni") or "[]")
        except ValueError:
            entries = []
        rows += [{"isin": isin, "borsa": e[0], "valuta": e[1], "ticker": e[2]} for e in entries if len(e) == 3]
    return pd.DataFrame(rows, columns=["isin", "borsa", "valuta", "ticker"])


def _wide(cols: dict[str, pd.Series]) -> pd.DataFrame:
    """One column per ISIN, one row per day of any of them."""
    wide = pd.concat(cols, axis=1, sort=True) if cols else pd.DataFrame()
    wide = wide.reindex(columns=list(cols))
    wide.index = pd.DatetimeIndex(wide.index, name="data")
    return wide.reset_index()[["data", *cols]]


def prices(quotes: dict[str, Listing]) -> pd.DataFrame:
    """The closes of the listings, one column per ISIN."""
    return _wide({isin: q.closes for isin, q in quotes.items()})


def total_returns(quotes: dict[str, Listing]) -> pd.DataFrame:
    """The closes with the distributions reinvested, one column per ISIN: what a series of total return is compared
    with."""
    return _wide({isin: q.total for isin, q in quotes.items()})


def distributions(quotes: dict[str, Listing]) -> pd.DataFrame:
    """The distributions per share on their ex-day: isin, data, importo."""
    frames = [pd.DataFrame({"isin": isin, "data": pd.DatetimeIndex(q.paid.index), "importo": q.paid.to_numpy()})
              for isin, q in quotes.items() if len(q.paid)]
    if not frames:
        return pd.DataFrame({"isin": pd.Series(dtype="object"), "data": pd.Series(dtype="datetime64[ns]"),
                             "importo": pd.Series(dtype="float64")})
    return pd.concat(frames, ignore_index=True)


@dataclass(frozen=True)
class Tables:
    """What the exports show of the instruments."""
    summary: pd.DataFrame          # build()
    listings: pd.DataFrame         # listings()
    prices: pd.DataFrame           # prices()
    total_returns: pd.DataFrame    # total_returns()
    distributions: pd.DataFrame    # distributions()


def tables(instruments: list[Instrument], specs, root: Path, currents: dict[str, pd.Series], *, texts: dict,
           min_months: int, start: date | None = None, end: date | None = None,
           known_on: date | None = None) -> Tables:
    """The tables of these rows of the register, in a period and with the values of today or as known on a day
    (`currents` must be known on the same day); the profile is always today's."""
    quotes = read(root, [i.isin for i in instruments], start=start, end=end, known_on=known_on)
    s = build(instruments, specs, root, currents, texts=texts, min_months=min_months, quotes=quotes)
    return Tables(s, listings(root, quotes), prices(quotes), total_returns(quotes), distributions(quotes))
