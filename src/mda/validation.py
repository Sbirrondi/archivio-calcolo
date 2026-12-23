"""Validation of the reconstructions against their control ETFs (design §9.4).

Over the days both series have, the last common day of each month gives the month-end levels; from their monthly
returns: the annual return difference net of the ETF's declared fee, the annualized tracking error and the correlation.
The European and British reconstructions have no control ETF in the catalog: the instruments of the register judge
them, with the comparison the night makes for the instruments' summary and the TER it reads from justETF (D62).
A reconstruction below the thresholds stays published and is marked «da rivedere» (coverage.json, health.json, the
Excel catalog). Every number comes from the logs."""
from __future__ import annotations

import math

import pandas as pd

from mda.pit import as_of
from mda.quality import Issue


def _number(x) -> float | None:
    return None if x is None or not math.isfinite(float(x)) else float(x)


def _month_end_levels(recon: pd.Series, etf: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The days both series have, and the last of them in each month."""
    both = pd.concat({"recon": recon.astype("float64"), "etf": etf.astype("float64")}, axis=1, join="inner")
    both = both.dropna().sort_index()
    both.index = pd.DatetimeIndex(both.index)
    return both, both.groupby(both.index.to_period("M")).tail(1)


def _judge(out: dict, thresholds) -> dict:
    """ok (None when not judged) and the note of a comparison, from its months, numbers and fee."""
    notes = [] if out["fee_pct"] is not None else ["commissione non inserita"]
    if out["months"] < thresholds.min_months:
        notes.append(f"periodo comune troppo breve per un giudizio ({out['months']} mesi)")
    else:
        diff, te, corr = out["annual_diff_pct"], out["tracking_error_pct"], out["correlation"]
        out["ok"] = bool(diff is not None and abs(diff) <= thresholds.max_annual_diff_pct
                         and te is not None and te <= thresholds.max_tracking_error_pct
                         and corr is not None and corr >= thresholds.min_correlation)
    out["note"] = "; ".join(notes) or None
    return out


def validate(recon: pd.Series, etf: pd.Series, fee_pct: float | None, thresholds) -> dict:
    """months, from, to, annual_diff_pct, tracking_error_pct, correlation, fee_pct, ok (None when not judged) and a
    note. annual_diff_pct = annualized return of the reconstruction − (the ETF's + its fee); tracking error = standard
    deviation of the monthly differences · √12."""
    both, ends = _month_end_levels(recon, etf)
    r = ends.pct_change().dropna()
    n = int(len(r))
    out = {"months": n, "from": None, "to": None, "annual_diff_pct": None, "tracking_error_pct": None,
           "correlation": None, "fee_pct": fee_pct, "ok": None, "note": None}
    if not both.empty:
        out["from"], out["to"] = both.index[0].date().isoformat(), both.index[-1].date().isoformat()
    if n >= 2:
        def annual(x: pd.Series) -> float:
            return 100.0 * (float((1.0 + x).prod()) ** (12.0 / n) - 1.0)
        out["annual_diff_pct"] = _number(annual(r["recon"]) - (annual(r["etf"]) + (fee_pct or 0.0)))
        out["tracking_error_pct"] = _number((r["recon"] - r["etf"]).std(ddof=1) * math.sqrt(12.0) * 100.0)
        out["correlation"] = _number(r["recon"].corr(r["etf"]))
    return _judge(out, thresholds)


def _note_the_passed(results: list[dict]) -> list[dict]:
    """A comparison below the thresholds says which ones the reconstruction passes."""
    passed = [r["ticker"] for r in results if r["ok"] is True]
    for r in results:
        if r["ok"] is False and passed:
            r["note"] = "; ".join(x for x in (r["note"], f"sotto soglia, ma la ricostruzione supera il confronto con "
                                                         f"{', '.join(passed)}") if x)
    return results


def controls_of(spec, specs) -> list:
    """The control ETFs of a reconstruction: the series with role controllo and of = its id; for an extension, the
    item it extends (UST_20PLUS_SYN → UST_20Y_ETF, TLT)."""
    out = [s for s in specs if s.role == "controllo" and s.of == spec.id]
    if spec.role == "estensione" and spec.of:
        out += [s for s in specs if s.id == spec.of]
    return out


def _has_fee(cand) -> bool:
    """An ETF or a fund has an annual fee; an index (the Solactive index that the extension of F68 continues) has none."""
    return not (cand.source == "yahoo" and cand.options.get("kind", "index") == "index")


def validate_all(specs, logs: dict[str, pd.DataFrame], settings) -> dict[str, list[dict]]:
    """For every synth series with a log, one comparison per control ETF with a log."""
    v = settings.validation
    fees = getattr(v, "etf_fees", None) or {}
    out: dict[str, list[dict]] = {}
    for spec in specs:
        if spec.candidates[0].source != "synth":
            continue
        recon = logs.get(spec.id)
        if recon is None or recon.empty:
            continue
        results = []
        for etf_spec in controls_of(spec, specs):
            etf = logs.get(etf_spec.id)
            if etf is None or etf.empty:
                continue
            cand = etf_spec.candidates[0]
            ticker = cand.code
            fee = (fees.get(ticker) or {}).get("pct") if _has_fee(cand) else 0.0
            results.append({"etf": etf_spec.id, "ticker": ticker,
                            **validate(as_of(recon, None), as_of(etf, None), fee, v)})
        if results:
            out[spec.id] = _note_the_passed(results)
    return out


def from_instruments(summary: pd.DataFrame, settings) -> dict[str, list[dict]]:
    """The reconstructions judged by the instruments of the register ([validation] instrument_controls: for each one,
    the listings of the funds with its same maturities), from the rows of the instruments' summary that have the
    comparison (mda.instruments.summary). The fee is the fund's TER."""
    v = settings.validation
    out: dict[str, list[dict]] = {}
    if summary.empty:
        return out
    for sid, listings in (getattr(v, "instrument_controls", None) or {}).items():
        results = []
        for listing in listings:
            rows = summary[(summary["serie"] == sid) & (summary["quotazione"] == listing)
                           & (summary["confronto"] == "fatto")]
            for row in rows.to_dict("records"):
                fee, less = _number(row["ter_pct"]), _number(row["differenza_annua_pct"])
                results.append(_judge(
                    {"etf": row["isin"], "ticker": listing, "months": int(row["mesi"]), "from": row["confronto_dal"],
                     "to": row["confronto_al"], "annual_diff_pct": None if less is None else -less - (fee or 0.0),
                     "tracking_error_pct": _number(row["tracking_error_pct"]),
                     "correlation": _number(row["correlazione"]), "fee_pct": fee, "ok": None, "note": None}, v))
        if results:
            out[sid] = _note_the_passed(results)
    return out


def under_review(validations: dict[str, list[dict]]) -> set[str]:
    """The reconstructions «da rivedere»: below the thresholds against every control ETF that could be judged. One
    that passes against an ETF is fine even if another, with a different maturity range, is further away (the 1–12
    month bills match SHV, 0–1 year, but not BIL, 1–3 months)."""
    return {sid for sid, results in validations.items()
            if any(r["ok"] is False for r in results) and not any(r["ok"] is True for r in results)}


def _fmt(x, spec: str) -> str:
    return "n.d." if x is None else format(x, spec)


def review_issues(validations: dict[str, list[dict]]) -> list[Issue]:
    """An «avviso» for every comparison below the thresholds of a reconstruction «da rivedere», with its numbers."""
    issues = []
    review = under_review(validations)
    for sid, results in sorted(validations.items()):
        if sid not in review:
            continue
        for r in results:
            if r["ok"] is False:
                issues.append(Issue(sid, "validazione", "avviso",
                                    f"ricostruzione da rivedere: contro {r['ticker']} differenza annua "
                                    f"{_fmt(r['annual_diff_pct'], '+.2f')} punti, tracking error "
                                    f"{_fmt(r['tracking_error_pct'], '.2f')}%, correlazione "
                                    f"{_fmt(r['correlation'], '.3f')} ({r['months']} mesi, dal {r['from']} al {r['to']})"))
    return issues
