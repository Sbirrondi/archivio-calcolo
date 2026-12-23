"""sonda.json and sonda.md: what each candidate source answered (design §15). Every number comes from the results."""
from __future__ import annotations

import json
from collections import defaultdict
from datetime import date, datetime, timezone
from pathlib import Path

from mda.config import ITEMS, SeriesSpec
from mda.probe.checks import ProbeResult

CHECK_OF_SOURCE = {"fred": "fred_series", "yahoo": "yahoo_symbol", "msci": "msci_index", "synth": "synth_preview"}


def _key(spec: SeriesSpec, cand) -> tuple[str | None, str]:
    """(check, target) of a candidate's result: the preview of a reconstruction is by series, the others by code."""
    return CHECK_OF_SOURCE.get(cand.source), spec.id if cand.source == "synth" else cand.code


def _cell(value) -> str:
    return "—" if value is None or value == "" else str(value).replace("|", "\\|")


def _threshold(d: dict) -> str | None:
    value = d.get("threshold_pct")
    return None if value is None else f"{float(value):g}"


def _round(x, digits: int):
    return None if x is None else round(float(x), digits)


def _note(r: ProbeResult) -> str:
    d = r.detail or {}
    if r.error and not r.ok:
        return r.error
    if r.check == "fred_series":
        return (f"vintage: {_cell(d.get('vintages'))}, primo vintage: {_cell(d.get('first_vintage'))}, "
                f"righe con tutti i vintage: {_cell(d.get('rows_all_vintages'))}, unità: {_cell(d.get('units'))}")
    if r.check == "msci_index":
        daily, monthly = d.get("daily", {}), d.get("monthly", {})
        return (f"giornaliera dal {_cell(daily.get('first'))}, fine mese dal {_cell(monthly.get('first'))}; "
                f"pagina: {_cell(d.get('page_title'))}")
    if r.check == "yahoo_symbol":
        meta = d.get("meta", {})
        return (f"{_cell(meta.get('instrument_type'))}, primo giorno {_cell(meta.get('first_trade_date'))}, "
                f"dividendi: {'sì' if d.get('has_dividends') else 'no'}, "
                f"plusvalenze: {'sì' if d.get('has_capital_gains') else 'no'}")
    if r.check == "yahoo_search":
        return "; ".join(f"{q.get('symbol')} ({q.get('name')}, {q.get('type')})" for q in d.get("quotes", [])) or "nessun risultato"
    if r.check == "msci_combos":
        parts = [f"{k} dal {v.get('first')} al {v.get('last')}" if v.get("rows") else f"{k}: {v.get('error', 'nessun livello')}"
                 for k, v in d.get("combos", {}).items()]
        return f"{d.get('name') or 'codice ' + r.target}: " + "; ".join(parts)
    if r.check == "msci_scan":
        return f"trovati: {d.get('found') or 'nessuno'}"
    if r.check == "page_links":
        links = d.get("links", [])
        sample = d.get("sample") or {}
        cols = sample.get("columns")
        return f"{len(links)} link; primo: {_cell(links[0] if links else None)}" + (f"; colonne: {cols}" if cols else "")
    if r.check == "wayback":
        return f"prima copia: {_cell(d.get('first_url'))}"
    if r.check == "dbnomics_provider":
        return "; ".join(f"{ds['code']}: " + ", ".join(f"{s['code']} {s['first']}→{s['last']}" for s in ds["series"])
                         for ds in d.get("datasets", [])) or "nessun dataset"
    if r.check == "page_contains":
        return f"trovate: {d.get('found')}, mancanti: {d.get('missing')}"
    if r.check in ("synth_preview", "synth_variant"):
        parts = [f"{_cell(r.rows)} giorni, buco più lungo {_cell(d.get('longest_gap_days'))} giorni "
                 f"(fino al {_cell(d.get('longest_gap_to'))}), date: {d.get('pit')}"]
        for v in d.get("validazione", []):
            if v.get("error"):
                parts.append(f"{v['ticker']}: {v['error']}")
                continue
            verdict = {True: "ok", False: "DA RIVEDERE", None: "non giudicata"}[v.get("ok")]
            parts.append(f"{v['ticker']}: {verdict}, {v.get('months')} mesi, differenza annua "
                         f"{_cell(_round(v.get('annual_diff_pct'), 2))} punti, tracking error "
                         f"{_cell(_round(v.get('tracking_error_pct'), 2))}%, correlazione "
                         f"{_cell(_round(v.get('correlation'), 3))}" + (f" ({v['note']})" if v.get("note") else ""))
        parts += [f"avviso: {w}" for w in d.get("warnings", [])]
        return "; ".join(parts)
    if r.check == "etf_check":
        largest = ", ".join(f"{day} {pct:+.2f}%" for day, pct in d.get("largest", []))
        return (f"rendimento annuo {_cell(d.get('annual_return_pct'))}%, volatilità {_cell(d.get('volatility_pct'))}%; "
                f"salti oltre il {_cell(_threshold(d))}%: {_cell(d.get('jumps_over'))}; "
                f"più grandi: {largest or '—'}")
    if r.check == "series_fetch":
        def ends(rows):
            return ", ".join(f"{p}: {_cell(v)} (nota dal {k})" for p, v, k in rows)
        parts = [f"{_cell(d.get('periods'))} periodi, date: {d.get('pit')}", f"primi {ends(d.get('head', []))}",
                 f"ultimi {ends(d.get('tail', []))}", f"fonte {_cell(d.get('source'))}"]
        return "; ".join(parts + [f"avviso: {w}" for w in d.get("warnings", [])])
    if r.check == "page_number":
        return f"valori: {d.get('values')}; testo: «{d.get('context') or ''}»"
    if r.check == "instrument":
        p, y, s = d.get("profilo") or {}, d.get("yahoo") or {}, d.get("serie") or {}
        meta = y.get("meta") or {}
        if meta:
            listing = (f"Yahoo {y.get('symbol')}: {_cell(meta.get('currency'))} {_cell(meta.get('exchange'))}, "
                       f"primo giorno {_cell(meta.get('first_trade_date'))}")
        else:
            listing = f"Yahoo {y.get('symbol')}: {y.get('error')}" if y else "Yahoo: nessun simbolo"
        same = {True: "stessa valuta della serie", None: "valuta non confrontata"}.get(
            d.get("stessa_valuta"), f"VALUTA DIVERSA dalla serie ({_cell(s.get('valuta'))})")
        found = ", ".join(f"{q.get('symbol')} ({q.get('exchange')})" for q in d.get("yahoo_cerca", []) if q.get("symbol"))
        return (f"{_cell(p.get('nome'))} — indice {_cell(p.get('indice'))}; TER {_cell(p.get('ter_pct'))}%; "
                f"{_cell(p.get('replica'))} ({_cell(p.get('metodo_replica'))}); {_cell(p.get('distribuzione'))}; "
                f"copertura {_cell(p.get('copertura_valutaria'))}; UCITS {_cell(p.get('ucits'))}; "
                f"lancio {_cell(p.get('data_lancio'))}; {listing}; {same}; simboli Yahoo dell'ISIN: {found or '—'}")
    if r.check == "fred_vintage_at":
        return f"vintage del {_cell(d.get('vintage_date'))}"
    return ""


def _row(label: str, r: ProbeResult | None, untested: str | None = None) -> str:
    if r is None:
        return f"| {label} | — | non provato dalla sonda | — | — | — | — | {_cell(untested)} |"
    outcome = "ok" if r.ok else "fallito"
    return (f"| {label} | {r.check} | {outcome} | {_cell(r.rows)} | {_cell(r.first)} | {_cell(r.last)} | "
            f"{_cell(r.lag_days)} | {_cell(_note(r))} |")


HEADER = ("| Candidato | Controllo | Esito | Righe | Prima | Ultima | Ritardo (giorni) | Note |\n"
          "|---|---|---|---|---|---|---|---|")


def _series_block(spec: SeriesSpec, index: dict) -> list[str]:
    lines = [HEADER]
    for cand in spec.candidates:
        check, target = _key(spec, cand)
        result = index.get((check, target)) if check else None
        label = f"{cand.source}: `{cand.code}`"
        lines.append(_row(label, result, None if check else f"fonte «{cand.source}»: {cand.code}"))
    return lines


def write_report(results: list[ProbeResult], specs: list[SeriesSpec], out_dir: Path, today: date) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    (out_dir / "sonda.json").write_text(json.dumps(
        {"generated_at": generated_at, "today": today.isoformat(), "results": [r.to_dict() for r in results]},
        ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    index = {(r.check, r.target): r for r in results}
    totals: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in results:
        totals[r.check][1] += 1
        totals[r.check][0] += int(r.ok)

    md = [f"# Sonda delle fonti — {today.strftime('%d/%m/%Y')}", "",
          f"Generata il {generated_at} con `python -m mda.probe`. Ogni numero viene dalle risposte delle fonti.", "",
          "## Riepilogo per controllo", "", "| Controllo | Raggiungibili | Totali |", "|---|---|---|"]
    md += [f"| {name} | {ok} | {n} |" for name, (ok, n) in sorted(totals.items())]
    md += [""]
    if specs:          # a probe without the catalog (--senza-catalogo) has only the extra checks
        md += ["## Voci", ""]
        by_item = {it: s for s in specs if s.role == "voce" for it in s.items}
        for item in ITEMS:
            spec = by_item.get(item)
            if spec is None:
                md += [f"### {item} — voce assente dal catalogo", ""]
                continue
            md += [f"### {item} — {spec.name} (`{spec.id}`, tipo atteso {spec.expected_type}, fase {spec.phase})", ""]
            md += _series_block(spec, index) + [""]
        md += ["## Serie di controllo, varianti, estensioni e basi", ""]
        for spec in specs:
            if spec.role != "voce":
                md += [f"### `{spec.id}` — {spec.name} (di `{spec.of}`)", ""] + _series_block(spec, index) + [""]
    md += ["## Controlli extra", "",
           "| Controllo | Obiettivo | Esito | Righe | Prima | Ultima | Ritardo (giorni) | Note |",
           "|---|---|---|---|---|---|---|---|"]
    candidate_keys = {_key(s, c) for s in specs for c in s.candidates}
    for r in results:
        if (r.check, r.target) not in candidate_keys:
            md.append(f"| {r.check} | {_cell(r.target)} | {'ok' if r.ok else 'fallito'} | {_cell(r.rows)} | "
                      f"{_cell(r.first)} | {_cell(r.last)} | {_cell(r.lag_days)} | {_cell(_note(r))} |")
    (out_dir / "sonda.md").write_text("\n".join(md) + "\n", encoding="utf-8")
