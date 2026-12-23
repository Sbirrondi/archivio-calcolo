"""python -m mda.probe --out DIR: run every live check of the sources and write sonda.json and sonda.md (design §15).
It never touches the archive and exits with 0 even when checks fail: a failure is a finding."""
from __future__ import annotations

import argparse
import os
import time
import tomllib
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

from mda.config import ROOT, Settings, SeriesSpec, load_catalog, load_settings
from mda.probe import checks
from mda.probe.checks import ProbeContext, ProbeResult
from mda.probe.report import write_report

PROBE_PATH = ROOT / "config" / "probe.toml"
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
          "november", "december"]


def _resolve(value, last_month: str):
    if isinstance(value, str):
        return value.replace("{last_month}", last_month)
    if isinstance(value, list):
        return [_resolve(v, last_month) for v in value]
    if isinstance(value, dict):
        return {k: _resolve(v, last_month) for k, v in value.items()}
    return value


def load_extra(today: date, settings: Settings, path: Path = PROBE_PATH) -> dict:
    """probe.toml with {last_month} resolved and the default vintage date filled in."""
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    last_month = MONTHS[(today.replace(day=1) - timedelta(days=1)).month - 1]
    extra = _resolve(raw, last_month)
    for entry in extra.get("fred_vintage_at", []):
        entry.setdefault("vintage_date", settings.probe.old_vintage_date)
    return extra


def plan_checks(specs: list[SeriesSpec], extra: dict) -> list[tuple[str, dict]]:
    """(check name, arguments in signature order) for every candidate of the catalog and every extra check,
    each distinct check once."""
    planned: list[tuple[str, dict]] = []
    seen: set[tuple] = set()

    def add(name: str, args: dict) -> None:
        key = (name, tuple(str(v) for v in args.values())[0])
        if key not in seen:
            seen.add(key)
            planned.append((name, args))

    for spec in specs:
        for cand in spec.candidates:
            if cand.source == "fred":
                add("fred_series", {"code": cand.code, "series_id": spec.id})
            elif cand.source == "yahoo":
                add("yahoo_symbol", {"symbol": cand.code, "series_id": spec.id})
            elif cand.source == "msci" and cand.code:
                add("msci_index", {"code": cand.code, "variant": cand.options.get("variant", "NETR"),
                                   "series_id": spec.id})
    for code in extra.get("fred_extra", []):
        add("fred_series", {"code": code, "series_id": None})
    for entry in extra.get("fred_vintage_at", []):
        planned.append(("fred_vintage_at", {"code": entry["code"], "vintage_date": entry["vintage_date"]}))
    for symbol in extra.get("yahoo_extra", []):
        add("yahoo_symbol", {"symbol": symbol, "series_id": None})
    for query in extra.get("yahoo_search", []):
        add("yahoo_search", {"query": query})
    for entry in extra.get("msci_combos", []):
        add("msci_combos", {"code": str(entry["code"]), "name": entry.get("name", ""),
                            "variants": list(entry.get("variants", ["NETR"])),
                            "currencies": list(entry.get("currencies", ["USD"]))})
    for block in extra.get("msci_range", []):
        for code in range(int(block["start"]), int(block["stop"])):
            add("msci_combos", {"code": str(code), "name": "", "variants": list(block.get("variants", ["NETR"])),
                                "currencies": list(block.get("currencies", ["USD"]))})
    if extra.get("msci_scan"):
        scan = extra["msci_scan"]
        planned.append(("msci_scan", {"codes": range(int(scan["start"]), int(scan["stop"])),
                                      "wanted": list(scan["wanted"])}))
    for entry in extra.get("page_links", []):
        add("page_links", {"url": entry["url"], "patterns": list(entry["patterns"])})
    for entry in extra.get("page_contains", []):
        add("page_contains", {"url": entry["url"], "needles": list(entry["needles"])})
    for entry in extra.get("page_number", []):
        add("page_number", {"url": entry["url"], "pattern": entry["pattern"]})
    if extra.get("synth_preview"):
        for spec in specs:
            if spec.candidates[0].source == "synth":
                add("synth_preview", {"series_id": spec.id})
    for ticker in extra.get("etf_check", []):
        add("etf_check", {"ticker": ticker})
    for v in extra.get("synth_variant", []):
        add("synth_variant", {"label": v["label"], "series_id": v["series"], "code": v["code"],
                              "options": dict(v.get("options", {})), "controls": list(v.get("controls", []))})
    for url in extra.get("wayback", []):
        add("wayback", {"url": url})
    for provider in extra.get("dbnomics", []):
        add("dbnomics_provider", {"provider": provider})
    for url in extra.get("sdmx", []):
        add("sdmx_series", {"url": url})
    for url in extra.get("file_sample", []):
        add("file_sample", {"url": url})
    for url in extra.get("whole_sample", []):
        add("whole_sample", {"url": url})
    for url in extra.get("pdf_text", []):
        add("pdf_text", {"url": url})
    for url in extra.get("zip_listing", []):
        add("zip_listing", {"url": url})
    for series_id in extra.get("series_fetch", []):
        add("series_fetch", {"series_id": series_id})
    for entry in extra.get("etf", []):          # a file in the format of config/etf.toml (phase 5f)
        add("instrument", {"isin": entry["isin"], "series_id": entry.get("series"), "yahoo": entry.get("yahoo", "")})
    return planned


def run_checks(planned: list[tuple[str, dict]], ctx: ProbeContext) -> list[ProbeResult]:
    results = []
    for name, args in planned:
        result = getattr(checks, name)(*args.values(), ctx)
        print(f"{'ok ' if result.ok else 'NO '} {name} {result.target} {result.error or ''}".rstrip(), flush=True)
        results.append(result)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mda.probe", description="Sonda delle fonti dati")
    parser.add_argument("--out", default="sonda", help="cartella dei risultati (predefinita: sonda)")
    parser.add_argument("--extra", default=str(PROBE_PATH),
                        help="file dei controlli extra (predefinito: config/probe.toml)")
    parser.add_argument("--senza-catalogo", action="store_true",
                        help="solo i controlli del file extra, senza i candidati del catalogo")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    settings = load_settings()
    specs = [] if args.senza_catalogo else load_catalog()
    today = datetime.now(ZoneInfo("America/New_York")).date()
    ctx = ProbeContext(session=requests.Session(), sleep=time.sleep, today=today, samples_dir=out / "campioni",
                       settings=settings, api_keys={"fred": os.environ.get("FRED_API_KEY", "")})
    results = run_checks(plan_checks(specs, load_extra(today, settings, Path(args.extra))), ctx)
    write_report(results, specs, out, today)
    print(f"Sonda: {sum(r.ok for r in results)} controlli riusciti su {len(results)}; rapporto in {out / 'sonda.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
