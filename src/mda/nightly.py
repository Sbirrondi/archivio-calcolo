"""The nightly run (design §11): previous archive -> sources -> log -> integrity check -> current tables, quality,
coverage, exports -> GitHub Release.

    python -m mda.nightly [--date AAAA-MM-GG] [--full] [--no-upload] [--work DIR]
    python -m mda.nightly --skip-if-done    the reserve run: nothing to do if today's run is already in the Release
    python -m mda.nightly --skip-if-ran     the other scheduled slots: nothing to do once today's run is uploaded,
                                            even with a critical
    python -m mda.nightly --check           exit code 1 if the last run has a critical problem
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tarfile
import time
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from mda import coverage, exclusions, health, http, quality, validation
from mda.api import catalog_frame
from mda.archive import manifest, release, store
from mda.archive.log import check_superset, merge
from mda.config import load_catalog, load_settings, validate_catalog
from mda.export import csvzip, excel
from mda.export import instruments as instruments_export
from mda.instruments import history as instruments_history
from mda.instruments import registry as instruments_registry
from mda.instruments import summary as instruments_summary
from mda.instruments import update as instruments_update
from mda.model import FetchFailure, RunContext
from mda.pit import as_of
from mda.sources import FETCHERS, yahoo
from mda.transform import diff_log, yoy_log

TAR, MANIFEST, HEALTH, XLSX, CSVZIP = "archivio.tar", "manifest.json", "health.json", "dati_storici.xlsx", "csv.zip"
INSTRUMENTS = "strumenti"           # the operational instruments (phase 5f): folder in the archive, key in health.json
INSTRUMENTS_XLSX, SUMMARY_FILE = "strumenti.xlsx", "riepilogo.parquet"
NEW_YORK = ZoneInfo("America/New_York")
RELEASE_TITLE = "Archivio dati storici"
RELEASE_NOTES = ("Archivio point-in-time aggiornato ogni notte da notte.yml. Prima di usare archivio.tar controllarne "
                 "lo sha256 con manifest.json (lo fa mda.download).")


class _Stop(Exception):
    """A critical problem that ends the run before anything is uploaded."""


def new_york_today() -> date:
    return datetime.now(NEW_YORK).date()


def _write_json(path: Path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def _read_json(path: Path) -> dict | None:
    try:
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return obj if isinstance(obj, dict) else None


def _iso(value) -> str | None:
    return None if value is None or pd.isna(value) else pd.Timestamp(value).date().isoformat()


def source_identity(source: str) -> str:
    """The identity of a source: the same for the same data, whatever may change around it (a file's address)."""
    return re.sub(r"^file:.*#", "file:#", source)


def _changed_source(log: pd.DataFrame, source: str) -> str | None:
    """The refusal message if rows from `source` would be spliced into a log written by another source (rule 5)."""
    if log.empty:
        return None
    before = sorted({source_identity(s) for s in log["source"].unique()})
    if source_identity(source) in before:
        return None
    return (f"fonte cambiata: il registro viene da {', '.join(before)}, ora arriva da {source}; fonti diverse non si "
            f"cuciono nella stessa serie: serve una serie nuova nel catalogo")


def _gone_periods(spec, cand, log: pd.DataFrame, res) -> quality.Issue | None:
    """Design §7.1: periods of the log missing from a full download. The history stays, but the source may have cut
    it. Not for sources that keep a rolling window (option rolling_window) nor for the levels we compute ourselves
    (Yahoo ETF and fund total-return indices, the synth reconstructions: their download brings only the new days)."""
    if log.empty or cand.options.get("rolling_window") or cand.source == "synth" or \
            (cand.source == "yahoo" and cand.options.get("kind", "index") in ("etf", "fund")):
        return None
    seen = pd.Index(res.rows["period"].unique())
    if res.current is not None:
        seen = seen.union(pd.Index(res.current["period"].unique()))
    missing = pd.Index(log["period"].unique()).difference(seen).sort_values()
    if missing.empty:
        return None
    return quality.Issue(spec.id, "avviso_fonte", "avviso",
                         f"{len(missing)} periodi del registro assenti dallo scarico completo (il primo: "
                         f"{missing[0].date().isoformat()}): lo storico resta, ma la fonte potrebbe averlo accorciato")


def _validate(specs, logs: dict[str, pd.DataFrame], settings, instruments: pd.DataFrame | None = None) -> dict:
    """The comparisons of every reconstruction with its control ETFs, or with the instruments that judge it (tonight's
    summary of the instruments, D62), the ones «da rivedere» and their issues."""
    validations = validation.validate_all(specs, logs, settings)
    if instruments is not None:
        validations.update(validation.from_instruments(instruments, settings))
    return {"validations": validations, "review": validation.under_review(validations),
            "issues": validation.review_issues(validations)}


def _due(last: str | None, today: date, every_days: int) -> bool:
    """A full control download is due when the last one is `every_days` old, or unknown."""
    try:
        return last is None or (today - date.fromisoformat(last)).days >= every_days
    except ValueError:
        return True


def _series(frame: pd.DataFrame) -> pd.Series:
    """A (period, value) table as a series sorted by period, without missing values or repeated periods."""
    df = frame.dropna(subset=["period", "value"])
    s = pd.Series(pd.to_numeric(df["value"]).to_numpy(dtype="float64"),
                  index=pd.DatetimeIndex(pd.to_datetime(df["period"]).astype("datetime64[ns]"), name="period"))
    return s[~s.index.duplicated(keep="last")].sort_index()


NEEDS_BOOTSTRAP = ("nella Release non c'è nessun archivio: la run non riparte mai da zero da sola; per il primo "
                   "avvio, o dopo aver deciso di ricominciare, lanciarla con --bootstrap")


def _restore(tag: str, prev_dir: Path, arch: Path, repo: str, run, bootstrap: bool) -> dict | None:
    """Download the previous archive, check it against its manifest and unpack it into `arch`. None: first run,
    allowed only with bootstrap (a missing archive is otherwise a critical stop, never a silent fresh start)."""
    try:
        exists = release.exists(tag, repo=repo, run=run)
        if exists:
            release.download(tag, [TAR, MANIFEST], prev_dir, repo=repo, run=run)
    except release.ReleaseError as e:
        raise _Stop(f"Release non raggiungibile, archivio precedente non scaricato: {e}") from e
    have = [name for name in (TAR, MANIFEST) if (prev_dir / name).exists()]
    if not have:
        if not bootstrap:
            raise _Stop(NEEDS_BOOTSTRAP)
        return None
    if len(have) == 1:
        raise _Stop(f"archivio incompleto nella Release: manca {MANIFEST if have == [TAR] else TAR}")
    man = _read_json(prev_dir / MANIFEST)
    if man is None:
        raise _Stop("archivio corrotto: manifest.json illeggibile")
    problems = manifest.verify(man, prev_dir, [TAR])
    if problems:
        raise _Stop("archivio corrotto: " + "; ".join(problems))
    try:
        store.unpack(prev_dir / TAR, arch)
    except (tarfile.TarError, ValueError, OSError) as e:
        raise _Stop(f"archivio illeggibile: {e}") from e
    return man


def _stopped(h: dict, reason: str, arch: Path, prev_health: dict | None, settings) -> dict:
    """Stop the night with a critical reason; health.json is written whatever happens."""
    health.add_critical(h, reason)
    try:
        health.finish(h, prev_health, [], settings)
    except Exception:                       # noqa: BLE001 - the reason must reach health.json anyway
        h["ok"] = False
    h["ok"] = False
    try:
        _write_json(arch / HEALTH, h)
    except Exception as e:                  # noqa: BLE001
        print(f"health.json non scritto: {type(e).__name__}: {e}", flush=True)
    print(f"Run fermata: {reason}", flush=True)
    return h


def _attempt(h: dict, what: str, fn, *args, **kwargs):
    """Run a step that is not essential for the archive: if it fails, the reason becomes a critical (red run, email)
    and the night goes on. Returns True if the step succeeded, None if it failed."""
    try:
        fn(*args, **kwargs)
        return True
    except Exception as e:                  # noqa: BLE001 - a broken step must not stop the archive's update
        health.add_critical(h, f"{what}: {type(e).__name__}: {e} (l'archivio è stato aggiornato comunque)")
        print(f"{what}: {type(e).__name__}: {e}", flush=True)
        return None


def _justetf_page(session, settings, sleep):
    """The text of a justETF page, or Refused with the HTTP status it answered."""
    def get_page(url: str) -> str:
        resp = http.get(url, headers=http.BROWSER_UA, session=session, timeout=settings.http.timeout_seconds,
                        retries=settings.http.retries, sleep=sleep)
        if resp.status_code != 200:
            raise instruments_update.Refused(f"justETF ha risposto HTTP {resp.status_code}")
        return resp.text
    return get_page


def _instruments(h: dict, root: Path, specs, *, registry, today: date, fetched_at: pd.Timestamp, settings,
                 prev_health: dict | None, session, sleep, clock, pages, charts) -> tuple[list, list]:
    """Phase 5f: profile, prices and distributions of the instruments of config/etf.toml (mda.instruments.update).
    One instrument that fails is an «avviso»; an invalid register, a bug, an integrity problem (last night's files
    stay) or no prices at all for fail_nights_critical nights are critical. Returns the issues and the register (empty
    when it is not valid); the state goes to h["strumenti"]."""
    prev_health = prev_health or {}
    prev = prev_health.get(INSTRUMENTS) or {}
    try:
        items = instruments_registry.load_registry() if registry is None else list(registry)
        errors = instruments_registry.validate_registry(items, specs)
    except Exception as e:                  # noqa: BLE001 - an unreadable config/etf.toml
        items, errors = [], [f"{type(e).__name__}: {e}"]
    if errors:
        h[INSTRUMENTS] = {"errori_registro": errors, "per_isin": prev.get("per_isin", {})}
        health.add_critical(h, "registro degli strumenti non valido: " + "; ".join(errors[:5]))
        return [], []
    get_page = pages or _justetf_page(session, settings, sleep)
    get_chart = charts or (lambda symbol, start: yahoo.fetch_chart(symbol, start, session=session, sleep=sleep,
                                                                    retries=settings.http.retries))
    try:
        out = instruments_update.update(items, specs, root, today=today, fetched_at=fetched_at, settings=settings,
                                        prev_state=prev, get_page=get_page, get_chart=get_chart, sleep=sleep,
                                        clock=clock, budget_minutes=settings.instruments.budget_minutes)
    except Exception as e:                  # noqa: BLE001 - a bug here never stops the series
        h[INSTRUMENTS] = {"errore": f"{type(e).__name__}: {e}", "per_isin": prev.get("per_isin", {})}
        health.add_critical(h, f"strumenti non aggiornati: {type(e).__name__}: {e} (l'archivio delle serie è stato "
                               f"aggiornato comunque)")
        return [], items
    state = out["state"]
    if state["problemi"]:
        health.add_critical(h, "strumenti: registro accorciato o modificato (restano i file della notte prima): "
                               + "; ".join(state["problemi"][:5]))
    streak = prev.get("notti_senza_prezzi", 0)
    if state["strumenti"] - state["rinviati"] > 0:
        if state["aggiornati"]:
            streak = 0
        else:
            streak = max(streak, 1) if prev_health.get("today") == h["today"] else streak + 1
    state["notti_senza_prezzi"] = streak
    if streak >= settings.health.fail_nights_critical:
        first = next((e["errore"] for e in state["per_isin"].values() if e.get("errore")), "")
        health.add_critical(h, f"strumenti: nessun prezzo aggiornato da {streak} notti di fila ({first})")
    h[INSTRUMENTS] = state
    return out["issues"], items


def _instrument_entries(arch: Path) -> list:
    """Manifest entries of the instruments' files: rows, first and last day, source; downloaded_at is when the
    newest row came."""
    entries = []
    root = arch / INSTRUMENTS
    for path in sorted(root.rglob("*.parquet")) if root.exists() else []:
        if path.name in (SUMMARY_FILE, instruments_history.EXCLUDED_FILE):   # derived every night, not a log
            continue
        log = pd.read_parquet(path)
        periods = log["period"] if "period" in log else pd.Series(dtype="datetime64[ns]")
        sources = sorted(set(log["source"].dropna())) if "source" in log and path.parent != root else []
        newest = pd.to_datetime(log["fetched_at"], utc=True).max() if len(log) else None
        entries.append(manifest.ManifestEntry(
            path.relative_to(arch).as_posix(), manifest.sha256_file(path), int(len(log)),
            _iso(periods.min()) if len(periods) else None, _iso(periods.max()) if len(periods) else None,
            ", ".join(sources) or None, [], newest.isoformat() if newest is not None else None))
    return entries


def _say(h: dict, series_id: str, seconds: float | None = None) -> None:
    e = h["series"][series_id]
    took = f"  {seconds:.1f} s" if seconds is not None else ""
    error = f"  {e['error']}" if e["error"] else ""
    print(f"{series_id:<26} {e['module'] or '-':<11} {e['status']:<12} +{e['appended']} righe{took}{error}", flush=True)


def run(*, work: Path, today: date | None = None, force_full: bool = False, fetchers: dict = FETCHERS,
        release_run=release._run, session=None, sleep=time.sleep, upload: bool = True, api_keys: dict | None = None,
        specs: list | None = None, settings=None, clock=time.monotonic, bootstrap: bool = False,
        instruments: list | None = None, instrument_pages=None, instrument_charts=None) -> dict:
    """One night (design §11). Returns the run's health.json, also written to work/archivio/health.json.
    It never raises: an unexpected error anywhere becomes a critical reason in health.json, and nothing is uploaded
    unless the archive was complete and checked."""
    today = today or new_york_today()
    fetched_at = pd.Timestamp.now(tz="UTC")
    h = health.new(fetched_at.strftime("%Y-%m-%dT%H:%M:%SZ"), today)
    state = {"uploaded": False, "prev_health": None}
    work = Path(work)
    try:
        settings = settings or load_settings()
        specs = load_catalog() if specs is None else specs
        return _night(h, state, work=work, today=today, fetched_at=fetched_at, force_full=force_full,
                      fetchers=fetchers, release_run=release_run, session=session, sleep=sleep, upload=upload,
                      api_keys=api_keys, specs=specs, settings=settings, clock=clock, bootstrap=bootstrap,
                      instruments=instruments, instrument_pages=instrument_pages,
                      instrument_charts=instrument_charts)
    except Exception as e:                  # noqa: BLE001 - the last safety net: never a crash without health.json
        when = "dopo il caricamento" if state["uploaded"] else "caricamento non fatto o non completo"
        return _stopped(h, f"errore inatteso nella run ({when}): {type(e).__name__}: {e}", work / "archivio",
                        state["prev_health"], settings)


def _night(h: dict, state: dict, *, work: Path, today: date, fetched_at: pd.Timestamp, force_full: bool, fetchers: dict,
           release_run, session, sleep, upload: bool, api_keys: dict | None, specs: list, settings, clock,
           bootstrap: bool, instruments: list | None, instrument_pages, instrument_charts) -> dict:
    run_at = h["run_at"]
    downloaded_at = fetched_at.isoformat()
    arch, prev_dir, out = work / "archivio", work / "prev", work / "out"
    for d in (arch, prev_dir, out):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
    tag, repo = settings.archive.release_tag, settings.archive.repo

    # 1. The previous archive (and the catalog it is read with).
    try:
        errors = validate_catalog(specs, require_items=False)
        if errors:
            raise _Stop("catalogo non valido: " + "; ".join(errors[:5]))
        prev_manifest = _restore(tag, prev_dir, arch, repo, release_run, bootstrap)
    except _Stop as stop:
        return _stopped(h, str(stop), arch, None, settings)
    prev_health = state["prev_health"] = _read_json(arch / HEALTH)
    last_full = (prev_health or {}).get("last_full", {})

    # 2-3. Sources, one series at a time, in catalog order; a series without a log file bootstraps alone.
    obs = arch / "observations"
    before = {}
    for s in specs:
        try:
            before[s.id] = store.read_log(obs / f"{s.id}.parquet")
        except Exception as e:              # noqa: BLE001 - the archive passed its sha256 check: a writer's bug
            return _stopped(h, f"archivio illeggibile: observations/{s.id}.parquet: {type(e).__name__}: {e} "
                               f"(nessun caricamento)", arch, prev_health, settings)
    logs = dict(before)
    results, fresh, appended, conflicts, spent, gone = {}, {}, {}, {}, {}, {}
    ctx = RunContext(settings=settings, today=today, fetched_at=fetched_at, full={"fred": False, "market": False},
                     session=session or requests.Session(), sleep=sleep,
                     api_keys=api_keys if api_keys is not None else {"fred": os.environ.get("FRED_API_KEY", "")})
    budgets = settings.nightly.module_budget_minutes
    deadline = settings.nightly.fetch_deadline_minutes * 60
    started = clock()
    for spec in specs:
        cand = spec.candidates[0]
        if cand.source == "transform":
            continue
        fetcher = fetchers.get(cand.source)
        # the reconstructions wait for [synth] enabled: they go live only after the probe's preview (phase 2)
        if fetcher is None or (cand.source == "synth" and not getattr(settings.synth, "enabled", False)):
            health.record(h, spec.id, None, True, status="da costruire")
            continue
        module, limit = cand.source, budgets.get(cand.source)
        if clock() - started >= deadline:
            health.record(h, spec.id, module, False, status="rinviata",
                          error=f"tempo della run esaurito ({deadline // 60} minuti di scarico): la serie riprende "
                                f"la notte dopo")
            _say(h, spec.id)
            continue
        if limit is not None and spent.get(module, 0.0) >= limit * 60:
            health.record(h, spec.id, module, False, status="rinviata",
                          error=f"tempo del modulo esaurito ({limit} minuti): la serie riprende la notte dopo")
            _say(h, spec.id)
            continue
        if cand.options.get("closed") and not logs[spec.id].empty and not force_full:
            # an archived copy never changes and it is already in the log: nothing to ask the web archive (D59)
            health.record(h, spec.id, None, True)
            _say(h, spec.id)
            continue
        every = settings.fred.full_every_days if module == "fred" else settings.market.full_every_days
        due = force_full or _due(last_full.get(spec.id), today, every)
        ctx.full = {"fred": due, "market": due}
        start = clock()
        try:
            res = fetcher(spec, cand, logs[spec.id], ctx)
            if isinstance(res, FetchFailure):
                health.record(h, spec.id, module, False, error=res.error)
            elif (refused := _changed_source(logs[spec.id], res.source)) is not None:
                health.record(h, spec.id, module, False, error=refused)
            else:
                m = merge(logs[spec.id], res.rows, source=res.source, fetched_at=fetched_at, exact=res.exact,
                          rtol=settings.archive.value_rtol, withdrawals=res.withdrawals)
                logs[spec.id], results[spec.id] = m.log, res
                appended[spec.id], conflicts[spec.id] = m.appended, m.conflicts
                fresh[spec.id] = (res.source, list(res.urls))
                health.record(h, spec.id, module, True, appended=m.appended, conflicts=m.conflicts)
                if due:
                    h["last_full"][spec.id] = today.isoformat()
                    gone[spec.id] = _gone_periods(spec, cand, before[spec.id], res)
        except Exception as e:      # a bug or an unexpected answer in one module must not stop the night
            health.record(h, spec.id, module, False, error=f"errore inatteso: {type(e).__name__}: {e}")
        finally:
            seconds = clock() - start
            spent[module] = spent.get(module, 0.0) + seconds
        _say(h, spec.id, seconds)

    # Transformations, after every other series: recomputed from the base's log, vintage by vintage (§7.6).
    for spec in specs:
        cand = spec.candidates[0]
        if cand.source != "transform":
            continue
        base = cand.options.get("base")
        try:
            if cand.code == "yoy":
                bases, source = [base], f"transform:yoy:{base}"
            elif cand.code == "diff":
                minus = cand.options.get("minus")
                bases, source = [base, minus], f"transform:diff:{base}-{minus}"
            else:
                raise ValueError(f"trasformazione sconosciuta: {cand.code!r}")
            refused = _changed_source(logs[spec.id], source)
            if refused is not None:
                health.record(h, spec.id, None, False, error=refused)
                _say(h, spec.id)
                continue
            rows = yoy_log(logs[base], periods=int(cand.options.get("periods", 12))) if cand.code == "yoy" else \
                diff_log(logs[base], logs[minus])
            m = merge(logs[spec.id], rows, source=source, fetched_at=fetched_at, exact=False,
                      rtol=settings.archive.value_rtol, withdrawals=True)
            logs[spec.id], appended[spec.id], conflicts[spec.id] = m.log, m.appended, m.conflicts
            stale = [b for b in bases if not h["series"].get(b, {}).get("ok", False)]
            ok = not stale
            if ok:
                fresh[spec.id] = (source, [])
            health.record(h, spec.id, None, ok, appended=m.appended, conflicts=m.conflicts,
                          error=None if ok else f"serie di base non aggiornata stanotte: {', '.join(stale)}")
        except Exception as e:
            health.record(h, spec.id, None, False, error=f"errore inatteso: {type(e).__name__}: {e}")
        _say(h, spec.id)

    # 4. Integrity: every row of the previous log is still there, identical (§11 step 4), and no row appended tonight
    # is known from a day after the run's day (a wrong date or a bug would be look-ahead, kept forever).
    changed = [s.id for s in specs if appended.get(s.id)]
    problems = [f"{sid}: {e}" for sid in changed for e in check_superset(before[sid], logs[sid])]
    if problems:
        return _stopped(h, "registro accorciato o modificato: " + "; ".join(problems[:5]), arch, prev_health, settings)
    future = []
    for sid in changed:
        new_rows = logs[sid][logs[sid]["fetched_at"] == fetched_at]
        late = new_rows[new_rows["known_from"] > pd.Timestamp(today)]
        if len(late):
            future.append(f"{sid}: {len(late)} righe (la prima noto dal {late['known_from'].min().date().isoformat()})")
    if future:
        return _stopped(h, "date di conoscenza nel futuro rispetto al giorno della run: " + "; ".join(future[:5]), arch,
                        prev_health, settings)
    for sid in changed:
        store.write_log(logs[sid], obs / f"{sid}.parquet")

    # 4b. The operational instruments (phase 5f) under strumenti/: never the series' fate.
    instrument_issues, instrument_items = _instruments(h, arch / INSTRUMENTS, specs, registry=instruments, today=today,
                                     fetched_at=fetched_at, settings=settings, prev_health=prev_health,
                                     session=ctx.session, sleep=sleep, clock=clock, pages=instrument_pages,
                                     charts=instrument_charts)

    # 5. Current tables: the latest version; for first-release series the source's current vintage (§7.5). Periods
    # wrong at the source (D39) stay in the log and leave the current tables and every export.
    currents = {}
    for spec in specs:
        if logs[spec.id].empty:
            continue
        try:
            res = results.get(spec.id)
            if res is not None and res.current is not None and not res.current.empty:
                cur = _series(res.current)
            elif spec.pit_policy == "prima_pubblicazione":
                cur = store.read_current(arch / "current", spec.id)   # last night's: the source failed tonight
                cur = cur if not cur.empty else as_of(logs[spec.id], None)
            else:
                cur = as_of(exclusions.drop_log(logs[spec.id], spec.exclude), None)
            currents[spec.id] = exclusions.drop(cur, spec.exclude).rename(spec.id)
        except Exception as e:              # noqa: BLE001 - last night's current table stays
            health.add_critical(h, f"tabella corrente di {spec.id} non aggiornata: {type(e).__name__}: {e}")
    _attempt(h, "tabelle correnti non aggiornate", store.write_current, currents, {s.id: s.frequency for s in specs},
             arch / "current")

    # 5b. The instruments' summary (phase 5f): each register row against its series, for the app and the exports, once
    # the values wrong at the source are found (D55).
    made: dict = {}
    if instrument_items:
        def summarize():
            (arch / INSTRUMENTS).mkdir(parents=True, exist_ok=True)
            wrong = instruments_history.find(instrument_items, arch / INSTRUMENTS, currents, settings.instruments)
            wrong.to_parquet(arch / INSTRUMENTS / instruments_history.EXCLUDED_FILE, index=False)
            h[INSTRUMENTS]["esclusi"] = {isin: int(n) for isin, n in wrong.groupby("isin").size().items()}
            t = instruments_summary.tables(instrument_items, specs, arch / INSTRUMENTS, currents,
                                           texts=instruments_registry.load_texts(),
                                           min_months=settings.validation.min_months)
            files = instruments_export.csv_files(t)
            t.summary.to_parquet(arch / INSTRUMENTS / SUMMARY_FILE, index=False)
            made.update(tables=t, csv=files)
        _attempt(h, "riepilogo degli strumenti non aggiornato, restano i file della notte prima", summarize)

    # Quality checks (§12): they flag, they never remove data.
    closures = frozenset(date.fromisoformat(d) for d in settings.calendar.closures)
    issues = list(instrument_issues)
    for spec in specs:
        if h["series"][spec.id]["status"] == "da costruire":
            continue
        cur = currents.get(spec.id, pd.Series(dtype="float64"))
        checks = [lambda: quality.check_freshness(spec, cur, today)]
        if not cur.empty:
            checks += [lambda: quality.check_gaps(spec, cur, closures=closures,
                                                  window_days=settings.calendar.gap_window_days),
                       lambda: quality.check_jumps(spec, cur, settings.health.jump_z, recent=settings.market.recent_days),
                       lambda: quality.check_values(spec, cur, today)]
        if appended.get(spec.id):
            new_rows = logs[spec.id][logs[spec.id]["fetched_at"] == fetched_at]
            checks += [lambda: quality.check_old_revisions(spec, new_rows, before[spec.id], today,
                                                           settings.health.old_revision_years),
                       lambda: quality.check_withdrawn(spec, new_rows)]
        for check in checks:
            try:
                found = check()
            except Exception as e:          # noqa: BLE001 - a broken check flags itself, the night goes on
                found = quality.Issue(spec.id, "controllo", "errore",
                                      f"controllo non eseguito: {type(e).__name__}: {e}")
            issues += found if isinstance(found, list) else ([found] if found else [])
        if conflicts.get(spec.id):
            issues.append(quality.Issue(spec.id, "conflitto", "avviso",
                                        f"{conflicts[spec.id]} valori diversi dal registro con una data di conoscenza "
                                        f"non successiva: scartati"))
        if spec.id in results:
            issues += [quality.Issue(spec.id, "avviso_fonte", "avviso", w) for w in results[spec.id].warnings]
        if gone.get(spec.id) is not None:
            issues.append(gone[spec.id])

    # Validation of the reconstructions against their control ETFs (§9.4): a non-essential stage (D26).
    checked: dict = {}
    _attempt(h, "validazione delle ricostruzioni non eseguita",
             lambda: checked.update(_validate(specs, logs, settings,
                                              made["tables"].summary if "tables" in made else None)))
    validations, review = checked.get("validations", {}), checked.get("review", set())
    issues += checked.get("issues", [])

    # 6. Coverage, catalog, health, exports: they show the logs without the excluded periods (D39).
    shown = {s.id: exclusions.drop_log(logs[s.id], s.exclude) for s in specs if s.id in logs}
    status = {sid: e["status"] for sid, e in h["series"].items()}
    _attempt(h, "copertura (coverage.json) non aggiornata",
             lambda: _write_json(arch / "coverage.json", coverage.build(specs, shown, status, today, run_at, settings,
                                                                                validations)))
    _attempt(h, "catalogo (catalog.parquet) non aggiornato",
             lambda: catalog_frame(specs).to_parquet(arch / "catalog.parquet", index=False))
    data_asof = max((pd.Timestamp(c.index.max()) for c in currents.values() if not c.empty), default=None)
    built = {}
    for name, what, build in (
            (XLSX, "Excel (dati_storici.xlsx) non generato, resta quello della notte prima",
             lambda: excel.build(specs, shown, currents, out / XLSX, generated_at=run_at,
                                 data_asof=data_asof.date().isoformat() if data_asof is not None else "—",
                                 review=review)),
            (CSVZIP, "CSV (csv.zip) non generato, resta quello della notte prima",
             lambda: csvzip.build(specs, shown, currents, out / CSVZIP, generated_at=run_at, review=review,
                                  extra=made.get("csv"),
                                  extra_readme=(instruments_export.CSV_README,) if made.get("csv") else ())),
            (INSTRUMENTS_XLSX, "Excel degli strumenti (strumenti.xlsx) non generato, resta quello della notte prima",
             (lambda: instruments_export.xlsx(made["tables"], out / INSTRUMENTS_XLSX, generated_at=run_at,
                                              texts=instruments_registry.load_texts())) if "tables" in made else None)):
        if build is None:
            built[name] = False
            continue
        built[name] = _attempt(h, what, build) is not None
        if not built[name]:
            (out / name).unlink(missing_ok=True)        # a half-written file is never uploaded
    health.finish(h, prev_health, issues, settings)
    _write_json(arch / HEALTH, h)

    # 7. The tar and its manifest (§10.1): one entry per observation file, one per asset.
    store.pack(arch, out / TAR)
    prev_files = {f.get("file"): f for f in (prev_manifest or {}).get("files", [])}
    entries = []
    for path in sorted(obs.glob("*.parquet")):
        sid, name = path.stem, f"observations/{path.name}"
        log = logs[sid] if sid in logs else store.read_log(path)       # a series no longer in the catalog
        if sid in fresh:
            source, urls, at = fresh[sid][0], fresh[sid][1], downloaded_at
        else:
            old = prev_files.get(name, {})
            source, urls, at = old.get("source"), old.get("urls", []), old.get("downloaded_at")
        entries.append(manifest.ManifestEntry(name, manifest.sha256_file(path), int(len(log)), _iso(log["period"].min()),
                                              _iso(log["period"].max()), source, urls, at))
    _attempt(h, "voci degli strumenti nel manifest non scritte", lambda: entries.extend(_instrument_entries(arch)))
    assets = [out / TAR] + [out / name for name in (XLSX, CSVZIP, INSTRUMENTS_XLSX) if built[name]] + [arch / HEALTH]
    for path in assets:
        entries.append(manifest.ManifestEntry(path.name, manifest.sha256_file(path), None, None, None, None))
    _write_json(out / MANIFEST, manifest.build(entries, run_at))

    # 8. Upload: the tar first, the manifest last; the monthly snapshot after the first complete upload of the month.
    if upload:
        files = assets + [out / MANIFEST]
        if prev_manifest is None and _archive_in_release(tag, repo, release_run, work / "controllo"):
            return _stopped(h, "la Release ha già un archivio: un primo avvio non lo sovrascrive mai (nessun caricamento)",
                            arch, prev_health, settings)
        try:
            release.upload(tag, files, repo=repo, title=RELEASE_TITLE, notes=RELEASE_NOTES, run=release_run,
                           attempts=settings.nightly.upload_attempts, pause=settings.nightly.upload_pause_seconds,
                           sleep=sleep)
        except release.ReleaseError as e:
            health.add_critical(h, f"caricamento fallito: {e}")
            h["ok"] = False
            _write_json(arch / HEALTH, h)
            return h
        state["uploaded"] = True
        if _attempt(h, "fotografia mensile non creata", release.ensure_snapshot,
                    f"{settings.archive.snapshot_prefix}{today:%Y-%m}", files, repo=repo, run=release_run) is None \
                and h["critical"]:
            h["ok"] = False
            _write_json(arch / HEALTH, h)
    return h


def _archive_in_release(tag: str, repo: str, run, dest: Path) -> bool:
    """Right before a first run uploads: does the Release hold an archive after all (a glitch that hid it)? An
    unreachable Release counts as yes: better no upload than an overwrite."""
    try:
        if not release.exists(tag, repo=repo, run=run):
            return False
        release.download(tag, [TAR, MANIFEST], dest, repo=repo, run=run)
    except release.ReleaseError:
        return True
    return any((dest / name).exists() for name in (TAR, MANIFEST))


def _already_done(today: date, work: Path, settings, *, even_with_critical: bool = False) -> bool:
    """True if the Release holds today's complete run: its health.json is today's and without critical problems (with
    even_with_critical, whatever its problems), and the manifest, uploaded last, lists that very health.json. Then it
    is copied where --check reads it. A day on which a source refused every series is not complete until the day has
    had max_runs_per_day runs: the next slot comes later and from another machine (D58)."""
    dest = Path(work) / "release"
    shutil.rmtree(dest, ignore_errors=True)
    try:
        release.download(settings.archive.release_tag, [HEALTH, MANIFEST], dest, repo=settings.archive.repo,
                         run=release._run)
    except release.ReleaseError:
        return False
    h, man = _read_json(dest / HEALTH), _read_json(dest / MANIFEST)
    if h is None or man is None or h.get("today") != today.isoformat() \
            or (h.get("critical") and not even_with_critical) or manifest.verify(man, dest, [HEALTH]):
        return False
    refused = health.refused_sources(h, settings.nightly.retry_source_min_series)
    if refused and h.get("runs", 1) < settings.nightly.max_runs_per_day:
        print(f"La run del {today.isoformat()} è nella Release, ma senza una fonte intera ({', '.join(refused)}): si "
              f"rifà da questa macchina.", flush=True)
        return False
    (Path(work) / "archivio").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(dest / HEALTH, Path(work) / "archivio" / HEALTH)
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mda.nightly", description="Run notturna dell'archivio dati storici.")
    parser.add_argument("--check", action="store_true", help="esce con 1 se l'ultima run ha un problema critico")
    parser.add_argument("--full", action="store_true", help="scarico completo di controllo di tutte le serie")
    parser.add_argument("--date", type=date.fromisoformat, help="giorno della run, AAAA-MM-GG (New York)")
    parser.add_argument("--skip-if-done", action="store_true", help="non fa niente se la run di oggi è già nella Release")
    parser.add_argument("--skip-if-ran", action="store_true",
                        help="non fa niente se la run di oggi è già nella Release, anche con un problema critico")
    parser.add_argument("--no-upload", action="store_true", help="prepara l'archivio senza caricarlo")
    parser.add_argument("--work", type=Path, default=Path("work"), help="cartella di lavoro (predefinita: work)")
    parser.add_argument("--bootstrap", action="store_true",
                        help="permette di partire da zero se nella Release non c'è un archivio (solo il primo avvio)")
    args = parser.parse_args(argv)
    try:
        return _main(args)
    except Exception as e:                  # noqa: BLE001 - never a bare traceback: the reason goes to health.json
        reason = f"errore inatteso nel comando: {type(e).__name__}: {e}"
        h = health.new(datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), args.date or date.today())
        health.add_critical(h, reason)
        h["ok"] = False
        try:
            _write_json(Path(args.work) / "archivio" / HEALTH, h)
        except Exception:                   # noqa: BLE001
            pass
        print(reason, flush=True)
        return 1


def _main(args) -> int:
    settings = load_settings()
    if args.check:
        return health.check_exit_code(args.work / "archivio" / HEALTH, settings, datetime.now(timezone.utc))
    today = args.date or new_york_today()
    if today != new_york_today() and not args.no_upload:
        print(f"Una run datata {today.isoformat()} (oggi a New York è {new_york_today().isoformat()}) scriverebbe nel "
              f"registro date di conoscenza non vere: si può fare solo con --no-upload.", flush=True)
        return 2
    if args.skip_if_done and _already_done(today, args.work, settings):
        print(f"La run del {today.isoformat()} è già completa nella Release: niente da fare.", flush=True)
        return 0
    if args.skip_if_ran and _already_done(today, args.work, settings, even_with_critical=True):
        print(f"La run del {today.isoformat()} è già nella Release: niente da fare (un critico lo ritenta la riserva "
              f"delle 11:20 UTC).", flush=True)
        return 0
    h = run(work=args.work, today=today, force_full=args.full, upload=not args.no_upload, release_run=release._run,
            bootstrap=args.bootstrap)
    failed = [sid for sid, e in h.get("series", {}).items() if not e["ok"]]
    print(f"Run del {today.isoformat()}: {len(h.get('series', {}))} serie, {len(failed)} non aggiornate; "
          f"problemi critici: {'; '.join(h['critical']) or 'nessuno'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
