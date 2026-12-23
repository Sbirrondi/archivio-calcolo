"""health.json: the state of the last nightly run (design §11), and the --check that turns it into an exit code."""
from __future__ import annotations

import json
from dataclasses import asdict
from datetime import date, datetime, timezone
from pathlib import Path

from mda.http import redact


def new(run_at: str, today: date) -> dict:
    return {"run_at": run_at, "today": today.isoformat(), "ok": True, "series": {}, "modules": {}, "critical": [],
            "issues": [], "last_full": {}}


def record(h: dict, series_id: str, source_module: str | None, ok: bool, error: str | None = None, appended: int = 0,
           conflicts: int = 0, status: str | None = None) -> None:
    """One series of the night. source_module None: no source was asked (the series is not built yet, or it is a closed
    copy already in the log)."""
    h["series"][series_id] = {"module": source_module, "ok": bool(ok), "error": redact(error), "appended": int(appended),
                              "conflicts": int(conflicts),
                              "status": status or ("aggiornata" if ok else "fallita")}


def add_critical(h: dict, reason: str) -> None:
    h["critical"].append(reason)


def finish(h: dict, prev: dict | None, issues: list, settings) -> None:
    """Failure streaks per module, how many runs the day has had, the critical reasons and the overall ok. A streak
    counts nights: another run of the same day that fails again does not lengthen it."""
    prev = prev or {}
    prev_modules = prev.get("modules", {})
    same_day = prev.get("today") == h["today"]
    attempted = [e for e in h["series"].values() if e["module"] is not None]
    by_module: dict[str, list[dict]] = {}
    for entry in attempted:
        by_module.setdefault(entry["module"], []).append(entry)
    for module, entries in sorted(by_module.items()):
        failed = sum(not e["ok"] for e in entries)
        prev_streak = prev_modules.get(module, {}).get("fail_streak", 0)
        if failed < len(entries):
            streak = 0
        else:
            streak = max(prev_streak, 1) if same_day else prev_streak + 1
        h["modules"][module] = {"attempted": len(entries), "failed": failed, "fail_streak": streak}
        if streak >= settings.health.fail_nights_critical:
            add_critical(h, f"modulo {module}: fallito per {streak} notti di fila")
    if attempted and all(not e["ok"] for e in attempted):
        add_critical(h, "tutte le fonti fallite")
    h["runs"] = int(prev.get("runs", 1)) + 1 if same_day else 1
    h["last_full"] = {**prev.get("last_full", {}), **h.get("last_full", {})}
    h["issues"] = [asdict(i) for i in issues]
    h["ok"] = not h["critical"] and all(e["ok"] for e in h["series"].values()) \
        and not any(i.severity == "errore" for i in issues)


def refused_sources(h: dict, min_series: int) -> list[str]:
    """The sources with at least min_series series of which not one was read: the source refused the whole run (MSCI,
    HTTP 403, on 23/12/2026), so another run, later and on another machine, can still save the day."""
    return sorted(name for name, m in (h.get("modules") or {}).items()
                  if m.get("attempted", 0) >= min_series and m.get("failed") == m.get("attempted"))


def check_exit_code(path: Path, settings, now: datetime) -> int:
    """1 if health.json is missing, unreadable, older than max_health_age_hours or has critical reasons."""
    try:
        h = json.loads(Path(path).read_text(encoding="utf-8"))
        run_at = datetime.fromisoformat(h["run_at"].replace("Z", "+00:00"))
    except (OSError, ValueError, KeyError):
        return 1
    if run_at.tzinfo is None:
        run_at = run_at.replace(tzinfo=timezone.utc)
    if (now - run_at).total_seconds() > settings.health.max_health_age_hours * 3600:
        return 1
    return 1 if h.get("critical") else 0
