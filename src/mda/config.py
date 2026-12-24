"""Settings and catalog of the archive: config/settings.toml and config/catalog.toml (design §6, §14)."""
from __future__ import annotations

import re
import tomllib
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
SETTINGS_PATH = ROOT / "config" / "settings.toml"
CATALOG_PATH = ROOT / "config" / "catalog.toml"

ITEMS = tuple(f"F{i:02d}" for i in range(1, 76)) + tuple(f"M{i:02d}" for i in range(1, 47))   # D48: F33-F75 e M25-M46 dalla seconda richiesta
SETTINGS_SECTIONS = ("archive", "fred", "market", "http", "health", "probe", "report", "calendar", "nightly",
                     "synth", "validation", "delivery", "app", "instruments")

ALLOWED = {
    "group": ("finanziaria", "macro", "controllo"),
    "role": ("voce", "controllo", "estensione", "variante", "base"),
    "frequency": ("D", "W", "M"),
    "calendar": ("nyse", "weekday", "source"),
    "value_kind": ("livello", "valore"),
    "pit_mode": ("alfred", "mercato", "osservato", "vintage_fonte", "derivata"),
    "pit_policy": ("completa", "prima_pubblicazione"),
    "expected_type": ("E", "P", "R", "Z", "N"),
}
SOURCES = ("fred", "yahoo", "msci", "file", "philly_ads", "transform", "synth", "dbnomics", "oecd", "aqr", "pmi", "lei",
           "pending")
_TIME = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


@dataclass(frozen=True)
class Candidate:
    source: str
    code: str
    options: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Exclusion:
    """Periods of a series wrong at the source (D39): they stay in the log and leave every view, start and end
    included. With `withdrawals` only the withdrawals are wrong (D70): the views leave those rows out, so the value the
    source had published stays."""
    start: date
    end: date
    reason: str
    withdrawals: bool = False


@dataclass(frozen=True)
class SeriesSpec:
    id: str
    items: tuple[str, ...]
    name: str
    group: str
    role: str
    of: str | None
    frequency: str
    unit: str
    currency: str
    return_variant: str
    calendar: str
    value_kind: str
    pit_mode: str
    pit_policy: str
    release_lag_days: int
    release_time_et: str | None
    max_age_days: int
    expected_type: str
    phase: int
    candidates: tuple[Candidate, ...]
    note: str = ""
    exclude: tuple[Exclusion, ...] = ()


@dataclass(frozen=True)
class Settings:
    archive: SimpleNamespace
    fred: SimpleNamespace
    market: SimpleNamespace
    http: SimpleNamespace
    health: SimpleNamespace
    probe: SimpleNamespace
    report: SimpleNamespace
    calendar: SimpleNamespace
    nightly: SimpleNamespace
    synth: SimpleNamespace
    validation: SimpleNamespace
    delivery: SimpleNamespace
    app: SimpleNamespace
    instruments: SimpleNamespace


def load_settings(path: Path = SETTINGS_PATH) -> Settings:
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    missing = [s for s in SETTINGS_SECTIONS if s not in data]
    if missing:
        raise ValueError(f"settings.toml: sezioni mancanti: {', '.join(missing)}")
    return Settings(**{s: SimpleNamespace(**data[s]) for s in SETTINGS_SECTIONS})


def _spec(raw: dict) -> SeriesSpec:
    candidates = tuple(Candidate(c["source"], str(c.get("code", "")), dict(c.get("options", {})))
                       for c in raw.get("candidates", []))
    return SeriesSpec(
        id=raw["id"], items=tuple(raw.get("items", [])), name=raw["name"], group=raw["group"],
        role=raw["role"], of=raw.get("of") or None, frequency=raw["frequency"], unit=raw["unit"],
        currency=raw.get("currency", ""), return_variant=raw.get("return_variant", ""),
        calendar=raw["calendar"], value_kind=raw["value_kind"], pit_mode=raw["pit_mode"],
        pit_policy=raw["pit_policy"], release_lag_days=int(raw["release_lag_days"]),
        release_time_et=raw.get("release_time_et") or None, max_age_days=int(raw["max_age_days"]),
        expected_type=raw["expected_type"], phase=int(raw["phase"]), candidates=candidates,
        note=raw.get("note", ""),
        exclude=tuple(Exclusion(_day(e["dal"]), _day(e["al"]), str(e.get("motivo", "")).strip(),
                                bool(e.get("solo_ritiri", False))) for e in raw.get("exclude", [])))


def _day(value) -> date:
    """A day of the catalog: a TOML date (or date-time, of which the day counts) or an ISO string."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


def load_catalog(path: Path = CATALOG_PATH) -> list[SeriesSpec]:
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    return [_spec(raw) for raw in data.get("series", [])]


def validate_catalog(specs: list[SeriesSpec], *, require_items: bool = True) -> list[str]:
    """Problems of the catalog, in Italian; an empty list means it is valid. With require_items False, items
    left uncovered or covered twice are not problems (the nightly run works on whatever the catalog holds)."""
    errors: list[str] = []
    ids = Counter(s.id for s in specs)
    errors += [f"id duplicato: {i}" for i, n in ids.items() if n > 1]
    known = set(ids)

    covered: dict[str, list[str]] = {}
    for s in specs:
        for name, allowed in ALLOWED.items():
            value = getattr(s, name)
            if value not in allowed:
                errors.append(f"{s.id}: valore non ammesso per {name}: {value!r}")
        if s.role == "voce":
            if not s.items:
                errors.append(f"{s.id}: una serie con role = voce deve avere almeno una voce (items)")
            for item in s.items:
                if item not in ITEMS:
                    errors.append(f"{s.id}: voce sconosciuta: {item}")
                covered.setdefault(item, []).append(s.id)
        else:
            if s.items:
                errors.append(f"{s.id}: solo le serie con role = voce hanno items")
            if not s.of:
                errors.append(f"{s.id}: una serie {s.role} deve indicare la voce a cui si riferisce (of)")
        if s.of and s.of not in known:
            errors.append(f"{s.id}: of inesistente: {s.of}")
        if not s.candidates:
            errors.append(f"{s.id}: serie senza candidati")
        for c in s.candidates:
            if c.source not in SOURCES:
                errors.append(f"{s.id}: fonte non ammessa: {c.source!r}")
            if c.source == "transform":
                for key in ("base", "minus") if c.code == "diff" else ("base",):
                    if c.options.get(key) not in known:
                        errors.append(f"{s.id}: trasformazione con serie di base inesistente: {c.options.get(key)!r}")
            if c.source == "msci" and c.options.get("currency", "USD") != s.currency:
                errors.append(f"{s.id}: valuta MSCI {c.options.get('currency', 'USD')} diversa dalla valuta della "
                              f"serie {s.currency}")
        if s.release_lag_days < 0:
            errors.append(f"{s.id}: release_lag_days negativo")
        if s.max_age_days <= 0:
            errors.append(f"{s.id}: max_age_days deve essere positivo")
        if not 1 <= s.phase <= 5:
            errors.append(f"{s.id}: phase deve essere tra 1 e 5")
        if s.release_time_et is not None and not _TIME.match(s.release_time_et):
            errors.append(f"{s.id}: release_time_et non è nel formato HH:MM: {s.release_time_et!r}")
        for rule in s.exclude:
            if rule.start > rule.end:
                errors.append(f"{s.id}: esclusione con dal dopo al")
            if not rule.reason.strip():
                errors.append(f"{s.id}: esclusione senza motivo")

    for item in ITEMS if require_items else ():
        owners = covered.get(item, [])
        if not owners:
            errors.append(f"voce mancante: {item}")
        elif len(owners) > 1:
            errors.append(f"voce ripetuta: {item} ({', '.join(owners)})")
    return errors
