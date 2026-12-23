"""The register of the operational instruments (config/etf.toml): for each index of the archive, the ETFs and ETCs
that follow it, with the listing whose prices the archive keeps. Everything else about them (name, issuer, index,
TER, replication, distribution, currencies, dates) is read from justETF by the code, never written here."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

from mda.config import ROOT
from mda.instruments.justetf import ISIN_RE

REGISTRY_PATH = ROOT / "config" / "etf.toml"
TEXTS_PATH = ROOT / "config" / "testi_strumenti.toml"


@dataclass(frozen=True)
class Instrument:
    isin: str
    series: str              # the archive series of the index the instrument follows
    yahoo: str               # the Yahoo symbol of the listing whose prices and distributions the archive keeps
    same_index: bool = True  # False: the instrument follows a close index, not the series' own (always declared)


def isin_ok(isin: str) -> bool:
    """ISO 6166: two letters, nine letters or digits, a check digit (Luhn over the letters written as 10-35)."""
    if not isinstance(isin, str) or not ISIN_RE.match(isin):
        return False
    digits = "".join(str(int(c, 36)) for c in isin[:-1])
    total = 0
    for i, d in enumerate(reversed(digits)):
        n = int(d) * (2 if i % 2 == 0 else 1)
        total += n // 10 + n % 10
    return (10 - total % 10) % 10 == int(isin[-1])


def load_texts(path: Path = TEXTS_PATH) -> dict:
    """The words of the instruments (columns, translations, readme), under the key «strumenti»."""
    return tomllib.loads(Path(path).read_text(encoding="utf-8"))


def load_registry(path: Path = REGISTRY_PATH) -> list[Instrument]:
    path = Path(path)
    if not path.exists():
        return []
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    return [Instrument(str(e.get("isin", "")), str(e.get("series", "")), str(e.get("yahoo", "")),
                       bool(e.get("same_index", True))) for e in data.get("etf", [])]


def validate_registry(instruments: list[Instrument], specs) -> list[str]:
    """Problems of the register, one line each: an invalid ISIN, the same ISIN twice for one series or with two
    listings, a series that is not an item of the archive, a missing Yahoo symbol. One instrument may serve two items
    (the UCITS twin of HYG is F16 and the substitute of F59), always with one listing."""
    by_id = {s.id: s for s in specs}
    errors, pairs, listing = [], set(), {}
    for inst in instruments:
        if (inst.isin, inst.series) in pairs:
            errors.append(f"ISIN ripetuto per la stessa serie: {inst.isin} ({inst.series})")
            continue
        pairs.add((inst.isin, inst.series))
        if not isin_ok(inst.isin):
            errors.append(f"ISIN non valido: {inst.isin!r}")
            continue
        spec = by_id.get(inst.series)
        if spec is None:
            errors.append(f"serie inesistente nel catalogo: {inst.series!r} ({inst.isin})")
        elif spec.role != "voce":
            errors.append(f"la serie {inst.series} non è una voce dell'archivio ({inst.isin})")
        if not inst.yahoo.strip():
            errors.append(f"simbolo Yahoo mancante: {inst.isin}")
        elif listing.setdefault(inst.isin, inst.yahoo) != inst.yahoo:
            errors.append(f"ISIN con due quotazioni: {inst.isin} ({listing[inst.isin]}, {inst.yahoo})")
    return errors
