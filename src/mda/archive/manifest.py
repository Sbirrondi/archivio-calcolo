"""The manifest of the archive (design §6.3.4, §10.1): for every file its sha256 and, for the observation files,
the source, URLs, download time, rows, first and last period. Readers check the tar against it."""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class ManifestEntry:
    file: str
    sha256: str
    rows: int | None
    first: str | None
    last: str | None
    source: str | None
    urls: list[str] = field(default_factory=list)
    downloaded_at: str | None = None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_id(entries: list[ManifestEntry]) -> str:
    """Identity of the archive's content: same files, same id, whatever the day (first 12 hex digits)."""
    lines = sorted(f"{e.file}:{e.sha256}" for e in entries)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()[:12]


def build(entries: list[ManifestEntry], generated_at: str) -> dict:
    return {"generated_at": generated_at, "snapshot_id": snapshot_id(entries), "files": [asdict(e) for e in entries]}


def verify(man: dict, dir: Path, files: list[str]) -> list[str]:
    """Problems with the named files against the manifest; an empty list means they match. A manifest that is not
    the expected structure is itself a problem, never an exception."""
    try:
        known = {f["file"]: f for f in man.get("files", [])}
    except (AttributeError, KeyError, TypeError):
        return ["manifest.json non valido"]
    problems = []
    for name in files:
        entry = known.get(name)
        path = Path(dir) / name
        if entry is None:
            problems.append(f"{name}: non è nel manifest")
        elif not path.exists():
            problems.append(f"{name}: file mancante")
        elif sha256_file(path) != entry.get("sha256"):
            problems.append(f"{name}: sha256 diverso dal manifest")
    return problems
