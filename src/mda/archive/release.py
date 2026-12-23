"""GitHub Release with `gh` (design §10.1): the rolling `archivio` and the monthly immutable snapshots."""
from __future__ import annotations

import subprocess
import time
from pathlib import Path


class ReleaseError(RuntimeError):
    """`gh` failed for a reason other than a missing release."""


def _run(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(args, capture_output=True, text=True)


def _output(proc) -> str:
    return f"{proc.stdout or ''}\n{proc.stderr or ''}".strip()


def _missing(proc) -> bool:
    """Only gh's own words for a missing release or missing assets: a bare HTTP 404 (a token without access, a
    glitch) is an error, never a reason to believe the archive does not exist."""
    text = _output(proc).lower()
    return "release not found" in text or "no assets match" in text


def _exists(tag: str, repo: str, run) -> bool:
    proc = run(["gh", "release", "view", tag, "--repo", repo])
    if proc.returncode == 0:
        return True
    if _missing(proc):
        return False
    raise ReleaseError(f"gh release view {tag}: {_output(proc)}")


def exists(tag: str, *, repo: str, run=_run) -> bool:
    """True if the release exists, False if it does not; any other `gh` failure raises ReleaseError."""
    return _exists(tag, repo, run)


def download(tag: str, names: list[str], dest: Path, *, repo: str, run=_run) -> bool:
    """Download the named assets into dest. False if the release (or the assets) does not exist."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    args = ["gh", "release", "download", tag, "--repo", repo, "--dir", str(dest), "--clobber"]
    for name in names:
        args += ["--pattern", name]
    proc = run(args)
    if proc.returncode != 0:
        if _missing(proc):
            return False
        raise ReleaseError(f"gh release download {tag}: {_output(proc)}")
    return all((dest / name).exists() for name in names)


def upload(tag: str, paths: list[Path], *, repo: str, title: str, notes: str, run=_run, attempts: int = 1,
           pause: float = 0, sleep=time.sleep) -> None:
    """Create the release if it is missing, then upload the files one by one in the given order (replacing assets).
    Each file is tried up to `attempts` times, `pause` seconds apart: `--clobber` deletes the old asset before the
    upload, so a failed upload leaves the asset missing until a retry succeeds."""
    if not _exists(tag, repo, run):
        proc = run(["gh", "release", "create", tag, "--repo", repo, "--title", title, "--notes", notes])
        if proc.returncode != 0:
            raise ReleaseError(f"gh release create {tag}: {_output(proc)}")
    for path in paths:
        for attempt in range(1, attempts + 1):
            proc = run(["gh", "release", "upload", tag, str(path), "--repo", repo, "--clobber"])
            if proc.returncode == 0:
                break
            if attempt == attempts:
                raise ReleaseError(f"gh release upload {tag} {Path(path).name}: {_output(proc)}")
            sleep(pause)


def ensure_snapshot(tag: str, paths: list[Path], *, repo: str, run=_run) -> bool:
    """Create the immutable release `tag` with the files if it does not exist yet; True if it was created."""
    if _exists(tag, repo, run):
        return False
    proc = run(["gh", "release", "create", tag, *[str(p) for p in paths], "--repo", repo, "--title", tag,
                "--notes", "Fotografia mensile immutabile dell'archivio dati storici."])
    if proc.returncode != 0:
        raise ReleaseError(f"gh release create {tag}: {_output(proc)}")
    return True
