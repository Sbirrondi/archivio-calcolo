"""The Python access to the archive (design §10.4): download it from the Release, then read series as they are now
or as they were known on a day. Names in English, like the rest of the code."""
from __future__ import annotations

import json
import os
import shutil
from dataclasses import fields
from pathlib import Path

import pandas as pd
import requests

from mda import exclusions, pit
from mda.archive import manifest, release, store
from mda.config import SeriesSpec

DEFAULT_REPO = "Sbirrondi/market-data-archive"
DEFAULT_TAG = "archivio"
NAMES = ["manifest.json", "archivio.tar"]


class ArchiveMismatch(RuntimeError):
    """The archive does not match its manifest: an upload is in progress."""


class ReleaseAccessError(RuntimeError):
    """GitHub refused the Release (status 401, 403 or 404 with a token: expired, or without access to the
    repository)."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _home() -> Path:
    return Path(os.environ.get("MDA_HOME", Path.home() / ".mda"))


def _root(path: Path | None) -> Path:
    if path is not None:
        return Path(path)
    return Path(os.environ.get("MDA_DATA", _home() / "archivio"))


def catalog_frame(specs: list[SeriesSpec]) -> pd.DataFrame:
    """The catalog as a table (catalog.parquet in the archive): one row per series, first candidate as source, the
    excluded periods (D39) as JSON."""
    scalar = [f.name for f in fields(SeriesSpec) if f.name not in ("items", "candidates", "exclude")]
    rows = []
    for s in specs:
        row = {name: getattr(s, name) for name in scalar}
        row["items"] = ", ".join(s.items)
        row["source"], row["code"] = s.candidates[0].source, s.candidates[0].code
        row["exclude"] = exclusions.to_json(s.exclude)
        rows.append(row)
    return pd.DataFrame(rows)


def catalog(path: Path | None = None) -> pd.DataFrame:
    return pd.read_parquet(_root(path) / "catalog.parquet")


def _row(cat: pd.DataFrame, series_id: str) -> pd.Series:
    match = cat[cat["id"] == series_id]
    if match.empty:
        raise KeyError(f"serie sconosciuta: {series_id}")
    return match.iloc[0]


def _rules(row: pd.Series):
    """The excluded periods of a catalog row; an archive written before D39 has none."""
    return exclusions.from_json(row.get("exclude"))


def vintages(series: str, path: Path | None = None) -> pd.DataFrame:
    """Every version of every period, without the periods wrong at the source (D39)."""
    root = _root(path)
    row = _row(catalog(root), series)
    return exclusions.drop_log(store.read_log(root / "observations" / f"{series}.parquet"), _rules(row))


def release_dates(series: str, path: Path | None = None) -> pd.DataFrame:
    return pit.release_dates(vintages(series, path))


def load(series: str | list[str], as_of=None, start=None, end=None, strict: bool = False,
         path: Path | None = None) -> pd.DataFrame:
    """Series in their original frequency, one column each, on the union of their dates (never filled).
    as_of=None gives the current version; a date gives the values known that day (design §7.1-§7.2)."""
    root = _root(path)
    cat = catalog(root)
    ids = [series] if isinstance(series, str) else list(series)
    columns = []
    for sid in ids:
        row = _row(cat, sid)
        rules = _rules(row)
        log = exclusions.drop_log(store.read_log(root / "observations" / f"{sid}.parquet"), rules)
        if as_of is None:
            current = store.read_current(root / "current", sid)
            values = current if row["pit_policy"] == "prima_pubblicazione" and not current.empty else pit.as_of(log, None)
        else:
            rte = row["release_time_et"]          # read back from Parquet an empty value can be None or NaN
            values = pit.as_of(log, as_of, strict=strict, release_time_et=rte if isinstance(rte, str) and rte else None)
        columns.append(exclusions.drop(values, rules).rename(sid))
    df = pd.concat(columns, axis=1, sort=True)
    df.index = pd.DatetimeIndex(df.index, name="period")
    if start is not None:
        df = df[df.index >= pd.Timestamp(start)]
    if end is not None:
        df = df[df.index <= pd.Timestamp(end)]
    return df[ids]


def _rest_download(repo: str, tag: str, dest: Path, http_get, token: str | None = None) -> None:
    token = token or os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if not token:
        raise RuntimeError("serve la GitHub CLI (gh) oppure la variabile GITHUB_TOKEN per scaricare l'archivio")
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
    resp = http_get(f"https://api.github.com/repos/{repo}/releases/tags/{tag}", headers=headers, timeout=60)
    if resp.status_code in (401, 403, 404):
        raise ReleaseAccessError(resp.status_code, f"Release {tag} non accessibile (HTTP {resp.status_code})")
    if resp.status_code != 200:
        raise RuntimeError(f"Release {tag} non trovata (HTTP {resp.status_code})")
    assets = {a["name"]: a["url"] for a in resp.json().get("assets", [])}
    for name in NAMES:
        if name not in assets:
            raise RuntimeError(f"la Release {tag} non ha il file {name}")
        data = http_get(assets[name], headers={**headers, "Accept": "application/octet-stream"}, timeout=600)
        if data.status_code != 200:
            raise RuntimeError(f"file {name} della Release {tag} non scaricato (HTTP {data.status_code})")
        (dest / name).write_bytes(data.content)


def download(dest: Path | None = None, *, repo: str = DEFAULT_REPO, tag: str = DEFAULT_TAG, run=None,
             http_get=None, token: str | None = None) -> Path:
    """Download the latest archive, check it against its manifest and extract it into dest/archivio. With a token
    (the app on Streamlit Community Cloud) always through the REST API, never through the GitHub CLI."""
    dest = Path(dest) if dest is not None else _home()
    tmp = dest / ".download"
    tmp.mkdir(parents=True, exist_ok=True)
    if token is None and (run is not None or shutil.which("gh")):
        if not release.download(tag, NAMES, tmp, repo=repo, run=run or release._run):
            raise RuntimeError(f"Release {tag} non trovata su {repo}")
    else:
        _rest_download(repo, tag, tmp, http_get or requests.get, token)
    man = json.loads((tmp / "manifest.json").read_text(encoding="utf-8"))
    if manifest.verify(man, tmp, ["archivio.tar"]):
        raise ArchiveMismatch("caricamento in corso: riprova tra qualche minuto")
    target, fresh = dest / "archivio", dest / "archivio.nuovo"
    if fresh.exists():
        shutil.rmtree(fresh)
    store.unpack(tmp / "archivio.tar", fresh)
    if target.exists():
        shutil.rmtree(target)
    fresh.rename(target)
    return target
