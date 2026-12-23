"""The archive on disk (design §10.1): observations/<id>.parquet (the log), current/ (latest versions), and the tar
that travels to the Release. Layout: observations/, current/, catalog.parquet, health.json, coverage.json."""
from __future__ import annotations

import tarfile
from pathlib import Path

import pandas as pd

from mda.archive.log import empty_log, normalize_log


def write_log(log: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    normalize_log(log).to_parquet(path, compression="zstd", index=False)


def read_log(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return empty_log()
    return normalize_log(pd.read_parquet(path))


def write_current(currents: dict[str, pd.Series], frequencies: dict[str, str], dir: Path) -> None:
    """current/<id>.parquet (period, value) for every series, and one wide table per frequency (D, W, M)."""
    dir = Path(dir)
    dir.mkdir(parents=True, exist_ok=True)
    by_freq: dict[str, dict[str, pd.Series]] = {}
    for series_id, s in currents.items():
        s = s.sort_index()
        pd.DataFrame({"period": pd.to_datetime(s.index).astype("datetime64[ns]"), "value": s.to_numpy(dtype="float64")}) \
            .to_parquet(dir / f"{series_id}.parquet", compression="zstd", index=False)
        by_freq.setdefault(frequencies[series_id], {})[series_id] = s.rename(series_id)
    for freq, members in by_freq.items():
        wide = pd.concat(members.values(), axis=1, sort=True).copy()      # one block: no fragmentation past 100 columns
        wide.index = pd.DatetimeIndex(wide.index, name="period")
        wide.reset_index().to_parquet(dir / f"{freq}.parquet", compression="zstd", index=False)


def read_current(dir: Path, series_id: str) -> pd.Series:
    path = Path(dir) / f"{series_id}.parquet"
    if not path.exists():
        return pd.Series(dtype="float64", name=series_id)
    df = pd.read_parquet(path)
    return pd.Series(df["value"].to_numpy(dtype="float64"),
                     index=pd.DatetimeIndex(pd.to_datetime(df["period"]).astype("datetime64[ns]"), name="period"),
                     name=series_id)


def pack(src_dir: Path, tar_path: Path) -> None:
    """Uncompressed tar of everything under src_dir (Parquet is already compressed), in a stable order."""
    src_dir, tar_path = Path(src_dir), Path(tar_path)
    files = sorted(p for p in src_dir.rglob("*") if p.is_file() and p.resolve() != tar_path.resolve())
    with tarfile.open(tar_path, "w") as tar:
        for p in files:
            tar.add(p, arcname=p.relative_to(src_dir).as_posix())


def unpack(tar_path: Path, dest: Path) -> None:
    """Extract the archive; a member that would land outside dest, or that is a link, is refused."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    with tarfile.open(tar_path, "r") as tar:
        members = tar.getmembers()
        for m in members:
            target = (root / m.name).resolve()
            if m.issym() or m.islnk() or not (target == root or root in target.parents):
                raise ValueError(f"archivio non valido: percorso non ammesso {m.name!r}")
        tar.extractall(dest, members=members, filter="data")
