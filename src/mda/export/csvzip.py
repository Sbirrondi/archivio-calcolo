"""csv.zip (design §10.3): UTF-8, comma separator, decimal point, ISO dates."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd

from mda.export.common import catalog_table, readme_lines


def _csv(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False, lineterminator="\n")
    return buf.getvalue().encode("utf-8")


def _iso(series) -> pd.Series:
    return pd.to_datetime(pd.Series(series)).dt.strftime("%Y-%m-%d")


def build(specs, logs: dict[str, pd.DataFrame], currents: dict[str, pd.Series], path: Path, *, generated_at: str,
          review: frozenset[str] | set[str] = frozenset(), extra: dict[str, bytes] | None = None,
          extra_readme: tuple[str, ...] = ()) -> None:
    """extra: more files (name in the zip -> content), e.g. the instruments' (phase 5f), each with a line in
    LEGGIMI.txt from extra_readme."""
    data_asof = max((pd.Timestamp(c.index.max()) for c in currents.values() if not c.empty), default=None)
    readme = readme_lines(generated_at, data_asof.date().isoformat() if data_asof is not None else "—")
    readme += ["", "Formato dei CSV: UTF-8, separatore virgola, punto decimale, date AAAA-MM-GG.",
               "serie/<id>.csv: periodo, valore (ultima versione). vintage/<id>.csv: periodo, valore, noto_dal, qualita, "
               "fonte (tutte le righe del registro)."]
    readme += list(extra_readme)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("LEGGIMI.txt", "\n".join(readme) + "\n")
        z.writestr("catalogo.csv", _csv(catalog_table(specs, logs, currents, review)))
        for s in specs:
            cur = currents.get(s.id)
            if cur is not None and not cur.empty:
                z.writestr(f"serie/{s.id}.csv", _csv(pd.DataFrame({"periodo": _iso(cur.index).to_numpy(),
                                                                    "valore": cur.to_numpy()})))
            log = logs.get(s.id)
            if log is not None and not log.empty:
                z.writestr(f"vintage/{s.id}.csv", _csv(pd.DataFrame({
                    "periodo": _iso(log["period"]).to_numpy(), "valore": log["value"].to_numpy(),
                    "noto_dal": _iso(log["known_from"]).to_numpy(), "qualita": log["pit"].to_numpy(),
                    "fonte": log["source"].to_numpy()})))
        for name, content in (extra or {}).items():
            z.writestr(name, content)
