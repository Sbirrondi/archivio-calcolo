"""dati_storici.xlsx (design §10.2), written in openpyxl's write-only mode: the vintage sheet can hold a million rows."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell

from mda.export.common import CATALOG_COLUMNS, RELEASE_PIT_MODES, catalog_table, readme_lines
from mda.export.sheets import DATE_WIDTH, LINE_WIDTH, NUMBER_WIDTH, bold as _bold, fitting, set_widths, words
from mda.pit import release_dates

SHEETS = ["Leggimi", "Catalogo", "Finanziarie_G", "Macro_G", "Macro_S", "Macro_M", "Controlli_G", "Controlli_S",
          "Controlli_M", "Date_pubblicazione", "Vintage"]
FREQ_SUFFIX = {"D": "G", "W": "S", "M": "M"}
DATE_FORMAT = "dd/mm/yyyy"


def _date(ws, value):
    cell = WriteOnlyCell(ws, value=None if value is None or pd.isna(value) else pd.Timestamp(value).to_pydatetime())
    cell.number_format = DATE_FORMAT
    return cell


def _num(value):
    return None if value is None or pd.isna(value) else float(value)


def _sheet_of(spec) -> str:
    suffix = FREQ_SUFFIX[spec.frequency]
    if spec.group == "finanziaria" and spec.role == "voce":
        return f"Finanziarie_{suffix}"
    if spec.group == "macro":
        return f"Macro_{suffix}"
    return f"Controlli_{suffix}"


def _wide(wb, title: str, members: list, currents: dict[str, pd.Series]) -> None:
    ws = wb.create_sheet(title)
    ws.freeze_panes = "B4"
    set_widths(ws, [DATE_WIDTH] + [NUMBER_WIDTH] * len(members))
    for row_label, values in (("N.", [", ".join(s.items) for s in members]), ("Voce", [s.name for s in members]),
                              ("id", [s.id for s in members])):
        ws.append([_bold(ws, row_label)] + [_bold(ws, v) for v in values])
    table = pd.concat([currents[s.id].rename(s.id) for s in members], axis=1, sort=True)
    for day, row in zip(table.index, table.itertuples(index=False)):
        ws.append([_date(ws, day)] + [_num(v) for v in row])


def build(specs, logs: dict[str, pd.DataFrame], currents: dict[str, pd.Series], path: Path, *, generated_at: str,
          data_asof: str, row_limit: int = 1_048_576, review: frozenset[str] | set[str] = frozenset()) -> None:
    wb = Workbook(write_only=True)

    ws = wb.create_sheet("Leggimi")
    ws.column_dimensions["A"].width = LINE_WIDTH
    for i, line in enumerate(readme_lines(generated_at, data_asof)):
        ws.append([_bold(ws, line) if i == 0 else words(ws, line)])

    ws = wb.create_sheet("Catalogo")
    ws.freeze_panes = "A2"
    table = catalog_table(specs, logs, currents, review)
    set_widths(ws, [fitting(name, table[name]) for name in CATALOG_COLUMNS])
    ws.append([_bold(ws, c) for c in CATALOG_COLUMNS])
    for row in table.itertuples(index=False):
        ws.append([None if (isinstance(v, float) and pd.isna(v)) else v for v in row])

    with_data = [s for s in specs if s.id in currents and not currents[s.id].empty]
    for title in SHEETS[2:9]:
        members = [s for s in with_data if _sheet_of(s) == title]
        if members:
            _wide(wb, title, members, currents)

    release_specs = [s for s in specs if s.pit_mode in RELEASE_PIT_MODES and s.id in logs and not logs[s.id].empty]
    ws = wb.create_sheet("Date_pubblicazione")
    ws.freeze_panes = "A3"
    ws.append(["Prima pubblicazione di ogni periodo, con la qualità della data (foglio Leggimi)."])
    ws.append([_bold(ws, c) for c in ["id", "periodo", "data_pubblicazione", "qualita", "valore_prima_pubblicazione",
                                       "valore_attuale"]])
    for s in release_specs:
        rd = release_dates(logs[s.id])
        cur = currents.get(s.id, pd.Series(dtype="float64"))
        for p, rel, pit, first in zip(rd["period"], rd["release_date"], rd["pit"], rd["first_value"]):
            ws.append([s.id, _date(ws, p), _date(ws, rel), pit, _num(first), _num(cur.get(p))])

    ws = wb.create_sheet("Vintage")
    ws.freeze_panes = "A3"
    budget = row_limit - 2
    included, excluded = [], []
    for s in release_specs:
        n = len(logs[s.id])
        if n <= budget:
            included.append(s)
            budget -= n
        else:
            excluded.append(s.id)
    note = "Tutte le revisioni delle serie macro."
    if excluded:
        note += f" Serie escluse per il limite di righe di Excel (sono in csv.zip): {', '.join(excluded)}."
    ws.append([note])
    ws.append([_bold(ws, c) for c in ["id", "periodo", "valore", "noto_dal", "qualita", "fonte"]])
    for s in included:
        log = logs[s.id]
        for p, v, k, pit, src in zip(log["period"], log["value"], log["known_from"], log["pit"], log["source"]):
            ws.append([s.id, _date(ws, p), _num(v), _date(ws, k), pit, src])

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
