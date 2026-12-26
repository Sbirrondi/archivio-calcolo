"""strumenti.xlsx and the strumenti/ files of csv.zip (phase 5f): the summary of the instruments (one row per row of
the register), every listing, the closes, the total return and the distributions. The words come from
config/testi_strumenti.toml [strumenti]; written in openpyxl's write-only mode like dati_storici.xlsx. The app puts the
same sheets in the workbook of the series (add_sheets)."""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell

from mda.export.numbers import clean
from mda.export.sheets import DATE_WIDTH, LINE_WIDTH, NUMBER_WIDTH, bold as _bold, fitting, set_widths, words
from mda.instruments.summary import COLUMNS, Tables

SHEETS = ["Strumenti", "Quotazioni", "Prezzi", "Rendimento totale", "Distribuzioni"]
DATE_COLUMNS = ("data_lancio", "prezzi_dal", "prezzi_al", "confronto_dal", "confronto_al")
FORMATS = {"ter_pct": "0.00", "rendimento_annuo_strumento_pct": "0.00", "rendimento_annuo_indice_pct": "0.00",
           "differenza_annua_pct": "0.00", "tracking_error_pct": "0.00", "correlazione": "0.000"}
DATE_FORMAT = "dd/mm/yyyy"
CSV_README = ("strumenti/: strumenti.csv (uno per riga del registro: anagrafica, quotazione e confronto con la serie), "
              "quotazioni.csv (tutte le quotazioni di ogni strumento), prezzi.csv (chiusure, una colonna per ISIN), "
              "rendimento_totale.csv (chiusure con le distribuzioni reinvestite, una colonna per ISIN), "
              "distribuzioni.csv (proventi per quota alla data di stacco). strumenti.xlsx descrive le colonne.")


def _missing(value) -> bool:
    return value is None or (not isinstance(value, str) and pd.isna(value))


def _date(ws, value):
    cell = WriteOnlyCell(ws, value=None if _missing(value) else pd.Timestamp(value).to_pydatetime())
    cell.number_format = DATE_FORMAT
    return cell


def _yes_no(value) -> str | None:
    return None if _missing(value) else "Sì" if bool(value) else "No"


def _cell(ws, column: str, value):
    if column in DATE_COLUMNS:
        return _date(ws, value)
    if column == "stesso_indice":
        return _yes_no(value)
    if _missing(value):
        return None
    if column in FORMATS:
        cell = WriteOnlyCell(ws, value=float(value))
        cell.number_format = FORMATS[column]
        return cell
    if isinstance(value, (bool, str)):
        return value
    return int(value) if float(value).is_integer() and column in ("prezzi", "distribuzioni", "mesi") else value


def _written(table: pd.DataFrame, columns=None) -> pd.DataFrame:
    """The table with its numbers as the files write them (mda.export.numbers)."""
    columns = [c for c in table.columns if c != "data"] if columns is None else list(columns)
    return table.assign(**{c: clean(table[c]) for c in columns}) if columns else table


def title(texts: dict) -> str:
    return texts.get("strumenti", {}).get("titolo", "Strumenti operativi")


def readme_lines(texts: dict) -> list[str]:
    """What the sheets hold, in words."""
    return list(texts.get("strumenti", {}).get("leggimi", []))


def add_sheets(wb, t: Tables, texts: dict) -> None:
    """The five sheets of the instruments (SHEETS), at the end of a write-only workbook."""
    labels = texts.get("strumenti", {}).get("colonne", {})
    names = dict(zip(t.summary["isin"], t.summary["nome"]))
    listing = {r.isin: (r.quotazione, r.valuta_quotazione) for r in t.summary.itertuples(index=False)}

    ws = wb.create_sheet("Strumenti")
    ws.freeze_panes = "A2"
    header = [labels.get(c, c) for c in COLUMNS]
    set_widths(ws, [DATE_WIDTH if c in DATE_COLUMNS else fitting(h, [] if c in FORMATS else t.summary[c])
                    for c, h in zip(COLUMNS, header)])
    ws.append([_bold(ws, h) for h in header])
    for row in _written(t.summary[COLUMNS], FORMATS).itertuples(index=False):
        ws.append([_cell(ws, c, v) for c, v in zip(COLUMNS, row)])

    ws = wb.create_sheet("Quotazioni")
    ws.freeze_panes = "A2"
    longest = fitting("Strumento", names.values())
    set_widths(ws, [fitting("ISIN", t.listings["isin"]), longest, fitting("Borsa", t.listings["borsa"]), 10, 10])
    ws.append([_bold(ws, c) for c in ("ISIN", "Strumento", "Borsa", "Valuta", "Ticker")])
    for r in t.listings.itertuples(index=False):
        ws.append([r.isin, names.get(r.isin), r.borsa, r.valuta, None if _missing(r.ticker) else r.ticker])

    for title, table in (("Prezzi", _written(t.prices)), ("Rendimento totale", _written(t.total_returns))):
        ws = wb.create_sheet(title)
        ws.freeze_panes = "B4"
        isins = [c for c in table.columns if c != "data"]
        set_widths(ws, [DATE_WIDTH] + [NUMBER_WIDTH] * len(isins))
        ws.append([_bold(ws, "ISIN")] + [_bold(ws, i) for i in isins])
        ws.append([_bold(ws, "Strumento")] + [words(ws, names.get(i)) for i in isins])
        ws.append([_bold(ws, "Quotazione")] + [f"{listing[i][0]} ({listing[i][1]})" if i in listing else None
                                               for i in isins])
        for row in table.itertuples(index=False):
            ws.append([_date(ws, row[0])] + [None if _missing(v) else float(v) for v in row[1:]])

    ws = wb.create_sheet("Distribuzioni")
    ws.freeze_panes = "A2"
    set_widths(ws, [fitting("ISIN", t.distributions["isin"]), longest, DATE_WIDTH, NUMBER_WIDTH, 10])
    ws.append([_bold(ws, c) for c in ("ISIN", "Strumento", "Data di stacco", "Importo per quota", "Valuta")])
    for r in _written(t.distributions, ["importo"]).itertuples(index=False):
        ws.append([r.isin, names.get(r.isin), _date(ws, r.data), float(r.importo), listing.get(r.isin, (None, None))[1]])


def xlsx(t: Tables, path: Path, *, generated_at: str, texts: dict, notes: tuple[str, ...] = ()) -> None:
    """The workbook of the instruments alone; `notes` go under the date of the file (its period)."""
    wb = Workbook(write_only=True)
    ws = wb.create_sheet("Leggimi")
    ws.column_dimensions["A"].width = LINE_WIDTH
    ws.append([_bold(ws, title(texts))])
    for line in ["", f"Generato il: {generated_at}", *notes, "", *readme_lines(texts)]:
        ws.append([words(ws, line)])
    add_sheets(wb, t, texts)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def _csv(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False, lineterminator="\n")
    return buf.getvalue().encode("utf-8")


def _iso(values) -> pd.Series:
    return pd.to_datetime(pd.Series(values)).dt.strftime("%Y-%m-%d")


def csv_files(t: Tables) -> dict[str, bytes]:
    """The strumenti/ files of csv.zip: UTF-8, comma separator, decimal point, ISO dates."""
    summary = _written(t.summary[COLUMNS], FORMATS)
    summary["stesso_indice"] = summary["stesso_indice"].map(lambda v: None if _missing(v) else "sì" if v else "no")

    def dated(table: pd.DataFrame, columns=None) -> bytes:
        return _csv(_written(table, columns).assign(data=_iso(table["data"]).to_numpy()))
    return {"strumenti/strumenti.csv": _csv(summary), "strumenti/quotazioni.csv": _csv(t.listings),
            "strumenti/prezzi.csv": dated(t.prices), "strumenti/rendimento_totale.csv": dated(t.total_returns),
            "strumenti/distribuzioni.csv": dated(t.distributions, ["importo"])}
