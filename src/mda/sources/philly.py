"""ADS Business Conditions Index of the Philadelphia Fed (design §7.5, policy prima_pubblicazione).

The log holds first releases, read every night from the workbook of all vintages (a zip with one xlsx: `Date` and
one ADS_INDEX_MMDDYY column per vintage, oldest first; 38 million cells, 1.5 GB of XML, read as a stream). The
current vintage comes from its own file. Both links carry a hash that changes, so they are read from the ADS page."""
from __future__ import annotations

import io
import re
import zipfile
from datetime import datetime
from html import unescape
from urllib.parse import urljoin
from xml.etree import ElementTree as ET

import pandas as pd

from mda.http import HttpError
from mda.model import FetchFailure, FetchResult
from mda.pit import assign_alfred_quality
from mda.sources.files import download, extract_series, read_table

DATE_FORMAT = "%Y:%m:%d"
HREF = re.compile(r"""href\s*=\s*["']([^"']+)["']""", re.IGNORECASE)
VINTAGE_HEADER = re.compile(r"^ADS_INDEX_(\d{6})$")
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
REL_ID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
ROW, VALUE, TEXT, SI = NS + "row", NS + "v", NS + "t", NS + "si"


def find_links(html: str, page: str, patterns: dict[str, str]) -> dict[str, str]:
    """For each name, the first link of the page whose absolute address matches the pattern."""
    hrefs = [urljoin(page, unescape(h.strip())) for h in HREF.findall(html)]
    found = {}
    for name, pattern in patterns.items():
        rx = re.compile(pattern, re.IGNORECASE)
        link = next((h for h in hrefs if rx.search(h)), None)
        if link is None:
            raise ValueError(f"nella pagina ADS manca il link del file {name} ({pattern})")
        found[name] = link
    return found


def parse_current(content: bytes) -> pd.DataFrame:
    """period, value of the current vintage (columns Date "AAAA:MM:GG" and ADS_Index)."""
    return extract_series(read_table(content, "xlsx"), "Date", "ADS_Index", DATE_FORMAT)


def _column(ref: str) -> int:
    n = 0
    for ch in ref:
        if not "A" <= ch <= "Z":
            break
        n = n * 26 + ord(ch) - 64
    return n


def _paths(z: zipfile.ZipFile) -> tuple[str, str | None]:
    """The first worksheet of the workbook and the shared strings, as paths inside the xlsx."""
    sheet_id = ET.fromstring(z.read("xl/workbook.xml")).find(f"{NS}sheets/{NS}sheet").get(REL_ID)
    sheet = strings = None
    for rel in ET.fromstring(z.read("xl/_rels/workbook.xml.rels")):
        target = rel.get("Target", "")
        path = target.lstrip("/") if target.startswith("/") else f"xl/{target}"
        if rel.get("Id") == sheet_id:
            sheet = path
        elif rel.get("Type", "").endswith("/sharedStrings"):
            strings = path
    if sheet is None:
        raise ValueError("nel file dei vintage ADS manca il foglio")
    return sheet, strings


def _shared_strings(z: zipfile.ZipFile, path: str | None) -> list[str]:
    if path is None or path not in z.namelist():
        return []
    out = []
    with z.open(path) as f:
        for _, el in ET.iterparse(f):
            if el.tag == SI:
                out.append("".join(t.text or "" for t in el.iter(TEXT)))
                el.clear()
    return out


def _text(cell, strings: list[str]) -> str | None:
    kind = cell.get("t")
    if kind == "inlineStr":
        return "".join(t.text or "" for t in cell.iter(TEXT))
    v = cell.find(VALUE)
    if v is None or v.text is None:
        return None
    return strings[int(v.text)] if kind == "s" else v.text


def _cells(row, strings: list[str]):
    """(column, cell) for each cell of the row; a cell without its reference follows the one before."""
    col = 0
    for cell in row:
        ref = cell.get("r")
        col = _column(ref) if ref else col + 1
        yield col, cell


def _header(row, strings: list[str]) -> tuple[int, dict[int, pd.Timestamp]]:
    date_col, vintages = None, {}
    for col, cell in _cells(row, strings):
        text = (_text(cell, strings) or "").strip()
        m = VINTAGE_HEADER.match(text)
        if text == "Date":
            date_col = col
        elif m:
            vintages[col] = pd.Timestamp(datetime.strptime(m.group(1), "%m%d%y"))
    if date_col is None:
        raise ValueError("nel file dei vintage ADS manca la colonna Date")
    if not vintages:
        raise ValueError("nel file dei vintage ADS non c'è nessuna colonna ADS_INDEX_MMDDYY")
    days = [vintages[c] for c in sorted(vintages)]
    if any(a > b for a, b in zip(days, days[1:])):
        raise ValueError("le colonne dei vintage ADS non sono in ordine cronologico")
    if date_col > min(vintages):
        raise ValueError("nel file dei vintage ADS la colonna Date non precede i vintage")
    return date_col, vintages


def first_releases(content: bytes) -> pd.DataFrame:
    """For each date: the value of the first vintage that has it, known from that vintage's date (period, value,
    known_from). Vintage columns run oldest first and empty cells are omitted, so the first number after the date
    is the first release."""
    outer = zipfile.ZipFile(io.BytesIO(content))
    members = [n for n in outer.namelist() if n.lower().endswith(".xlsx")]
    if not members:
        raise ValueError("lo zip dei vintage ADS non contiene un file xlsx")
    z = zipfile.ZipFile(io.BytesIO(outer.read(members[0])))
    sheet, strings_path = _paths(z)
    strings = _shared_strings(z, strings_path)
    date_col, vintages = None, {}
    days, values, known = [], [], []
    with z.open(sheet) as f:
        for _, el in ET.iterparse(f):
            if el.tag != ROW:
                continue
            if date_col is None:
                date_col, vintages = _header(el, strings)
            else:
                day = None
                for col, cell in _cells(el, strings):
                    if col == date_col:
                        day = _text(cell, strings)
                    elif col in vintages and cell.get("t") in (None, "n"):
                        v = cell.find(VALUE)
                        if v is not None and v.text:
                            if day is not None:
                                days.append(day)
                                values.append(float(v.text))
                                known.append(vintages[col])
                            break
            el.clear()
    out = pd.DataFrame({"period": pd.to_datetime(pd.Series(days, dtype="object"), format=DATE_FORMAT, errors="coerce"),
                        "value": pd.Series(values, dtype="float64"),
                        "known_from": pd.Series(known, dtype="datetime64[ns]")})
    out["period"] = out["period"].astype("datetime64[ns]")
    out = out.dropna(subset=["period"]).drop_duplicates("period", keep="first")
    return out.sort_values("period", kind="mergesort").reset_index(drop=True)


def fetch(spec, cand, log: pd.DataFrame, ctx) -> FetchResult | FetchFailure:
    o = cand.options
    page = o["page"]
    source = f"philly_ads:{cand.code}"
    urls = [page]
    try:
        html = download(page, ctx).decode("utf-8", errors="replace")
        links = find_links(html, page, {"corrente": o["current_pattern"], "vintage": o["vintages_pattern"]})
        urls += [links["corrente"], links["vintage"]]
        current = parse_current(download(links["corrente"], ctx))
        firsts = first_releases(download(links["vintage"], ctx))
    except HttpError as exc:
        return FetchFailure(spec.id, source, f"file ADS non scaricabile: {exc}", urls)
    except KeyError as exc:
        return FetchFailure(spec.id, source, f"colonna attesa assente: {exc.args[0]}", urls)
    except (ValueError, OSError, zipfile.BadZipFile, ET.ParseError) as exc:
        return FetchFailure(spec.id, source, f"file ADS non leggibile: {exc}", urls)
    finally:
        if len(urls) == 3:
            ctx.cache.pop(urls[2], None)          # about 170 MB, not needed again tonight
    if firsts.empty or current.empty:
        return FetchFailure(spec.id, source, "i file ADS non hanno valori leggibili", urls)
    rows = assign_alfred_quality(firsts, spec.frequency, spec.release_lag_days)
    warnings = []
    last = firsts["known_from"].max()
    if (pd.Timestamp(ctx.today) - last).days > spec.max_age_days:
        warnings.append(f"il file di tutti i vintage ADS è fermo al vintage del {last.date().isoformat()}: "
                        f"le prime pubblicazioni più recenti mancano")
    return FetchResult(spec.id, rows, source, urls, exact=False, current=current, warnings=warnings)
