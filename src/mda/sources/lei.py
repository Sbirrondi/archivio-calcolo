"""The Conference Board's Leading Economic Index (M14, M46; phase 5e, D60), rebuilt from its free documents.

The history of the index is sold to subscribers; what is free is one document a month. The press release prints the
index for the last three months and its change over six; until August 2021 the technical notes print the last seven
months. Of a few releases only the web page is left: its first sentence gives the last level and two changes, and with
them the two months before. A release enters the log as a vintage: its levels, known from its day. Once a year the
Conference Board revises the whole history (a new base year included) and prints only those months: the older ones move
to the new scale by the ratio between the new and the old levels of the first months of the table (revise). So the last
months of every vintage are the published ones, the older ones are rebuilt (type R).

The archived documents, listed in config/lei.toml, are read once, in order of release and a batch a night: a vintage
never enters the log before an earlier one. Then a night asks the public page for the latest release and reads its PDF
only if the log does not have it. Whatever does not add up (day, months, base year, levels against printed changes) is
refused with its reason, never a wrong value."""
from __future__ import annotations

import html
import re
import tomllib
import urllib.parse
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from mda.config import ROOT
from mda.http import HttpError
from mda.model import FetchFailure, FetchResult
from mda.pit import as_of
from mda.sources.files import download
from mda.sources.pmi import MONTHS, pdf_text

SITE = "https://www.conference-board.org"
PAGE_URL = SITE + "/topics/us-leading-indicators"

_NAMES = "(" + "|".join(MONTHS) + ")"
_DAY = re.compile(r"(?:10:00 ?A\.?M\.?,? ?E[SD]?T,?(?: on)?,? (?:[A-Z][a-z]+day,? )?|NEW YORK,? )"
                  + _NAMES + r" (\d{1,2}),? ?(\d{4})", re.I)
_MON = r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?"
_LEVEL = r"(\d{2,3}\.\d) ?(?:[rpc*] ?)?"
_CHANGE = r"(-?\d*\.\d+|-?\d+) ?(?:[rpc*] ?)?"
_PRESS = re.compile(rf"\b{_MON} {_MON} {_MON}(?: {_MON} to {_MON})? Leading Index " + _LEVEL * 3 +
                    "Percent Change " + _CHANGE * 4 + "Diffusion", re.I)
_NOTES = re.compile(r"(?:\b(\d{4}) )?(?:\b(\d{4}) )?" + rf"\b{_MON} " + f"{_MON} " * 6 + "Leading index " + _LEVEL * 7 + "Percent change " +
                    _CHANGE * 7 + "Diffusion", re.I)
_STATED = re.compile(r"\b(\d{2,3}(?:\.\d)?) ?\((\d{4}) ?= ?100\)")
_BENCHMARK = re.compile(r"(?:release|index\w*)[^.]{0,60} incorporates annual benchmark revisions", re.I)
_UPDATED = re.compile(r"(?:Updated|Released) ?: ?(?:[A-Z][a-z]+, " + _NAMES + r" (\d{1,2}), (\d{4})|(\d{4}-\d\d-\d\d))")
_SENTENCE = re.compile(r"\(LEI\) ?for ?the ?U\.? ?S\.?,? ([a-z ]{1,40}(?:(?:\d*\.\d+|\d+) ?(?:%|percent))?) in " +
                       _NAMES + r"(?: \d{4})? (?:to|at) (\d{2,3}(?:\.\d)?) ?\((\d{4}) ?= ?100\), (?:following|after) "
                       r"(.{2,40}?) in " + _NAMES)
_LINK = re.compile(r"Full Press Release</h5>\s*<a href=\"([^\"]+\.pdf)\".{0,600}?class=\"dateDiv\">\s*"
                   + _NAMES + r" (\d{1,2}), (\d{4})", re.S)
CHANGE_TOLERANCE = 0.15       # percentage points: levels and changes are both printed with one decimal
UNDECLARED_REVISION = 0.9     # percent, six months before: beyond it an ordinary release is signalled


@dataclass(frozen=True)
class Release:
    day: pd.Timestamp                        # day of the release
    base: int                                # year whose average is 100
    levels: dict[pd.Timestamp, float]        # first day of the month -> level, the last three or seven months
    six_months: float | None                 # change over the six months to the last one, percent (three-month table)
    benchmark: bool                          # it says that it incorporates the annual revision


@dataclass(frozen=True)
class Archived:
    day: pd.Timestamp
    url: str
    benchmark: bool                          # the whole history changed with this release


def _date(month: str, day: str, year: str) -> pd.Timestamp:
    return pd.Timestamp(int(year), [m.lower() for m in MONTHS].index(month.lower()) + 1, int(day))


def _shift(month: pd.Timestamp, n: int) -> pd.Timestamp:
    return month + pd.DateOffset(months=n)


def _last_month(day: pd.Timestamp, name: str) -> pd.Timestamp | None:
    """The month with that name (or its first three letters) among the three before the release."""
    before = [_shift(day.to_period("M").to_timestamp(), -k) for k in (1, 2, 3)]
    return next((m for m in before if MONTHS[m.month - 1][:3] == name[:3].capitalize()), None)


def parse_release(text: str) -> Release:
    """What a press release or the technical notes print of the index, or ValueError saying what does not add up."""
    flat = re.sub(r"\s+", " ", re.sub(r"[–−]", "-", text))
    found = _DAY.search(flat)
    if found is None:
        raise ValueError("data di uscita non trovata nel documento")
    day = _date(*found.groups())
    tables = list(_NOTES.finditer(flat)) or list(_PRESS.finditer(flat))
    if len(tables) != 1:
        raise ValueError(f"tabella del LEI non leggibile ({len(tables)} trovate)")
    cells, n = tables[0].groups(), 7 if tables[0].re is _NOTES else 3
    names = cells[2:9] if n == 7 else cells[:3]
    levels = [float(x) for x in cells[-14:-7]] if n == 7 else [float(x) for x in cells[5:8]]
    changes = [float(x) for x in cells[-7:]] if n == 7 else [float(x) for x in cells[8:11]]
    last = _last_month(day, names[-1])
    months = [_shift(last, k - n + 1) for k in range(n)] if last is not None else []
    if [MONTHS[m.month - 1][:3] for m in months] != [x.capitalize() for x in names] or \
            (n == 7 and not {int(y) for y in cells[:2] if y} <= {m.year for m in months}):
        raise ValueError(f"mesi della tabella ({' '.join(names)}) diversi da quelli attesi per un'uscita del "
                         f"{day:%d/%m/%Y}")
    for before, after, change in zip(levels, levels[1:], changes[1:]):
        if abs((after / before - 1) * 100 - change) > CHANGE_TOLERANCE:
            raise ValueError(f"livelli ({before:.1f}, {after:.1f}) e variazione stampata ({change}) non tornano")
    bases = {int(y) for value, y in _STATED.findall(flat) if float(value) == levels[-1]}
    if len(bases) != 1:
        raise ValueError(f"l'ultimo livello ({levels[-1]:.1f}) non è scritto nel testo con la sua base")
    return Release(day, bases.pop(), dict(zip(months, levels)), None if n == 7 else float(cells[11]),
                   _BENCHMARK.search(flat) is not None)


def _signed(words: str) -> float:
    """The change, in percent, told by words such as «declined by 0.4 percent» or «no change»."""
    if re.search(r"unchanged|no change", words):
        return 0.0
    number = re.search(r"\d*\.\d+|\d+", words)
    down, up = re.search(r"\b(?:declin|decreas|fell|fall)", words), re.search(r"\b(?:increas|rose|ris)", words)
    if number is None or (down is None) == (up is None):
        raise ValueError(f"variazione del LEI non leggibile nella pagina: «{words}»")
    return float(number.group(0)) * (-1 if down else 1)


def parse_release_page(page: str) -> Release:
    """The web page of one release: the last level, as its first sentence prints it, and the two months before, worked
    out from the changes of the last two months (both printed with one decimal)."""
    text = re.sub(r"(?s)<[^>]+>", " ", re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", page))
    flat = re.sub(r"\s+", " ", html.unescape(text).replace("®", " "))
    found = _UPDATED.search(flat)
    if found is None:
        raise ValueError("data di uscita non trovata nella pagina")
    day = pd.Timestamp(found.group(4)) if found.group(4) else _date(*found.groups()[:3])
    told = _SENTENCE.search(flat)
    if told is None:
        raise ValueError("frase con il livello del LEI non trovata nella pagina")
    change, name, level, base, change_before, name_before = told.groups()
    last = _last_month(day, name)
    if last is None or _last_month(day, name_before) != _shift(last, -1):
        raise ValueError(f"mesi della frase ({name}, {name_before}) diversi da quelli attesi per un'uscita del "
                         f"{day:%d/%m/%Y}")
    before = float(level) / (1 + _signed(change) / 100)
    levels = [before / (1 + _signed(change_before) / 100), before, float(level)]
    return Release(day, int(base), {_shift(last, k - 2): round(v, 1) for k, v in enumerate(levels)}, None, False)


def parse_page(page: str) -> tuple[pd.Timestamp, str]:
    """(day, address of the PDF) of the latest press release on the public page."""
    found = _LINK.search(page)
    if found is None:
        raise ValueError("pagina del LEI senza il comunicato («Full Press Release»)")
    path = urllib.parse.quote(urllib.parse.unquote(html.unescape(found.group(1))), safe="/:")
    return _date(*found.groups()[1:]), urllib.parse.urljoin(SITE, path)


def _six_months_before(known: dict, release: Release) -> tuple[pd.Timestamp, float]:
    """The month six months before the last one and the ratio between its level for this release and the known one."""
    last = max(release.levels)
    month = _shift(last, -6)
    if month not in known:
        raise ValueError(f"il registro non ha il mese {month:%m/%Y}, che serve per la revisione annuale")
    level = release.levels.get(month)
    if level is None:
        level = release.levels[last] / (1 + release.six_months / 100)
    return month, level / known[month]


def revise(known: dict, release: Release, *, benchmark: bool) -> dict[pd.Timestamp, float]:
    """The levels that a release changes or adds. An ordinary one: the months it prints. An annual revision (or a new
    base year): also every older month, on the new scale. Up to six months before the last one the ratio is the one of
    that month: printed by the seven-month table, implied by the change over six months in the three-month one; between
    it and the first printed month it goes along a straight line."""
    out = dict(release.levels)
    first = min(out)
    older = [m for m in known if m < first]
    if not benchmark or not older:
        return out
    start, ratio = _six_months_before(known, release)
    if first not in known:
        raise ValueError(f"il registro non ha il mese {first:%m/%Y}, che serve per la revisione annuale")
    slope = 0.0 if first == start else (out[first] / known[first] - ratio) / ((first.to_period("M") - start.to_period("M")).n)
    for m in older:
        steps = max(0, (m.to_period("M") - start.to_period("M")).n)
        out[m] = round(known[m] * (ratio + slope * steps), 4)
    return out


def load_releases(path: Path) -> list[Archived]:
    """The archived documents, one per release day, in order."""
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    listed = [Archived(pd.Timestamp(r["day"]), r["url"], bool(r.get("benchmark", False))) for r in data["releases"]]
    return sorted(listed, key=lambda r: r.day)


def _rows(levels: dict[pd.Timestamp, float], day: pd.Timestamp) -> pd.DataFrame:
    return pd.DataFrame({"period": pd.Series(list(levels), dtype="datetime64[ns]"),
                         "value": pd.Series(list(levels.values()), dtype="float64"),
                         "known_from": pd.Series([day] * len(levels), dtype="datetime64[ns]"),
                         "pit": pd.Series(["vintage"] * len(levels), dtype="object")})


def fetch(spec, cand, log: pd.DataFrame, ctx) -> FetchResult | FetchFailure:
    """Candidate rows of the LEI: options.archive = the list of the archived documents, options.batch = how many a
    night, options.base_year = the base year of the unit in the catalog."""
    o, source, urls = cand.options, f"lei:{cand.code}", []
    empty = log is None or log.empty
    known = {} if empty else as_of(log, None).to_dict()
    done = pd.Timestamp.min if empty else pd.to_datetime(log["known_from"]).max()
    rows, warnings, where = [], [], ""

    def read(url: str, day: pd.Timestamp) -> Release:
        urls.append(url)
        content = download(url, ctx)
        release = parse_release(pdf_text(content)) if content[:5] == b"%PDF-" else \
            parse_release_page(content.decode("utf-8", errors="replace"))
        if release.day != day:
            raise ValueError(f"il documento porta la data {release.day:%d/%m/%Y}")
        return release

    def add(release: Release, benchmark: bool) -> None:
        levels = revise(known, release, benchmark=benchmark)
        known.update(levels)
        rows.append(_rows(levels, release.day))

    try:
        todo = [r for r in load_releases(ROOT / o["archive"]) if r.day > done]
        for r in todo[:int(o["batch"])]:
            where = f"documento del LEI del {r.day:%d/%m/%Y}"
            if r.url not in ctx.cache:
                ctx.sleep(ctx.settings.http.lei_pause_seconds)       # go easy on the web archive
            add(read(r.url, r.day), r.benchmark)
            done = r.day
        left = len(todo) - int(o["batch"])
        if left > 0:
            warnings.append(f"storia del LEI in caricamento: {left} documenti nelle prossime run")
        else:
            where = "pagina del LEI del Conference Board"
            urls.append(PAGE_URL)
            day, url = parse_page(download(PAGE_URL, ctx).decode("utf-8", errors="replace"))
            if day > done:
                where = f"comunicato del LEI del {day:%d/%m/%Y}"
                release = read(url, day)
                rebased = release.base != int(o["base_year"])
                benchmark = release.benchmark or rebased
                if known and not benchmark:
                    ratio = _six_months_before(known, release)[1]
                    if abs(ratio - 1) * 100 > UNDECLARED_REVISION:
                        warnings.append(f"{where}: il livello di sei mesi prima cambia del {(ratio - 1) * 100:+.1f}%: "
                                        f"può essere una revisione annuale non dichiarata")
                add(release, benchmark)
                if rebased:
                    warnings.append(f"{where}: la base è {release.base} = 100, non più {o['base_year']}: aggiornare "
                                    f"l'unità nel catalogo")
    except (HttpError, ValueError) as exc:
        if not rows:
            return FetchFailure(spec.id, source, f"{where}: {exc}", urls)
        warnings.append(f"{where}: {exc}")
    frame = pd.concat(rows, ignore_index=True) if rows else _rows({}, pd.NaT)
    return FetchResult(spec.id, frame, source, urls, exact=True, warnings=warnings)
