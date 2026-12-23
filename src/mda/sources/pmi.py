"""S&P Global's PMI press releases (phase 5e, D52): the headline value of each final release, collected forward.

The list of releases on pmi.spglobal.com (the latest few weeks) gives each release's time in UTC, its title and its
link; the release is a PDF that states the month of the data, the headline value and the embargo. The catalog names
the release by its exact title (candidate code: flash releases and translations have other titles) and the phrases
that introduce the value (options.headline). A value enters the archive only when the release states it at least
twice, always the same, right after those phrases, for the month before the release, on the day the list gives:
anything else is refused with a warning, never a wrong value. Each value is known from the day of its release, as the
release itself says (a vintage of the source). The list keeps only the latest weeks (rolling_window): the history
stays in the log, and a night reads only the releases of days not yet in the log."""
from __future__ import annotations

import html
import io
import re
from dataclasses import dataclass

import pandas as pd

from mda.http import HttpError
from mda.model import FetchFailure, FetchResult
from mda.sources.files import download

LIST_URL = "https://www.pmi.spglobal.com/Public/Release/PressReleases?language=en"
RELEASE_URL = "https://www.pmi.spglobal.com/Public/Home/PressRelease/{id}"
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December")
_MONTH = "(" + "|".join(MONTHS) + ")"
_ITEM = re.compile(r'<span class="releaseDate">([^<]+)</span>\s*<span class="releaseTitle">([^<]+)</span>\s*'
                   r'<span class="greenListItem">\s*<a href="[^"]*/PressRelease/([0-9a-f]{32})"')
# A value: a verb that states it, the number with one decimal, perhaps the month it refers to. «from 52.8 in October»
# and «(Flash: 53.1)» have no such verb: they are never the value.
_VALUE = re.compile(r"\b(?:at|posted|registered|was|of|to|recorded)\s+(\d{1,3}\.\d)(?![\d%])(?:\s+in\s+" + _MONTH + ")?")
_COLLECTED = re.compile(r"[Dd]ata (?:were |was )?collected\b([^.]{0,80})")
_MONTH_YEAR = re.compile(_MONTH + r"\s+(\d{4})")
_EMBARGO = re.compile(r"Embargoed until\b.{0,60}?(\d{1,2})\s+" + _MONTH + r"\s+(\d{4})")
WINDOW = 160              # characters after a phrase where its value must be, in the same sentence
_NAME_WORDS = {"Index", "PMI"}   # capitalised words allowed between a phrase and its value («Managers’ Index (PMI)»)


@dataclass(frozen=True)
class Release:
    released: pd.Timestamp        # time of release, UTC, from the list
    title: str
    id: str


def parse_list(page: str) -> list[Release]:
    """Every release on the list page, in the page's order (newest first)."""
    out = []
    for when, title, rid in _ITEM.findall(page):
        when = html.unescape(when).replace("\xa0", " ").strip()
        stamp = pd.to_datetime(when.removesuffix(" UTC"), format="%B %d %Y %H:%M").tz_localize("UTC")
        out.append(Release(stamp, html.unescape(title).strip(), rid))
    if not out:
        raise ValueError("pagina dei comunicati di S&P Global senza comunicati leggibili")
    return out


def pdf_text(content: bytes) -> str:
    """The text of every page of a release."""
    from pypdf import PdfReader     # only the nightly run reads releases: the app never needs pypdf

    try:
        return "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(content)).pages)
    except Exception as exc:        # noqa: BLE001 - a broken or non-PDF answer, whatever pypdf raises
        raise ValueError(f"PDF illeggibile ({type(exc).__name__})") from exc


def _flat(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("®", "").replace("™", "")).strip()


def _month(text: str) -> pd.Timestamp:
    """The month of the data: the last month and year of the sentence «Data were collected ...»."""
    found = _COLLECTED.search(text)
    dates = _MONTH_YEAR.findall(found.group(1)) if found else []
    if not dates:
        raise ValueError("mese dei dati non indicato nel comunicato («Data were collected ...»)")
    month, year = dates[-1]
    return pd.Timestamp(int(year), MONTHS.index(month) + 1, 1)


def _values(text: str, phrases: list[str], month: str) -> list[float]:
    """The values stated right after the phrases, one per place in the text: after each mention of a phrase, the first
    value in the same sentence (within WINDOW characters), if it is stated for `month` or for no month and nothing
    between the phrase and the value names another index («Manufacturing PMI Output Index at 50.1»)."""
    found: dict[int, float] = {}
    for phrase in phrases:
        for hit in re.finditer(re.escape(phrase), text):
            window = re.split(r"[.;]\s", text[hit.end():hit.end() + WINDOW], maxsplit=1)[0]
            m = _VALUE.search(window)
            if m is None or m.group(2) not in (None, month):
                continue
            if any(w[0].isupper() and w not in _NAME_WORDS for w in re.findall(r"[A-Za-z]+", window[:m.start()])):
                continue
            found[hit.end() + m.start(1)] = float(m.group(1))
    return [found[k] for k in sorted(found)]


def parse_release(text: str, *, title: str, phrases: list[str], released: pd.Timestamp) -> tuple[pd.Timestamp, float]:
    """(first day of the month of the data, headline value) of a release, or ValueError saying why not."""
    flat = _flat(text)
    if _flat(title) not in flat:
        raise ValueError(f"il comunicato non ha il titolo «{title}»")
    embargo = _EMBARGO.search(flat)
    if embargo is None:
        raise ValueError("data dell'embargo non indicata nel comunicato")
    day = pd.Timestamp(int(embargo.group(3)), MONTHS.index(embargo.group(2)) + 1, int(embargo.group(1)))
    if day != released.tz_convert("UTC").normalize().tz_localize(None):
        raise ValueError(f"data dell'embargo ({day:%d/%m/%Y}) diversa da quella dell'elenco "
                         f"({released:%d/%m/%Y})")
    period = _month(flat)
    if period != day.to_period("M").to_timestamp() - pd.DateOffset(months=1):
        raise ValueError(f"mese dei dati ({period:%m/%Y}) diverso dal mese prima del comunicato ({day:%d/%m/%Y})")
    values = _values(flat, phrases, MONTHS[period.month - 1])
    if not values:
        raise ValueError(f"valore di testa non trovato dopo {' / '.join(phrases)}")
    if len(set(values)) > 1:
        raise ValueError("valori di testa diversi nello stesso comunicato: " +
                         ", ".join(f"{v:.1f}" for v in sorted(set(values))))
    if len(values) < 2:
        raise ValueError(f"valore di testa ({values[0]:.1f}) letto una volta sola: serve leggerlo due volte")
    value = values[0]
    if not 0 < value < 100:
        raise ValueError(f"valore di testa fuori scala: {value:.1f}")
    return period, value


def _rows(found: list[tuple[pd.Timestamp, float, pd.Timestamp]]) -> pd.DataFrame:
    return pd.DataFrame({"period": pd.Series([p for p, _, _ in found], dtype="datetime64[ns]"),
                         "value": pd.Series([v for _, v, _ in found], dtype="float64"),
                         "known_from": pd.Series([k for _, _, k in found], dtype="datetime64[ns]"),
                         "pit": pd.Series(["vintage"] * len(found), dtype="object")})


def fetch(spec, cand, log: pd.DataFrame, ctx) -> FetchResult | FetchFailure:
    """Candidate rows of a PMI series; code = the exact title of its final release, options.headline = the phrases
    that introduce the value."""
    title, phrases = cand.code, list(cand.options["headline"])
    source, urls = f"pmi:{title}", [LIST_URL]
    try:
        releases = parse_list(download(LIST_URL, ctx).decode("utf-8", errors="replace"))
    except HttpError as exc:
        return FetchFailure(spec.id, source, f"pagina dei comunicati di S&P Global non scaricabile: {exc}", urls)
    except ValueError as exc:
        return FetchFailure(spec.id, source, str(exc), urls)
    known = set(pd.to_datetime(log["known_from"])) if log is not None and not log.empty else set()
    found, problems = [], []
    for r in sorted((r for r in releases if r.title == title), key=lambda r: r.released):
        if r.released.normalize().tz_localize(None) in known:
            continue
        url = RELEASE_URL.format(id=r.id)
        urls.append(url)
        try:
            period, value = parse_release(pdf_text(download(url, ctx)), title=title, phrases=phrases,
                                          released=r.released)
        except (HttpError, ValueError) as exc:
            problems.append(f"comunicato «{title}» del {r.released:%d/%m/%Y}: {exc}")
            continue
        found.append((period, value, r.released.normalize().tz_localize(None)))
    if problems and not found:
        return FetchFailure(spec.id, source, "; ".join(problems), urls)
    return FetchResult(spec.id, _rows(found), source, urls, exact=True, warnings=problems)
