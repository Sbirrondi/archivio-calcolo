"""S&P Global's PMI press releases (phase 5e, D52): the headline value of each final release, collected forward.

The list of releases on pmi.spglobal.com (the latest few weeks) gives each release's time in UTC, its title and its
link; the release is a PDF that states the month of the data, the headline value and the embargo. The catalog names
the release by its exact title (candidate code: flash releases and translations have other titles) and the phrases
that name the index (options.headline). A value enters the archive only when the release states it for that index, for
the month before the release, on the day the list gives, always the same: at least twice, or once in full, with its
month and the comparison with the month before («registered 53.3 in November, up from 52.8 in October»). Anything else
is refused with a warning, never a wrong value. Each value is known from the day of its release, as the release itself
says (a vintage of the source). The list keeps only the latest weeks (rolling_window): the history stays in the log,
and a night reads only the releases of days not yet in the log."""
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
# A value: a verb that states it, the number with one decimal, perhaps the month it refers to. «from 52.8 in October»,
# «(Flash: 53.1)», «above October's reading of 52.8» and «above the no-change mark of 50.0» are never the value.
_NUMBER = r"(\d{1,3}\.\d)(?![\d%])"
_VALUE = re.compile(r"\b(?:at|posted|registered|was|(?<!['’]s )(?:high|low|reading) of|to|recorded)\s+" + _NUMBER +
                    r"(?:\s+in\s+" + _MONTH + ")?")
# The value before its index: «At 53.3 in November, up from 52.8 in October, the headline ... Index».
_LEADING = re.compile(r"\bAt " + _NUMBER + " in " + _MONTH + r",(?: (?:up|down|unchanged)\b(?:[^.;,]|\.\d)*,)?"
                      r" the (?:[a-z-]+ )*(?:S&P Global )?$")
_ASIDE = re.compile(r"\s[–—]\s[^–—.;]{1,400}\s[–—]\s")    # «PMI – a measure of ... – rose to»: not about the value
_COLLECTED = re.compile(r"[Dd]ata (?:were |was )?collected\b([^.]{0,80})")
_MONTH_YEAR = re.compile(_MONTH + r"\s+(\d{4})")
_EMBARGO = re.compile(r"Embargoed until\b.{0,60}?(\d{1,2})\s+" + _MONTH + r"\s+(\d{4})")
WINDOW = 160              # characters after a phrase (or before it, «At 53.3 ...») where its value must be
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


def _statements(text: str, phrases: list[str], month: str, before: str) -> list[tuple[float, bool]]:
    """The values that the text states for the index named by the phrases, one per place, with whether each is stated in
    full: for `month` and compared with the month before. The value is the first one after the phrase in the same
    sentence (within WINDOW characters) or the one that opens the sentence («At 53.3 in November, the ...»), if it is
    stated for `month` or for no month and nothing between it and the phrase names another index («Manufacturing PMI
    Output Index at 50.1»). What an aside between dashes says is left out."""
    text = _ASIDE.sub(" ", text)
    compared = re.compile(rf"\b(?:from {_NUMBER} in {before}\b|unchanged (?:from|on) {before}\b|unchanged at \d)")
    found: dict[int, tuple[float, bool]] = {}
    for phrase in phrases:
        for hit in re.finditer(re.escape(phrase), text):
            window = re.split(r"[.;]\s", text[hit.end():hit.end() + WINDOW], maxsplit=1)[0]
            start = max(0, hit.start() - WINDOW)
            m = _LEADING.search(text[start:hit.start()])
            if m is not None:
                place, sentence = start + m.start(1), m.group(0) + window
            else:
                m = _VALUE.search(window)
                if m is None or any(w[0].isupper() and w not in _NAME_WORDS
                                    for w in re.findall(r"[A-Za-z]+", window[:m.start()].replace(before, ""))):
                    continue
                place, sentence = hit.end() + m.start(1), window
            if m.group(2) in (None, month):
                found[place] = float(m.group(1)), m.group(2) == month and compared.search(sentence) is not None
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
    stated = _statements(flat, phrases, MONTHS[period.month - 1], MONTHS[period.month - 2])
    if not stated:
        raise ValueError(f"valore di testa non trovato per {' / '.join(phrases)}")
    values = sorted({v for v, _ in stated})
    if len(values) > 1:
        raise ValueError("valori di testa diversi nello stesso comunicato: " + ", ".join(f"{v:.1f}" for v in values))
    value = values[0]
    if len(stated) < 2 and not stated[0][1]:
        raise ValueError(f"valore di testa ({value:.1f}) letto una volta sola, senza il confronto con il mese prima")
    if not 0 < value < 100:
        raise ValueError(f"valore di testa fuori scala: {value:.1f}")
    return period, value


def _rows(found: list[tuple[pd.Timestamp, float, pd.Timestamp]]) -> pd.DataFrame:
    return pd.DataFrame({"period": pd.Series([p for p, _, _ in found], dtype="datetime64[ns]"),
                         "value": pd.Series([v for _, v, _ in found], dtype="float64"),
                         "known_from": pd.Series([k for _, _, k in found], dtype="datetime64[ns]"),
                         "pit": pd.Series(["vintage"] * len(found), dtype="object")})


def _page(url: str, ctx) -> bytes:
    """The content of a page of the site, after a pause unless this run has already read it."""
    if url not in ctx.cache:
        ctx.sleep(ctx.settings.http.pmi_pause_seconds)
    return download(url, ctx)


def fetch(spec, cand, log: pd.DataFrame, ctx) -> FetchResult | FetchFailure:
    """Candidate rows of a PMI series; code = the exact title of its final release, options.headline = the phrases
    that name the index."""
    title, phrases = cand.code, list(cand.options["headline"])
    source, urls = f"pmi:{title}", [LIST_URL]
    try:
        releases = parse_list(_page(LIST_URL, ctx).decode("utf-8", errors="replace"))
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
            period, value = parse_release(pdf_text(_page(url, ctx)), title=title, phrases=phrases,
                                          released=r.released)
        except (HttpError, ValueError) as exc:
            problems.append(f"comunicato «{title}» del {r.released:%d/%m/%Y}: {exc}")
            continue
        found.append((period, value, r.released.normalize().tz_localize(None)))
    if problems and not found:
        return FetchFailure(spec.id, source, "; ".join(problems), urls)
    return FetchResult(spec.id, _rows(found), source, urls, exact=True, warnings=problems)
