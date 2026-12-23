"""justETF's public ETF profile pages: name, issuer, ISIN, index, TER, replication, distribution, currency, hedging,
launch date, domicile, UCITS and listings (phase 5f).

The page is read by its `data-testid` attributes with the standard library's HTML parser. A field the page does not
have, or whose text cannot be read (a TER without a percentage, a date in another format), is None: never a guess.
Values keep the page's words (Physical, Accumulating, Ireland...); config/testi_strumenti.toml translates them."""
from __future__ import annotations

import re
from datetime import date
from html.parser import HTMLParser

PROFILE_URL = "https://www.justetf.com/en/etf-profile.html?isin={isin}"

ISIN_RE = re.compile(r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$")
_LISTING_ROW = re.compile(r"^etf-trade-data-panel_row-[a-z0-9]+$")
_LISTING_CELL = re.compile(r"^etf-trade-data-panel_row-[a-z0-9]+_(listing|trade-currency|ticker)$")
_PERCENT = re.compile(r"^(\d+(?:\.\d+)?)\s*%")
_DATE = re.compile(r"^(\d{1,2}) ([A-Za-z]+) (\d{4})$")
_MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                       "september", "october", "november", "december"], start=1)}
_VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}

# field -> data-testid of the value in the table of basic data
_BASICS = {
    "emittente": "tl_etf-basics_value_fund-provider",
    "indice": "tl_etf-basics_value_index-name",
    "replica": "tl_etf-basics_value_replication",
    "metodo_replica": "tl_etf-basics_value_replication-method",
    "struttura": "tl_etf-basics_value_legal-structure",
    "valuta_fondo": "tl_etf-basics_value_fund-currency",
    "copertura_valutaria": "tl_etf-basics_value_currency-hedge",
    "distribuzione": "tl_etf-basics_value_distribution-policy",
    "frequenza_distribuzione": "tl_etf-basics_value_distribution-interval",
    "domicilio": "tl_etf-basics_value_domicile-country",
}


def profile_url(isin: str) -> str:
    return PROFILE_URL.format(isin=isin)


def _clean(text: str | None) -> str | None:
    """Text with single spaces; None for nothing or a dash."""
    if text is None:
        return None
    text = " ".join(text.split())
    return None if text in ("", "-", "–", "—") else text


class _Page(HTMLParser):
    """Text of the first element with each data-testid, the title, the cells of every table row and the listings."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack: list[tuple[str, list | None, str | None]] = []   # tag, its text buffer, its data-testid
        self.texts: dict[str, str] = {}
        self.title: str | None = None
        self.rows: list[list[str]] = []
        self.listings: list[dict] = []
        self._cells: list[str] | None = None

    def _open(self) -> list[list]:
        return [buf for _, buf, _ in self.stack if buf is not None]

    def handle_starttag(self, tag, attrs):
        if tag in _VOID:
            return
        a = dict(attrs)
        testid = a.get("data-testid")
        capture = tag in ("title", "td", "th") or testid is not None
        if tag == "tr":
            self._cells = []
            if testid and _LISTING_ROW.match(testid):
                self.listings.append({})
        self.stack.append((tag, [] if capture else None, testid))

    def handle_startendtag(self, tag, attrs):
        pass

    def handle_endtag(self, tag):
        if not any(t == tag for t, _, _ in self.stack):
            return                                          # a stray end tag closes nothing
        while self.stack:
            t, buf, testid = self.stack.pop()
            self._close(t, None if buf is None else " ".join(buf), testid)
            if t == tag:
                break

    def _close(self, tag: str, text: str | None, testid: str | None) -> None:
        if tag == "tr" and self._cells is not None:
            self.rows.append(self._cells)
            self._cells = None
        if text is None:
            return
        if tag == "title" and self.title is None:
            self.title = text
        if tag in ("td", "th") and self._cells is not None:
            self._cells.append(text)
        if testid:
            self.texts.setdefault(testid, text)
            cell = _LISTING_CELL.match(testid)
            if cell and self.listings:
                self.listings[-1].setdefault(cell.group(1), text)

    def handle_data(self, data):
        for buf in self._open():
            buf.append(data)


def _ter(text: str | None) -> float | None:
    m = _PERCENT.match(text or "")
    return float(m.group(1)) if m else None


def _launch(text: str | None) -> str | None:
    m = _DATE.match(text or "")
    if not m or m.group(2).lower() not in _MONTHS:
        return None
    day, month, year = int(m.group(1)), _MONTHS[m.group(2).lower()], int(m.group(3))
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def _isin(page: _Page) -> str | None:
    value = _clean(page.texts.get("etf-profile-header_isin-value"))
    if value and ISIN_RE.match(value):
        return value
    last = _clean((page.title or "").split("|")[-1])
    return last if last and ISIN_RE.match(last) else None


def _row_value(page: _Page, label: str) -> str | None:
    for cells in page.rows:
        if len(cells) >= 2 and _clean(cells[0]) == label:
            return _clean(cells[1])
    return None


def parse_profile(html: str) -> dict:
    """The profile's fields (None where the page has no readable value) and its listings, in page order, as
    (exchange, trading currency, ticker or None)."""
    page = _Page()
    try:
        page.feed(html or "")
        page.close()
    except Exception:                       # noqa: BLE001 - a broken page gives what was read before the break
        pass
    out = {"isin": _isin(page), "nome": _clean(page.texts.get("etf-profile-header_etf-name"))}
    out.update({field: _clean(page.texts.get(testid)) for field, testid in _BASICS.items()})
    out["ter_pct"] = _ter(_clean(page.texts.get("tl_etf-basics_value_ter")))
    out["data_lancio"] = _launch(_clean(page.texts.get("tl_etf-basics_value_launch-date")))
    out["ucits"] = _row_value(page, "UCITS compliance")
    out["quotazioni"] = [(_clean(x.get("listing")), _clean(x.get("trade-currency")), _clean(x.get("ticker")))
                         for x in page.listings if _clean(x.get("listing"))]
    return out
