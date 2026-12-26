"""The look the workbooks share (openpyxl's write-only mode): one font, headers and long lines on more lines, columns as
wide as what they hold. The width of a column goes on the sheet before its rows."""
from __future__ import annotations

import pandas as pd
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter

DATE_WIDTH, NUMBER_WIDTH, LINE_WIDTH = 12, 15, 120              # characters
WRAP = Alignment(vertical="top", wrap_text=True)


def font(**options) -> Font:
    """Calibri 11 where nothing else is said: without a name every program picks a font of its own."""
    return Font(**{"name": "Calibri", "size": 11, **options})


BOLD = font(bold=True)


def words(ws, value, style: Font | None = None) -> WriteOnlyCell:
    """A cell of words that goes on more lines when its column is narrower."""
    cell = WriteOnlyCell(ws, value=value)
    cell.alignment = WRAP
    if style is not None:
        cell.font = style
    return cell


def bold(ws, value) -> WriteOnlyCell:
    return words(ws, value, BOLD)


def set_widths(ws, widths) -> None:
    """One width for each column, from the first."""
    for n, width in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(n)].width = width


def fitting(header: str, values, most: int = 60) -> int:
    """The width of a column of words: its longest value, or the longest word of its header, up to `most`."""
    longest = max((len(str(v)) for v in values if not pd.isna(v)), default=0)
    return min(max(longest, *map(len, header.split())), most) + 2
