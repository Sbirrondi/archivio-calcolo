"""The numbers as the files write them. Some sources keep their prices in single precision, and 23.35 becomes
23.350000381469727; a computed index carries sixteen digits. The files show the shortest decimal that is the same
number for the source, or ten significant digits: the archive keeps every value as it was received."""
from __future__ import annotations

import numpy as np

DIGITS = 10                    # of a number that is not a single-precision one


def _significant(values: np.ndarray, digits: int) -> np.ndarray:
    """The values (finite, not zero) with this many significant digits, each the nearest number to its decimal."""
    out = np.empty_like(values)
    decimals = digits - 1 - np.floor(np.log10(np.abs(values))).astype(int)
    for d in np.unique(decimals):
        rows = decimals == d
        exact = d <= 22                                                          # 10**d is itself exact up to here
        out[rows] = np.round(values[rows], d) if exact else [float(f"{v:.{digits}g}") for v in values[rows]]
    return out


def clean(values) -> np.ndarray:
    """The values to write, in their shape: whole numbers as they are; a single-precision number as the shortest decimal it stands
    for; any other with DIGITS significant digits. Missing values stay missing."""
    table = np.asarray(values, dtype="float64")
    given = table.ravel()
    out = given.copy()
    todo = np.isfinite(given) & (given != np.rint(given))
    with np.errstate(over="ignore", under="ignore"):
        single = given.astype("float32")
    short = todo & (single.astype("float64") == given)
    out[todo & ~short] = _significant(given[todo & ~short], DIGITS)
    for digits in (6, 7, 8, 9):                                                  # nine always give it back
        where = np.flatnonzero(short)
        if not where.size:
            break
        tried = _significant(given[where], digits)
        same = tried.astype("float32") == single[where]
        out[where[same]] = tried[same]
        short[where[same]] = False
    return out.reshape(table.shape)
