"""Yield curves for the reconstructions (design §9): the CMT par curve from FRED's nodes, with the converted bills of
the years before DGS3MO and DGS6MO, the Fed's GSW curves (Gürkaynak, Sack and Wright) and the ECB's curve of all euro
area government bonds, whose zero yields come from the Svensson parameters for any maturity, and the Bank of England's
nominal curve of gilts (GLC), whose zero yields come on a grid of maturities."""
from __future__ import annotations

import io
import zipfile
from datetime import date

import numpy as np
import openpyxl
import pandas as pd

PARAMS = ("BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2")


def discount_to_bey(discount_pct: pd.Series, days: int) -> pd.Series:
    """Bond-equivalent yield in % of a bill quoted as a discount rate in % (§9.2): 365·d / (360 − d·days)."""
    d = discount_pct.astype("float64") / 100.0
    return 100.0 * 365.0 * d / (360.0 - d * days)


def _nodes(series: dict[str, pd.Series], months: dict[str, int]) -> dict[float, pd.Series]:
    return {m / 12: series[code].astype("float64") for code, m in months.items() if code in series}


def _frame(cols: dict[float, pd.Series]) -> pd.DataFrame:
    df = pd.DataFrame(cols) if cols else pd.DataFrame()
    df = df.reindex(sorted(df.columns), axis=1)
    df.index = pd.DatetimeIndex(pd.to_datetime(df.index), name="date")
    return df.sort_index()


def cmt_curve(series: dict[str, pd.Series], settings) -> pd.DataFrame:
    """Par yields in % by day (index) and maturity in years (columns, sorted); NaN where a node is missing. The 3- and
    6-month nodes come from DTB3/DTB6 converted only on the days before the first DGS3MO/DGS6MO observation."""
    cols = _nodes(series, settings.synth.nominal_nodes_months)
    for code, rule in settings.synth.bills_before.items():
        if code not in series:
            continue
        converted = discount_to_bey(series[code].dropna(), int(rule["days"]))
        later = series.get(rule["until"])
        if later is not None and later.notna().any():
            converted = converted[converted.index < later.dropna().index.min()]
        m = rule["months"] / 12
        cols[m] = converted if m not in cols else cols[m].combine_first(converted)
    return _frame(cols)


def real_curve(series: dict[str, pd.Series], settings) -> pd.DataFrame:
    """Real par yields in % from the TIPS CMT nodes (DFII), same shape as cmt_curve."""
    return _frame(_nodes(series, settings.synth.real_nodes_months))


def read_gsw(content: bytes) -> pd.DataFrame:
    """A GSW file of the Fed: notes and a legend, then the table from the line that starts with "Date"."""
    lines = content.decode("utf-8", errors="replace").splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.startswith("Date,"))
    except StopIteration:
        raise ValueError("file GSW senza la riga di intestazione Date") from None
    table = pd.read_csv(io.StringIO("\n".join(lines[start:])), na_values=["NA"])
    table.index = pd.DatetimeIndex(pd.to_datetime(table.pop("Date")), name="date")
    missing = [p for p in PARAMS if p not in table.columns]
    if missing:
        raise ValueError(f"file GSW senza i parametri {', '.join(missing)}")
    return table.apply(pd.to_numeric, errors="coerce").astype("float64").sort_index()


def read_ecb_yc(content: bytes) -> pd.DataFrame:
    """The ECB's yield curve parameters (YC …SV_C_YM, CSV of the data portal): one row per parameter and day, the
    parameter in DATA_TYPE_FM (or at the end of KEY), the day in TIME_PERIOD, the value in OBS_VALUE. Out: one row per
    day with the six parameters in the order of PARAMS, like read_gsw (the ECB's series titles: "Svensson model -
    continuous compounding", yields in % per year, taus in years)."""
    table = pd.read_csv(io.BytesIO(content), dtype=str)
    missing = [c for c in ("TIME_PERIOD", "OBS_VALUE") if c not in table.columns]
    if missing:
        raise ValueError(f"file della curva BCE senza le colonne {', '.join(missing)}")
    if "DATA_TYPE_FM" in table.columns:
        names = table["DATA_TYPE_FM"]
    elif "KEY" in table.columns:
        names = table["KEY"].str.rsplit(".", n=1).str[-1]
    else:
        raise ValueError("file della curva BCE senza il nome del parametro (DATA_TYPE_FM o KEY)")
    long = pd.DataFrame({"day": pd.to_datetime(table["TIME_PERIOD"], format="%Y-%m-%d", errors="coerce"),
                         "name": names.str.strip(), "value": pd.to_numeric(table["OBS_VALUE"], errors="coerce")})
    long = long.dropna(subset=["day"])
    long = long[long["name"].isin(PARAMS)]
    absent = [p for p in PARAMS if p not in set(long["name"])]
    if absent:
        raise ValueError(f"file della curva BCE senza i parametri {', '.join(absent)}")
    wide = long.pivot_table(index="day", columns="name", values="value", aggfunc="last")
    wide = wide.reindex(columns=list(PARAMS)).astype("float64").sort_index()
    wide.index = pd.DatetimeIndex(wide.index, name="date")
    wide.columns.name = None
    return wide


def _svensson(b0, b1, b2, b3, t1, t2, n):
    x1 = n / t1
    f1 = -np.expm1(-x1) / x1
    y = b0 + b1 * f1 + b2 * (f1 - np.exp(-x1))
    svensson = np.isfinite(b3) & np.isfinite(t2) & (t2 > 0)
    x2 = n / np.where(svensson, t2, 1.0)
    f2 = -np.expm1(-x2) / x2
    return y + np.where(svensson, b3, 0.0) * (f2 - np.exp(-x2))


def svensson_zero(params: pd.DataFrame, years: np.ndarray) -> np.ndarray:
    """Zero-coupon yields in %, continuously compounded, shape (days, maturities). Svensson:
    y(n) = β0 + β1·(1 − e^(−n/τ1))/(n/τ1) + β2·[(1 − e^(−n/τ1))/(n/τ1) − e^(−n/τ1)] + β3·[(1 − e^(−n/τ2))/(n/τ2) − e^(−n/τ2)].
    Rows without a usable fourth term (BETA3 = 0 and TAU2 = -999.99 in the nominal file, NA in the TIPS file) are
    Nelson-Siegel: the fourth term is zero."""
    cols = [params[p].to_numpy(dtype="float64")[:, None] for p in PARAMS]
    return _svensson(*cols, np.asarray(years, dtype="float64")[None, :])


def svensson_curve(row) -> callable:
    """The zero curve in % of one day, from its six parameters in the order of PARAMS (fast path of the ladders)."""
    p = [np.float64(v) for v in row]
    return lambda t: _svensson(*p, np.asarray(t, dtype="float64"))


# ---- The Bank of England's nominal curve (GLC): zip files of workbooks, one per period of years

BOE_HEADERS = {"months:": 1 / 12, "years:": 1.0}      # label of the maturity row → years per unit


def _number(v) -> float:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else np.nan


def _maturity(v, unit: float) -> float:
    """A maturity of the header in years, on the month when it is one (the short end says 58.00000000000001 months)."""
    months = float(v) * unit * 12
    k = round(months)
    return k / 12 if abs(months - k) < 1e-6 else months / 12


def _boe_sheet(ws, label: str) -> pd.DataFrame:
    """One spot sheet: the maturities of the row that starts with label (months on the short end, years on the long
    curve; blank headers are skipped), then one row per day with a date in the first column (other rows are notes)."""
    rows = ws.iter_rows(values_only=True)
    header = next((r for r in rows if r and isinstance(r[0], str) and r[0].strip().lower() == label), None)
    if header is None:
        raise ValueError(f"foglio {ws.title!r} senza la riga {label}")
    cols = [(i, _maturity(v, BOE_HEADERS[label])) for i, v in enumerate(header) if i and not np.isnan(_number(v))]
    days, values = [], []
    for r in rows:
        if r and isinstance(r[0], date):
            days.append(r[0])
            values.append([_number(r[i]) if i < len(r) else np.nan for i, _ in cols])
    frame = pd.DataFrame(np.array(values, dtype="float64").reshape(len(days), len(cols)),
                         index=pd.DatetimeIndex(pd.to_datetime(days)).normalize(), columns=[m for _, m in cols])
    frame = frame.loc[~frame.index.duplicated(keep="last"), ~frame.columns.duplicated()]
    return frame


def _boe_workbook(content: bytes, name: str) -> pd.DataFrame:
    """The spot curve of one workbook: the long curve, and the short end where the long one has no value."""
    wb = openpyxl.load_workbook(io.BytesIO(content), read_only=True, data_only=True)
    try:
        spots = [ws for ws in wb.worksheets if "spot" in ws.title.lower()]
        long = [ws for ws in spots if "short" not in ws.title.lower()]
        short = [ws for ws in spots if "short" in ws.title.lower()]
        if not long:
            raise ValueError(f"{name}: nessun foglio della curva spot")
        frame = _boe_sheet(long[0], "years:")
        if short:
            frame = frame.combine_first(_boe_sheet(short[0], "months:"))
    finally:
        wb.close()
    return frame.sort_index(axis=1).dropna(how="all")


def read_boe_glc(zips: list[bytes]) -> pd.DataFrame:
    """The Bank of England's nominal spot curve (GLC) from its zip files, in the order given (the history, then the
    current month): only the nominal workbooks are read. Out: zero yields in % (continuously compounded) by day
    (index) and maturity in years (columns, sorted: the short end by month up to 5 years, then every half year); NaN
    where the curve of the day does not reach. A day in two files keeps the later file's values."""
    frames, found = [], []
    for order, content in enumerate(zips):
        try:
            archive = zipfile.ZipFile(io.BytesIO(content))
        except zipfile.BadZipFile as exc:
            raise ValueError(f"file zip della Bank of England illeggibile: {exc}") from None
        with archive:
            for name in archive.namelist():
                if "nominal" not in name.lower() or not name.lower().endswith(".xlsx"):
                    continue
                found.append(name)
                frame = _boe_workbook(archive.read(name), name)
                if not frame.empty:
                    frames.append((order, frame.index.min(), frame))
    if not found:
        raise ValueError("file della Bank of England senza la curva nominale")
    if not frames:
        raise ValueError("curva nominale della Bank of England senza valori")
    frames.sort(key=lambda f: (f[0], f[1]))
    spot = pd.concat([f for _, _, f in frames])
    spot = spot[~spot.index.duplicated(keep="last")].sort_index().sort_index(axis=1).astype("float64")
    spot.index = pd.DatetimeIndex(spot.index, name="date")
    return spot
