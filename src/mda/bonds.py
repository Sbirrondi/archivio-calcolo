"""Bond arithmetic of the reconstructions (design §9): discount factors from par yields or zero yields, the price of a
semiannual bond, and the one-period return of a ladder of constant-maturity par bonds bought at t and priced at t′.

Conventions (§9.1): yields in %; simple interest up to 6 months, semiannual compounding beyond; Δ in years =
days/365.25; flows every 6 months, counted back from the maturity. On a zero curve (GSW, ECB, BoE) the par bonds can
pay once a year (per_year=1, euro area government bonds) instead of twice."""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

DiscountFn = Callable[[np.ndarray], np.ndarray]
HALF = 0.5


def df_from_par(years: np.ndarray, par_pct: np.ndarray, max_years: float | None = None) -> DiscountFn:
    """Discount factors from par yields at the nodes. Par yields are interpolated linearly on the semiannual grid
    (constant before the first node and after the last); the grid is bootstrapped bond by bond; up to 6 months
    DF(t) = 1/(1 + y·t); between grid points log-linear; beyond the grid the last forward rate."""
    years = np.asarray(years, dtype="float64")
    par = np.asarray(par_pct, dtype="float64") / 100.0
    order = np.argsort(years)
    years, par = years[order], par[order]
    top = max(float(years[-1]), max_years or 0.0, HALF)
    grid = HALF * np.arange(1, int(np.ceil(top / HALF - 1e-9)) + 1)
    coupons = np.interp(grid, years, par)
    dfs = np.empty(len(grid))
    paid = 0.0
    for k, c in enumerate(coupons):
        dfs[k] = (1.0 - c / 2.0 * paid) / (1.0 + c / 2.0)
        paid += dfs[k]
    log_dfs = np.log(dfs)
    last_slope = (log_dfs[-1] - log_dfs[-2]) / HALF if len(grid) > 1 else np.log(dfs[0]) / HALF

    def df(t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype="float64")
        out = np.empty_like(t)
        short = t <= HALF
        out[short] = 1.0 / (1.0 + np.interp(t[short], years, par) * t[short])
        mid = ~short & (t <= grid[-1])
        out[mid] = np.exp(np.interp(t[mid], grid, log_dfs))
        far = t > grid[-1]
        out[far] = np.exp(log_dfs[-1] + last_slope * (t[far] - grid[-1]))
        return out
    return df


def df_from_zero(zero_pct: Callable[[np.ndarray], np.ndarray]) -> DiscountFn:
    """Discount factors from continuously compounded zero yields in % (GSW): DF(t) = exp(−z(t)/100 · t)."""
    def df(t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype="float64")
        return np.exp(-np.asarray(zero_pct(t), dtype="float64") / 100.0 * t)
    return df


def par_coupon_from_nodes(years: np.ndarray, par_pct: np.ndarray, m: float) -> float:
    """The coupon of a par bond of maturity m: the par yield interpolated linearly between the nodes (§9.1 point 3)."""
    years = np.asarray(years, dtype="float64")
    order = np.argsort(years)
    return float(np.interp(m, years[order], np.asarray(par_pct, dtype="float64")[order]))


def _flow_times(residual: float) -> np.ndarray:
    """Coupon dates of a semiannual bond, counted back from its residual maturity, all after 0."""
    return residual - HALF * np.arange(int(np.floor(residual / HALF + 1e-9)) + 1)[::-1] if residual > 0 else np.empty(0)


def par_coupon_from_df(df: DiscountFn, m: float) -> float:
    """Semiannual coupon in % that prices a bond of maturity m at 100 on a curve of discount factors (GSW)."""
    times = _flow_times(m)
    times = times[times > 1e-12]
    return float(200.0 * (1.0 - df(np.array([m]))[0]) / df(times).sum())


def _flows(coupon_pct: float, residual: float) -> tuple[np.ndarray, np.ndarray]:
    """Times and cash flows per 100 of a semiannual bond: coupon c/2 at each date, 100 more at maturity."""
    times = _flow_times(residual)
    times = times[times > 1e-12]
    cash = np.full(len(times), coupon_pct / 2.0)
    if len(cash):
        cash[-1] += 100.0
    return times, cash


def bond_price(df: DiscountFn, coupon_pct: float, residual: float) -> float:
    """Full price per 100 of a semiannual bond with the given coupon and residual maturity in years."""
    times, cash = _flows(coupon_pct, residual)
    return float((cash * df(times)).sum())


def bond_return(df_t: DiscountFn, df_t1: DiscountFn, coupon_pct: float, m: float, delta: float) -> float:
    """Return from t to t′ of the bond bought at t with coupon c and maturity m: full price at t′ (residual m − Δ, curve
    of t′) plus the coupons paid in between, over the full price at t on the curve of t. With maturities off the
    semiannual grid the first coupon is short and the full price at t is not 100: counting 100 would earn its
    accrued part for free."""
    times, cash = _flows(coupon_pct, m)
    left = times - delta
    alive = left > 1e-12
    value = (cash[alive] * df_t1(left[alive])).sum() + cash[~alive].sum()
    return float(value / (cash * df_t(times)).sum() - 1.0)


def band_return(df_t: DiscountFn, df_t1: DiscountFn, coupons_pct: np.ndarray, maturities: np.ndarray,
                delta: float) -> float:
    """Return of the ladder from t to t′: the simple mean of the bond returns over the maturities (§9.1 points 3-4)."""
    return float(np.mean([bond_return(df_t, df_t1, c, m, delta) for c, m in zip(coupons_pct, maturities)]))


# --------------------------------------------------------------------------- daily returns of the ladders (§9.1-§9.2)

def _grid(a: float, b: float, step_months: int) -> np.ndarray:
    return np.arange(int(round(a * 12)), int(round(b * 12)) + 1, step_months) / 12.0


def _par_valid(curve: pd.DataFrame, a: float, b: float) -> pd.Series:
    """Days with every node in [a, b], the first node from b on, and at least one node shorter than a (§9.1)."""
    cols = np.array(curve.columns, dtype="float64")
    above = cols[cols >= b - 1e-9]
    below = cols[cols < a - 1e-9]
    if len(above) == 0 or len(below) == 0:
        return pd.Series(False, index=curve.index)
    need = list(cols[(cols >= a - 1e-9) & (cols <= b + 1e-9)]) + [above.min()]
    return curve[sorted(set(need))].notna().all(axis=1) & curve[list(below)].notna().any(axis=1)


def _returns(days: list, values: dict) -> pd.Series:
    out = pd.Series(values, dtype="float64")
    out.index = pd.DatetimeIndex(out.index, name="date")
    out.attrs["first_day"] = days[0] if days else None
    return out


def _flow_grid(maturities: np.ndarray, per_year: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Times of every flow of every maturity (rows: maturities; column 0: the maturity itself), one every
    1/per_year years counted back from the maturity, and the mask of the real flows; where there is no flow the time
    is a harmless 1.0, masked out by the caller."""
    period = 1.0 / per_year
    j = np.arange(int(np.floor(maturities.max() / period + 1e-9)) + 1)
    tau = maturities[:, None] - period * j[None, :]
    alive = tau > 1e-12
    return np.where(alive, tau, 1.0), alive


def ladder_return(df_t: DiscountFn, df_t1: DiscountFn, coupons_pct: np.ndarray, maturities: np.ndarray,
                  delta: float, per_year: int = 2) -> float:
    """band_return computed on all maturities at once: the same number, a hundred times faster. With per_year=1 the
    bonds pay the whole coupon once a year."""
    ms = np.asarray(maturities, dtype="float64")
    tau, alive = _flow_grid(ms, per_year)
    cash = np.where(alive, np.asarray(coupons_pct, dtype="float64")[:, None] / per_year, 0.0)
    cash[:, 0] += 100.0
    p0 = (cash * df_t(tau.ravel()).reshape(tau.shape)).sum(axis=1)
    left = tau - delta
    later = alive & (left > 1e-12)
    d1 = df_t1(np.where(later, left, 1.0).ravel()).reshape(tau.shape)
    p1 = np.where(later, cash * d1, 0.0).sum(axis=1) + np.where(alive & ~later, cash, 0.0).sum(axis=1)
    return float(np.mean(p1 / p0 - 1.0))


def par_coupons_from_df(df: DiscountFn, maturities: np.ndarray, per_year: int = 2) -> np.ndarray:
    """par_coupon_from_df for all maturities at once: the yearly coupon in % that prices each bond at 100 (full price)
    with per_year flows a year."""
    tau, alive = _flow_grid(np.asarray(maturities, dtype="float64"), per_year)
    d = df(tau.ravel()).reshape(tau.shape)
    return 100.0 * per_year * (1.0 - d[:, 0]) / np.where(alive, d, 0.0).sum(axis=1)


def par_ladder_returns(curve: pd.DataFrame, a: float, b: float, step_months: int) -> pd.Series:
    """Daily returns of the band [a, b] years on the CMT par curve (cmt_curve's shape), indexed by t′. A day without
    the band's nodes is skipped and the next return covers the gap (§9.1 point 5); attrs["first_day"] is the base day."""
    ms = _grid(a, b, step_months)
    cols = np.array(curve.columns, dtype="float64")
    values = curve.to_numpy(dtype="float64")
    rows = np.flatnonzero(_par_valid(curve, a, b).to_numpy())
    days = list(curve.index[rows])
    out, prev = {}, None
    for i, day in zip(rows, days):
        ok = np.isfinite(values[i])
        years, par = cols[ok], values[i][ok]
        df = df_from_par(years, par)
        if prev is not None:
            p_day, p_years, p_par, p_df = prev
            out[day] = ladder_return(p_df, df, np.interp(ms, p_years, p_par), ms, (day - p_day).days / 365.25)
        prev = (day, years, par, df)
    return _returns(days, out)


def svensson_curves(params: pd.DataFrame) -> list[tuple[pd.Timestamp, DiscountFn]]:
    """The discount curve of every day with usable Svensson parameters (read_gsw, read_ecb_yc): β0–β2 and τ1 > 0;
    without β3 and τ2 the day is Nelson-Siegel."""
    from mda.curves import PARAMS, svensson_curve
    arr = params[list(PARAMS)].to_numpy(dtype="float64")
    ok = np.isfinite(arr[:, :3]).all(axis=1) & np.isfinite(arr[:, 4]) & (arr[:, 4] > 0)
    return [(params.index[i], df_from_zero(svensson_curve(arr[i]))) for i in np.flatnonzero(ok)]


def curve_ladder_returns(day_curves: list[tuple[pd.Timestamp, DiscountFn]], a: float, b: float, step_months: int,
                         per_year: int = 2) -> pd.Series:
    """Daily returns of the band [a, b] years on a sequence of discount curves (one per day): coupons that price at
    par on the curve of t, prices on the curve of t′, per_year flows a year."""
    ms = _grid(a, b, step_months)
    days = [day for day, _ in day_curves]
    out, prev = {}, None
    for day, df in day_curves:
        if prev is not None:
            p_day, p_df = prev
            out[day] = ladder_return(p_df, df, par_coupons_from_df(p_df, ms, per_year), ms,
                                     (day - p_day).days / 365.25, per_year)
        prev = (day, df)
    return _returns(days, out)


def grid_curves(spots: pd.DataFrame) -> list[tuple[pd.Timestamp, DiscountFn]]:
    """The discount curve of every day of a curve given as continuously compounded zero yields in % on a grid of
    maturities in years (read_boe_glc): linear between the maturities of the day, flat before the first and after the
    last one; a day without values is not a curve."""
    spots = spots.sort_index(axis=1)
    years = spots.columns.to_numpy(dtype="float64")
    values = spots.to_numpy(dtype="float64")
    out = []
    for i, day in enumerate(spots.index):
        ok = np.isfinite(values[i])
        if ok.any():
            x, y = years[ok], values[i, ok]
            out.append((day, df_from_zero(lambda t, x=x, y=y: np.interp(t, x, y))))
    return out


def zero_ladder_returns(params: pd.DataFrame, a: float, b: float, step_months: int, per_year: int = 2) -> pd.Series:
    """Daily returns of the band [a, b] on a Svensson curve (read_gsw's or read_ecb_yc's parameters): coupons that
    price at par on the curve of t, prices on the curve of t′; a day is valid when its parameters are there."""
    return curve_ladder_returns(svensson_curves(params), a, b, step_months, per_year)


def zero_bill_returns(day_curves: list[tuple[pd.Timestamp, DiscountFn]], months: list[int]) -> pd.Series:
    """Daily returns of a ladder of zero-coupon bills of the given months on a sequence of discount curves (the 0–1
    year bands of the ECB and BoE curves): r = mean of DF_t′(m − Δ)/DF_t(m) − 1, a matured bill is worth 1."""
    ms = np.asarray(months, dtype="float64") / 12.0
    days = [day for day, _ in day_curves]
    out, prev = {}, None
    for day, df in day_curves:
        if prev is not None:
            p_day, p_df = prev
            left = ms - (day - p_day).days / 365.25
            later = left > 1e-12
            now = np.where(later, df(np.where(later, left, 1.0)), 1.0)
            out[day] = float(np.mean(now / p_df(ms)) - 1.0)
        prev = (day, df)
    return _returns(days, out)


def _bill_prices(nodes: pd.Series, maturities: np.ndarray) -> np.ndarray:
    """Prices per 1 of zero-coupon bills (§9.2): yield in % interpolated linearly in maturity, converted to a
    continuous rate (simple interest up to 6 months, semiannual beyond), P = exp(−z·m); a matured bill is worth 1."""
    years, par = nodes.index.to_numpy(dtype="float64"), nodes.to_numpy(dtype="float64") / 100.0
    m = np.asarray(maturities, dtype="float64")
    y = np.interp(np.clip(m, 0.0, None), years, par)
    safe = np.where(m > 0, m, 1.0)
    z = np.where(m <= HALF, np.log1p(y * safe) / safe, 2.0 * np.log1p(y / 2.0))
    return np.where(m > 0, np.exp(-z * m), 1.0)


def bill_ladder_returns(curve: pd.DataFrame, months: list[int]) -> pd.Series:
    """Daily returns of the bills ladder (§9.2): r = mean of P_t′(m − Δ)/P_t(m) − 1. A day is valid with the 12-month
    node and a node of 3 months or less."""
    cols = np.array(curve.columns, dtype="float64")
    keep = cols <= 1.0 + 1e-9
    short = cols <= 0.25 + 1e-9
    if not np.any(np.isclose(cols, 1.0)) or not short.any():
        return _returns([], {})
    values = curve.to_numpy(dtype="float64")
    one = int(np.flatnonzero(np.isclose(cols, 1.0))[0])
    valid = np.isfinite(values[:, one]) & np.isfinite(values[:, short]).any(axis=1)
    rows = np.flatnonzero(valid)
    days = list(curve.index[rows])
    ms = np.asarray(months, dtype="float64") / 12.0
    out, prev = {}, None
    for i, day in zip(rows, days):
        ok = keep & np.isfinite(values[i])
        nodes = pd.Series(values[i][ok], index=cols[ok])
        if prev is not None:
            p_day, p_nodes = prev
            delta = (day - p_day).days / 365.25
            out[day] = float(np.mean(_bill_prices(nodes, ms - delta) / _bill_prices(p_nodes, ms)) - 1.0)
        prev = (day, nodes)
    return _returns(days, out)


def index_levels(returns: pd.Series, first_day: pd.Timestamp, base: float = 100.0) -> pd.Series:
    """Index levels: `base` on the first day, then the cumulative product of the returns."""
    levels = base * (1.0 + returns.astype("float64")).cumprod()
    out = pd.concat([pd.Series([base], index=pd.DatetimeIndex([first_day])), levels])
    out.index = pd.DatetimeIndex(out.index, name="date")
    return out


# --------------------------------------------------------------------------- TIPS (§9.3)

def _month_start(days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(days.values.astype("datetime64[M]"))


def treasury_cpi(cpi_nsa: pd.Series) -> pd.Series:
    """Monthly CPI as the TIPS rule uses it: a month missing between two published ones gets the Treasury's index
    number. 31 CFR part 356, appendix B, I.4(iv) (eCFR, read by the probe on 29/11/2026): "If the CPI for a
    particular month is not reported by the last day of the following month, we will announce an index number based
    on the last available twelve-month change in the CPI." (b) generalizes it "for the last reported CPI issued N
    months prior to month M", and (c): "we will use the last CPI that has been reported to calculate CPI numbers for
    months for which the CPI has not been reported timely". The two formulas are images (Federal Register of 28/7/2004,
    ER28JY04.004 and .005, read by the probe): CPI(M) = CPI(M−1) · (CPI(M−1)/CPI(M−13))^(1/12) and, in general,
    CPI(M) = CPI(M−N) · (CPI(M−N)/CPI(M−N−12))^(N/12). Months after the last published one are not filled:
    a gap at the end is a CPI not out yet (or an input not up to date), never a number to invent."""
    cpi = cpi_nsa.astype("float64").dropna()
    cpi.index = pd.DatetimeIndex(cpi.index).normalize()
    if cpi.empty:
        return cpi
    months = pd.date_range(cpi.index.min(), cpi.index.max(), freq="MS")
    values = cpi.reindex(months).to_numpy(dtype="float64", copy=True)
    reported = np.isfinite(values)
    last = None
    for k in range(len(values)):
        if reported[k]:
            last = k
            continue
        if last is None or last < 12 or not np.isfinite(values[last - 12]):
            continue
        n = k - last
        values[k] = values[last] * (values[last] / values[last - 12]) ** (n / 12)
    return pd.Series(values, index=months, dtype="float64")


def ref_cpi(cpi_nsa: pd.Series, days: pd.DatetimeIndex) -> pd.Series:
    """Daily reference CPI of the Treasury (§9.3): RefCPI(d) = CPI(M−3) + (day(d) − 1)/days(M) · (CPI(M−2) − CPI(M−3)),
    from the monthly not seasonally adjusted CPI (periods on the first of the month), with the Treasury's index
    number for a month not published (treasury_cpi). NaN where a month needed is still missing."""
    cpi = treasury_cpi(cpi_nsa)
    days = pd.DatetimeIndex(days)
    month = _month_start(days)
    c3 = cpi.reindex(month - pd.DateOffset(months=3)).to_numpy()
    c2 = cpi.reindex(month - pd.DateOffset(months=2)).to_numpy()
    frac = (days.day.to_numpy() - 1) / days.days_in_month.to_numpy()
    return pd.Series(c3 + frac * (c2 - c3), index=days, dtype="float64")


def tips_ladder_returns(real: pd.DataFrame, refcpi: pd.Series, a: float, b: float, step_months: int,
                        zero: bool) -> pd.Series:
    """Daily nominal returns of a TIPS band: the real return of the par-bond ladder on the real curve (GSW TIPS
    parameters with zero=True, DFII nodes with zero=False), then (1 + r_real) · RefCPI(t′)/RefCPI(t) − 1 (§9.3).
    A return whose RefCPI is missing on t or t′ is dropped, and the next one starts from the last day kept."""
    real_r = zero_ladder_returns(real, a, b, step_months) if zero else par_ladder_returns(real, a, b, step_months)
    first = real_r.attrs.get("first_day")
    if first is None or real_r.empty:
        return _returns([], {})
    days = [first] + list(real_r.index)
    ref = refcpi.reindex(pd.DatetimeIndex(days)).to_numpy(dtype="float64")
    out, base, growth, first_kept = {}, None, 1.0, None
    for k, r in enumerate(real_r.to_numpy()):
        if base is None:
            if not np.isfinite(ref[k]):
                continue                    # no reference CPI yet: the index has not started
            base, growth, first_kept = k, 1.0, first_kept or days[k]
        growth *= 1.0 + r
        if not np.isfinite(ref[k + 1]):
            continue                        # carry the real growth to the next day with a reference CPI
        out[days[k + 1]] = growth * ref[k + 1] / ref[base] - 1.0
        base, growth = k + 1, 1.0
    return _returns([first_kept] if first_kept is not None else [], out)
