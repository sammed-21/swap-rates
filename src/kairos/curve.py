"""Aave V3 kinked interest-rate curve and its (onchain) parameter history."""
from __future__ import annotations

import numpy as np
import pandas as pd


def borrow_rate(u, uopt, base, s1, s2):
    """Variable borrow APR (decimal) as a function of utilisation. Vectorised."""
    u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
    below = base + s1 * u / uopt
    above = base + s1 + s2 * (u - uopt) / (1.0 - uopt)
    return np.where(u <= uopt, below, above)


def supply_rate(u, uopt, base, s1, s2, reserve_factor):
    return borrow_rate(u, uopt, base, s1, s2) * np.clip(u, 0, 1) * (1 - reserve_factor)


def daily_params(hist: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Expand regime table (from onchain.curve_history) to a daily parameter frame."""
    h = hist.sort_values("from_date").set_index("from_date")
    cols = ["uopt", "base", "slope1", "slope2", "reserve_factor"]
    return h[cols].reindex(index.union(h.index)).ffill().reindex(index)


def rate_on_curve(u, p: pd.DataFrame | dict) -> np.ndarray:
    return borrow_rate(u, p["uopt"], p["base"], p["slope1"], p["slope2"])


def decompose_rate_change(u: pd.Series, params: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Split r(t+h) - r(t) into a utilisation part and a governance (curve) part.

    du part    = r_t-curve(u_{t+h}) - r_t-curve(u_t)        (market moved along a fixed curve)
    curve part = r_{t+h}-curve(u_{t+h}) - r_t-curve(u_{t+h})  (governance moved the curve)
    """
    p0 = params
    p1 = params.shift(-horizon)
    u1 = u.shift(-horizon)
    r00 = rate_on_curve(u, p0)
    r01 = rate_on_curve(u1, p0)
    r11 = rate_on_curve(u1, p1)
    return pd.DataFrame({"d_util": r01 - r00, "d_curve": r11 - r01, "d_total": r11 - r00}, index=u.index) * 100
