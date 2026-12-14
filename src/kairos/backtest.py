"""Out-of-sample backtest of TWA-rate forecasts (the 'base rate') and risk-premium sizing.

At each weekly origin t (no look-ahead):
  * fit the utilisation models on the trailing `train_days` of data up to t
  * simulate u paths for h days, map through the curve live at t (frozen curve)
  * compare with the realised TWA borrow APR over [t, t+h) - which *includes* any
    governance curve change during the term - and with the realised TWA under the
    frozen curve (isolates the utilisation forecast error from curve-change risk).

Benchmarks: persistence (today's rate) and a SOFR-linked forecast
(SOFR_t + trailing-90d mean Aave-SOFR basis).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .curve import borrow_rate
from .utilisation import AnalogModel, TARLogitOU, regime_of, twa_rate, REGIME_NAMES


def realised_twa(r: pd.Series, t: pd.Timestamp, h: int) -> float:
    w = r.loc[t: t + pd.Timedelta(days=h - 1)]
    return float(w.mean()) if len(w) == h else np.nan


def run_backtest(df: pd.DataFrame, params: pd.DataFrame, tenors=(7, 30, 90), step: int = 7,
                 train_days: int = 365, n_sims: int = 3000, start: str | None = None,
                 tar_kwargs: dict | None = None) -> pd.DataFrame:
    u, r = df["u"], df["borrow_apr"]
    first = pd.Timestamp(start) if start else df.index[0] + pd.Timedelta(days=train_days)
    origins = pd.date_range(first, df.index[-1], freq=f"{step}D")
    rows = []
    for t in origins:
        tr = df.loc[t - pd.Timedelta(days=train_days): t]
        ptr = params.loc[tr.index]
        tar = TARLogitOU(**(tar_kwargs or {})).fit(tr["u"], ptr["uopt"])
        ana = AnalogModel().fit(tr["u"], ptr["uopt"])
        p = params.loc[t]
        cp = (p.uopt, p.base, p.slope1, p.slope2)
        u0 = float(u.loc[t])
        basis90 = (df["borrow_apr"] - df["sofr_smooth"]).loc[t - pd.Timedelta(days=90): t].mean()
        for h in tenors:
            real = realised_twa(r, t, h)
            if np.isnan(real):
                continue
            upath = u.loc[t: t + pd.Timedelta(days=h - 1)].values
            real_frozen = float(borrow_rate(upath, *cp).mean() * 100)
            sims = twa_rate(tar.simulate(u0, p.uopt, h, n_sims, seed=h), *cp)
            asims = twa_rate(ana.simulate(u0, p.uopt, h), *cp)
            rows.append({
                "origin": t, "tenor": h, "u0": u0, "z0": u0 - p.uopt,
                "state": REGIME_NAMES[int(regime_of(u0 - p.uopt))],
                "r0": float(r.loc[t]), "sofr0": float(df["sofr_smooth"].loc[t]),
                "realised": real, "realised_frozen_curve": real_frozen,
                "tar_mean": sims.mean(), "tar_q05": np.quantile(sims, .05), "tar_q50": np.median(sims),
                "tar_q95": np.quantile(sims, .95), "tar_pit": (sims <= real_frozen).mean(),
                "ana_mean": asims.mean() if len(asims) else np.nan,
                "ana_q05": np.quantile(asims, .05) if len(asims) else np.nan,
                "ana_q95": np.quantile(asims, .95) if len(asims) else np.nan,
                "ana_n": len(asims),
                "persist": float(r.loc[t]),
                "sofr_linked": float(df["sofr_smooth"].loc[t] + basis90),
            })
    bt = pd.DataFrame(rows)
    bt["curve_change_effect"] = bt.realised - bt.realised_frozen_curve
    return bt


def score(bt: pd.DataFrame) -> pd.DataFrame:
    """Forecast accuracy by tenor (errors in pct pts of APR; target = realised TWA)."""
    out = []
    for h, g in bt.groupby("tenor"):
        for name in ["tar_mean", "ana_mean", "persist", "sofr_linked"]:
            e = g.realised - g[name]
            ef = g.realised_frozen_curve - g[name]
            out.append({"tenor": h, "forecast": name, "n": len(g), "bias": e.mean(), "MAE": e.abs().mean(),
                        "RMSE": np.sqrt((e ** 2).mean()), "MAE_vs_frozen_curve": ef.abs().mean()})
    s = pd.DataFrame(out)
    cov = bt.groupby("tenor").apply(lambda g: pd.Series({
        "tar_90pct_coverage": ((g.realised_frozen_curve >= g.tar_q05) & (g.realised_frozen_curve <= g.tar_q95)).mean(),
        "ana_90pct_coverage": ((g.realised_frozen_curve >= g.ana_q05) & (g.realised_frozen_curve <= g.ana_q95)).mean(),
    }), include_groups=False)
    return s.merge(cov, left_on="tenor", right_index=True)


def premium_table(bt: pd.DataFrame, base: str = "tar_mean", qs=(0.90, 0.95, 0.99)) -> pd.DataFrame:
    """Empirical premium needed on each side so the LP is covered with prob q.

    BUY_FIXED  (trader pays fixed, LP pays floating) -> LP loses if realised > quote:
        premium_fixed(q)   = Q_q(realised - base)
    BUY_FLOATING (trader pays floating, LP pays fixed) -> LP loses if realised < quote:
        premium_floating(q) = Q_q(base - realised)
    Also reports expected shortfall beyond the 95% level (bps of APR).
    """
    rows = []
    for (h, st), g in bt.groupby(["tenor", "state"]):
        e = (g.realised - g[base]) * 100  # bps
        row = {"tenor": h, "state": st, "n_origins": len(g), "mean_err_bp": e.mean()}
        for q in qs:
            row[f"fixed_q{int(q*100)}_bp"] = np.quantile(e, q)
            row[f"floating_q{int(q*100)}_bp"] = np.quantile(-e, q)
        row["fixed_ES95_bp"] = e[e >= np.quantile(e, .95)].mean()
        row["floating_ES95_bp"] = (-e)[(-e) >= np.quantile(-e, .95)].mean()
        rows.append(row)
    return pd.DataFrame(rows)
