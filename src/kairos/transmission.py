"""Fed/SOFR -> Aave transmission: event study, distributed-lag pass-through, flow channel."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


def event_study(df: pd.DataFrame, events: pd.DataFrame, cols: list[str],
                pre: int = 10, post: int = 30, base_win: tuple[int, int] = (-5, -1),
                per_bp: float = 25.0) -> pd.DataFrame:
    """Responses x(t0+k) - mean(x over base_win), signed so every event reads as a
    +`per_bp` hike (cuts are flipped and everything scaled by |move|/per_bp).

    Returns long frame: event date, move_bp, k, column, raw change, normalised change.
    """
    rows = []
    for _, ev in events.iterrows():
        t0 = ev["date"]
        scale = ev["move_bp"] / per_bp  # e.g. -50bp cut -> -2
        win = df.loc[t0 - pd.Timedelta(days=pre): t0 + pd.Timedelta(days=post), cols]
        base = df.loc[t0 + pd.Timedelta(days=base_win[0]): t0 + pd.Timedelta(days=base_win[1]), cols].mean()
        for t, r in win.iterrows():
            k = (t - t0).days
            for c in cols:
                ch = r[c] - base[c]
                rows.append({"event": t0.date(), "move_bp": ev["move_bp"], "direction": ev["direction"],
                             "k": k, "col": c, "chg": ch, "chg_norm": ch / scale})
    return pd.DataFrame(rows)


def event_summary(es: pd.DataFrame, horizons=(1, 7, 14, 30)) -> pd.DataFrame:
    """Pass-through per +25bp policy move at given horizons (pct-pt changes)."""
    s = es[es.k.isin(horizons)]
    g = s.groupby(["col", "k"])["chg_norm"]
    out = pd.DataFrame({"mean": g.mean(), "median": g.median(), "std": g.std(), "n": g.count(),
                        "frac_right_sign": s.assign(pos=s.chg_norm > 0).groupby(["col", "k"])["pos"].mean()})
    out["t_stat"] = out["mean"] / (out["std"] / np.sqrt(out["n"]))
    return out


def weekly(df: pd.DataFrame, day: str = "W-WED") -> pd.DataFrame:
    return df.resample(day).last()


def distributed_lag(y: pd.Series, x: pd.Series, lags: int = 8, hac_lags: int = 4) -> pd.DataFrame:
    """dy_t = a + sum_{k=0..L} b_k dx_{t-k} + e  (weekly), Newey-West SEs.

    Returns per-lag coefficients and the cumulative pass-through with 95% CI.
    """
    dy, dx = y.diff(), x.diff()
    X = pd.concat({f"L{k}": dx.shift(k) for k in range(lags + 1)}, axis=1)
    d = pd.concat([dy.rename("dy"), X], axis=1).dropna()
    res = sm.OLS(d["dy"], sm.add_constant(d.drop(columns="dy"))).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})
    names = [f"L{k}" for k in range(lags + 1)]
    b, V = res.params[names].values, res.cov_params().loc[names, names].values
    cum, cse = [], []
    for k in range(lags + 1):
        w = np.r_[np.ones(k + 1), np.zeros(lags - k)]
        cum.append(w @ b)
        cse.append(np.sqrt(w @ V @ w))
    out = pd.DataFrame({"lag_weeks": range(lags + 1), "coef": b, "se": np.sqrt(np.diag(V)),
                        "cum": cum, "cum_se": cse})
    out["cum_lo"], out["cum_hi"] = out.cum - 1.96 * out.cum_se, out.cum + 1.96 * out.cum_se
    out.attrs["nobs"], out.attrs["r2"] = int(res.nobs), float(res.rsquared)
    return out


def flow_channel(df: pd.DataFrame, horizon_w: int = 4) -> pd.DataFrame:
    """Does the onchain-vs-TradFi spread move balances? (the 'capital flight' channel)

    Regress forward `horizon_w`-week log changes of supply, borrow and utilisation on the
    current supply-APR minus 3m T-bill spread (pct pts), controlling for the current
    utilisation level (otherwise the spread just proxies for high-u states that mean-revert
    mechanically). Overlapping obs -> HAC SEs.
    """
    w = weekly(df)
    X = pd.DataFrame({"spread": w["supply_apr"] - w["DTB3"], "u_level": w["u"]})
    out = []
    for name, series, logd in [("supply", w["supply_usd"], True), ("borrow", w["borrow_usd"], True),
                               ("utilisation", w["u"], False)]:
        fwd = (np.log(series).shift(-horizon_w) - np.log(series)) if logd else (series.shift(-horizon_w) - series)
        d = pd.concat([fwd.rename("y"), X], axis=1).dropna()
        for spec, cols in [("spread only", ["spread"]), ("spread + u control", ["spread", "u_level"])]:
            r = sm.OLS(d.y, sm.add_constant(d[cols])).fit(cov_type="HAC", cov_kwds={"maxlags": horizon_w + 1})
            out.append({"dependent": f"{horizon_w}w fwd {'log-chg' if logd else 'chg'} {name}", "spec": spec,
                        "beta_per_1pp_spread": r.params["spread"], "t_stat": r.tvalues["spread"],
                        "r2": r.rsquared, "nobs": int(r.nobs)})
    return pd.DataFrame(out)
