"""Utilisation state models and forward simulation of time-weighted average (TWA) rates.

Two models of the *state* (utilisation), both mapped to rates through the curve:

1. TARLogitOU - a threshold AR(1) / discretised OU on x = logit(u), where the speed of
   mean-reversion, the equilibrium and the vol depend on where u sits relative to the kink
   (the IR controller pushes harder above it). Shocks are block-bootstrapped from the
   regime's standardised residuals (filtered historical simulation: fat tails + some
   volatility clustering without assuming a distribution).

2. AnalogModel - the actuarial approach: take every historical date whose distance to the
   kink was close to today's, and replay the logit-utilisation path that followed.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .curve import borrow_rate

EPS = 1e-4


def logit(u):
    u = np.clip(u, EPS, 1 - EPS)
    return np.log(u / (1 - u))


def expit(x):
    return 1 / (1 + np.exp(-x))


# regimes on z = u - uopt: the controller's slope changes discontinuously at the kink.
# (A 3-way split with a "near kink" band was tried; the extra regime is too sparsely
# visited in a 1-2y window to estimate reliably.)
REGIME_EDGES = (0.0,)
REGIME_NAMES = ("below kink", "above kink")


def regime_of(z):
    return np.digitize(z, REGIME_EDGES)


@dataclass
class TARLogitOU:
    min_obs: int = 40
    block: int = 5
    relative: bool = True  # model x = logit(u) - logit(uopt): equilibrium defined relative to the kink
    params: dict = field(default_factory=dict)
    resid: dict = field(default_factory=dict)

    def _x(self, u, uopt):
        return logit(u) - (logit(uopt) if self.relative else 0.0)

    def fit(self, u: pd.Series, uopt: pd.Series) -> "TARLogitOU":
        x = pd.Series(self._x(u.values, uopt.values), index=u.index)
        dx = x.shift(-1) - x
        reg = pd.Series(regime_of((u - uopt).values), index=u.index)
        self.uopt_ref = float(uopt.iloc[-1])
        d = pd.DataFrame({"x": x, "dx": dx, "reg": reg}).dropna()
        pooled = self._ols(d)
        for r in range(len(REGIME_NAMES)):
            dr = d[d.reg == r]
            p = self._ols(dr) if len(dr) >= self.min_obs else None
            if p is None or p["kappa"] <= 0:  # unidentified / explosive: borrow pooled dynamics
                p = dict(pooled, sigma=float(dr.dx.std()) if len(dr) > 5 else pooled["sigma"], pooled=True)
            self.params[r] = p
            e = (dr.dx - (p["a"] + p["b"] * dr.x)) / p["sigma"] if len(dr) > 5 else pd.Series(dtype=float)
            self.resid[r] = e.values if len(e) > 20 else pooled["e_std"]
        return self

    @staticmethod
    def _ols(d: pd.DataFrame) -> dict:
        X = np.c_[np.ones(len(d)), d.x.values]
        coef, *_ = np.linalg.lstsq(X, d.dx.values, rcond=None)
        a, b = coef
        e = d.dx.values - X @ coef
        s = e.std(ddof=2)
        kappa = -b
        mu = a / kappa if kappa > 0 else np.nan
        return {"a": a, "b": b, "kappa": kappa, "mu_x": mu, "mu_u": expit(mu) if kappa > 0 else np.nan,
                "half_life_d": np.log(2) / kappa if kappa > 0 else np.inf, "sigma": s, "n": len(d),
                "e_std": e / s, "pooled": False}

    def table(self) -> pd.DataFrame:
        """Per-regime dynamics. `u_eq` is the regime's equilibrium utilisation at the
        latest kink (each regime's equilibrium can lie outside its own region: it is the
        level the local drift points at, not a level the process sits at)."""
        t = pd.DataFrame({REGIME_NAMES[r]: {k: v for k, v in p.items() if k not in ("e_std", "mu_u")}
                          for r, p in self.params.items()}).T
        shift = logit(self.uopt_ref) if self.relative else 0.0
        t["u_eq"] = [expit(m + shift) if np.isfinite(m) else np.nan for m in t["mu_x"].astype(float)]
        t["resid_kurtosis"] = [pd.Series(self.resid[r]).kurt() for r in self.params]
        return t

    def simulate(self, u0: float, uopt: float, h: int, n: int = 5000, seed: int = 0) -> np.ndarray:
        """Utilisation paths, shape (n, h+1), column 0 = u0. uopt held fixed (frozen curve)."""
        rng = np.random.default_rng(seed)
        x = np.full(n, self._x(u0, uopt))
        shift = logit(uopt) if self.relative else 0.0
        out = np.empty((n, h + 1))
        out[:, 0] = u0
        # block bootstrap: each path keeps a pointer into its regime's residual pool
        ptr = {r: rng.integers(0, len(self.resid[r]), n) for r in self.params}
        for t in range(1, h + 1):
            reg = regime_of(expit(x + shift) - uopt)
            new_block = (t - 1) % self.block == 0
            dx = np.empty(n)
            for r, p in self.params.items():
                m = reg == r
                if not m.any():
                    continue
                pool = self.resid[r]
                if new_block:
                    ptr[r][m] = rng.integers(0, len(pool), m.sum())
                else:
                    ptr[r][m] = (ptr[r][m] + 1) % len(pool)
                dx[m] = p["a"] + p["b"] * x[m] + p["sigma"] * pool[ptr[r][m]]
            x = x + dx
            out[:, t] = expit(x + shift)
        return out


@dataclass
class AnalogModel:
    band: float = 0.02  # match on distance-to-kink within +-2pp

    def fit(self, u: pd.Series, uopt: pd.Series) -> "AnalogModel":
        self.x = logit(u.values)
        self.z = (u - uopt).values
        return self

    def simulate(self, u0: float, uopt: float, h: int, n: int | None = None, seed: int = 0) -> np.ndarray:
        z0, x0 = u0 - uopt, logit(u0)
        T = len(self.x)
        starts = [t for t in range(T - h) if abs(self.z[t] - z0) <= self.band and not np.isnan(self.x[t:t + h + 1]).any()]
        band = self.band
        while len(starts) < 30 and band < 0.2:  # widen if the state is rarely visited
            band *= 1.5
            starts = [t for t in range(T - h) if abs(self.z[t] - z0) <= band]
        paths = np.array([x0 + self.x[t:t + h + 1] - self.x[t] for t in starts])
        if n is not None and len(paths):
            rng = np.random.default_rng(seed)
            paths = paths[rng.integers(0, len(paths), n)]
        return expit(paths)


def twa_rate(u_paths: np.ndarray, uopt, base, s1, s2) -> np.ndarray:
    """Time-weighted average borrow APR (%) over the term: mean of daily rates set on days 0..h-1."""
    r = borrow_rate(u_paths[:, :-1], uopt, base, s1, s2)
    return r.mean(axis=1) * 100
