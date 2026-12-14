"""Public data loaders: Aave V3 market history (DeFiLlama) and rates (FRED).

Notes on the Aave series (verified against an onchain read on 2026-12-14):
  * DeFiLlama `apyBaseBorrow` / `apyBase` for aave-v3 are the *APR* values the
    pool stores (currentVariableBorrowRate / currentLiquidityRate), in percent.
  * totalBorrowUsd / totalSupplyUsd reproduces the utilisation the IR strategy
    sees: mapping it through the live curve reproduces the live rate to <0.5bp.
  * One snapshot per day at ~23:00 UTC. A daily *snapshot*, not a daily average:
    intraday spikes to u=100% are under-sampled.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"

# DeFiLlama pool ids (Aave V3 core market, Ethereum)
POOLS = {
    "USDC": "aa70268e-4b52-42bf-a116-608b370f9501",
    "USDT": "f981a304-bb6c-45b8-b0c5-fd2f515ad23a",
}
# Analysis starts once the markets are mature (both > $100m supply by Apr-2023)
START = "2023-04-01"


def _get(url: str, path: Path, refresh: bool) -> bytes:
    if path.exists() and not refresh:
        return path.read_bytes()
    r = requests.get(url, timeout=60, headers={"User-Agent": "rates-research/0.1"})
    r.raise_for_status()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(r.content)
    return r.content


def load_aave(asset: str, refresh: bool = False) -> pd.DataFrame:
    pid = POOLS[asset]
    raw = _get(f"https://yields.llama.fi/chartLendBorrow/{pid}", RAW / f"llama_{asset}.json", refresh)
    d = pd.DataFrame(json.loads(raw)["data"])
    d["date"] = pd.to_datetime(d["timestamp"]).dt.tz_localize(None).dt.normalize()
    d = d.drop_duplicates("date", keep="last").set_index("date").sort_index()
    out = pd.DataFrame(
        {
            "supply_usd": d["totalSupplyUsd"].astype(float),
            "borrow_usd": d["totalBorrowUsd"].astype(float),
            "borrow_apr": d["apyBaseBorrow"].astype(float),  # % (APR, see module doc)
            "supply_apr": d["apyBase"].astype(float),
        }
    )
    out["u"] = out["borrow_usd"] / out["supply_usd"]
    out = out.asfreq("D")
    out = out.interpolate(limit=3)  # a handful of missing snapshots
    return out


def load_fred(series: str, refresh: bool = False) -> pd.Series:
    raw = _get(
        f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}",
        RAW / f"fred_{series}.csv",
        refresh,
    )
    s = pd.read_csv(io.BytesIO(raw), parse_dates=["observation_date"], na_values=".")
    return s.set_index("observation_date")[series].astype(float).rename(series)


def fed_events(fed_upper: pd.Series, start: str = START) -> pd.DataFrame:
    """FOMC decisions inferred from changes in the target upper bound.

    DFEDTARU changes on the *effective* date (day after the announcement).
    The announcement (14:00 ET) precedes the 23:00 UTC Aave snapshot, so
    event day 0 = announcement date = effective date - 1 day.
    """
    s = fed_upper.dropna()
    ch = s.diff()
    ch = ch[ch.abs() > 0]
    ev = pd.DataFrame({"effective": ch.index, "move_bp": (ch.values * 100).round()})
    ev["date"] = ev["effective"] - pd.Timedelta(days=1)
    ev["direction"] = np.where(ev["move_bp"] > 0, "hike", "cut")
    return ev[ev["date"] >= start].reset_index(drop=True)


def build_panel(refresh: bool = False) -> dict[str, pd.DataFrame]:
    """Daily panel per asset, with SOFR / Fed target / 3m T-bill aligned (ffill)."""
    sofr = load_fred("SOFR", refresh)
    fed = load_fred("DFEDTARU", refresh)
    tb3m = load_fred("DTB3", refresh)
    macro = pd.concat([sofr, fed, tb3m], axis=1).asfreq("D").ffill()
    # SOFR has month/quarter-end spikes; a 5-business-day median is a cleaner policy proxy
    macro["sofr_smooth"] = macro["SOFR"].rolling(7, min_periods=1).median()
    out = {}
    for a in POOLS:
        d = load_aave(a, refresh).join(macro, how="left")
        d[macro.columns] = d[macro.columns].ffill()
        d = d.loc[START:]
        d["basis_borrow"] = d["borrow_apr"] - d["sofr_smooth"]
        d["basis_supply"] = d["supply_apr"] - d["sofr_smooth"]
        out[a] = d
    return out
