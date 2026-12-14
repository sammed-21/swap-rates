"""Reconstruct the history of Aave V3 interest-rate curve parameters from chain state.

Reads Pool.getReserveData(asset).interestRateStrategyAddress at historical blocks and
then the strategy's parameters, handling both strategy generations:
  * v3.0/3.1 per-reserve strategies: OPTIMAL_USAGE_RATIO(), getBaseVariableBorrowRate(),
    getVariableRateSlope1(), getVariableRateSlope2()  (ray, 1e27)
  * v3.2+ shared strategy: getInterestRateDataBps(asset) -> (uopt, base, s1, s2) in bps

Sampled weekly at 23:00 UTC (the DeFiLlama snapshot time), then bisected to the day.
Needs an RPC that serves archive state; the free public endpoints below do (Dec-2026).
"""
from __future__ import annotations

import time
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import pandas as pd
import requests
from Crypto.Hash import keccak

from .data import RAW

RPCS = ["https://eth.drpc.org", "https://rpc.mevblocker.io"]
POOL = "0x87870Bca3F3fD6335C3F4ce8392D69350B4fA4E2"
ASSETS = {
    "USDC": "0xA0b86991c6218b36c1d19D4a2e9Eb0cE3606eB48",
    "USDT": "0xdAC17F958D2ee523a2206206994597C13D831ec7",
}
MERGE_BLOCK, MERGE_TS = 15537394, 1663224179


def _sel(sig: str) -> str:
    k = keccak.new(digest_bits=256)
    k.update(sig.encode())
    return "0x" + k.hexdigest()[:8]


def _rpc(method: str, params: list):
    last = None
    for attempt in range(12):
        url = RPCS[attempt % len(RPCS)]
        try:
            r = requests.post(url, json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params}, timeout=30)
            j = r.json()
            if "result" in j:
                return j["result"]
            last = j.get("error")
            if "revert" in str(last).lower():
                return None
        except Exception as e:  # network hiccup / non-JSON rate-limit page
            last = e
        time.sleep(min(10, 1.0 * (attempt + 1)))
    raise RuntimeError(f"RPC failed: {method} {last}")


def _call(to: str, data: str, block: int):
    return _rpc("eth_call", [{"to": to, "data": data}, hex(block)])


def _words(h: str) -> list[int]:
    return [int(h[2 + 64 * i: 66 + 64 * i], 16) for i in range((len(h) - 2) // 64)]


_block_cache: dict[int, int] = {}  # (thread-safe enough: idempotent writes)
_head: list[int] = []


def block_at(ts: int) -> int:
    """Last block with timestamp <= ts (post-merge 12s slots; Newton refine).

    The slot-count estimate overshoots (missed slots), so it is clamped to the chain head."""
    if ts in _block_cache:
        return _block_cache[ts]
    if not _head:
        _head.append(int(_rpc("eth_blockNumber", []), 16))
    b = min(MERGE_BLOCK + (ts - MERGE_TS) // 12, _head[0])
    for _ in range(6):
        bts = int(_rpc("eth_getBlockByNumber", [hex(b), False])["timestamp"], 16)
        step = (ts - bts) // 12
        if step == 0:
            break
        b = min(b + step, _head[0])
    while int(_rpc("eth_getBlockByNumber", [hex(b), False])["timestamp"], 16) > ts:
        b -= 1
    _block_cache[ts] = b
    return b


def curve_params(asset: str, block: int) -> dict:
    addr = ASSETS[asset]
    arg = "0" * 24 + addr[2:].lower()
    rd = _words(_call(POOL, _sel("getReserveData(address)") + arg, block))
    strat = "0x" + format(rd[11], "040x")
    out = _call(strat, _sel("getInterestRateDataBps(address)") + arg, block)
    if out and len(out) >= 2 + 64 * 4:
        w = _words(out)[:4]
        uopt, base, s1, s2 = (x / 1e4 for x in w)
    else:
        ray = 1e27
        g = lambda sig: _words(_call(strat, _sel(sig), block))[0] / ray  # noqa: E731
        uopt, base, s1, s2 = (g("OPTIMAL_USAGE_RATIO()"), g("getBaseVariableBorrowRate()"),
                              g("getVariableRateSlope1()"), g("getVariableRateSlope2()"))
    reserve_factor = ((rd[0] >> 64) & 0xFFFF) / 1e4  # ReserveConfiguration bits 64-79
    return {"strategy": strat, "uopt": round(uopt, 6), "base": round(base, 6),
            "slope1": round(s1, 6), "slope2": round(s2, 6), "reserve_factor": reserve_factor}


def _snap_ts(d: pd.Timestamp) -> int:
    return int(datetime(d.year, d.month, d.day, 23, 0, tzinfo=timezone.utc).timestamp())


def _key(p: dict) -> tuple:
    return (p["uopt"], p["base"], p["slope1"], p["slope2"], p["reserve_factor"])


LISTED = {"USDC": "2023-02-01", "USDT": "2023-03-01"}  # first sample date (reserve must exist)


def curve_history(asset: str, start: str | None = None, end: str | None = None,
                  refresh: bool = False) -> pd.DataFrame:
    """Piecewise-constant curve regimes: one row per regime with its first snapshot date."""
    path = RAW / f"curve_history_{asset}.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, parse_dates=["from_date"])
    start = start or LISTED[asset]
    end = end or (pd.Timestamp.utcnow().tz_localize(None).normalize() - pd.Timedelta(days=1))
    dates = list(pd.date_range(start, end, freq="7D"))
    if dates[-1] != pd.Timestamp(end):
        dates.append(pd.Timestamp(end))
    # per-date reads are checkpointed to disk so a rate-limited run can resume
    ckpt = RAW / f"curve_samples_{asset}.json"
    cache: dict[pd.Timestamp, dict] = {}
    if ckpt.exists():
        cache = {pd.Timestamp(k): v for k, v in json.loads(ckpt.read_text()).items()}

    def fetch(ds):
        todo = [d for d in ds if d not in cache]
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = {ex.submit(lambda d: curve_params(asset, block_at(_snap_ts(d))), d): d for d in todo}
            try:
                for f in as_completed(futs):
                    cache[futs[f]] = f.result()
            finally:
                ckpt.write_text(json.dumps({str(k.date()): v for k, v in sorted(cache.items())}))

    fetch(dates)
    print(f"[{asset}] weekly samples done ({len(dates)})", flush=True)
    changed = [(a, b) for a, b in zip(dates[:-1], dates[1:]) if _key(cache[a]) != _key(cache[b])]
    # scan weeks containing a change day by day (a change reverted within one week is missed)
    fetch([d for a, b in changed for d in pd.date_range(a + pd.Timedelta(days=1), b)])
    print(f"[{asset}] {len(changed)} weeks with changes resolved to the day", flush=True)
    rows = [{"from_date": dates[0], **cache[dates[0]]}]
    for d in sorted(cache):
        if d > dates[0] and _key(cache[d]) != _key(rows[-1]):
            rows.append({"from_date": d, **cache[d]})
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df
