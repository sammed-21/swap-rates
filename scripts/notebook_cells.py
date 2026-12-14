"""Cell sources for notebooks/01_transmission_and_utilisation.ipynb (built by build_notebook.py)."""

CELLS = [
("md", r"""
# Aave USDC rates: Fed transmission, utilisation dynamics, and risk-premium sizing

*Research notebook. Data through 2026-12-14. Rebuild with `.venv/bin/python scripts/build_notebook.py`.*

**Questions**
1. Does a Fed/SOFR move transmit into Aave V3 USDC borrow rates, and **through which channel** (market utilisation vs governance changes to the rate curve)? With what lag?
2. Can a state (utilisation) model forecast the time-weighted average (TWA) rate over 7/30/90 days better than naive or SOFR-linked forecasts?
3. How large must the risk premium be, per side and tenor, for an LP quoting around that forecast?

**Data.** Aave V3 Ethereum USDC/USDT daily snapshots (DeFiLlama `chartLendBorrow`, ~23:00 UTC), SOFR, Fed target upper bound and 3m T-bill (FRED). **Plus the full onchain history of the interest-rate-curve parameters**, read from archive state (`Pool.getReserveData → strategy`) weekly and resolved to the day. That history is what makes the channel decomposition possible.
"""),
("code", r"""
import sys, warnings
from pathlib import Path
ROOT = Path.cwd().parent
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from IPython.display import display, Markdown

from kairos.data import build_panel, fed_events
from kairos.onchain import curve_history
from kairos.curve import daily_params, rate_on_curve, decompose_rate_change
from kairos import transmission as tm
from kairos.utilisation import TARLogitOU, AnalogModel, twa_rate
from kairos.backtest import run_backtest, score, premium_table
from kairos import plots

pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30); pd.set_option("display.precision", 3)
FIG, TAB = ROOT / "outputs" / "figures", ROOT / "outputs" / "tables"
FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)
REFRESH = False      # True: re-download DeFiLlama/FRED and re-read curve history from chain
ASSET = "USDC"

P = build_panel(refresh=REFRESH)
d = P[ASSET].copy()
hist = curve_history(ASSET, refresh=REFRESH)
prm = daily_params(hist, d.index)
events = fed_events(d["DFEDTARU"])
print(f"{ASSET}: {d.index[0].date()} → {d.index[-1].date()}  ({len(d)} days), {len(hist)} curve regimes, {len(events)} FOMC moves")
"""),
("md", r"""
## 0. Data checks

The DeFiLlama `apyBaseBorrow` field is actually the pool's stored **APR**, not an APY. Mapping DeFiLlama's borrow/supply ratio through the onchain curve that was live each day should therefore reproduce the observed rate. If it does, (a) the utilisation series is the one the strategy contract sees and (b) the reconstructed curve history is complete.
"""),
("code", r"""
d["model_rate"] = rate_on_curve(d.u, prm) * 100
err_bp = (d.borrow_apr - d.model_rate).abs() * 100
print(f"|observed − curve(u)|: median {err_bp.median():.2f}bp, p95 {err_bp.quantile(.95):.2f}bp, "
      f"days > 10bp: {(err_bp > 10).sum()} of {len(err_bp)}")
display(d.loc[err_bp.nlargest(3).index, ["u", "borrow_apr", "model_rate"]])
"""),
("md", r"""
The fit is essentially exact. The handful of misses are days pinned at u≈100%, where the snapshot and the rate update fall in different blocks. **Every daily rate move can therefore be split exactly into a utilisation part (moving along a fixed curve) and a governance part (the curve itself moving).**

## 1. The curve is not fixed: governance changes it about every six weeks
"""),
("code", r"""
h = hist.drop(columns="strategy").copy()
h["kink_rate_%"] = (h.base + h.slope1) * 100
h["rate_at_u85_%"] = rate_on_curve(0.85, h) * 100
h.to_csv(TAB / f"curve_history_{ASSET}.csv", index=False)
gap = h.from_date.diff().dt.days.iloc[1:]
print(f"{len(h)-1} parameter changes in {(d.index[-1]-h.from_date.iloc[0]).days/365:.1f}y; median gap {gap.median():.0f} days")
display(h.assign(from_date=h.from_date.dt.date).round({"kink_rate_%": 2, "rate_at_u85_%": 2}).set_index("from_date"))
"""),
("code", r"""
d["gov_rate_u85"] = rate_on_curve(0.85, prm) * 100   # governance-set rate at a fixed utilisation
fig, ax = plt.subplots(figsize=(10, 3.4))
ax.step(d.index, d.gov_rate_u85, where="post", color=plots.BLUE, label="curve rate at u=85% (governance)")
ax.step(d.index, d.DFEDTARU, where="post", color=plots.ORANGE, label="Fed target upper")
for t in events.date: ax.axvline(t, color=plots.GRAY, lw=.7, ls=":")
plots.end_labels(ax, d.index[-1], [(d.gov_rate_u85.iloc[-1], "curve @85%", plots.BLUE),
                                   (d.DFEDTARU.iloc[-1], "Fed upper", plots.ORANGE)], min_gap=0.55)
ax.set_ylabel("% APR"); ax.set_title("Holding utilisation fixed: the governance-set rate vs the Fed")
ax.text(0, -.16, "Dotted: FOMC decisions. Curve rate at a fixed u=85% isolates parameter changes from market moves.",
        transform=ax.transAxes, fontsize=8, color=plots.INK2)
fig.savefig(FIG / "01_curve_vs_fed.png"); plt.show()
"""),
("md", r"""
Two regimes stand out:
* **2024 → Q1 2025 (demand-driven):** governance set the curve far *above* the Fed, raising it even as the Fed cut (the Dec-2024 cut coincided with a +7pp kink-rate increase). Crypto leverage demand set the price.
* **Mid-2025 → now (policy-anchored):** the kink rate converges on the Fed target (kink − Fed upper ≈ +1–2pp in H2-2025, +0.3–0.5pp through 2026), and since October 2025 the curve change preceding each Fed move has had the Fed's sign.

## 2. Transmission

### 2a. Levels and the Aave–SOFR basis
"""),
("code", r"""
fig = plots.rates_vs_policy(d, events, f"Aave V3 {ASSET} rates vs the Fed target")
fig.savefig(FIG / "02_rates_vs_fed.png"); plt.show()
basis = d.groupby(d.index.year)[["basis_borrow", "basis_supply"]].agg(["mean", "std", lambda s: s.quantile(.95)])
basis.columns = [f"{a}_{b if isinstance(b,str) else 'p95'}".replace("<lambda_0>", "p95") for a, b in basis.columns]
display(basis.round(2))
"""),
("md", r"""
### 2b. Classic event study: SOFR moves 1:1 overnight, Aave does not

Each FOMC move is scaled to a +25bp hike (cuts flipped). The baseline is the mean over days −5…−1.
"""),
("code", r"""
d["cum_util"]  = decompose_rate_change(d.u, prm, 1).d_util.cumsum().shift(1).fillna(0)
d["cum_curve"] = decompose_rate_change(d.u, prm, 1).d_curve.cumsum().shift(1).fillna(0)
cols = ["SOFR", "borrow_apr", "supply_apr", "u", "cum_util", "cum_curve"]
es = tm.event_study(d, events, cols, pre=10, post=30)
summ = tm.event_summary(es, (1, 7, 14, 30))
summ.round(3).to_csv(TAB / "event_study_summary.csv")
display(summ.loc[["SOFR", "borrow_apr", "cum_util", "cum_curve"]].round(3))
fig = plots.event_paths(es, {"SOFR": "SOFR", "borrow_apr": "Aave borrow APR", "u": "Aave utilisation (Δ, fraction)"},
                        "Response to a +25bp FOMC move (10 decisions, 2023–2026)")
fig.savefig(FIG / "03_event_study.png"); plt.show()
"""),
("md", r"""
Against a short pre-event baseline the Aave response is small, sign-unstable (right sign in only about 5–6 of 9–10 events) and insignificant. Utilisation does not react to the decision at all. This is the "weak, lagged or even inverted" transmission that Kairos describes. Before concluding there is no transmission, though, check *when* the curve moves relative to the decision.

### 2c. The real channel: governance moves the curve *ahead of* the FOMC
"""),
("code", r"""
rows = []
for _, e in events.iterrows():
    g = lambda o: d.gov_rate_u85.asof(e.date + pd.Timedelta(days=o))
    rows.append({"FOMC": e.date.date(), "move_bp": int(e.move_bp),
                 "curve@85 Δ[-45,-1]": g(-1) - g(-45), "Δ[0,+30]": g(30) - g(0),
                 "same sign as Fed (pre)": np.sign(g(-1) - g(-45)) == np.sign(e.move_bp) if abs(g(-1) - g(-45)) > 1e-9 else None})
ant = pd.DataFrame(rows); display(ant.round(2))
ant.to_csv(TAB / "governance_anticipation.csv", index=False)

chg = hist.from_date.iloc[1:]
window = 30
near = sum(any(0 <= (f - c).days <= window for f in events.date) for c in chg)
span = d.loc[chg.min():].index
p0 = np.mean([any(0 <= (f - t).days <= window for f in events.date) for t in span])
bt_ = stats.binomtest(near, len(chg), p0, alternative="greater")
fig = plots.anticipation_bars(ant, "Pre-FOMC curve changes vs the Fed move: same sign in 5 of 7 cases, and in each of the last 4")
fig.savefig(FIG / "03b_governance_anticipation.png"); plt.show()
print(f"Curve changes within {window}d before an FOMC decision: {near}/{len(chg)} = {near/len(chg):.0%} "
      f"vs {p0:.0%} of calendar days → binomial p = {bt_.pvalue:.3f}")
"""),
("code", r"""
dec = decompose_rate_change(d.u, prm, 1)
fig = plots.decomposition_bars(dec.dropna(), "What moved the USDC borrow rate each month: market vs governance")
fig.savefig(FIG / "04_decomposition.png"); plt.show()
m = dec.resample("QE").sum()[["d_util", "d_curve"]]
print("Quarterly |Δrate| attributable to curve changes: "
      f"{(m.d_curve.abs().sum() / (m.d_curve.abs().sum() + m.d_util.abs().sum())):.0%} of gross quarterly moves")
"""),
("md", r"""
### 2d. The "capital flight" channel: do balances chase the onchain vs T-bill spread?

If Fed moves transmitted through flows, a higher Aave supply APR relative to T-bills should attract supply. The spread is mechanically correlated with utilisation, so the second specification controls for the utilisation level.
"""),
("code", r"""
fc = pd.concat({a: tm.flow_channel(P[a]) for a in P}, names=["asset"]).droplevel(1)
fc.to_csv(TAB / "flow_channel.csv"); display(fc.round(4))
"""),
("md", r"""
Controlling for utilisation, **supply does not respond to the spread** (t ≈ 0.3–0.5 for both stablecoins). The raw-spread result is a utilisation artefact. Big balance moves happen, but they are idiosyncratic: whale deposits and withdrawals, leverage unwinds, and incentive campaigns (e.g. 2026-11-19: +$1.2B USDC supply in a day, u −32pp).

### 2e. Distributed-lag pass-through (weekly, Newey–West)
With only 10 policy moves and fat-tailed weekly rate changes, this is reported for completeness. Confidence intervals are wide.
"""),
("code", r"""
w = tm.weekly(d)
dl = {lab: tm.distributed_lag(w[c], w.DFEDTARU, lags=12) for lab, c in
      [("borrow APR (total)", "borrow_apr"), ("governance part", "cum_curve"), ("curve rate @ u=85%", "gov_rate_u85")]}
display(pd.concat({k: v.set_index("lag_weeks")[["cum", "cum_lo", "cum_hi"]].iloc[[0, 2, 4, 8, 12]] for k, v in dl.items()}, axis=1).round(2))
"""),
("md", r"""
### Transmission: conclusions
* **Market channel ≈ 0.** Utilisation does not respond to policy moves, and balances do not chase the TradFi spread once utilisation is controlled for.
* **Governance channel = the transmission mechanism.** Curve changes account for ~46% of gross quarterly rate moves, and they cluster in the 30 days *before* FOMC decisions (38% of changes vs 21% of days, p≈0.03). Each of the last four Fed moves (Oct-2025 → Dec-2026) was preceded by a same-sign curve change of 0.28–0.46pp at fixed u=85%, i.e. roughly 1–2× the 25bp policy move. Transmission is **anticipatory**: the curve resets on expectations, typically 1–6 weeks *before* the decision, so a post-announcement event window sees nothing. Of the seven moves with a pre-decision curve change, five had the Fed's sign; the two exceptions (Dec-2024, Sep-2025) were demand-driven increases.
* **Regime-dependent.** In demand-driven regimes (2024, Q1-2025) governance moves with crypto demand and can move *against* the Fed. The Aave–Fed spread at the kink was +4–5.6pp then, versus +0.3–0.5pp now.
* **Pricing implication:** a Fed move is a **jump risk in the curve** with a known schedule (FOMC dates) and a partly observable sign (futures-implied path). It belongs in a separate, calendar-aware premium component, not inside a utilisation model.

## 3. Utilisation model

State: $x_t = \mathrm{logit}(u_t) - \mathrm{logit}(u^*_t)$, i.e. utilisation measured relative to the live kink $u^*$, since the controller targets the kink and governance moves it. Dynamics: threshold AR(1) (a discretised OU), with separate speed, equilibrium and vol below vs above the kink. Shocks come from a 5-day block bootstrap of each regime's standardised residuals, which keeps the fat tails from whale flows without assuming a distribution. The model is fitted on a trailing 365 days.

In the backtest, the kink-relative state beat raw logit(u), and the 365-day window beat a 540-day one: 90% interval coverage was 0.90/0.91/0.78 vs 0.87/0.86/0.70 at 7/30/90d (origins from Oct 2024).
"""),
("code", r"""
tr = d.iloc[-366:]
tar = TARLogitOU().fit(tr.u, prm.uopt.loc[tr.index])
display(tar.table()[["kappa", "half_life_d", "u_eq", "sigma", "n", "resid_kurtosis"]].astype(float).round(3))
"""),
("md", r"""
Both regimes' drifts point at the kink: below it, utilisation drifts slowly *up* towards ≈ the kink (half-life ~3 weeks); above it, the controller pulls it back within ~2 days. Utilisation is attracted to the kink, as the controller is designed to do. Residual excess kurtosis is extreme (hundreds below the kink; normal = 0): most of the time u barely moves, then a whale flow moves it 10–30pp in a day. A Gaussian OU would badly misprice those tails, so shocks come from the bootstrap instead.

### 3a. Today's forward distribution of the TWA borrow rate (curve frozen at today's parameters)
"""),
("code", r"""
p_now, u0 = prm.iloc[-1], float(d.u.iloc[-1])
cp = (p_now.uopt, p_now.base, p_now.slope1, p_now.slope2)
ana = AnalogModel().fit(tr.u, prm.uopt.loc[tr.index])
sims, rows = {}, []
for hzn in (7, 30, 90):
    s = twa_rate(tar.simulate(u0, p_now.uopt, hzn, 20000, seed=hzn), *cp); sims[hzn] = s
    a = twa_rate(ana.simulate(u0, p_now.uopt, hzn), *cp)
    rows.append({"tenor": hzn, "TAR mean": s.mean(), "TAR p05": np.quantile(s, .05), "TAR p50": np.median(s),
                 "TAR p95": np.quantile(s, .95), "TAR p99": np.quantile(s, .99),
                 "analog mean": a.mean(), "analog p05": np.quantile(a, .05), "analog p95": np.quantile(a, .95), "analog n": len(a)})
fwd = pd.DataFrame(rows).set_index("tenor"); fwd.to_csv(TAB / "forward_twa_today.csv"); display(fwd.round(3))
print(f"Today: u={u0:.3f} (kink {p_now.uopt:.2f}), borrow APR {d.borrow_apr.iloc[-1]:.2f}%, "
      f"curve base {p_now.base:.1%} / slope1 {p_now.slope1:.1%} / slope2 {p_now.slope2:.0%}")
fig = plots.fan(d.u, sims, "Simulated TWA borrow APR from today's state (TAR model, 20k paths, today's curve)")
fig.savefig(FIG / "05_forward_twa.png"); plt.show()
"""),
("md", r"""
The distribution is right-skewed: the floor is set by the slope below the kink, while the tail comes from paths that cross the kink. With slope2 now only 10% (it was 60% before Dec-2024), the above-kink tail is much thinner than it used to be. Governance has structurally reduced spike risk.

## 4. Out-of-sample backtest (weekly origins, no look-ahead)

At each origin: fit on the trailing 365 days, simulate with the curve live *at the origin*, and compare against
* `realised`: the TWA of actual borrow APR, **including** any mid-term curve changes (what a swap settles on), and
* `realised_frozen_curve`: actual utilisation path through the origin's curve (isolates the utilisation forecast).

Benchmarks: persistence (today's rate) and SOFR-linked (SOFR + trailing-90d mean basis).
"""),
("code", r"""
bt = run_backtest(d, prm, n_sims=3000)
bt.to_csv(TAB / f"backtest_{ASSET}.csv", index=False)
sc_all = score(bt).assign(sample="all (Apr-24→)")
sc_calm = score(bt[bt.origin >= "2025-06-01"]).assign(sample="calm regime (Jun-25→)")
sc = pd.concat([sc_all, sc_calm]); sc.to_csv(TAB / "backtest_scores.csv", index=False)
display(sc.pivot_table(index=["sample", "tenor"], columns="forecast", values="MAE").round(2))
display(sc.drop_duplicates(["sample", "tenor"]).set_index(["sample", "tenor"])[["tar_90pct_coverage", "ana_90pct_coverage"]].round(2))
fig = plots.backtest_errors(bt, "Forecast errors through time: TAR model vs SOFR-linked")
fig.savefig(FIG / "06_backtest_errors.png"); plt.show()
"""),
("code", r"""
gov = bt.groupby("tenor").curve_change_effect.quantile([.05, .5, .95]).unstack().mul(100).round(0)
gov.columns = ["p05_bp", "p50_bp", "p95_bp"]
print("Effect of mid-term curve changes on realised TWA (realised − realised on frozen curve):"); display(gov)
"""),
("md", r"""
Reading the backtest:
* **Across the full sample (incl. the 2024 boom), nothing beats persistence on the point forecast.** Errors are dominated by (i) the boom-era above-kink episodes and (ii) **governance curve changes**, worth up to ±2–3pp of TWA over 90 days. No utilisation model can see the latter.
* **In the current regime, the TAR model is the best forecaster at every tenor**: 26%/26%/39% lower MAE than persistence at 7/30/90d. It clearly beats the SOFR-linked forecast at 7–30d, but only marginally at 90d (0.50 vs 0.54pp). That fits section 2: while governance anchors the curve to the Fed, the Fed carries long-horizon information. In the boom, a SOFR anchor was badly wrong (1.3–1.8pp MAE). **A regime-weighted blend (TAR short end, Fed-anchored long end) is the natural base-rate oracle.**
* **The model's 90% bands are reasonably calibrated at 7–30d (0.86–0.88 in the calm regime) but too narrow at 90d** (0.75 calm, 0.67 all). Long-horizon uncertainty about the equilibrium itself is missing. That argues for sizing premiums from *empirical* errors, not from model quantiles alone.

## 5. Risk-premium sizing

For each side, the premium in bp of APR that covers the LP with probability q, measured as the empirical distribution of (realised TWA − TAR base-rate forecast):
* **BUY_FIXED** (trader pays fixed, LP pays floating): the LP loses if realised > quote, so premium = Q_q(realised − base).
* **BUY_FLOATING** (trader pays floating, LP pays fixed): the LP loses if realised < quote, so premium = Q_q(base − realised).
"""),
("code", r"""
prem_all = premium_table(bt).assign(sample="all")
prem_calm = premium_table(bt[bt.origin >= "2025-06-01"]).assign(sample="calm (Jun-25→)")
prem = pd.concat([prem_all, prem_calm]); prem.to_csv(TAB / "premium_table.csv", index=False)
show = ["sample", "tenor", "state", "n_origins", "mean_err_bp", "fixed_q90_bp", "fixed_q95_bp", "fixed_ES95_bp",
        "floating_q90_bp", "floating_q95_bp", "floating_ES95_bp"]
display(prem[show].round(0).set_index(["sample", "tenor", "state"]))
"""),
("code", r"""
# Decompose the calm-regime premium need into utilisation risk vs curve-change risk (below-kink origins)
c = bt[(bt.origin >= "2025-06-01") & (bt.state == "below kink")]
comp = c.groupby("tenor").apply(lambda g: pd.Series({
    "util_up_q90": np.quantile((g.realised_frozen_curve - g.tar_mean) * 100, .9),
    "util_down_q90": np.quantile((g.tar_mean - g.realised_frozen_curve) * 100, .9),
    "curve_up_q90": np.quantile(g.curve_change_effect * 100, .9),
    "curve_down_q90": np.quantile(-g.curve_change_effect * 100, .9),
    "eff_indep_obs": len(g) * 7 / max(g.name, 7)}), include_groups=False).round(1)
display(comp)
"""),
("md", r"""
### Suggested premium range for current conditions (USDC, u ≈ 82%, 8pp below the kink, curve 1% / 3.7% / 10%, after two 2026 hikes)

| Tenor | BUY_FIXED premium (LP short rates) | BUY_FLOATING premium (LP long rates) | Notes |
|---|---|---|---|
| 7d | **≈ 25–40 bp** | **≈ 25–40 bp** | q90–q95 of calm-regime errors; nearly symmetric |
| 30d | **≈ 35–60 bp**, plus a tail charge | **≈ 65–80 bp** | the fixed side's q99 is ~280bp: kink-crossing spikes |
| 90d | **≈ 65–125 bp** | **≈ 70 bp** | ~5 independent 90d windows: treat as indicative only |

Plus a **calendar-aware FOMC/governance add-on** for swaps whose term spans a decision:
* Since Oct-2025 the curve has moved ≈0.3–0.45pp at fixed u ahead of each 25bp Fed move, in the Fed's direction. If such a change lands inside the term with a fraction f of the term remaining, it shifts the TWA by f × 0.3–0.45pp; for f = ½ that is ≈ 15–25bp.
* **Direction:** charge it on the side that loses if the market-implied Fed move happens (after two hikes, mostly the fixed side if futures price another hike). Then size the residual uncertainty symmetrically.

The recent premia are **regime-conditional**. If the market re-enters a demand-driven regime (u persistently above the kink, curve repriced upward by governance), the all-sample column applies, and the fixed side's q95 goes to several hundred bp. Regime detection (time above kink, kink−Fed spread, curve-change frequency) should gate which table the oracle uses.

## 6. Limitations and next steps
* **Daily snapshots** under-sample intraday spikes to u=100%. Rebuilding u from onchain events (Supply/Withdraw/Borrow/Repay) at block level would fix this and sharpen the above-kink regime.
* **Small samples:** 10 FOMC moves, a handful of boom episodes, overlapping 90d windows. Bootstrap CIs over origins (block = tenor) belong in the premium table before production use.
* **Governance model:** treat curve changes as a marked point process whose intensity rises before FOMC meetings, with marks conditioned on the futures-implied Fed path and the kink–Fed spread. This is the piece that turns "Fed transmission" into a priceable component.
* **Equilibrium uncertainty:** let the below-kink equilibrium drift (a local-level state-space model) to fix 90d under-coverage.
* **Cross-market:** USDT and USDC have shared one strategy contract since 2024-09-10, and 29 of USDC's 32 curve changes landed on the same day as a USDT change (identical slope1 path; USDT has 43 changes in all). Curve-change risk is therefore **highly correlated across markets**, which matters for LP pool aggregation: governance risk does not diversify across these two markets. Extend to Base USDC and Morpho vaults.
"""),
("code", r"""
# Robustness: USDT (same pipeline) if its curve history has been fetched (scripts/fetch_data.py)
from kairos.data import RAW
if (RAW / "curve_history_USDT.csv").exists():
    du = P["USDT"]; prm_u = daily_params(curve_history("USDT"), du.index)
    e_u = (du.borrow_apr - rate_on_curve(du.u, prm_u) * 100).abs() * 100
    print(f"USDT curve fit: median {e_u.median():.2f}bp, p95 {e_u.quantile(.95):.2f}bp")
    hu, hc = curve_history("USDT"), curve_history("USDC")
    print(f"USDT curve changes: {len(hu)-1}; same-day as a USDC change: {len(set(hu.from_date[1:]) & set(hc.from_date[1:]))} of USDC's {len(hc)-1}")
    bt_u = run_backtest(du, prm_u, n_sims=2000); bt_u.to_csv(TAB / "backtest_USDT.csv", index=False)
    sc_u = pd.concat([score(bt_u).assign(sample="all"), score(bt_u[bt_u.origin >= "2025-06-01"]).assign(sample="calm")])
    display(sc_u.pivot_table(index=["sample", "tenor"], columns="forecast", values="MAE").round(2))
else:
    print("USDT curve history not cached; run scripts/fetch_data.py")
"""),
]
