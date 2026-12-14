"""Figure helpers. Static matplotlib (notebook/README). Palette: validated categorical
slots 1-3 (blue, orange, aqua) in fixed order; gray for reference/context marks.
One y-axis per chart (no dual axes); direct labels instead of legends where possible."""
from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, INK, INK2 = "#9c9c9c", "#191919", "#666666"
SERIES = [BLUE, ORANGE, AQUA]

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8,
    "xtick.color": INK2, "ytick.color": INK2, "font.size": 9, "lines.linewidth": 1.6,
    "legend.frameon": False,
})


def end_label(ax, x, y, text, color, label_y=None):
    ax.plot([x], [y], "o", ms=4, color=color)
    ax.annotate(text, (x, y), xytext=(x, label_y if label_y is not None else y), textcoords="data",
                va="center", fontsize=8.5, color=INK2, fontweight="bold",
                arrowprops=None)


def end_labels(ax, x, items, min_gap):
    """Direct labels at line ends, nudged apart vertically so they never collide.
    items: list of (y, text, color)."""
    items = sorted(items, key=lambda t: t[0])
    ys = [t[0] for t in items]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + min_gap)
    dx = (ax.get_xlim()[1] - ax.get_xlim()[0]) * 0.012
    xl = x + pd.Timedelta(days=dx) if isinstance(x, pd.Timestamp) else x + dx
    for (y, text, color), ly in zip(items, ys):
        ax.plot([x], [y], "o", ms=4, color=color)
        ax.text(xl, ly, text, va="center", fontsize=8.5, color=INK2, fontweight="bold")


def rates_vs_policy(d: pd.DataFrame, events: pd.DataFrame, title: str):
    fig, ax = plt.subplots(figsize=(10, 3.6))
    w = d[["borrow_apr", "supply_apr", "DFEDTARU"]].rolling(7).mean()
    ax.plot(w.index, w.borrow_apr, color=BLUE, label="Aave borrow APR (7d avg)")
    ax.plot(w.index, w.supply_apr, color=AQUA, label="Aave supply APR (7d avg)")
    ax.plot(d.index, d.DFEDTARU, color=ORANGE, label="Fed funds target (upper)")
    for t in events.date:
        ax.axvline(t, color=GRAY, lw=0.7, ls=":")
    last = w.dropna().index[-1]
    ax.set_ylim(0, min(16, w.borrow_apr.max() * 1.05))
    end_labels(ax, last, [(w.borrow_apr.iloc[-1], "borrow", BLUE), (w.supply_apr.iloc[-1], "supply", AQUA),
                          (d.DFEDTARU.iloc[-1], "Fed upper", ORANGE)], min_gap=0.75)
    ax.set_ylabel("% APR")
    ax.set_title(title)
    ax.text(0, -0.16, "Dotted lines: FOMC decisions. 7-day averages clip a few spikes above the axis.",
            transform=ax.transAxes, fontsize=8, color=INK2)
    return fig


def decomposition_bars(dec: pd.DataFrame, title: str):
    """Monthly sum of daily rate changes split into utilisation vs governance (curve) parts."""
    m = dec[["d_util", "d_curve"]].resample("MS").sum()
    fig, ax = plt.subplots(figsize=(10, 3.2))
    x = np.arange(len(m))
    ax.bar(x - 0.21, m.d_util, width=0.4, color=BLUE, label="utilisation (market)")
    ax.bar(x + 0.21, m.d_curve, width=0.4, color=ORANGE, label="curve change (governance)")
    ax.axhline(0, color=INK2, lw=0.8)
    step = max(1, len(m) // 14)
    ax.set_xticks(x[::step], [d.strftime("%b %y") for d in m.index[::step]])
    ax.set_ylabel("pct pts / month")
    ax.set_title(title, pad=22)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.2)
    return fig


def event_paths(es: pd.DataFrame, cols: dict[str, str], title: str):
    """Median (line) and interquartile band of per-+25bp responses around FOMC day 0."""
    fig, axes = plt.subplots(1, len(cols), figsize=(4 * len(cols), 3.2), sharey=False)
    for ax, (c, lab), color in zip(np.atleast_1d(axes), cols.items(), SERIES * 3):
        g = es[es.col == c].groupby("k")["chg_norm"]
        med, q1, q3 = g.median(), g.quantile(.25), g.quantile(.75)
        ax.fill_between(med.index, q1, q3, color=color, alpha=0.15, lw=0)
        ax.plot(med.index, med, color=color)
        ax.axvline(0, color=GRAY, lw=0.8, ls=":")
        ax.axhline(0, color=INK2, lw=0.6)
        ax.axhline(0.25, color=GRAY, lw=0.8, ls="--")
        ax.set_title(lab, fontsize=10)
        ax.set_xlabel("days from FOMC decision")
    np.atleast_1d(axes)[0].set_ylabel("pct pts per +25bp move")
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.text(0.01, -0.04, "Line: median across events; band: interquartile range. Dashed: 1:1 pass-through (+0.25).",
             fontsize=8, color=INK2)
    fig.tight_layout()
    return fig


def passthrough(dl: dict[str, pd.DataFrame], title: str):
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for (lab, t), color, off in zip(dl.items(), SERIES, (-0.15, 0, 0.15)):
        ax.errorbar(t.lag_weeks + off, t.cum, yerr=1.96 * t.cum_se, color=color, marker="o", ms=4,
                    capsize=0, lw=1.4, label=lab)
    ax.axhline(1, color=GRAY, ls="--", lw=0.8)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xlabel("weeks after the policy move")
    ax.set_ylabel("cumulative pass-through (Δ Aave / Δ Fed)")
    ax.set_title(title)
    ax.legend(loc="upper left")
    return fig


def fan(d_u: pd.Series, sims: dict[int, np.ndarray], title: str):
    """Histogram of simulated TWA rates per tenor (small multiples, own x-range each)."""
    fig, axes = plt.subplots(1, len(sims), figsize=(4 * len(sims), 3), sharex=False)
    for ax, (h, s), color in zip(axes, sims.items(), SERIES):
        lo, hi = np.quantile(s, [0.001, 0.995])
        ax.hist(s[(s >= lo) & (s <= hi)], bins=60, color=color, alpha=0.85, edgecolor="white", linewidth=0.4)
        ax.set_xlim(lo, hi * 1.02)
        for q, ls in [(0.5, "-"), (0.95, "--"), (0.99, ":")]:
            v = np.quantile(s, q)
            ax.axvline(v, color=INK, lw=0.9, ls=ls)
            ax.annotate(f"p{int(q*100)} {v:.2f}%", (v, ax.get_ylim()[1] * (0.92 - 0.12 * (q > .5) - 0.12 * (q > .95))),
                        xytext=(3, 0), textcoords="offset points", fontsize=8, color=INK2)
        ax.axvline(s.mean(), color=GRAY, lw=1.2)
        ax.set_title(f"{h}-day TWA borrow APR  (mean {s.mean():.2f}%)", fontsize=10)
        ax.set_yticks([])
        ax.set_xlabel("% APR")
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.text(0.01, -0.04, "Solid black: median; gray: mean; dashed: p95; dotted: p99. Top 0.5% of paths not drawn.",
             fontsize=8, color=INK2)
    fig.tight_layout()
    return fig


def anticipation_bars(ant: pd.DataFrame, title: str, clip: float = 1.2):
    """Per FOMC decision: the Fed move vs the governance curve change (at fixed u) in the
    45 days *before* the decision. Same unit (pct pts) on one axis; off-scale bars are clipped
    and their value printed."""
    fig, ax = plt.subplots(figsize=(10, 3.4))
    x = np.arange(len(ant))
    fed = ant["move_bp"].values / 100
    pre = ant["curve@85 Δ[-45,-1]"].fillna(0).values
    ax.bar(x - 0.2, fed, width=0.38, color=ORANGE, label="Fed move")
    ax.bar(x + 0.2, np.clip(pre, -clip, clip), width=0.38, color=BLUE,
           label="curve change at u=85% in the 45 days before")
    for xi, v in zip(x, pre):
        if abs(v) > clip:
            ax.text(xi + 0.2, np.sign(v) * clip, f"{v:+.1f}", ha="center", va="bottom" if v > 0 else "top",
                    fontsize=8, color=INK2, fontweight="bold")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x, [pd.Timestamp(t).strftime("%b %y") for t in ant["FOMC"]])
    ax.set_ylim(-clip * 1.1, clip * 1.25)
    ax.set_ylabel("pct pts")
    ax.set_title(title, pad=22)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.2)
    ax.text(0, -0.18, "May-23: panel starts <45 days before (no pre-window). Bars clipped at ±1.2pp; value printed.",
            transform=ax.transAxes, fontsize=8, color=INK2)
    return fig


def backtest_errors(bt: pd.DataFrame, title: str):
    fig, axes = plt.subplots(1, bt.tenor.nunique(), figsize=(12, 3.2), sharey=False)
    for ax, (h, g) in zip(axes, bt.groupby("tenor")):
        ax.plot(g.origin, (g.realised - g.tar_mean) * 100, color=BLUE, lw=1.2, label="realised − TAR model")
        ax.plot(g.origin, (g.realised - g.sofr_linked) * 100, color=ORANGE, lw=1.2, label="realised − SOFR-linked")
        ax.fill_between(g.origin, (g.tar_q05 - g.tar_mean) * 100, (g.tar_q95 - g.tar_mean) * 100,
                        color=BLUE, alpha=0.12, lw=0)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_title(f"{h}-day tenor", fontsize=10)
        ax.set_ylabel("bps of APR")
        ax.set_ylim(-500, 800)
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.text(0.01, -0.04, "Shaded: model 5–95% band, centred on its mean. y-axis clipped to −500…+800bp (boom-era errors run off-scale).", fontsize=8, color=INK2)
    fig.tight_layout()
    return fig
