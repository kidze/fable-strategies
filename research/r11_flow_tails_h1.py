"""R11: where the lead book (flow + funding, K=30) gets hurt, on hourly marks: worst hours and the coin
behind each, worst coin-episodes on the short side, how often a short doubles against the book. Dev only."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fable  # noqa: F401,E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fable.checks import load_strategy  # noqa: E402
from fable.data import liq_rank_at_close, load_h1  # noqa: E402
from fable.engine import backtest  # noqa: E402
from fable.panel import Panel  # noqa: E402
from fable.xs import attribution, daily_to_bars  # noqa: E402

pd.set_option("display.width", 250, "display.max_columns", 40)
h = load_h1(dev=True, fields=["qvol", "tbq", "fund_charge", "fund_cum"])
g = lambda x: x.resample("1D")
d = {"close": g(h.close).last(), "qvol": g(h.qvol).sum(min_count=1), "tbq": g(h.tbq).sum(min_count=1),
     "valid": g(h.valid).max().astype(bool), "fund_cum": g(h.fund_cum).last(),
     "fund_charge": g(h.f["fund_charge"]).sum(min_count=1).fillna(0.0)}
d["liq_rank"] = liq_rank_at_close(d["qvol"].astype("float64"), d["valid"])
pd_ = Panel({k: (v if k == "valid" else v.astype("float64")) for k, v in d.items()}, "1D")
mod = load_strategy("strategies/lead_flow_v1.py")
Wd = mod.make_weights(pd_)
res = backtest(daily_to_bars(Wd, h.index), h, start="2021-01-01", rebalance="1D")
m = res.metrics()
print(f"CAGR {m['cagr']:+.1%} maxDD {m['max_dd']:.1%} Sharpe {m['sharpe']:.2f}")
a = attribution(res)
tot = a["tot"]                                   # per hour, per coin, in NAV fractions
hr = tot.sum(axis=1)
print("\nworst 12 hours of the book and the coin that did most of it:")
for t in hr.nsmallest(12).index:
    row = tot.loc[t]
    c = row.idxmin()
    side = "short" if res.positions.loc[t, c] < 0 else "long"
    px = h.close[c]
    print(f"  {t}  book {hr[t]:+.2%}  | {c} ({side}) {row[c]:+.2%}, coin move {px.loc[t] / px.shift(1).loc[t] - 1:+.1%}")
# coin-episodes: cumulative contribution of one coin over any 7 days
roll = tot.rolling(24 * 7, min_periods=1).sum()
worst = roll.min().nsmallest(12)
print("\nworst 7-day damage from a single coin:")
for c, v in worst.items():
    t = roll[c].idxmin()
    pos = res.positions[c].loc[t - pd.Timedelta("7D"):t]
    side = "short" if pos.mean() < 0 else "long"
    px = h.close[c]
    print(f"  {c:12s} {v:+.2%} of the account ({side}), week ending {t}, coin moved {px.loc[t] / px.loc[t - pd.Timedelta('7D')] - 1:+.0%}")
best = roll.max().nlargest(8)
print("\nbest 7-day gain from a single coin:")
for c, v in best.items():
    t = roll[c].idxmax()
    pos = res.positions[c].loc[t - pd.Timedelta("7D"):t]
    side = "short" if pos.mean() < 0 else "long"
    px = h.close[c]
    print(f"  {c:12s} {v:+.2%} ({side}), week ending {t}, coin moved {px.loc[t] / px.loc[t - pd.Timedelta('7D')] - 1:+.0%}")
# how often does a held short rise 50% / 100% within 24h and within 7 days?
sh = (res.positions < 0)
up24 = (h.close / h.close.shift(24) - 1).reindex(sh.index)
up7 = (h.close / h.close.shift(168) - 1).reindex(sh.index)
n_sh_days = sh.sum().sum() / 24
print(f"\nshort coin-days held: {n_sh_days:,.0f}; hours with the coin up >50% in 24h while short: {int((sh & (up24 > 0.5)).sum().sum())}, "
      f">100% in 24h: {int((sh & (up24 > 1.0)).sum().sum())}; >100% in 7d: {int((sh & (up7 > 1.0)).sum().sum())}, >200% in 7d: {int((sh & (up7 > 2.0)).sum().sum())}")
by = a["by_coin"]
print("long-run by coin: best", [(k, round(v, 3)) for k, v in by.tail(6)[::-1].items()], "worst", [(k, round(v, 3)) for k, v in by.head(6).items()])
print("share of coins that made money:", round(a["pct_coins_up"], 3), "of", a["n_coins"])
