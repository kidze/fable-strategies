from common import *
from fable.checks import load_strategy
from fable.engine import backtest
from fable.xs import score_book
cs = coins(50)
p = hp(["liq_rank","fund_charge","prem_avg","fund_last","fund_cum"], cs, start="2020-10-01")
mod = load_strategy(ROOT / "strategies/intra_prefund.py")
w = mod.make_weights(p)
r = score_book(w, p, label="prefund", rebalance=None)
m = r["_res"].metrics()
print("base:", {k: round(m[k],3) for k in ("cagr","max_dd","calmar","sharpe","turnover_per_year","n_trades","trades_per_week","win_rate","profit_factor","avg_hold_hours","avg_gross","max_gross_seen","fees_paid","funding_paid")})
print("per year", {k: round(v,3) for k,v in m["per_year"].items()})
print("x5", r["cagr_x5"], "top1", r["top1"], "up%", r["up%"], "price", r["price"], "fund", r["fund"], "long", r["long"], "short", r["short"], "worst_d", r["worst_d"])
print("top names", r["_att"]["top_names"], "bot", r["_att"]["bot_names"])
for f in (0.0015, 0.002, 0.003, 0.004):
    x = backtest(w, p, start="2021-01-01", fee=f).metrics(); print(f"fee {f*1e4:.0f}bp/side: cagr {x['cagr']:.1%} dd {x['max_dd']:.1%} sharpe {x['sharpe']:.2f}")
for lag in (1,):
    x = backtest(w.shift(lag).fillna(0), p, start="2021-01-01").metrics()
    print("late", lag, f"cagr {x['cagr']:.1%} dd {x['max_dd']:.1%}", {k: round(v,3) for k,v in x["per_year"].items()})
for sc in (0.5, 0.75):
    x = backtest(w, p, start="2021-01-01", scale=sc).metrics(); print("scale", sc, f"cagr {x['cagr']:.1%} dd {x['max_dd']:.1%} sharpe {x['sharpe']:.2f}")
# no 2021
x = backtest(w, p, start="2022-01-01").metrics(); print("from 2022:", f"cagr {x['cagr']:.1%} dd {x['max_dd']:.1%} sharpe {x['sharpe']:.2f}", {k: round(v,3) for k,v in x["per_year"].items()})
# rank buckets contribution: attribution by coin liquidity not available; trade stats
f = r["_res"].fills
print("fills", len(f), "avg abs notional/NAV not computed")
# avg round trip stats in bps from attribution: price+fund per trade
n_trades = len(f)/2
a = r["_att"]
print("round trips ~", n_trades, "price per RT (NAV frac sum)", a["price"]/n_trades, "fund per RT", a["funding"]/n_trades)
