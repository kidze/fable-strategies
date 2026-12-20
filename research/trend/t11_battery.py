from lib import *
from fable.checks import load_strategy
from fable.config import FEE_STRESS, LATE_STARTS
from fable.engine import scale_for_dd, align_weights
from fable.data import load_h1
from fable.xs import daily_to_bars
import json, sys
p = load_d1x(dev=True)
bench = {}
w = pd.DataFrame(0.0, index=p.index, columns=p.coins); w["btc"] = 1.0
bench["BTC b&h"] = (w, "1D")
u = universe(p, 30, 30)
ew = u.astype(float).div(u.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
dayn = ((p.index + pd.Timedelta("1D") - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta("1D")) % 30 == 0
bench["EW top30 /30d"] = (ew.where(pd.Series(dayn, index=p.index), np.nan, axis=0).ffill().fillna(0.0), "30D")
res_btc = backtest(bench["BTC b&h"][0], p, start="2021-01-01", rebalance="1D")
res_ew = backtest(bench["EW top30 /30d"][0], p, start="2021-01-01", rebalance="30D")
mk_btc = res_btc.nav.pct_change().dropna(); mk_ew = res_ew.nav.pct_change().dropna()
def weekly(nav):
    nv = nav.copy(); nv.index = nv.index - pd.Timedelta("1s")      # a close at 00:00 belongs to the day it ends
    return nv.resample("W-SUN").last().pct_change().dropna()
wk_ew, wk_btc = weekly(res_ew.nav), weekly(res_btc.nav)
worst_ew = wk_ew.nsmallest(10).index; worst_btc = wk_btc.nsmallest(10).index
print("EW30 worst-10 weeks mean", round(wk_ew[worst_ew].mean(), 3), " BTC worst-10", round(wk_btc[worst_btc].mean(), 3))

def full_card(label, W, reb, p):
    out = {"label": label}
    s = scale_for_dd(W, p, 0.20, start="2021-01-01", rebalance=reb)
    out["scale"] = s
    r1 = backtest(W, p, start="2021-01-01", rebalance=reb); m1 = r1.metrics()
    r = backtest(W, p, start="2021-01-01", rebalance=reb, scale=s); m = r.metrics()
    r2 = backtest(W, p, start="2021-01-01", rebalance=reb, scale=s, fee=FEE_STRESS).metrics()
    lag = backtest(align_weights(W, p).shift(1).fillna(0.0), p, start="2021-01-01", rebalance=reb, scale=s).metrics()
    late = {str(st.year): backtest(W, p, start=st, rebalance=reb, scale=s).metrics() for st in LATE_STARTS}
    pk = lambda m: {k: m[k] for k in ("cagr", "max_dd", "calmar", "sharpe")}
    out.update(design=dict(**pk(m1), turn=m1["turnover_per_year"], gross=m1["avg_gross"], maxg=m1["max_gross_seen"], trades_wk=m1["trades_per_week"], exposure=m1["exposure"]),
               sized=dict(**pk(m), turn=m["turnover_per_year"], gross=m["avg_gross"], maxg=m["max_gross_seen"], trades_wk=m["trades_per_week"], exposure=m["exposure"], fees=m["fees_paid"], fund=m["funding_paid"]),
               years={k: round(v, 3) for k, v in m["per_year"].items()},
               x2=pk(r2), late1={**pk(lag)}, late={k: pk(v) for k, v in late.items()})
    a = attribution(r)
    out["x5"] = trimmed_cagr(r, a, 5); out["x5_names"] = a["top_names"]
    out["legs"] = {k: round(a[k], 3) for k in ("price", "funding", "fees", "long", "short", "top5", "top1")}
    dr = r.nav.pct_change().dropna()
    out["corr_btc_d"] = float(dr.corr(mk_btc)); out["corr_ew_d"] = float(dr.corr(mk_ew))
    out["beta_btc"] = float(dr.cov(mk_btc) / mk_btc.var())
    wk = weekly(r.nav)
    out["wk_corr_btc"] = float(wk.corr(wk_btc))
    out["worst10_ew_weeks"] = dict(strat_mean=float(wk.reindex(worst_ew).mean()), strat_sum=float(wk.reindex(worst_ew).sum()),
                                   n_pos=int((wk.reindex(worst_ew) > 0).sum()), mkt_mean=float(wk_ew[worst_ew].mean()))
    out["worst10_btc_weeks"] = dict(strat_mean=float(wk.reindex(worst_btc).mean()), n_pos=int((wk.reindex(worst_btc) > 0).sum()), mkt_mean=float(wk_btc[worst_btc].mean()))
    out["strat_worst10_weeks_mean"] = float(wk.nsmallest(10).mean())
    nv = r.nav
    out["oct10"] = float(nv.loc["2025-10-11"] / nv.loc["2025-10-10"] - 1)
    out["oct_week"] = float(nv.loc["2025-10-13"] / nv.loc["2025-10-06"] - 1)
    out["y2022_exposure"] = float((r.gross.loc["2022"] > 0).mean())
    out["_nav"] = nv
    return out

cards = []
for nm, (W, reb) in bench.items():
    cards.append(full_card(nm, W, reb, p))
for f in ("trend_ens_flat", "trend_donchian", "trend_bear_short"):
    mod = load_strategy(f"../../strategies/{f}.py")
    W = align_weights(mod.make_weights(p), p)
    cards.append(full_card(f, W, "1D", p))
    sys.stdout.flush()
# hourly re-score of the 3 candidates
coins = [c for c in p.coins if (p.liq_rank[c] <= 50).any()]
h = load_h1(dev=True, fields=["close", "valid", "fund_charge"], coins=coins, start="2020-12-01")
hist = {}
for card, f in zip(cards[2:], ("trend_ens_flat", "trend_donchian", "trend_bear_short")):
    mod = load_strategy(f"../../strategies/{f}.py")
    W = align_weights(mod.make_weights(p), p)[coins]
    Wh = daily_to_bars(W, h.index)
    rh = backtest(Wh, h, start="2021-01-01", rebalance="1D", scale=card["scale"]).metrics()
    card["hourly_marks"] = {k: rh[k] for k in ("cagr", "max_dd", "calmar", "sharpe")}
for c in cards:
    c.pop("_nav")
json.dump(cards, open("../../results/trend/t11_battery.json", "w"), indent=1, default=float)
for c in cards:
    print("\n=====", c["label"], "scale", round(c["scale"], 3))
    for k in ("design", "sized", "years", "x2", "late1", "late", "x5", "legs", "corr_btc_d", "corr_ew_d", "beta_btc", "wk_corr_btc", "worst10_ew_weeks", "worst10_btc_weeks", "strat_worst10_weeks_mean", "oct10", "oct_week", "y2022_exposure", "hourly_marks"):
        if k in c: print(k, json.dumps(c[k], default=float) if not isinstance(c[k], float) else round(c[k], 4))
