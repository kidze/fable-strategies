from common import *
from fable.xs import universe, xrank, slots, tranche, score_book, table
import warnings; warnings.filterwarnings("ignore")
cs = ever_top(50)
p = hp(["liq_rank","qvol","tbq","fund_charge"], cs, start="2020-11-01")
u = universe(p, 50, 24*30)
close = p.close
ret1 = close.pct_change(fill_method=None)
rows = []
def run(nm, score, k, hold, fee=0.001):
    W = tranche(slots(score, k=k, min_n=30), hold)
    r = score_book(W, p, label=nm, rebalance=None, fee=fee)
    m = r["_res"].metrics()
    print(f"{nm:34s} cagr {m['cagr']:7.1%} dd {m['max_dd']:7.1%} sharpe {m['sharpe']:5.2f} turn {m['turnover_per_year']:6.0f} | " + " ".join(f"{v:6.1%}" for v in m["per_year"].values()) + f" | price {r['price']:+.2f} fund {r['fund']:+.2f} x5 {r['cagr_x5']:.1%}", flush=True)
    return r
# 1h reversal, held 24h (24 overlapping hourly tranches)
S = xrank(-ret1, u)
for k in (5, 10):
    run(f"rev1h K{k} hold24", S, k, 24)
# fee sweep for break-even
for fee in (0.0, 0.0005):
    run(f"rev1h K10 hold24 fee {fee*1e4:.0f}bp", S, 10, 24, fee=fee)
S4 = xrank(-close.pct_change(4, fill_method=None), u)
run("rev4h K10 hold24", S4, 10, 24)
# taker flow 72h imbalance held 48h
def rs(a, k): return a.rolling(k, min_periods=k).sum()
imb72 = 2 * rs(p.tbq, 72) / rs(p.qvol, 72).replace(0, np.nan) - 1
run("flow72h K10 hold48", xrank(imb72, u), 10, 48)
run("flow72h K10 hold96", xrank(imb72, u), 10, 96)
run("flow72h K10 hold168", xrank(imb72, u), 10, 168)
imb24 = 2 * rs(p.tbq, 24) / rs(p.qvol, 24).replace(0, np.nan) - 1
run("flow24h K10 hold48", xrank(imb24, u), 10, 48)
