from fundlib2 import *
from fable.xs import attribution
cs = ever_top(50)
p = hp(["liq_rank","fund_charge","prem_avg","fund_last","fund_cum"], cs, start="2020-11-01")
nxt, settle2 = schedule_from_cum(p.fund_cum)
sig = predicted_rate2(p.prem_avg, settle2, p.fund_last)
print("prepared", flush=True)
def show(nm, w, extra=True):
    res = backtest(w, p, start="2021-01-01")
    m = res.metrics()
    ys = " ".join(f"{v:6.1%}" for v in m["per_year"].values())
    a = attribution(res) if extra else None
    s = f"{nm:28s} cagr {m['cagr']:7.1%} dd {m['max_dd']:7.1%} sharpe {m['sharpe']:5.2f} fills {m['n_trades']:6d} | {ys}"
    if a: s += f" | price {a['price']:+.2f} fund {a['funding']:+.2f} fees {a['fees']:+.2f}  top1 {a['top1']:.2f}"
    print(s, flush=True)
    return res, m
for thr in (0.002, 0.003, 0.004):
    for k in (2, 3, 4):
        w = weights_from(p, thr=thr, k=k, size=0.05, nxt=nxt, settle2=settle2, sig=sig)
        show(f"pred thr{thr} k{k} s.05", w)
