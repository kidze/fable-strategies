from fundlib2 import *
from fable.xs import score_book
cs = ever_top(50)
p = hp(["liq_rank","fund_charge","prem_avg","fund_last","fund_cum"], cs, start="2020-11-01")
nxt, settle2 = schedule_from_cum(p.fund_cum)
sig = predicted_rate2(p.prem_avg, settle2, p.fund_last)
def L(m): return f"cagr {m['cagr']:6.1%} dd {m['max_dd']:6.1%} calmar {m['calmar']:5.2f} sharpe {m['sharpe']:4.2f}"
def bat(nm, **kw):
    w = weights_from(p, nxt=nxt, settle2=settle2, sig=sig, **kw)
    r = score_book(w, p, label=nm, rebalance=None)
    m = r["_res"].metrics()
    ys = " ".join(f"{v:6.1%}" for v in m["per_year"].values())
    print(f"{nm:30s} {L(m)} fills {m['n_trades']} | {ys} | x5 {r['cagr_x5']:.1%} up% {r['up%']:.2f} top1 {r['top1']:.2f} worst_d {r['worst_d']:.2%}", flush=True)
    r2 = backtest(w, p, start="2021-01-01", fee=0.002).metrics()
    r3 = backtest(w.shift(1).fillna(0), p, start="2021-01-01").metrics()
    r3b = backtest(w.shift(2).fillna(0), p, start="2021-01-01").metrics()
    ls = []
    for s in ("2022-01-01","2023-01-01","2024-01-01","2025-01-01"):
        x = backtest(w, p, start=s).metrics(); ls.append(f"{s[:4]}:{x['cagr']:.0%}/{x['max_dd']:.0%}")
    print(f"      2x fees: {L(r2)} | 1 bar late: {L(r3)} | 2 late: {L(r3b)}\n      later starts: " + " ".join(ls), flush=True)
    return r
for thr, k, size in ((0.002,2,0.05),(0.003,2,0.05),(0.004,2,0.05),(0.003,3,0.05),(0.003,2,0.10),(0.003,2,0.15)):
    bat(f"pred thr{thr} k{k} s{size}", thr=thr, k=k, size=size)
