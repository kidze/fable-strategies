from fundlib2 import *
import sys
cs = ever_top(50)
p = hp(["liq_rank","fund_charge","prem_avg","fund_last","fund_cum"], cs, start="2020-11-01")
nxt, settle2 = schedule_from_cum(p.fund_cum)
sig = predicted_rate2(p.prem_avg, settle2, p.fund_last)
sigL = p.fund_last
def L(m): return f"cagr {m['cagr']:6.1%} dd {m['max_dd']:6.1%} sh {m['sharpe']:4.2f}"
n = 0
def go(nm, w):
    global n; n += 1
    m = backtest(w, p, start="2021-01-01").metrics()
    ml = backtest(w.shift(1).fillna(0), p, start="2021-01-01").metrics()
    m2 = backtest(w, p, start="2021-01-01", fee=0.002).metrics()
    ys = " ".join(f"{v:6.1%}" for v in m["per_year"].values())
    print(f"{nm:34s} {L(m)} fills {m['n_trades']:5d} | {ys} | 2x {m2['cagr']:6.1%} | late {ml['cagr']:6.1%}", flush=True)
for thr in ():
    go(f"pred thr{thr} k2 rk50 s.1", weights_from(p, thr=thr, k=2, size=0.10, nxt=nxt, settle2=settle2, sig=sig))
for rk in ():
    go(f"pred thr.003 k2 rk{rk} s.1", weights_from(p, thr=0.003, k=2, size=0.10, rk=rk, nxt=nxt, settle2=settle2, sig=sig))
for thr in (0.002, 0.003):
    go(f"pred thr{thr} k1 rk50 s.1", weights_from(p, thr=thr, k=1, size=0.10, nxt=nxt, settle2=settle2, sig=sig))
    go(f"pred thr{thr} k3 rk50 s.1", weights_from(p, thr=thr, k=3, size=0.10, nxt=nxt, settle2=settle2, sig=sig))
    go(f"last thr{thr} k2 rk50 s.1", weights_from(p, thr=thr, k=2, size=0.10, nxt=nxt, settle2=settle2, sig=sigL))
print("variants", n)
