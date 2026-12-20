from fundlib2 import *
cs = ever_top(50)
p = hp(["liq_rank","fund_charge","prem_avg","fund_last","fund_cum"], cs, start="2020-11-01")
nxt, settle2 = schedule_from_cum(p.fund_cum)
sig = predicted_rate2(p.prem_avg, settle2, p.fund_last)
def L(m): return f"cagr {m['cagr']:6.1%} dd {m['max_dd']:6.1%} sharpe {m['sharpe']:4.2f}"
for thr in (0.003, 0.005):
    for a, b in ((2,2),(3,2),(4,2),(5,2),(3,1),(2,1)):
        w = weights_window(p, thr, a, b, size=0.05, nxt=nxt, settle2=settle2, sig=sig)
        m = backtest(w, p, start="2021-01-01").metrics()
        ml = backtest(w.shift(1).fillna(0), p, start="2021-01-01").metrics()
        ys = " ".join(f"{v:6.1%}" for v in m["per_year"].values())
        print(f"thr{thr} enter d={a} exit after d={b}: {L(m)} fills {m['n_trades']} | {ys} || late: {L(ml)}", flush=True)
