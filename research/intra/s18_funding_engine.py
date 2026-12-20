from fundlib import *
import time
cs = ever_top(50)
p = hp(["liq_rank","fund_charge","prem_avg","fund_last"], cs, start="2020-11-01")
t=time.time()
nxt = settle_schedule(p.f["fund_charge"].fillna(0))
print("schedule", time.time()-t, flush=True)
pred = predicted_rate(p)
sigF = pred.where(pred.notna(), p.fund_last)
sigL = p.fund_last
# check: share of rows with a known next settlement
print("known share", float(nxt.notna().mean().mean()))
rows = []
for nm, sig in (("pred", sigF), ("last", sigL)):
    for thr in (0.002, 0.003, 0.004, 0.006):
        for k in (1, 2, 3):
            w = funding_weights(p, nxt, sig, thr=thr, k=k, size=0.05)
            res = backtest(w, p, start="2021-01-01")
            m = res.metrics()
            ys = " ".join(f"{v:6.1%}" for v in m["per_year"].values())
            fp = -res.funding_paid.sum().sum()/1e5
            print(f"{nm} thr{thr} k{k}: cagr {m['cagr']:7.1%} dd {m['max_dd']:7.1%} sharpe {m['sharpe']:5.2f} trades {m['n_trades']:6d} funding recv {fp:7.1%} of capital | {ys}", flush=True)
