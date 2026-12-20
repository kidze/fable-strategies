from h0lib import *
from fable.xs import score_book
cs = ever_top(30)
p = hp(["liq_rank","fund_charge"], cs, start="2020-11-01")
def bat(nm, kw, G=0.4):
    w = hour0_weights(p, gross=G, **kw)
    base = score_book(w, p, label=nm, rebalance=None)
    m = base["_res"].metrics()
    print(line(nm+f" G{G}", m, f"| x5 {base['cagr_x5']:.1%} up% {base['up%']:.2f} top1 {base['top1']:.2f}"), flush=True)
    r2 = backtest(w, p, start="2021-01-01", fee=0.002).metrics(); print("   2x fees   ", f"cagr {r2['cagr']:.1%} dd {r2['max_dd']:.1%}", flush=True)
    r3 = backtest(w.shift(1).fillna(0), p, start="2021-01-01").metrics(); print("   1 bar late", f"cagr {r3['cagr']:.1%} dd {r3['max_dd']:.1%}")
    r4 = backtest(w.shift(2).fillna(0), p, start="2021-01-01").metrics(); print("   2 bars late", f"cagr {r4['cagr']:.1%} dd {r4['max_dd']:.1%}")
    ls = []
    for s in ("2022-01-01","2023-01-01","2024-01-01","2025-01-01"):
        r5 = backtest(w, p, start=s).metrics(); ls.append(f"{s[:4]}: {r5['cagr']:.1%}/{r5['max_dd']:.1%}")
    print("   later starts", " | ".join(ls), flush=True)
bat("coin rk20 z0 hold23", dict(rk=20, hold=23))
bat("coin rk30 z0 hold23", dict(rk=30, hold=23))
bat("coin rk20 z1 hold23", dict(rk=20, hold=23, zthr=1.0))
bat("coin rk20 z1.5 hold23", dict(rk=20, hold=23, zthr=1.5))
bat("coin rk20 z2 hold23", dict(rk=20, hold=23, zthr=2.0))
