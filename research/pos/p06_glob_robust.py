import sys, time; sys.path.insert(0, "research/pos")
from lib import *
from fable.engine import backtest
p = load(); F, ret = features(p)
lsr = np.log(p.glob_acct_lsr.where(p.glob_acct_lsr > 0))
def run(label, top=100, k=20, hold=7, win=1, start=START, shift=0, fee=None, mask=None, frac=None):
    u = uni(p, top)
    x = lsr.rolling(win, min_periods=max(1, win // 2)).mean() if win > 1 else lsr
    s = xrank(-x, u)
    P = slots(s, k=k, frac=frac, min_n=min(30, 2 * k + 2))
    W = tranche(P, hold)
    if shift: W = W.shift(shift).fillna(0.0)
    if mask is not None: W = W.drop(columns=mask)
    kw = {} if fee is None else {"fee": fee}
    r = score_book(W, p, start=start, label=label, **kw)
    return r
rows = [run("centre top100 K20 h7 win1")]
for w in (3, 7, 14, 30): rows.append(run(f"win {w}", win=w))
for h in (1, 3, 5, 10, 14, 21, 30): rows.append(run(f"hold {h}", hold=h))
for k in (5, 10, 15, 30, 40): rows.append(run(f"K {k}", k=k))
for t in (30, 50, 150, 200): rows.append(run(f"top{t} (K=20% names)", top=t, frac=0.2))
rows.append(run("top50 K10", top=50, k=10))
rows.append(run("2x fees", fee=0.002))
rows.append(run("one bar late", shift=1))
for s in ("2023-01-01", "2024-01-01", "2025-01-01"): rows.append(run(f"start {s}", start=s))
rows.append(run("drop MYX", mask=["myx"]))
rows.append(run("drop MYX TRB M REEF OM", mask=["myx", "trb", "m", "reef", "om"]))
t = table(rows); t.to_csv("results/pos/p06_glob_robust.csv", index=False)
print(len(rows), "variants"); print(t[COLS].round(2).to_string(index=False))
