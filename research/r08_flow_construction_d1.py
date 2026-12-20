"""R08: construction grid of the order-flow book (daily bars, tranches, daily re-size, fees + funding, dev).
Centre: score = rank(30d taker imbalance) + rank(30d minus 180d imbalance), top-100 universe, K=20 a side, 7 tranches.
One thing changed at a time; then a few 2-way grids to see plateaus. 64 variants."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fable  # noqa: F401,E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fable.data import load_d1  # noqa: E402
from fable.xs import combo, score_book, slots, table, tranche, universe, xrank  # noqa: E402

pd.set_option("display.width", 280, "display.max_rows", 400, "display.max_columns", 50)
p = load_d1(dev=True)
c, qv = p.close, p.qvol
lr = np.log(c).diff()
imb = 2 * p.tbq / qv.replace(0, np.nan) - 1
fd = p.fund_1d
vol30 = lr.rolling(30, min_periods=15).std()
age = p.valid.cumsum()


def score(u, n=30, base=180, parts=("lvl", "abn"), nf=30, wts=None):
    lvl = imb.rolling(n, min_periods=n // 2).mean()
    R = []
    for s in parts:
        if s == "lvl":
            R.append(xrank(lvl, u))
        elif s == "abn":
            R.append(xrank(lvl - imb.rolling(base, min_periods=base // 3).mean(), u))
        elif s == "fund":
            R.append(xrank(-fd.rolling(nf, min_periods=max(1, nf // 2)).mean(), u))
    return combo(R, wts)


def run(label, top=100, min_age=30, k=20, hold=7, lo=None, ivol=False, frac=None, **kw):
    u = universe(p, top, min_age)
    if lo is not None:                       # liquidity band: ranks lo+1 .. top
        u = u & (p.liq_rank > lo)
    P = slots(score(u, **kw), k=k, frac=frac, vol=vol30 if ivol else None, min_n=min(30, 2 * k + 2))
    return score_book(tranche(P, hold), p, label=label)


rows = [run("CENTRE top100 K20 hold7")]
for top in (30, 50, 150, 200, 300):
    rows.append(run(f"top{top} (K = 20% of names)", top=top, frac=0.2))
for k in (5, 10, 15, 30, 40):
    rows.append(run(f"K={k}", k=k))
for hold in (1, 3, 5, 10, 14, 21, 30):
    rows.append(run(f"hold={hold}", hold=hold))
for n in (7, 14, 21, 45, 60, 90):
    rows.append(run(f"imbalance window {n}d", n=n))
for base in (90, 120, 270, 365):
    rows.append(run(f"own-level base {base}d", base=base))
for ma in (60, 90, 180, 365):
    rows.append(run(f"min age {ma}d", min_age=ma))
rows.append(run("level only", parts=("lvl",)))
rows.append(run("abnormal only", parts=("abn",)))
for nf in (7, 30):
    rows.append(run(f"+ funding {nf}d (equal thirds)", parts=("lvl", "abn", "fund"), nf=nf))
    rows.append(run(f"+ funding {nf}d (half weight)", parts=("lvl", "abn", "fund"), nf=nf, wts=(1, 1, 0.5)))
rows.append(run("inverse-vol sizes", ivol=True))
# liquidity bands: where does the edge live?
rows.append(run("band rank 1-30, K=6", top=30, k=6))
rows.append(run("band rank 1-50, K=10", top=50, k=10))
rows.append(run("band rank 31-100, K=14", top=100, lo=30, k=14))
rows.append(run("band rank 51-150, K=20", top=150, lo=50, k=20))
rows.append(run("band rank 101-250, K=30", top=250, lo=100, k=30))
# 2-way plateaus
for top, k in ((50, 10), (50, 15), (150, 20), (150, 30), (200, 30), (200, 40)):
    rows.append(run(f"top{top} K{k}", top=top, k=k))
for n, hold in ((14, 3), (14, 7), (21, 7), (45, 14), (60, 14)):
    rows.append(run(f"window {n}d hold {hold}", n=n, hold=hold))
t = table(rows)
t.to_csv("results/r08_flow_construction_d1.csv", index=False)
cols = ["case", "cagr", "max_dd", "calmar", "sharpe", "turn", "cagr_x5", "top1", "up%", "price", "fund", "long", "short",
        "worst_d", "y21", "y22", "y23", "y24", "y25"]
print(len(rows), "variants")
print(t[cols].round(2).to_string(index=False))
