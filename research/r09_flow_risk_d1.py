"""R09: risk shaping of the flow(+funding) book on daily bars: market exposure, beta hedge, volatility
targeting, tail by coin. Dev only. 16 variants."""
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
ret = c.pct_change()
imb = 2 * p.tbq / qv.replace(0, np.nan) - 1
fd = p.fund_1d
u = universe(p, 100, 30)
lvl = imb.rolling(30, min_periods=15).mean()
abn = lvl - imb.rolling(180, min_periods=60).mean()
f7 = -fd.rolling(7, min_periods=3).mean()
S2 = combo([xrank(lvl, u), xrank(abn, u)])
S3 = combo([xrank(lvl, u), xrank(abn, u), xrank(f7, u)])
mkt = ret.where(u.shift(1, fill_value=False)).mean(axis=1)          # equal-weight return of yesterday's universe


def book_ret(w):
    """Daily return of a weight matrix before costs (weights of day t earn day t+1)."""
    return (w.shift(1) * ret).sum(axis=1) - (w.shift(1) * p.fund_charge).sum(axis=1)


def vol_target(w, target=0.20, win=60, lo=0.5, hi=2.5):
    r = book_ret(w)
    rv = r.rolling(win, min_periods=30).std() * np.sqrt(365)
    s = (target / rv).clip(lo, hi).fillna(1.0)
    return w.mul(s, axis=0).round(8), s


def beta_hedge(w, win=60):
    """Add a BTC position that cancels the book's trailing beta to BTC."""
    rb = ret["btc"]
    var = rb.rolling(win, min_periods=30).var()
    beta = ret.rolling(win, min_periods=30).cov(rb).div(var, axis=0)
    net = (w * beta).sum(axis=1)                     # all known at the close of the row
    w2 = w.copy()
    w2["btc"] = w2["btc"] - net.fillna(0.0)
    return w2.round(8), net


rows = []
for name, S in (("flow", S2), ("flow+fund7", S3)):
    for k in (20, 30):
        w = tranche(slots(S, k=k), 7)
        r = score_book(w, p, label=f"{name} K{k}")
        rows.append(r)
        nav = r["_res"].nav
        dr = nav.pct_change().dropna()
        dr.index = dr.index - pd.Timedelta("1D")
        x = pd.concat([dr, ret["btc"], mkt], axis=1, keys=["b", "btc", "mkt"]).dropna()
        cb, cm = x["b"].corr(x["btc"]), x["b"].corr(x["mkt"])
        bb = np.polyfit(x["btc"], x["b"], 1)[0]
        dn = x[x["mkt"] < x["mkt"].quantile(0.05)]
        print(f"{name} K{k}: corr BTC {cb:+.2f}  corr alt-market {cm:+.2f}  beta to BTC {bb:+.2f}  "
              f"vol {x['b'].std() * np.sqrt(365):.1%}  mean return on the market's worst 5% days {dn['b'].mean():+.2%} "
              f"(market {dn['mkt'].mean():+.1%})")
        wh, net = beta_hedge(w)
        rows.append(score_book(wh, p, label=f"{name} K{k} + BTC beta hedge (avg hedge {net.loc['2021':].mean():+.2f})"))
        for tgt in (0.20, 0.30):
            wv, s = vol_target(w, tgt)
            rows.append(score_book(wv, p, label=f"{name} K{k} vol target {tgt:.0%} (avg scale {s.loc['2021':].mean():.2f})"))
t = table(rows)
t.to_csv("results/r09_flow_risk_d1.csv", index=False)
cols = ["case", "cagr", "max_dd", "calmar", "sharpe", "turn", "cagr_x5", "top1", "price", "fund", "long", "short",
        "worst_d", "y21", "y22", "y23", "y24", "y25"]
print(t[cols].round(2).to_string(index=False))
