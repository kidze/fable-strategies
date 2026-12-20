"""R01: first map of cross-sectional predictability on DAILY bars, all crypto perps, dev data only.

Question: among the liquid coins of each day, which simple, known-at-the-close features rank the
next 1/3/7/14-day returns? Output: rank-IC table (mean, t, per year) -> results/r01_ic.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fable  # noqa: F401,E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fable.data import load_d1  # noqa: E402
from fable.research import ic_table  # noqa: E402

pd.set_option("display.width", 250, "display.max_rows", 400, "display.max_columns", 30)


def features(p):
    c, h, l, o = p.close, p.high, p.low, p.open
    r = c.pct_change()
    lr = np.log(c).diff()
    f = {}
    for n in (1, 2, 3, 5, 7, 14, 21, 30, 60, 90):
        f[f"ret{n}"] = c / c.shift(n) - 1
    f["ret7_skip1"] = c.shift(1) / c.shift(8) - 1
    f["ret30_skip7"] = c.shift(7) / c.shift(30) - 1
    f["ret90_skip30"] = c.shift(30) / c.shift(90) - 1
    for n in (7, 30, 90):
        f[f"vol{n}"] = lr.rolling(n, min_periods=n // 2).std()
        f[f"max{n}"] = r.rolling(n, min_periods=n // 2).max()
        f[f"min{n}"] = r.rolling(n, min_periods=n // 2).min()
    f["skew30"] = lr.rolling(30, min_periods=20).skew()
    f["downvol30"] = lr.clip(upper=0).pow(2).rolling(30, min_periods=15).mean().pow(0.5)
    f["upvol30"] = lr.clip(lower=0).pow(2).rolling(30, min_periods=15).mean().pow(0.5)
    f["volofvol"] = f["vol7"] / f["vol30"]
    # range / location
    hh30, ll30 = h.rolling(30, min_periods=15).max(), l.rolling(30, min_periods=15).min()
    hh90, ll90 = h.rolling(90, min_periods=45).max(), l.rolling(90, min_periods=45).min()
    f["near_hi30"] = c / hh30 - 1
    f["near_hi90"] = c / hh90 - 1
    f["near_lo90"] = c / ll90 - 1
    f["pos30"] = (c - ll30) / (hh30 - ll30)
    f["clv1"] = (c - l) / (h - l).replace(0, np.nan)              # close location in the day's range
    f["clv7"] = f["clv1"].rolling(7, min_periods=4).mean()
    f["range1"] = (h - l) / c
    f["gap_oc"] = c / o - 1
    f["uwick"] = (h - np.maximum(o, c)) / c
    f["lwick"] = (np.minimum(o, c) - l) / c
    # market beta / residual
    mkt = r.where(p.liq_rank <= 50).mean(axis=1)
    btc = r["btc"]
    cov = r.rolling(60, min_periods=30).cov(btc)
    var = btc.rolling(60, min_periods=30).var()
    beta = cov.div(var, axis=0)
    f["beta60"] = beta
    resid = r.sub(beta.mul(btc, axis=0))
    f["ivol30"] = resid.rolling(30, min_periods=15).std()
    for n in (1, 3, 7, 30):
        f[f"resid{n}"] = resid.rolling(n, min_periods=max(1, n // 2)).sum()
    f["corr60"] = r.rolling(60, min_periods=30).corr(btc)
    # volume / liquidity
    qv = p.qvol
    f["lqvol30"] = np.log(qv.rolling(30, min_periods=15).mean())
    f["vol_surge1"] = qv / qv.rolling(30, min_periods=15).mean()
    f["vol_surge7"] = qv.rolling(7, min_periods=4).mean() / qv.rolling(30, min_periods=15).mean()
    f["vol_trend"] = qv.rolling(30, min_periods=15).mean() / qv.rolling(90, min_periods=45).mean()
    f["amihud30"] = (r.abs() / qv.replace(0, np.nan)).rolling(30, min_periods=15).mean().pipe(np.log)
    f["liq_rank"] = -p.liq_rank
    # taker flow and trade size
    imb = 2 * p.tbq / qv.replace(0, np.nan) - 1
    for n in (1, 3, 7, 30):
        f[f"imb{n}"] = imb.rolling(n, min_periods=max(1, n // 2)).mean()
    f["imb_x_ret1"] = imb * np.sign(r)
    ts = qv / p.trades.replace(0, np.nan)
    f["tsize_chg7"] = ts.rolling(7, min_periods=4).mean() / ts.rolling(30, min_periods=15).mean()
    f["trades_surge7"] = p.trades.rolling(7, min_periods=4).mean() / p.trades.rolling(30, min_periods=15).mean()
    # signed volume (price-volume trend)
    f["pv7"] = (np.sign(r) * qv).rolling(7, min_periods=4).sum() / qv.rolling(7, min_periods=4).sum()
    f["pv30"] = (np.sign(r) * qv).rolling(30, min_periods=15).sum() / qv.rolling(30, min_periods=15).sum()
    # age
    age = p.valid.cumsum()
    f["age"] = np.log(age.where(age > 0))
    # days up
    f["up_days30"] = (r > 0).rolling(30, min_periods=15).mean().where(c.notna())
    # trend strength: return / vol
    f["tstat30"] = f["ret30"] / (f["vol30"] * np.sqrt(30))
    f["tstat90"] = f["ret90"] / (f["vol90"] * np.sqrt(90))
    f["tstat7"] = f["ret7"] / (f["vol7"] * np.sqrt(7))
    return f


def main():
    p = load_d1(dev=True)
    print("daily dev panel:", p.index[0].date(), "->", p.index[-1].date(), len(p.coins), "coins")
    age = p.valid.cumsum()
    F = features(p)
    out = []
    for uname, lo, hi in (("top50", 1, 50), ("top20", 1, 20), ("r21-50", 21, 50), ("r51-100", 51, 100)):
        mask = (p.liq_rank >= lo) & (p.liq_rank <= hi) & (age >= 30) & p.valid
        print(uname, "avg coins/day 2021+:", round(mask.loc["2021":].sum(axis=1).mean(), 1))
        t = ic_table(F, p.close, mask, horizons=(1, 3, 7, 14), start="2021-01-01")
        t.insert(0, "universe", uname)
        out.append(t)
    t = pd.concat(out, ignore_index=True)
    Path("results").mkdir(exist_ok=True)
    t.to_csv("results/r01_ic.csv", index=False)
    piv = t[t.universe == "top50"].pivot(index="feature", columns="h", values="t").round(1)
    piv["abs_max"] = piv.abs().max(axis=1)
    print("\n=== top50: t-stat of the daily rank IC by horizon (days) ===")
    print(piv.sort_values("abs_max", ascending=False).to_string())
    for h in (1, 7):
        s = t[(t.universe == "top50") & (t.h == h)].set_index("feature")
        cols = ["ic", "t"] + [c for c in s.columns if c.startswith("ic") and c != "ic"]
        s = s.reindex(s.t.abs().sort_values(ascending=False).index)[cols].head(25)
        print(f"\n=== top50, horizon {h}d: strongest 25 (IC, t, IC per year) ===")
        print(s.round(3).to_string())


if __name__ == "__main__":
    main()
