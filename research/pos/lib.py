import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import fable
import numpy as np, pandas as pd
from fable.data import load_d1x
from fable.xs import combo, score_book, slots, table, tranche, universe, xrank

pd.set_option("display.width", 250, "display.max_rows", 400, "display.max_columns", 50)
START = "2022-01-01"

def load():
    return load_d1x(dev=True)

def features(p):
    F = {}
    lg = lambda x: np.log(x.where(x > 0))
    c = p.close
    ret = lambda n: np.log(c).diff(n)
    g, tp, ta = lg(p.glob_acct_lsr), lg(p.top_pos_lsr), lg(p.top_acct_lsr)
    oi = lg(p.oi_usd); oic = lg(p.oi)
    for n in (1, 3, 7, 30):
        F[f"d{n}_oi_usd"] = oi.diff(n)
        F[f"d{n}_oi_coin"] = oic.diff(n)
    for nm, x in (("glob", g), ("tpos", tp), ("tacc", ta)):
        F[f"{nm}_lvl"] = x
        F[f"{nm}_lvl7"] = x.rolling(7, min_periods=4).mean()
        F[f"{nm}_z90"] = x - x.rolling(90, min_periods=45).mean()
        for n in (3, 7, 30):
            F[f"{nm}_d{n}"] = x.diff(n)
    for nm, x in (("tpos", tp), ("tacc", ta)):
        gap = x - g
        F[f"{nm}_gap"] = gap
        F[f"{nm}_gap7"] = gap.rolling(7, min_periods=4).mean()
        for n in (3, 7, 30):
            F[f"{nm}_gap_d{n}"] = gap.diff(n)
    qv30 = p.qvol.rolling(30, min_periods=15).mean()
    F["oi_over_vol"] = lg(p.oi_usd / qv30)
    F["oi_over_vol_z90"] = F["oi_over_vol"] - F["oi_over_vol"].rolling(90, min_periods=45).mean()
    return F, ret

def uni(p, top=100, age=30):
    return universe(p, top, age)

def book(score, p, k=20, hold=7, start=START, label="", **kw):
    P = slots(score, k=k, min_n=min(30, 2 * k + 2))
    return score_book(tranche(P, hold), p, start=start, label=label, **kw)

COLS = ["case", "cagr", "max_dd", "calmar", "sharpe", "turn", "cagr_x5", "top1", "price", "fund", "long", "short", "y22", "y23", "y24", "y25"]
