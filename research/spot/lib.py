import sys; sys.path.insert(0,'.')
import warnings; warnings.filterwarnings("ignore")
import fable, numpy as np, pandas as pd
from fable.data import load_d1x
from fable.xs import universe, xrank, combo, slots, tranche, score_book, table
from fable.research import fwd_ret, rank_ic, ic_summary

pd.set_option("display.width",250,"display.max_rows",400,"display.max_columns",60)
p = load_d1x(dev=True)
c = p.close
sp_ok = p.sp_close.notna() & (p.sp_qvol > 0)
age = p.valid.cumsum()

def rm(x, n, mp=None):
    return x.rolling(n, min_periods=mp or max(2, n//2)).mean()

pimb = 2*p.tbq/p.qvol.replace(0,np.nan)-1
simb = (2*p.sp_tbq/p.sp_qvol.replace(0,np.nan)-1).where(sp_ok)
# spot-perp scale (1000x coins): point-in-time power of ten
ratio = (c/p.sp_close).where(sp_ok)
scale = 10.0**np.round(np.log10(ratio.clip(1e-6,1e9)))
scale = scale.where((np.log10(ratio.clip(1e-6,1e9)).abs()>0.5), 1.0)
gap = (ratio/scale - 1).clip(-0.2,0.2)
sh = (p.sp_qvol/(p.sp_qvol+p.qvol)).where(sp_ok)
netsp = ((2*p.sp_tbq - p.sp_qvol)/p.qvol.replace(0,np.nan)).where(sp_ok)   # net spot taker flow USD / perp volume
netperp = (2*p.tbq - p.qvol)/p.qvol.replace(0,np.nan)  # = pimb
prem = p.prem_avg
fd = p.fund_cum.ffill().diff(1)        # daily funding
def U(top, spot=True, min_age=30):
    u = universe(p, top, min_age)
    return u & sp_ok if spot else u

def book(score, u, k, hold=7, label="", **kw):
    n = int(u.sum(1).median())
    P = slots(score, k=k, min_n=min(30, 2*k+2))
    return score_book(tranche(P, hold), p, label=label, **kw)

COLS = ["case","cagr","max_dd","calmar","sharpe","turn","cagr_x5","top1","up%","price","fund","long","short","y21","y22","y23","y24","y25"]
def show(rows):
    t = table(rows)
    print(t[COLS].round(3).to_string(index=False))
    return t
