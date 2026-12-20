from common import *
import warnings; warnings.filterwarnings("ignore")
cs = ever_top(30)
p = hp(["liq_rank"], cs, start="2020-12-01")
close = p.close; valid=p.valid; rank=p.liq_rank
ret = close.pct_change(fill_method=None)
u = (rank<=30)&valid
btc = ret["btc"]
alts = [c for c in close.columns if c!="btc"]
R = ret[alts].where(u[alts])
# rolling beta to btc (past 30d, shifted)
cov = R.rolling(720, min_periods=300).cov(btc); var = btc.rolling(720, min_periods=300).var()
beta = cov.div(var, axis=0).shift(1)
idio = R - beta.mul(btc, axis=0)       # hedged alt return at each bar (beta known before)
idx = ret.index
sel = (idx>="2021-01-01")
for k in (1,2,4,8):
    # predictor: btc return over last k hours (ending at t); target: alt idio return next h bars
    x = btc.rolling(k).apply(lambda a: np.prod(1+a)-1, raw=True) if k>1 else btc
    for h in (1,2,4,8,24):
        y = idio.rolling(h).sum().shift(-h)           # idio return over (t, t+h]
        m = y.notna() & x.notna().to_numpy()[:,None]
        xs = np.broadcast_to(x.to_numpy()[:,None], y.shape)
        a = xs[(m & sel[:,None]).to_numpy()]; b = y.to_numpy()[(m & sel[:,None]).to_numpy()]
        sl = (a*b).sum()/(a*a).sum()
        corr = np.corrcoef(a,b)[0,1]
        # signed trade: sign(btc move) * alt idio fwd (bps), thr = top 20% |x|
        thr = np.quantile(np.abs(a), 0.8); big = np.abs(a)>=thr
        g = np.sign(a[big])*b[big]
        print(f"btc_last{k}h -> alt idio next {h:2d}h: slope {sl:7.4f} corr {corr:7.4f} | top20% trade mean {g.mean()*1e4:6.2f}bp (thr {thr*1e4:.0f}bp, n={big.sum()})")
