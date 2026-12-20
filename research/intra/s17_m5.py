from common import *
from fable.data import load_m5
import warnings; warnings.filterwarnings("ignore")
cs = ["btc","eth","sol","bnb","xrp","doge"]
p = load_m5(cs, dev=True, fields=("open","high","low","close","volume","qvol","tbq","trades"))
close = p.close.to_numpy(np.float64); qv = p.qvol.to_numpy(np.float64); tb = p.tbq.to_numpy(np.float64); valid = p.valid.to_numpy()
idx = p.index; T,N = close.shape
print(close.shape, idx[0], idx[-1])
ret = np.full_like(close, np.nan); ret[1:] = close[1:]/close[:-1]-1
sig = pd.DataFrame(ret).rolling(288, min_periods=200).std().shift(1).to_numpy()
z = ret/sig
vm = pd.DataFrame(qv).rolling(288*3, min_periods=288).median().shift(1).to_numpy()
vs = qv/vm
imb = 2*tb/np.where(qv>0,qv,np.nan)-1
yr = np.broadcast_to(idx.year.to_numpy()[:,None], close.shape)
ok = valid & np.isfinite(z) & (idx>="2021-01-01")[:,None]
hs = (1,3,6,12,24,48,96)   # 5m bars
fw = {}
for h in hs:
    f = np.full_like(close, np.nan); f[:-h] = close[h:]/close[:-h]-1; fw[h]=f
def rep(name, cond):
    m = ok & cond
    s = np.sign(ret[m]); out=[f"{name:30s} n={m.sum():6d} |r|{np.nanmean(np.abs(ret[m]))*1e4:5.0f}bp"]
    for h in hs:
        g = s*fw[h][m]; out.append(f"{h*5}m:{np.nanmean(g)*1e4:5.1f}")
    g = s*fw[12][m]; yy = yr[m]
    out.append("| 1h by yr " + " ".join(f"{np.nanmean(g[yy==y])*1e4:5.1f}" for y in range(2021,2026)))
    print(" ".join(out))
for k in (3,4,5,6,8):
    rep(f"5m |z|>={k}", np.abs(z)>=k)
for k in (4,6):
    rep(f"5m |z|>={k} & vs>=5", (np.abs(z)>=k)&(vs>=5))
    rep(f"5m |z|>={k} & vs<2", (np.abs(z)>=k)&(vs<2))
    rep(f"5m |z|>={k} imb agrees>.3", (np.abs(z)>=k)&(np.sign(imb)==np.sign(ret))&(np.abs(imb)>0.3))
    rep(f"5m |z|>={k} imb disagrees", (np.abs(z)>=k)&(np.sign(imb)!=np.sign(ret))&(np.abs(imb)>0.1))
rep("5m |ret|>=50bp", np.abs(ret)>=0.005)
rep("5m |ret|>=100bp", np.abs(ret)>=0.01)
# persistent 15m / 1h cumulative extremes
for w in (3, 12):
    c = np.full_like(close, np.nan); c[w:] = close[w:]/close[:-w]-1
    sg = sig*np.sqrt(w)
    zz = c/sg
    for k in (4,6):
        m = ok & (np.abs(zz)>=k) & np.isfinite(zz)
        s = np.sign(c[m]); out=[f"{w*5}m move |z|>={k} n={m.sum():6d}"]
        for h in (3,12,48,96):
            out.append(f"{h*5}m:{np.nanmean(s*fw[h][m])*1e4:5.1f}")
        print(" ".join(out))
