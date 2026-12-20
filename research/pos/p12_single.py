import sys; sys.path.insert(0, "research/pos")
from lib import *
p = load(); F, ret = features(p)
c = p.close
res = []
for coin in ("btc", "eth", "sol"):
    for nm in ("glob_lvl", "glob_z90", "tpos_lvl", "tpos_gap", "tacc_lvl", "d30_oi_usd", "oi_over_vol_z90"):
        x = F[nm][coin].loc[START:]
        z = (x - x.rolling(180, min_periods=90).mean()) / x.rolling(180, min_periods=90).std()
        for h in (3, 7, 14):
            fr = (np.log(c[coin]).shift(-h) - np.log(c[coin])).loc[START:]
            d = pd.concat([z, fr], axis=1, keys=["z", "f"]).dropna()
            hi, lo = d[d.z > 1], d[d.z < -1]
            ok = d.z.notna()
            res.append(dict(coin=coin, f=nm, h=h, n_hi=len(hi), hi_mean=hi.f.mean(), n_lo=len(lo), lo_mean=lo.f.mean(), all_mean=d.f.mean(),
                            spread=hi.f.mean() - lo.f.mean(), t=(hi.f.mean() - lo.f.mean()) / np.sqrt(hi.f.var() / max(len(hi)/h,1) + lo.f.var() / max(len(lo)/h,1))))
r = pd.DataFrame(res)
print(r[r.h == 7].round(3).to_string(index=False))
print("abs t>2:", r[(r.t.abs() > 2)].round(3).to_string(index=False))
