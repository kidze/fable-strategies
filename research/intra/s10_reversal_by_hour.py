from common import *
import warnings; warnings.filterwarnings("ignore")
cs = ever_top(20)
p = hp(["liq_rank"], cs, start="2020-12-25")
close = p.close.to_numpy(np.float64); valid = p.valid.to_numpy(); rank = p.liq_rank.to_numpy()
idx = p.index; T,N = close.shape
uni = (rank<=20)&valid
ret = np.full_like(close, np.nan); ret[1:] = close[1:]/close[:-1]-1
H = 23
fwd = np.full_like(close, np.nan); fwd[:-H] = close[H:]/close[:-H] - 1   # close(t) -> close(t+23)
mk = np.nanmedian(np.where(uni, ret, np.nan), axis=1)
fmk = np.nanmedian(np.where(uni, fwd, np.nan), axis=1)
hour = idx.hour.to_numpy(); yr = idx.year.to_numpy()
m = uni & np.isfinite(ret) & np.isfinite(fwd) & (idx>="2021-01-01")[:,None]
print("raw: reversal gain bp = -sign(r_h)*fwd23 by start hour; idio version uses r-mkt & f-fmk")
rows=[]
for h in range(24):
    sel = m & (hour==h)[:,None]
    s = np.sign(ret[sel]); g = -s*fwd[sel]*1e4
    idio_x = (ret - mk[:,None])[sel]; idio_f = (fwd - fmk[:,None])[sel]
    gi = -np.sign(idio_x)*idio_f*1e4
    yy = np.broadcast_to(yr[:,None], close.shape)[sel]
    rows.append({"hour": h, "n": sel.sum(), "raw_gain": np.nanmean(g), "idio_gain": np.nanmean(gi),
                 **{f"y{y%100}": np.nanmean(g[yy==y]) for y in range(2021,2026)},
                 **{f"i{y%100}": np.nanmean(gi[yy==y]) for y in range(2021,2026)}})
print(pd.DataFrame(rows).round(1).to_string(index=False))
