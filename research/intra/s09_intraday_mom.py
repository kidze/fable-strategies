from common import *
import warnings; warnings.filterwarnings("ignore")
cs = ever_top(20)
p = hp(["liq_rank"], cs, start="2020-12-25")
close = p.close; valid = p.valid
rank = p.liq_rank
idx = p.index
# C[d, h] = close of bar opening at hour h on day d (known at h+1:00). prev-day close = C[d-1,23]
def day_hour(frame):
    f = frame.copy()
    f.index = pd.MultiIndex.from_arrays([f.index.normalize(), f.index.hour])
    return f
lc = np.log(close.where(valid | True))
D = {}
cl = close.copy()
days = cl.index.normalize().unique()
def pivot(c):
    s = c.copy(); s.index = pd.MultiIndex.from_arrays([s.index.normalize(), s.index.hour], names=["d","h"])
    return s.unstack("h")
def test(coin_set_name, coin_list, win_pred, win_tgt, thr_bp=0, label=""):
    """win = (h_start_open, h_end_close_inclusive) in hours of day; pred measured from close of bar (h_start-1) to close of bar h_end"""
    res = []
    for c in coin_list:
        P = pivot(close[c])
        if P.shape[1] < 24: continue
        def cl_at(h, d_off=0):
            return P[h]
        def ret(win):
            a, b = win
            c0 = P[a-1] if a > 0 else P[23].shift(1)
            return P[b]/c0 - 1
        x = ret(win_pred); y = ret(win_tgt)
        df = pd.DataFrame({"x": x, "y": y}).dropna()
        res.append(df.assign(coin=c))
    return pd.concat(res)
def summarize(df, name):
    df = df[(df.index >= "2021-01-01")]
    out = [f"{name:44s}"]
    ok = df["x"].abs() >= 0
    s = np.sign(df["x"])*df["y"]*1e4
    corr = df["x"].corr(df["y"], method="spearman")
    out.append(f"n={len(df):6d} mom {s.mean():6.1f}bp t {s.mean()/s.std()*np.sqrt(len(s)):5.1f} sp-corr {corr:5.3f}")
    ys = [f"{s[df.index.year==y].mean():5.1f}" for y in range(2021,2026)]
    out.append("by yr " + " ".join(ys))
    # with threshold: |x| >= 1 daily sigma-ish: use top tercile
    q = df["x"].abs().quantile(0.8)
    s2 = s[df["x"].abs() >= q]
    out.append(f"| top20% |x|>={q*1e4:.0f}bp: {s2.mean():6.1f}bp n={len(s2)}")
    print(" ".join(out))
maj = [c for c in ["btc","eth","sol","bnb","xrp","doge"] if c in close.columns]
rest = [c for c in cs if c not in maj]
tests = [
 ("0-1 -> 2-23", (0,1), (2,23)),
 ("0-3 -> 4-23", (0,3), (4,23)),
 ("0-5 -> 6-23", (0,5), (6,23)),
 ("0-7 (asia) -> 8-23", (0,7), (8,23)),
 ("0-11 -> 12-23", (0,11), (12,23)),
 ("13-14 (US open 2h) -> 15-23", (13,14), (15,23)),
 ("13-15 -> 16-23", (13,15), (16,23)),
 ("8-12 (EU) -> 13-23", (8,12), (13,23)),
 ("13-20 (US) -> 21-23", (13,20), (21,23)),
 ("0-20 -> 21-23", (0,20), (21,23)),
 ("0-22 -> 23 (last hour)", (0,22), (23,23)),
 ("0-0 first hour -> 1-23", (0,0), (1,23)),
]
for sname, lst in (("majors", maj), ("rest(top20)", rest)):
    print("=====", sname)
    for nm, wp, wt in tests:
        df = test(sname, lst, wp, wt)
        summarize(df, nm)
