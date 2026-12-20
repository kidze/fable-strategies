from common import *
import warnings; warnings.filterwarnings("ignore")
cs = ever_top(50)
p = hp(["liq_rank","qvol","tbq","fund_ph","prem_avg"], cs, start="2020-10-01")
close = p.close.to_numpy(np.float64); valid = p.valid.to_numpy()
rank = p.liq_rank.to_numpy()
age = np.cumsum(valid, axis=0)
uni = (rank <= 50) & valid & (age >= 24*30)
idx = p.index; T, N = close.shape
qv = p.qvol.to_numpy(np.float64); tb = p.tbq.to_numpy(np.float64)
fph = p.fund_ph.to_numpy(np.float64); pr = p.prem_avg.to_numpy(np.float64)
def lag_ret(k):
    out = np.full_like(close, np.nan); out[k:] = close[k:]/close[:-k]-1; return out
def rsum(a, k):
    return pd.DataFrame(a).rolling(k, min_periods=k).sum().to_numpy()
btc = list(p.coins).index("btc")
feats = {}
for k in (1,2,4,8,24,72,168):
    feats[f"ret{k}"] = lag_ret(k)
for k in (4,24,72):
    imb = (2*rsum(tb,k)/np.where(rsum(qv,k)>0, rsum(qv,k), np.nan) - 1)
    feats[f"imb{k}"] = imb
# abnormal flow: 4h imbalance minus 7d imbalance
imb168 = 2*rsum(tb,168)/np.where(rsum(qv,168)>0, rsum(qv,168), np.nan) - 1
feats["imb4_abn"] = feats["imb4"] - imb168
# volume shock
feats["vshock4"] = rsum(qv,4)/ (rsum(qv,168)/42)
# rel strength vs btc over k: ret_k - ret_btc_k (beta 1)
for k in (4,24):
    r = lag_ret(k); feats[f"rsbtc{k}"] = r - r[:, [btc]]
feats["fund"] = fph
feats["prem"] = pr
# range-free realized: ret1 sign * vshock ... skip
fw = {}
def fwd(h):
    out = np.full_like(close, np.nan); out[:-h] = close[h:]/close[:-h]-1
    return np.nan_to_num(out, nan=0.0)
K = 10
def book(F, sign=1):
    """long top-K by F, short bottom-K within uni; returns weights (T x N) with +/-1/K"""
    A = np.where(uni & np.isfinite(F), F*sign, np.nan)
    n = np.isfinite(A).sum(1)
    order = np.argsort(np.where(np.isfinite(A), A, np.inf), axis=1, kind="stable")
    W = np.zeros_like(A)
    for i in range(T):
        if n[i] < 30: continue
        W[i, order[i, n[i]-K:n[i]]] = 1.0/K
        W[i, order[i, :K]] = -1.0/K
    return W
res = []
for name, F in feats.items():
    W = book(F)
    for h in (1,4,8,24,48):
        f = fwd(h)
        rows = np.arange(24*40, T-h, h)
        Wr = W[rows]
        g = (Wr * f[rows]).sum(1)                 # per $1 long + $1 short book
        act = (np.abs(Wr).sum(1) > 0)
        # turnover: fraction of the book replaced between successive rebalances (sum|dw|/2 per leg basis: 0..2)
        dW = np.abs(np.diff(Wr, axis=0)).sum(1)    # in units of gross-2 book: full replace = 4 (sell 2 buy 2)? gross is 2, full flip =4
        turn = dW[act[1:]].mean() if act.any() else np.nan   # traded notional per rebalance, in $ per $2 gross
        cost = turn * 10e-4 if np.isfinite(turn) else np.nan  # 10bp per side
        ga = g[act]
        yrs = idx[rows][act].year
        by = [ga[yrs==y].mean()*1e4 for y in range(2021,2026)]
        res.append({"feat": name, "h": h, "gross_bp": ga.mean()*1e4, "turn": turn, "cost_bp": cost*1e4, "net_bp": (ga.mean()-cost)*1e4,
                    "t_gross": ga.mean()/ga.std()*np.sqrt(len(ga)), **{f"y{y%100}": v for y, v in zip(range(2021,2026), by)}})
R = pd.DataFrame(res)
R.to_csv(ROOT/"results/intra/s08_xs_screen.csv", index=False)
print(R.round(2).to_string(index=False))
