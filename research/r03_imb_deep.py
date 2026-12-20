"""R03: the taker-flow imbalance factor on daily bars: decay, legs, controls, definitions. Dev only."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fable  # noqa: F401,E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fable.data import load_d1  # noqa: E402
from fable.research import fwd_ret, quantile_weights, rank_ic, spread_stats, ic_summary, _rank_rows  # noqa: E402

pd.set_option("display.width", 250, "display.max_rows", 400, "display.max_columns", 40)
p = load_d1(dev=True)
age = p.valid.cumsum()
c, qv = p.close, p.qvol
r = c.pct_change()
imb = 2 * p.tbq / qv.replace(0, np.nan) - 1
U = {"top50": (p.liq_rank <= 50) & (age >= 30) & p.valid,
     "r21-100": (p.liq_rank >= 21) & (p.liq_rank <= 100) & (age >= 30) & p.valid,
     "top100": (p.liq_rank <= 100) & (age >= 30) & p.valid}
S = "2021-01-01"

print("=== 1. lookback x horizon: t-stat of rank IC (top100) ===")
rows = []
for n in (1, 3, 7, 14, 30, 60, 90):
    f = imb.rolling(n, min_periods=max(1, n // 2)).mean()
    row = {"lookback": n}
    for h in (1, 3, 7, 14, 30):
        row[f"h{h}"] = round(ic_summary(rank_ic(f, fwd_ret(c, h), U["top100"]).loc[S:], h)["t"], 1)
    rows.append(row)
print(pd.DataFrame(rows).to_string(index=False))

print("\n=== 2. definitions (top100, 7d re-set, per 1 gross, net of 10 bps/side) ===")
vw = lambda n: (p.tbq.rolling(n, min_periods=n // 2).sum() / qv.rolling(n, min_periods=n // 2).sum()) * 2 - 1
defs = {
    "mean30": imb.rolling(30, min_periods=15).mean(),
    "volw30": vw(30),
    "volw14": vw(14),
    "volw60": vw(60),
    "median30": imb.rolling(30, min_periods=15).median(),
    "frac_pos30": (imb > 0).rolling(30, min_periods=15).mean().where(c.notna()),
    "abn30_vs_180": imb.rolling(30, min_periods=15).mean() - imb.rolling(180, min_periods=60).mean(),
    "z30_own": (imb.rolling(30, min_periods=15).mean() - imb.rolling(365, min_periods=90).mean()) / imb.rolling(365, min_periods=90).std(),
    "level180": imb.rolling(180, min_periods=60).mean(),
    "level365": imb.rolling(365, min_periods=120).mean(),
}
rows = []
for k, f in defs.items():
    for u in ("top100", "top50", "r21-100"):
        w = quantile_weights(f, U[u], 0.2) / 2
        rows.append({"def": k, "u": u, **spread_stats(w, c, hold=7, start=S)})
print(pd.DataFrame(rows).round(3).to_string(index=False))

print("\n=== 3. legs vs the equal-weight universe (top100, mean30, 7d hold): excess return per year of each quintile ===")
f = defs["mean30"]
a = f.to_numpy(float).copy(); a[~(U["top100"].to_numpy() & np.isfinite(a))] = np.nan
rk = _rank_rows(a) + 0.5
r1 = r.shift(-1)
uni_ret = r1.where(U["top100"]).mean(axis=1)
rows = {}
for qi in range(5):
    m = (rk > qi / 5) & (rk <= (qi + 1) / 5)
    w = pd.DataFrame(m / np.maximum(m.sum(1, keepdims=True), 1), index=c.index, columns=c.columns)
    keep = np.arange(len(w)) % 7 == 0
    w = w.where(pd.Series(keep, index=w.index), np.nan, axis=0).ffill().fillna(0)
    ex = ((w * r1).sum(axis=1) - uni_ret).loc[S:]
    rows[f"Q{qi + 1}"] = {"excess_ann": ex.mean() * 365, "t": ex.mean() / ex.std() * np.sqrt(len(ex)),
                          **{f"y{y % 100}": g.sum() for y, g in ex.groupby(ex.index.year)}}
print(pd.DataFrame(rows).T.round(3).to_string())

print("\n=== 4. controls: Fama-MacBeth style, daily cross-sectional regression of next-7d return on RANKED features (top100) ===")
feats = {"imb30": defs["mean30"], "ret30": c / c.shift(30) - 1, "ret7": c / c.shift(7) - 1,
         "vol30": np.log(c).diff().rolling(30, min_periods=15).std(), "near_hi30": c / p.high.rolling(30, min_periods=15).max() - 1,
         "liq": -p.liq_rank, "age": np.log(age.where(age > 0)), "corr60": r.rolling(60, min_periods=30).corr(r["btc"]),
         "pv30": (np.sign(r) * qv).rolling(30, min_periods=15).sum() / qv.rolling(30, min_periods=15).sum()}
fw = fwd_ret(c, 7).to_numpy(float)
M = U["top100"].to_numpy()
X = {}
for k, f in feats.items():
    a = f.to_numpy(float).copy(); a[~(M & np.isfinite(a))] = np.nan
    X[k] = _rank_rows(a)
names = list(X)
betas = []
idx = c.index
for i in range(len(idx)):
    if idx[i] < pd.Timestamp(S, tz="UTC"):
        continue
    cols = np.column_stack([X[k][i] for k in names])
    y = fw[i]
    ok = np.isfinite(cols).all(axis=1) & np.isfinite(y) & M[i]
    if ok.sum() < 30:
        continue
    A = np.column_stack([np.ones(ok.sum()), cols[ok]])
    b = np.linalg.lstsq(A, y[ok], rcond=None)[0]
    betas.append(pd.Series(b[1:], index=names, name=idx[i]))
B = pd.DataFrame(betas)
summ = pd.DataFrame({"coef_7d(top-bottom)": B.mean(), "t(adj for 7d overlap)": B.mean() / B.std() * np.sqrt(len(B) / 7)})
for y, g in B.groupby(B.index.year):
    summ[f"y{y % 100}"] = g.mean()
print(summ.round(4).to_string())

print("\n=== 5. who are they? average characteristics by imb30 quintile (top100, 2021+) ===")
chars = {"imb30": defs["mean30"], "ret30": feats["ret30"], "vol30": feats["vol30"], "liq_rank": p.liq_rank, "age_days": age.astype(float),
         "corr60": feats["corr60"], "price": c}
rows = {}
sl = slice(S, None)
for qi in range(5):
    m = pd.DataFrame((rk > qi / 5) & (rk <= (qi + 1) / 5), index=c.index, columns=c.columns)
    rows[f"Q{qi + 1}"] = {k: float(v.where(m).loc[sl].stack().median()) for k, v in chars.items()}
print(pd.DataFrame(rows).T.round(4).to_string())
# persistence of membership
top = pd.DataFrame(rk > 0.8, index=c.index, columns=c.columns); bot = pd.DataFrame(rk <= 0.2, index=c.index, columns=c.columns)
for nm, m in (("top", top), ("bottom", bot)):
    stay = (m & m.shift(30)).loc[sl].sum().sum() / m.shift(30).loc[sl].sum().sum()
    print(f"share of the {nm} quintile still there 30 days later: {stay:.2f}")
