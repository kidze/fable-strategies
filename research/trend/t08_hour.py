import lib
from lib import *
from fable.data import load_h1
from fable.panel import Panel
import time
pd_ = load()
coins = [c for c in pd_.coins if (pd_.liq_rank[c] <= 50).any()]
print(len(coins), "coins ever in top 50")
t = time.time()
h = load_h1(dev=True, fields=["close", "valid", "liq_rank", "fund_charge"], coins=coins, start="2020-01-01")
print("loaded", round(time.time() - t), h.close.shape, h.index[0])
fc24 = h.fund_charge.fillna(0.0).rolling(24, min_periods=1).sum()
def daily_at(hr):
    sel = np.where(h.index.hour == (hr - 1) % 24)[0]
    sel = sel[sel >= 23]
    idx0 = h.index[sel]
    fake_close = (idx0 + pd.Timedelta("1h")).normalize()
    if hr == 0:
        fake_close = idx0 + pd.Timedelta("1h")
    ix = pd.DatetimeIndex(fake_close - pd.Timedelta("1D"))
    fr = {}
    for k in ("close", "valid", "liq_rank"):
        fr[k] = h.f[k].iloc[sel].set_axis(ix)
    fr["fund_charge"] = fc24.iloc[sel].set_axis(ix)
    fr["valid"] = fr["valid"].astype(bool)
    return Panel(fr, "1D")
rows = []
for top in (30, 50):
    for hr in (0, 4, 8, 12, 16, 20):
        ph = daily_at(hr)
        lib._C.clear()
        W = build(ph, top=top, kind="ret", mode="bear", looks=(10, 20, 30, 50), br=0.4, bandtol=0.005)
        rows.append(row(W, ph, f"top{top} decide at {hr:02d}:00 UTC", full=True))
bump(len(rows))
T = tab(rows); print(T.drop(columns=["top5", "long", "short", "gross"]))
T.to_csv("../../results/trend/t08_hour.csv", index=False)
