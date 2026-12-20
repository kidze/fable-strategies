from common import *
from fable.engine import backtest

def schedule_from_cum(fund_cum):
    """Distance (bars) from each row to the NEXT settlement bar (the bar whose close is the settlement), inferred
    only from the history of `fund_cum` changes (a settlement shows in fund_cum one bar after its charge bar).
    next charge bar = last change row + last gap - 1. NaN when unknown or overdue."""
    a = np.nan_to_num(fund_cum.to_numpy(dtype=np.float64), nan=0.0)
    T, N = a.shape
    d_out = np.full((T, N), np.nan, dtype=np.float32)
    dc = np.zeros_like(a); dc[1:] = a[1:] - a[:-1]
    for j in range(N):
        s = np.where(np.abs(dc[:, j]) > 1e-12)[0]
        for i in range(1, len(s)):
            g = s[i] - s[i - 1]
            lo = s[i]; hi = s[i + 1] if i + 1 < len(s) else T
            t = np.arange(lo, hi)
            d = lo + g - 1 - t
            d_out[t, j] = np.where(d >= 1, d, np.nan)
    return pd.DataFrame(d_out, index=fund_cum.index, columns=fund_cum.columns), pd.DataFrame(np.abs(dc) > 1e-12, index=fund_cum.index, columns=fund_cum.columns)

def predicted_rate2(prem_avg, settle2, fund_last):
    """Funding rate of the running interval, estimated from the average premium since the last settlement
    (Binance rule: P + clamp(0.01% - P, +-0.05%)). Falls back to the last settled rate."""
    pa = prem_avg
    cs_ = pa.fillna(0).cumsum(); cnt = pa.notna().astype("float64").cumsum()
    cs_at = cs_.shift(1).where(settle2).ffill(); cnt_at = cnt.shift(1).where(settle2).ffill()
    pred = (cs_ - cs_at) / (cnt - cnt_at).replace(0, np.nan)
    pred = pred + (1e-4 - pred).clip(-5e-4, 5e-4)
    return pred.where(pred.notna(), fund_last)

def weights_from(panel, thr=0.003, k=2, size=0.05, rk=50, max_gross=1.0, age_days=30, sigtype="pred", nxt=None, settle2=None, sig=None):
    valid = panel.valid; age = valid.cumsum()
    elig = (panel.liq_rank <= rk) & valid & (age >= age_days * 24)
    if nxt is None:
        nxt, settle2 = schedule_from_cum(panel.fund_cum)
    if sig is None:
        sig = predicted_rate2(panel.prem_avg, settle2, panel.fund_last) if sigtype == "pred" else panel.fund_last
    big = (sig.abs() >= thr) & elig
    entry = (-np.sign(sig)).where(big & (nxt == k))
    held = (entry.ffill(limit=k - 1) if k > 1 else entry).where((nxt >= 1) & (nxt <= k))
    w = held.fillna(0.0) * size
    g = w.abs().sum(axis=1)
    sc = (max_gross / g.replace(0, np.nan)).clip(upper=1.0).fillna(1.0)
    return w.mul(sc, axis=0)

def weights_window(panel, thr, a, b, size=0.05, rk=50, max_gross=1.0, age_days=30, nxt=None, settle2=None, sig=None):
    """enter at the close of the row with nxt==a (a bars before the settlement bar), hold while nxt in [b..a]
    (b=1 holds over the settlement bar; b=2 exits at the close of the bar before it)."""
    valid = panel.valid; age = valid.cumsum()
    elig = (panel.liq_rank <= rk) & valid & (age >= age_days * 24)
    big = (sig.abs() >= thr) & elig
    entry = (-np.sign(sig)).where(big & (nxt == a))
    held = (entry.ffill(limit=a - b) if a > b else entry).where((nxt >= b) & (nxt <= a))
    w = held.fillna(0.0) * size
    g = w.abs().sum(axis=1)
    sc = (max_gross / g.replace(0, np.nan)).clip(upper=1.0).fillna(1.0)
    return w.mul(sc, axis=0)
