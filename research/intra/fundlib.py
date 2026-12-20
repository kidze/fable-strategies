from common import *
from fable.engine import backtest

def settle_schedule(fc):
    """fc: DataFrame fund_charge (known history). Returns (next_settle_row - t) as a DataFrame of ints (NaN if unknown),
    using only past settlements: next = last settlement row + last gap."""
    a = fc.to_numpy()
    T, N = a.shape
    nxt_in = np.full((T, N), np.nan, dtype=np.float32)
    for j in range(N):
        s = np.where(a[:, j] != 0)[0]
        if len(s) < 2: continue
        gaps = np.diff(s)
        # for rows t in (s[i], s[i+1]] known: last settle s[i], last gap gaps[i-1] (gap before s[i])
        for i in range(1, len(s)):
            g = gaps[i-1]
            lo = s[i]; hi = s[i+1] if i+1 < len(s) else T
            # rows t in [lo, hi): next expected = lo + g ; distance = lo + g - t
            t = np.arange(lo, min(hi, T))
            d = lo + g - t
            nxt_in[t, j] = np.where(d >= 1, d, np.nan)       # if the expected settlement is overdue -> unknown
    return pd.DataFrame(nxt_in, index=fc.index, columns=fc.columns)

def predicted_rate(p):
    fc = p.f["fund_charge"].fillna(0); pa = p.prem_avg
    settle = (fc != 0)
    cs_ = pa.fillna(0).cumsum(); cnt = pa.notna().astype("float64").cumsum()
    cs_at = cs_.where(settle).ffill(); cnt_at = cnt.where(settle).ffill()
    pred = (cs_ - cs_at) / (cnt - cnt_at).replace(0, np.nan)
    return pred + (1e-4 - pred).clip(-5e-4, 5e-4)

def funding_weights(p, nxt, sig, thr=0.003, k=2, size=0.05, rk=50, max_gross=1.0, age_days=30):
    valid = p.valid; age = valid.cumsum()
    elig = (p.liq_rank <= rk) & valid & (age >= age_days*24)
    big = (sig.abs() >= thr) & elig
    inwin = (nxt >= 1) & (nxt <= k)
    on = big & inwin
    side = -np.sign(sig).where(on, 0.0)
    # hold from entry until the settlement bar closes: position persists while still inside window
    w = side * size
    g = w.abs().sum(axis=1)
    sc = (max_gross / g).clip(upper=1.0)
    return w.mul(sc, axis=0)
