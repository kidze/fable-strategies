from common import *
from fable.engine import backtest

def hour0_weights(p, rk=20, hold=23, zthr=0.0, gross=1.0, mode="coin", age_days=30, entry_hour=0, sig_hours=1, sigwin=24*14):
    """Fade the move of the first `sig_hours` hours of the UTC day (bars entry_hour..entry_hour+sig_hours-1) for 'hold' hours."""
    close = p.close; valid = p.valid
    idx = p.index
    x_last = entry_hour + sig_hours - 1
    ret1 = close.pct_change(fill_method=None)
    sig_ = ret1.rolling(sigwin, min_periods=sigwin // 2).std().shift(1)
    x = close / close.shift(sig_hours) - 1
    z = x / (sig_ * np.sqrt(sig_hours))
    age = valid.cumsum()
    elig = (p.liq_rank <= rk) & valid & (age >= age_days * 24)
    at = (idx.hour == x_last)
    side = -np.sign(x)
    if mode == "basket":
        mkt = x.where(elig).median(axis=1)
        side = pd.DataFrame(-np.sign(mkt.to_numpy())[:, None] * np.ones(x.shape), index=idx, columns=close.columns)
    ok = elig & (z.abs() >= zthr) & side.ne(0) & x.notna()
    ent = side.where(ok, 0.0).where(pd.Series(at, index=idx), 0.0, axis=0)
    n = (elig & ok).sum(axis=1).where(at)
    # equal size across the coins taken that day, `gross` total (denominator floor so thin days stay small)
    sz = gross / n.clip(lower=1)
    W = ent.mul(sz, axis=0).fillna(0.0)
    # hold: row of entry t carries weight through t+hold-1; flat at t+hold
    out = W.copy() * 0.0
    A = W.to_numpy()
    O = np.zeros_like(A)
    rows = np.where(at)[0]
    for r in rows:
        O[r:r + hold] = A[r]
    return pd.DataFrame(O, index=idx, columns=close.columns)

def run(w, p, start="2021-01-01", end=None, fee=0.001, label="", **kw):
    res = backtest(w, p, start=start, end=end, fee=fee, **kw)
    m = res.metrics()
    return res, m

def line(label, m, extra=""):
    py = m["per_year"]
    ys = " ".join(f"{v:6.1%}" for v in py.values())
    return (f"{label:44s} cagr {m['cagr']:7.1%} dd {m['max_dd']:7.1%} calmar {m['calmar']:5.2f} sharpe {m['sharpe']:5.2f} "
            f"turn {m['turnover_per_year']:7.0f} trades {m['n_trades']:6d} | {ys} {extra}")
