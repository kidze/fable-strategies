"""Long-flat ensemble time-series momentum on the 50 most traded perps."""
import numpy as np
import pandas as pd

NAME = "trend-ens-flat"
DESCRIPTION = ("Long-flat trend on the 50 most traded perps (point in time). Each coin: average of sign(N-day return) for N = 10, 20, 30, 50, long only, sized by 40% / its own 20-day-half-life volatility, divided by 50. Everything flat while BTC is under its 100-day mean, and longs are cut when under 40% of the universe is above its own 50-day mean. Daily re-size with a 0.5% no-trade band. Edge: crypto trends persist for weeks (slow-reacting holders, momentum chasing) and the regime filter steps aside in bear markets.")
BAR = "1D"
REBALANCE = "1D"
TOP, MIN_AGE = 50, 100                 # universe: 50 most traded perps (point in time), at least 100 days of history
LOOKS = (10, 20, 30, 50)               # days
COIN_VOL = 0.40                        # target annual vol of one coin's slice before dividing by TOP
BTC_TREND = 100                        # market regime: BTC close above its own 100-day mean
BREADTH_MIN = 0.40                     # share of the universe above its 50-day mean
BAND = 0.005                           # no-trade band, share of the account
CAP = 0.15                             # max weight per coin (never binds at gross design size)
BEAR_SHORT = 0.0              # weight of the short signal when the market regime is down (0 = stay flat)
SIGNAL = "ret"


def _donchian(c, n):
    m = max(2, n // 2)
    up = c.rolling(n, min_periods=n).max().shift(1)
    dn = c.rolling(n, min_periods=n).min().shift(1)
    xl = c.rolling(m, min_periods=m).min().shift(1)
    xs = c.rolling(m, min_periods=m).max().shift(1)
    C, U, D, XL, XS = (x.to_numpy() for x in (c, up, dn, xl, xs))
    out = np.zeros_like(C, dtype=float)
    st = np.zeros(C.shape[1])
    for i in range(C.shape[0]):
        ci = C[i]
        with np.errstate(invalid="ignore"):
            goL, goS, exL, exS = ci > U[i], ci < D[i], ci < XL[i], ci > XS[i]
        nst = st.copy()
        nst[(st > 0) & exL] = 0
        nst[(st < 0) & exS] = 0
        nst[(nst == 0) & goL] = 1
        nst[(nst == 0) & goS] = -1
        nst[~np.isfinite(ci)] = 0
        st = nst
        out[i] = st
    return pd.DataFrame(out, index=c.index, columns=c.columns)


def _signal(c):
    parts = []
    for n in LOOKS:
        if SIGNAL == "ret":
            parts.append(np.sign(c / c.shift(n) - 1.0))
        else:
            parts.append(_donchian(c, n))
    return sum(x.fillna(0.0) for x in parts) / len(parts)


def _band(W, tol):
    T = W.to_numpy()
    out = np.zeros_like(T)
    held = np.zeros(T.shape[1])
    for i in range(T.shape[0]):
        t = np.nan_to_num(T[i])
        mv = (np.abs(t - held) > tol) | ((t == 0) & (held != 0)) | (np.sign(t) != np.sign(held))
        held = np.where(mv, t, held)
        out[i] = held
    return pd.DataFrame(out, index=W.index, columns=W.columns)


def make_weights(panel):
    c = panel.close
    u = (panel.liq_rank <= TOP) & (panel.valid.cumsum() >= MIN_AGE) & panel.valid
    vol = np.log(c / c.shift(1)).ewm(halflife=20, min_periods=20).std() * np.sqrt(365.0)
    s = _signal(c)
    btc = c["btc"]
    up = btc > btc.rolling(BTC_TREND, min_periods=BTC_TREND).mean()
    known = btc.rolling(BTC_TREND, min_periods=BTC_TREND).mean().notna()
    bear = s.clip(upper=0) * BEAR_SHORT
    s = s.clip(lower=0).where(up, bear).where(known, 0.0)
    breadth = ((c > c.rolling(50, min_periods=50).mean()) & u).sum(axis=1) / u.sum(axis=1).replace(0, np.nan)
    s = s.where(breadth >= BREADTH_MIN, s.clip(upper=0))
    s = s.where(u, 0.0)
    W = (s * (COIN_VOL / vol.clip(lower=0.15)) / TOP).clip(-CAP, CAP).fillna(0.0)
    return _band(W.round(8), BAND).round(8)
