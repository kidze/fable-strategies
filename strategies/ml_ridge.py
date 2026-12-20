"""Walk-forward ridge combiner of 73 daily features, long-short top-100 perps (research candidate, does NOT beat
the three-term flow/funding score; kept to be reproducible)."""
import numpy as np
import pandas as pd

from fable.xs import slots, tranche, universe, xrank

NAME = "ml-ridge-wf"
DESCRIPTION = ("Every quarter-start a ridge regression (alpha 1e5) is refit on all earlier days whose 7-day outcome was "
               "known a week before the refit; 73 cross-sectionally ranked features (momentum, volatility, liquidity, "
               "taker flow, funding/premium); target = coin's next-7-day return minus the universe mean, clipped per day. "
               "Long the 30 best / short the 30 worst predicted of the top-100 coins, 7 overlapping daily tranches.")
BAR = "1D"
REBALANCE = "1D"
TOP, MIN_AGE, K, HOLD, H, GAP = 100, 30, 30, 7, 7, 8
ALPHA, MIN_COINS, WARM_DAYS = 100000.0, 30, 330


def _features(p):
    c, h, l = p.close, p.high, p.low
    qv, tr = p.qvol, p.trades
    lr = np.log(c).diff()
    imb = 2 * p.tbq / qv.replace(0, np.nan) - 1
    fc = p.fund_cum.ffill()
    fd = fc.diff()
    F = {}
    for n in (1, 2, 3, 5, 7, 10, 14, 21, 30, 45, 60, 90, 120, 180):
        F[f"ret{n}"] = c / c.shift(n) - 1
    F["ret30_skip7"] = c.shift(7) / c.shift(37) - 1
    F["ret90_skip30"] = c.shift(30) / c.shift(120) - 1
    for n in (30, 90, 180):
        F[f"dhi{n}"] = c / h.rolling(n, min_periods=n // 2).max()
        F[f"dlo{n}"] = c / l.rolling(n, min_periods=n // 2).min()
    for n in (7, 30, 90):
        F[f"vol{n}"] = lr.rolling(n, min_periods=n // 2).std()
    F["volratio7_30"] = lr.rolling(7, min_periods=4).std() / lr.rolling(30, min_periods=15).std().replace(0, np.nan)
    F["rv30"] = np.sqrt(p.rv.rolling(30, min_periods=15).mean())
    F["skew30"] = lr.rolling(30, min_periods=15).skew()
    F["kurt60"] = lr.rolling(60, min_periods=30).kurt()
    F["max30"] = lr.rolling(30, min_periods=15).max()
    F["min30"] = lr.rolling(30, min_periods=15).min()
    F["max7"] = lr.rolling(7, min_periods=4).max()
    rng = (h - l) / c
    F["range7"] = rng.rolling(7, min_periods=4).mean()
    F["range30"] = rng.rolling(30, min_periods=15).mean()
    F["closepos7"] = ((c - l) / (h - l).replace(0, np.nan)).rolling(7, min_periods=4).mean()
    F["upvol30"] = (p.rvp / p.rv.replace(0, np.nan)).rolling(30, min_periods=15).mean()
    F["amihud30"] = (lr.abs() / qv.replace(0, np.nan)).rolling(30, min_periods=15).mean()
    F["logq30"] = np.log(qv.rolling(30, min_periods=15).mean().replace(0, np.nan))
    F["liqrank"] = -p.liq_rank
    F["age"] = p.valid.cumsum().astype(float)
    for a, b in ((3, 30), (7, 60), (30, 180)):
        F[f"qvchg{a}_{b}"] = qv.rolling(a, min_periods=1).mean() / qv.rolling(b, min_periods=b // 2).mean().replace(0, np.nan)
    for a, b in ((3, 30), (7, 60)):
        F[f"trchg{a}_{b}"] = tr.rolling(a, min_periods=1).mean() / tr.rolling(b, min_periods=b // 2).mean().replace(0, np.nan)
    ats = qv / tr.replace(0, np.nan)
    F["avgtrade7"] = ats.rolling(7, min_periods=4).mean()
    F["avgtrade30"] = ats.rolling(30, min_periods=15).mean()
    F["avgtradechg"] = ats.rolling(7, min_periods=4).mean() / ats.rolling(60, min_periods=30).mean()
    for n in (1, 3, 7, 14, 30, 60, 90):
        F[f"imb{n}"] = imb.rolling(n, min_periods=max(1, n // 2)).mean()
    i30 = imb.rolling(30, min_periods=15).mean()
    F["imb_abn180"] = i30 - imb.rolling(180, min_periods=60).mean()
    F["imb_abn90"] = i30 - imb.rolling(90, min_periods=45).mean()
    F["imb7_30"] = imb.rolling(7, min_periods=4).mean() - i30
    F["imbstd30"] = imb.rolling(30, min_periods=15).std()
    F["imbpos30"] = (imb > 0).where(imb.notna()).rolling(30, min_periods=15).mean()
    F["imbz30"] = i30 / imb.rolling(30, min_periods=15).std().replace(0, np.nan)
    F["imbvw30"] = 2 * p.tbq.rolling(30, min_periods=15).sum() / qv.rolling(30, min_periods=15).sum().replace(0, np.nan) - 1
    for n in (1, 3, 7, 14, 30, 90):
        F[f"fund{n}"] = -(fc - fc.shift(n)) / n
    F["fund7_30"] = -(fc - fc.shift(7)) / 7 + (fc - fc.shift(30)) / 30
    F["fundstd30"] = fd.rolling(30, min_periods=15).std()
    F["prem"] = p.prem
    F["prem7"] = p.prem_avg.rolling(7, min_periods=4).mean()
    F["prem30"] = p.prem_avg.rolling(30, min_periods=15).mean()
    F["premchg"] = p.prem_avg.rolling(3, min_periods=2).mean() - p.prem_avg.rolling(30, min_periods=15).mean()
    return F


def make_weights(panel):
    from sklearn.linear_model import Ridge

    p = panel
    u = universe(p, TOP, MIN_AGE)
    ua = u.to_numpy(dtype=bool)
    cols = u.any().to_numpy()
    T = len(p.index)
    F = _features(p)
    X = np.empty((T, int(cols.sum()), len(F)), dtype=np.float32)
    for j, nm in enumerate(list(F)):
        X[:, :, j] = xrank(F.pop(nm).replace([np.inf, -np.inf], np.nan), u).to_numpy(dtype=np.float32)[:, cols]
    uc = ua[:, cols]
    # target: coin's next-7-day return minus the day's universe mean, clipped at the day's 1%/99% quantiles
    fwd = (p.close.shift(-H) / p.close - 1.0).where(u)
    d = fwd.sub(fwd.mean(axis=1), axis=0)
    d = d.clip(lower=d.quantile(0.01, axis=1), upper=d.quantile(0.99, axis=1), axis=0)
    y = d.to_numpy(dtype=np.float32)[:, cols]
    # refit on the first day of each calendar quarter, starting WARM_DAYS after the universe has MIN_COINS coins
    n_u = ua.sum(axis=1)
    ok = np.flatnonzero(n_u >= MIN_COINS)
    pred = np.full((T, int(cols.sum())), np.nan, dtype=np.float32)
    if len(ok):
        t0 = p.index[ok[0]] + pd.Timedelta(days=WARM_DAYS)
        q = p.index.tz_localize(None).to_series().dt.to_period("Q").set_axis(p.index)
        starts = np.flatnonzero((q != q.shift(1)).to_numpy() & (p.index >= t0))
        bounds = list(starts) + [T]
        for k, r in enumerate(starts):
            hi = r - GAP + 1
            m = uc[:hi] & np.isfinite(y[:hi])
            Xtr, ytr = np.nan_to_num(X[:hi][m]), y[:hi][m]
            ytr = ytr / (np.median(np.abs(ytr)) + 1e-12)
            mdl = Ridge(alpha=ALPHA).fit(Xtr, ytr)
            mp = uc[r:bounds[k + 1]]
            out = np.full(mp.shape, np.nan, dtype=np.float32)
            out[mp] = mdl.predict(np.nan_to_num(X[r:bounds[k + 1]][mp]))
            pred[r:bounds[k + 1]] = out
    score = pd.DataFrame(pred, index=p.index, columns=np.array(p.coins)[cols]).reindex(columns=p.coins)
    return tranche(slots(score, k=K), HOLD)
