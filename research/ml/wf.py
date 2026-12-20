"""Walk-forward machinery for the ml lab (research use). Panels live as [T, C, F] float32 arrays."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import fable  # noqa
import numpy as np
import pandas as pd
from fable.data import load_d1x
from fable.xs import combo, universe, xrank, slots, tranche, score_book, table
from fable.research import fwd_ret, rank_ic

H = 7
SCORE_START = "2021-07-08"      # first predictions 2021-07-01, tranche warm-up 7 days; benchmark scored identically


def load_all():
    p = load_d1x(dev=True)
    z = np.load("results/ml/feats_d1.npz", allow_pickle=False)
    X = z["X"]; names = list(z["names"]); fam = list(z["fam"]); coins = list(z["coins"])
    idx = pd.DatetimeIndex(z["index"]).tz_localize("UTC") if pd.DatetimeIndex(z["index"]).tz is None else pd.DatetimeIndex(z["index"])
    u = universe(p, 100, 30)[coins]
    fwd = fwd_ret(p.close, H)[coins]
    return p, X, names, fam, coins, u, fwd


def make_target(fwd, u, kind="rank"):
    f = fwd.where(u)
    if kind == "rank":
        return xrank(f, u).to_numpy(dtype=np.float32)          # [-0.5,0.5]
    if kind == "demean":
        d = f.sub(f.mean(axis=1), axis=0)
        lo, hi = d.quantile(0.01, axis=1), d.quantile(0.99, axis=1)
        d = d.clip(lower=lo, upper=hi, axis=0)                  # winsor per day (cross-section only)
        return d.to_numpy(dtype=np.float32)               # scaled inside each fit (train rows only)
    raise ValueError(kind)


def refit_dates(index, first="2021-07-01", last=None, freq="QS"):
    last = index[-1] if last is None else last
    d = pd.date_range(pd.Timestamp(first, tz=index.tz), last, freq=freq)
    return [x for x in d if x in index]


def walk_forward(X, y, u_arr, index, fit_predict, feat_idx, first="2021-07-01", freq="QS", window=None, gap=8,
                 train_mask=None):
    """fit_predict(Xtr, ytr, Xte) -> (pred, info). Train rows: day t <= R - gap (so the 7-day target is known
    a week before R) and, if window, t > R - window. Predict days R .. next R - 1."""
    T, C, F = X.shape
    pred = np.full((T, C), np.nan, dtype=np.float32)
    rd = refit_dates(index, first, freq=freq)
    pos = [index.get_loc(d) for d in rd] + [T]
    infos = []
    uu = u_arr
    for k, r in enumerate(pos[:-1]):
        t_hi = r - gap + 1
        t_lo = 0 if window is None else max(0, r - window)
        Xt = X[t_lo:t_hi][:, :, feat_idx]
        yt = y[t_lo:t_hi]
        m = (uu if train_mask is None else train_mask)[t_lo:t_hi] & np.isfinite(yt)
        Xtr, ytr = Xt[m], yt[m]
        Xp = X[r:pos[k + 1]][:, :, feat_idx]
        mp = uu[r:pos[k + 1]]
        p_, info = fit_predict(Xtr, ytr, Xp[mp])
        out = np.full(mp.shape, np.nan, dtype=np.float32)
        out[mp] = p_
        pred[r:pos[k + 1]] = out
        infos.append((index[r], len(ytr), info))
    return pred, infos


def ridge_fp(alpha=5000.0, kind_dem=True):
    from sklearn.linear_model import Ridge

    def fp(Xtr, ytr, Xte):
        Xtr = np.nan_to_num(Xtr); Xte = np.nan_to_num(Xte)
        ytr = ytr / (np.median(np.abs(ytr)) + 1e-12) if kind_dem else ytr
        mdl = Ridge(alpha=alpha).fit(Xtr, ytr)
        return mdl.predict(Xte), mdl.coef_.copy()
    return fp


def lgb_fp(kind_dem=True, n_est=200, leaves=7, depth=3, lr=0.03, mdl=500, ff=0.5, l2=50.0, objective="regression", seed=7):
    import lightgbm as lgb

    def fp(Xtr, ytr, Xte):
        ytr = ytr / (np.median(np.abs(ytr)) + 1e-12) if kind_dem else ytr
        m = lgb.LGBMRegressor(n_estimators=n_est, num_leaves=leaves, max_depth=depth, learning_rate=lr,
                              min_child_samples=mdl, subsample=0.5, subsample_freq=1, colsample_bytree=ff,
                              reg_lambda=l2, objective=objective, n_jobs=4, random_state=seed, deterministic=True,
                              force_row_wise=True, verbose=-1)
        m.fit(Xtr, ytr)
        return m.predict(Xte), m.booster_.feature_importance("gain")
    return fp


def to_wide(pred, index, coins, p):
    return pd.DataFrame(pred, index=index, columns=coins).reindex(columns=p.coins)


def benchmark_score(p):
    u = universe(p, 100, 30)
    imb = 2 * p.tbq / p.qvol.replace(0, np.nan) - 1
    lvl = imb.rolling(30, min_periods=15).mean()
    abn = lvl - imb.rolling(180, min_periods=60).mean()
    fc = p.fund_cum.ffill()
    carry = -(fc - fc.shift(7)) / 7
    return combo([xrank(lvl, u), xrank(abn, u), xrank(carry, u)]), u


def book_from_score(score, k=30, hold=7):
    return tranche(slots(score, k=k), hold)


def oos_ic(score, p, u, start="2021-07-01"):
    ic = rank_ic(score, fwd_ret(p.close, H), u).loc[start:].dropna()
    return ic
