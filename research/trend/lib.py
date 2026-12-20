"""Shared helpers for the trend study (dev data only, daily panel)."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import fable  # noqa
import numpy as np, pandas as pd
from fable.data import load_d1x
from fable.engine import backtest, align_weights
from fable.xs import attribution, trimmed_cagr

pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_columns", 60)
FIELDS = ["close", "valid", "liq_rank", "fund_charge", "high", "low"]
LOOKS = (10, 20, 30, 50, 100, 150, 200)
COUNT_FILE = Path(__file__).resolve().parents[2] / "results" / "trend" / "variant_count.json"


def load(fields=None):
    return load_d1x(dev=True, fields=fields or FIELDS)


def bump(n=1):
    c = json.loads(COUNT_FILE.read_text()) if COUNT_FILE.exists() else {"n": 0}
    c["n"] += n
    COUNT_FILE.write_text(json.dumps(c))
    return c["n"]


# ---------------- signals: DataFrame in [-1, 1], known at the close of the row -----------------
def sig_ret(c, n):
    return np.sign(c / c.shift(n) - 1.0)


def sig_ema(c, fast, slow):
    return np.sign(c.ewm(span=fast, min_periods=fast).mean() - c.ewm(span=slow, min_periods=slow).mean())


def sig_tsmom_vol(c, n, vol):
    """return over n days divided by its vol, squashed (continuous in [-1,1])."""
    r = np.log(c / c.shift(n))
    z = r / (vol * np.sqrt(n / 365.0))
    return np.tanh(z)


def donchian(c, n, m=None, hi=None, lo=None):
    """Long when close breaks the prior n-day high, exit when it falls under the prior m-day low
    (short mirrored). State machine; returns +1/0/-1 DataFrame."""
    m = m or max(2, n // 2)
    hi = c if hi is None else hi
    lo = c if lo is None else lo
    up = hi.rolling(n, min_periods=n).max().shift(1)
    dn = lo.rolling(n, min_periods=n).min().shift(1)
    xl = lo.rolling(m, min_periods=m).min().shift(1)      # long exit
    xs = hi.rolling(m, min_periods=m).max().shift(1)      # short exit
    C = c.to_numpy(); U = up.to_numpy(); D = dn.to_numpy(); XL = xl.to_numpy(); XS = xs.to_numpy()
    out = np.zeros_like(C, dtype=float)
    st = np.zeros(C.shape[1])
    for i in range(C.shape[0]):
        ci = C[i]
        with np.errstate(invalid="ignore"):
            goL = ci > U[i]; goS = ci < D[i]
            exL = ci < XL[i]; exS = ci > XS[i]
        nst = st.copy()
        nst[(st > 0) & exL] = 0
        nst[(st < 0) & exS] = 0
        nst[(nst == 0) & goL] = 1
        nst[(nst == 0) & goS] = -1
        nst[~np.isfinite(ci)] = 0
        st = nst
        out[i] = st
    return pd.DataFrame(out, index=c.index, columns=c.columns)


def ensemble(kind, c, looks=LOOKS, vol=None):
    if kind == "mix":
        return sum(ensemble(k, c, looks, vol) for k in ("ret", "ema", "don")) / 3.0
    parts = []
    for n in looks:
        if kind == "ret":
            parts.append(sig_ret(c, n))
        elif kind == "ema":
            parts.append(sig_ema(c, max(2, n // 4), n))
        elif kind == "don":
            parts.append(donchian(c, n))
        elif kind == "tsz":
            parts.append(sig_tsmom_vol(c, n, vol))
    return sum(x.fillna(0.0) for x in parts) / len(parts)


# ---------------- universe -----------------
def universe(p, top, min_age=100, keep=1.0):
    age = p.valid.cumsum()
    rk = p.liq_rank
    base = (rk <= top) & (age >= min_age) & p.valid
    if keep <= 1.0:
        return base
    # hysteresis: stay in until rank > keep*top
    stay = (rk <= keep * top) & (age >= min_age) & p.valid
    B = base.to_numpy(); S = stay.to_numpy()
    out = np.zeros_like(B)
    prev = np.zeros(B.shape[1], dtype=bool)
    for i in range(B.shape[0]):
        cur = B[i] | (prev & S[i])
        out[i] = cur; prev = cur
    return pd.DataFrame(out, index=B.index if hasattr(B, "index") else base.index, columns=base.columns)


def ewm_vol(c, hl=20):
    r = np.log(c / c.shift(1))
    return r.ewm(halflife=hl, min_periods=20).std() * np.sqrt(365.0)


def btc_trend(c, n=100):
    return (c["btc"] > c["btc"].rolling(n, min_periods=n).mean())


def breadth(c, u, n=50):
    above = (c > c.rolling(n, min_periods=n).mean()) & u
    return above.sum(axis=1) / u.sum(axis=1).replace(0, np.nan)


def band(W, tol):
    """No-trade band: keep the previous weight unless |target - held| > tol (absolute, NAV fraction)
    or the target is exactly 0 / changes sign."""
    if tol <= 0:
        return W
    T = W.to_numpy(); out = np.zeros_like(T)
    held = np.zeros(T.shape[1])
    for i in range(T.shape[0]):
        t = np.nan_to_num(T[i])
        mv = (np.abs(t - held) > tol) | ((t == 0) & (held != 0)) | (np.sign(t) != np.sign(held))
        held = np.where(mv, t, held)
        out[i] = held
    return pd.DataFrame(out, index=W.index, columns=W.columns).round(8)


_C = {}


def _cached(key, fn):
    if key not in _C:
        _C[key] = fn()
    return _C[key]


def build(p, top=30, kind="ret", looks=LOOKS, mode="ls", coin_vol=0.40, port_vol=None, pv_win=60,
          cap=0.15, bt=100, br=None, bandtol=0.0, min_age=100, keep=1.0, hl=20, regime_ls="flat", denom=None,
          pv_hi=2.0, vs=True, bear_w=1.0):
    """mode: 'ls' long-short, 'lf' long-flat, 'ls_bear' long-flat when BTC>trend else long-short
    (regime_ls='short' -> shorts only in bear). Weight = sig * coin_vol/vol / denom, cap per coin, optional
    portfolio vol target (trailing, past weights only), optional no-trade band."""
    c = p.close
    u = _cached(("u", top, min_age, keep), lambda: universe(p, top, min_age, keep))
    vol = _cached(("vol", hl), lambda: ewm_vol(c, hl))
    s = _cached(("sig", kind, tuple(looks), hl), lambda: ensemble(kind, c, looks, vol)).copy()
    if mode == "lf":
        s = s.clip(lower=0)
    elif mode == "so":
        s = s.clip(upper=0)
    elif mode == "bear":          # long-flat when BTC above its trend; in the bear: flat / 'short' only / 'ls'
        up = btc_trend(c, bt)
        bs = {"flat": 0.0 * s, "short": s.clip(upper=0), "ls": s}[regime_ls] * bear_w
        s = s.clip(lower=0).where(up, bs)
        s = s.where(up.notna(), 0.0)
    if br is not None:                      # breadth filter: kill longs when breadth < br
        bd = breadth(c, u, 50)
        s = s.where(bd >= br, s.clip(upper=0))
    s = s.where(u, 0.0)
    d = denom or top
    sz = (coin_vol / vol.clip(lower=0.15)) if vs else coin_vol / 0.8
    W = (s * sz / d).clip(-cap, cap).fillna(0.0)
    if port_vol:
        ret = c.pct_change().fillna(0.0)
        bk = (W.shift(1) * ret).sum(axis=1)
        rv = bk.rolling(pv_win, min_periods=30).std() * np.sqrt(365)
        sc = (port_vol / rv).clip(upper=pv_hi).fillna(1.0)
        W = W.mul(sc, axis=0)
    W = band(W.round(8), bandtol)
    return W


# ---------------- scoring -----------------
def run(W, p, start="2021-01-01", fee=0.001, scale=1.0, reb="1D", end=None):
    return backtest(W, p, start=start, end=end, rebalance=reb, fee=fee, scale=scale)


def row(W, p, label="", full=False, scale=1.0):
    r = run(W, p, scale=scale)
    m = r.metrics()
    d = {"case": label, "cagr": m["cagr"], "dd": m["max_dd"], "cal": m["calmar"], "sh": m["sharpe"],
         "turn": m["turnover_per_year"], "gross": m["avg_gross"]}
    for k, v in m["per_year"].items():
        d["y" + k[2:]] = v
    if full == "sized":
        s, m2, r2 = sized(W, p)
        d["scale"] = s; d["c20"] = m2["cagr"]; d["cal20"] = m2["calmar"]
    if full:
        a = attribution(r)
        d["x5"] = trimmed_cagr(r, a, 5)
        d["top5"] = a["top5"]
        d["long"] = a["long"]; d["short"] = a["short"]
    d["_r"] = r
    return d


def sized(W, p, target=0.20, **kw):
    from fable.engine import scale_for_dd
    s = scale_for_dd(W, p, target=target, start="2021-01-01", rebalance="1D")
    r = run(W, p, scale=s)
    m = r.metrics()
    return s, m, r


def tab(rows):
    return pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]).round(3)
