"""Market-wide aggregates (point in time) + targets for the timing study. Daily panel only."""
import sys
sys.path.insert(0, "C:/fable-strategies")
import fable
import numpy as np, pandas as pd
from fable.data import load_d1x

FIELDS = ["close", "valid", "liq_rank", "qvol", "tbq", "fund_cum", "prem_avg", "oi_usd", "glob_acct_lsr",
          "top_pos_lsr", "top_acct_lsr", "fund_charge", "rv"]


def load(fields=FIELDS):
    return load_d1x(dev=True, fields=fields)


def _rowmean(x, m, minn=20):
    a = x.where(m)
    out = a.mean(axis=1)
    return out.where(a.notna().sum(axis=1) >= minn)


def _rowmed(x, m, minn=20):
    a = x.where(m)
    out = a.median(axis=1)
    return out.where(a.notna().sum(axis=1) >= minn)


def build(p):
    c = p.f["close"]; v = p.f["valid"]; lr = p.f["liq_rank"]
    r = c.pct_change()
    age = v.cumsum()
    U100 = (lr <= 100) & v & (age >= 30)
    U50 = (lr <= 50) & v & (age >= 30)
    A = {}
    # ---- breadth
    for n in (20, 50, 100):
        ma = c.rolling(n).mean()
        ok = U100 & ma.notna() & c.notna()
        A[f"br{n}"] = ((c > ma) & ok).sum(axis=1) / ok.sum(axis=1).replace(0, np.nan)
    hi = c >= c.rolling(30).max(); lo = c <= c.rolling(30).min()
    ok = U100 & c.rolling(30).max().notna()
    nh = (hi & ok).sum(axis=1) / ok.sum(axis=1).replace(0, np.nan)
    nl = (lo & ok).sum(axis=1) / ok.sum(axis=1).replace(0, np.nan)
    A["nh30"] = nh; A["nl30"] = nl; A["hl30"] = (nh - nl).rolling(5).mean()
    adv = ((r > 0) & U100).sum(axis=1) / (U100 & r.notna()).sum(axis=1).replace(0, np.nan)
    A["adv7"] = adv.rolling(7).mean()
    r7 = c.pct_change(7)
    A["adv_w"] = ((r7 > 0) & U100).sum(axis=1) / (U100 & r7.notna()).sum(axis=1).replace(0, np.nan)
    # ---- dispersion / correlation
    disp = r.where(U100).std(axis=1)
    A["disp20"] = disp.rolling(20).mean()
    ew50 = _rowmean(r, U50, 10)
    var_ew = ew50.rolling(30).var()
    mvar = r.where(U50).pow(2).mean(axis=1).rolling(30).mean()   # mean individual 2nd moment
    A["corr30"] = var_ew / mvar
    # ---- alt vs BTC
    altU = U100.copy(); altU["btc"] = False
    alt = r.where(altU)
    altr = alt.mean(axis=1)
    ratio = (1 + altr.fillna(0)).cumprod() / (1 + r["btc"].fillna(0)).cumprod()
    A["alt_rel50"] = ratio / ratio.rolling(50).mean() - 1
    A["alt_rel200"] = ratio / ratio.rolling(200).mean() - 1
    A["alt_mom30"] = ratio.pct_change(30)
    A["alt_mom90"] = ratio.pct_change(90)
    # ---- funding
    f7 = p.f["fund_cum"].diff(7); f30 = p.f["fund_cum"].diff(30)
    A["fund7"] = _rowmean(f7, U100); A["fund7_med"] = _rowmed(f7, U100); A["fund30"] = _rowmean(f30, U100)
    A["fund_chg"] = A["fund7"] - A["fund7"].shift(30)
    A["btc_fund7"] = f7["btc"]; A["btc_fund30"] = f30["btc"]
    # ---- premium
    pm = p.f["prem_avg"]
    A["prem7"] = _rowmean(pm.rolling(7).mean(), U100); A["btc_prem7"] = pm["btc"].rolling(7).mean()
    # ---- OI
    oi = p.f["oi_usd"]
    oi = oi.astype(float).where(oi > 0)
    g30 = np.log(oi / oi.shift(30)); pr30 = np.log(c / c.shift(30))
    A["oi_g30"] = _rowmed(g30, U100, 30)
    A["oi_rel30"] = _rowmed(g30 - pr30, U100, 30)
    A["btc_oi_g30"] = g30["btc"]; A["btc_oi_rel30"] = g30["btc"] - pr30["btc"]
    # ---- taker imbalance
    q7 = p.f["qvol"].rolling(7).sum(); t7 = p.f["tbq"].rolling(7).sum()
    q30 = p.f["qvol"].rolling(30).sum(); t30 = p.f["tbq"].rolling(30).sum()
    for n, q, t in ((7, q7, t7), (30, q30, t30)):
        imb = 2 * t / q.replace(0, np.nan) - 1
        A[f"imb{n}"] = 2 * t.where(U100).sum(axis=1) / q.where(U100).sum(axis=1).replace(0, np.nan) - 1
        A[f"imb{n}_med"] = _rowmed(imb, U100)
        A[f"btc_imb{n}"] = imb["btc"]
    # ---- long/short ratios
    lg = np.log(p.f["glob_acct_lsr"].astype(float).where(p.f["glob_acct_lsr"] > 0)).rolling(7).mean()
    A["lsr_glob"] = _rowmean(lg, U100, 30); A["btc_lsr_glob"] = lg["btc"]
    tp = np.log(p.f["top_pos_lsr"].astype(float).where(p.f["top_pos_lsr"] > 0)).rolling(7).mean()
    A["lsr_top"] = _rowmean(tp, U100, 30); A["btc_lsr_top"] = tp["btc"]
    # ---- vol & drawdown
    rb = r["btc"]
    A["btc_vol30"] = rb.rolling(30).std()
    A["vol_ratio"] = rb.rolling(20).std() / rb.rolling(120).std()
    A["btc_dd365"] = c["btc"] / c["btc"].rolling(365, min_periods=90).max() - 1
    A["btc_dd90"] = c["btc"] / c["btc"].rolling(90).max() - 1
    # ---- price-only benchmarks (for conditioning)
    A["btc_ma50"] = c["btc"] / c["btc"].rolling(50).mean() - 1
    A["btc_mom30"] = c["btc"].pct_change(30)
    return pd.DataFrame(A)


def top_n_basket(p, n=10):
    """daily EW basket return of the n most liquid coins; membership known the day BEFORE (row t-1)."""
    c = p.f["close"]; lr = p.f["liq_rank"]; v = p.f["valid"]
    r = c.pct_change()
    m = ((lr <= n) & v).shift(1, fill_value=False)
    return r.where(m).mean(axis=1), m


def targets(p):
    c = p.f["close"]
    r = c.pct_change()
    T = {"btc": r["btc"], "eth": r["eth"]}
    b, m = top_n_basket(p, 10)
    T["t10"] = b
    for k in ("sol", "bnb", "xrp", "doge"):
        T[k] = r[k]
    return pd.DataFrame(T), m


def fwd(rets: pd.Series, h):
    """forward compounded return from the close of row t over the next h days."""
    lg = np.log1p(rets.fillna(0.0))
    cs = lg.cumsum()
    return np.expm1(cs.shift(-h) - cs)


def small_panel(p, extra=()):
    lr = p.f["liq_rank"]
    ever = [c for c in p.coins if (lr[c] <= 10).any()]
    keep = sorted(set(ever) | {"btc", "eth", "sol", "bnb", "xrp", "doge"} | set(extra))
    return p.subset(keep), keep


def book_weights(sig: pd.Series, target: str, sp, scale=1.0):
    """sig: exposure series in [-1, 1] decided at the close of row t. target: coin name or 't10' basket."""
    cols = sp.coins
    if target == "t10":
        m = ((sp.f["liq_rank"] <= 10) & sp.f["valid"])
        w = m.div(m.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
        return w.mul(sig.reindex(sp.index).fillna(0.0) * scale, axis=0)
    w = pd.DataFrame(0.0, index=sp.index, columns=cols)
    w[target] = sig.reindex(sp.index).fillna(0.0) * scale
    return w


def rpct(x: pd.Series, w=365, minp=180):
    """rolling percentile of the last value within the previous w values (point in time)."""
    return x.rolling(w, min_periods=minp).apply(lambda a: (a <= a[-1]).mean(), raw=True)


def own_index(T, t):
    return (1 + T[t].fillna(0.0)).cumprod()


class Runner:
    """Account-engine runs for one target. Panels are cached per target."""
    def __init__(self, p, T):
        self.p = p; self.T = T
        self.sp, _ = small_panel(p)
        self.panels = {}
        for t in ["btc", "eth", "sol", "bnb", "xrp", "doge"]:
            self.panels[t] = p.subset([t])
        self.panels["t10"] = self.sp

    def run(self, sig, target, start="2021-01-01", fee=None, late=0, rebalance="1D", scale=1.0):
        from fable.engine import backtest
        sp = self.panels[target]
        s = sig.reindex(sp.index).fillna(0.0)
        if late:
            s = s.shift(late).fillna(0.0)
        w = book_weights(s, target, sp, scale)
        kw = {} if fee is None else {"fee": fee}
        return backtest(w, sp, start=start, rebalance=rebalance, **kw)


def summ(res, sig=None, start="2021-01-01"):
    m = res.metrics()
    d = dict(cagr=m["cagr"], mdd=m["max_dd"], calmar=m["calmar"], sharpe=m["sharpe"], exp=m["exposure"])
    for y, v in m["per_year"].items():
        d[f"y{str(y)[-2:]}"] = v
    if sig is not None:
        s = sig.loc[start:]
        on = (s.abs() > 0).astype(int)
        d["rt"] = int(((on.diff() == 1).sum()))   # round trips (entries)
        d["flips"] = int((np.sign(s).diff().abs() > 0).sum())
    return d


def btc_imb(p, n):
    q = p.f["qvol"]["btc"]; t = p.f["tbq"]["btc"]
    return 2 * t.rolling(n).sum() / q.rolling(n).sum() - 1


def sig_imb(p, n=45, w=365, q=0.75):
    pr = rpct(btc_imb(p, n), w, min(180, w))
    return (pr > q).astype(float).where(pr.notna(), 0.0)


def battery(R, sig, targets=("btc", "eth", "t10", "sol", "bnb", "xrp", "doge"), scale=1.0):
    """full robustness table for one signal. returns DataFrame rows = variant, cols = metrics per target."""
    out = {}
    for t in targets:
        base = summ(R.run(sig, t, scale=scale), sig)
        out[(t, "base")] = base
        out[(t, "fee2x")] = summ(R.run(sig, t, fee=0.002, scale=scale))
        out[(t, "late1")] = summ(R.run(sig, t, late=1, scale=scale))
        for y in (2022, 2023, 2024, 2025):
            out[(t, f"from{y}")] = summ(R.run(sig, t, start=f"{y}-01-01", scale=scale))
    return pd.DataFrame(out).T
