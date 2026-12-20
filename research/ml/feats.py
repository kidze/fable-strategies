"""Feature builder for the ml lab: every feature is known at the close of row t, then ranked ACROSS the day's
universe (top-100 by liq_rank, age>=30). Returns dict name -> ranked wide frame, family map."""
import numpy as np
import pandas as pd
from fable.xs import universe, xrank


def raw_features(p):
    c, h, l, o = p.close, p.high, p.low, p.open
    qv, tr = p.qvol, p.trades
    lr = np.log(c).diff()
    imb = 2 * p.tbq / qv.replace(0, np.nan) - 1
    fc = p.fund_cum.ffill()
    fd = fc.diff()                      # funding of the last day
    F, fam = {}, {}

    def add(name, f, family):
        F[name] = f
        fam[name] = family

    # ---- momentum / returns
    for n in (1, 2, 3, 5, 7, 10, 14, 21, 30, 45, 60, 90, 120, 180):
        add(f"ret{n}", c / c.shift(n) - 1, "momentum")
    add("ret30_skip7", c.shift(7) / c.shift(37) - 1, "momentum")
    add("ret90_skip30", c.shift(30) / c.shift(120) - 1, "momentum")
    for n in (30, 90, 180):
        add(f"dhi{n}", c / h.rolling(n, min_periods=n // 2).max(), "momentum")
        add(f"dlo{n}", c / l.rolling(n, min_periods=n // 2).min(), "momentum")
    # ---- volatility / distribution
    for n in (7, 30, 90):
        add(f"vol{n}", lr.rolling(n, min_periods=n // 2).std(), "vol")
    add("volratio7_30", lr.rolling(7, min_periods=4).std() / lr.rolling(30, min_periods=15).std().replace(0, np.nan), "vol")
    add("rv30", np.sqrt(p.rv.rolling(30, min_periods=15).mean()), "vol")
    add("skew30", lr.rolling(30, min_periods=15).skew(), "vol")
    add("kurt60", lr.rolling(60, min_periods=30).kurt(), "vol")
    add("max30", lr.rolling(30, min_periods=15).max(), "vol")
    add("min30", lr.rolling(30, min_periods=15).min(), "vol")
    add("max7", lr.rolling(7, min_periods=4).max(), "vol")
    rng = (h - l) / c
    add("range7", rng.rolling(7, min_periods=4).mean(), "vol")
    add("range30", rng.rolling(30, min_periods=15).mean(), "vol")
    add("closepos7", ((c - l) / (h - l).replace(0, np.nan)).rolling(7, min_periods=4).mean(), "vol")
    add("upvol30", (p.rvp / p.rv.replace(0, np.nan)).rolling(30, min_periods=15).mean(), "vol")
    amh = lr.abs() / qv.replace(0, np.nan)
    add("amihud30", amh.rolling(30, min_periods=15).mean(), "liq")
    # ---- liquidity / activity / age
    add("logq30", np.log(qv.rolling(30, min_periods=15).mean().replace(0, np.nan)), "liq")
    add("liqrank", -p.liq_rank, "liq")
    add("age", p.valid.cumsum().astype(float), "liq")
    for a, b in ((3, 30), (7, 60), (30, 180)):
        add(f"qvchg{a}_{b}", qv.rolling(a, min_periods=1).mean() / qv.rolling(b, min_periods=b // 2).mean().replace(0, np.nan), "liq")
    for a, b in ((3, 30), (7, 60)):
        add(f"trchg{a}_{b}", tr.rolling(a, min_periods=1).mean() / tr.rolling(b, min_periods=b // 2).mean().replace(0, np.nan), "liq")
    ats = qv / tr.replace(0, np.nan)
    add("avgtrade7", ats.rolling(7, min_periods=4).mean(), "liq")
    add("avgtrade30", ats.rolling(30, min_periods=15).mean(), "liq")
    add("avgtradechg", ats.rolling(7, min_periods=4).mean() / ats.rolling(60, min_periods=30).mean(), "liq")
    # ---- flows
    for n in (1, 3, 7, 14, 30, 60, 90):
        add(f"imb{n}", imb.rolling(n, min_periods=max(1, n // 2)).mean(), "flow")
    i30 = imb.rolling(30, min_periods=15).mean()
    add("imb_abn180", i30 - imb.rolling(180, min_periods=60).mean(), "flow")
    add("imb_abn90", i30 - imb.rolling(90, min_periods=45).mean(), "flow")
    add("imb7_30", imb.rolling(7, min_periods=4).mean() - i30, "flow")
    add("imbstd30", imb.rolling(30, min_periods=15).std(), "flow")
    add("imbpos30", (imb > 0).where(imb.notna()).rolling(30, min_periods=15).mean(), "flow")
    add("imbz30", i30 / imb.rolling(30, min_periods=15).std().replace(0, np.nan), "flow")
    add("imbvw30", 2 * p.tbq.rolling(30, min_periods=15).sum() / qv.rolling(30, min_periods=15).sum().replace(0, np.nan) - 1, "flow")
    # ---- funding / premium
    for n in (1, 3, 7, 14, 30, 90):
        add(f"fund{n}", -(fc - fc.shift(n)) / n, "funding")
    add("fund7_30", -(fc - fc.shift(7)) / 7 + (fc - fc.shift(30)) / 30, "funding")
    add("fundstd30", fd.rolling(30, min_periods=15).std(), "funding")
    add("prem", p.prem, "funding")
    add("prem7", p.prem_avg.rolling(7, min_periods=4).mean(), "funding")
    add("prem30", p.prem_avg.rolling(30, min_periods=15).mean(), "funding")
    add("premchg", p.prem_avg.rolling(3, min_periods=2).mean() - p.prem_avg.rolling(30, min_periods=15).mean(), "funding")
    return F, fam


def pos_features(p):
    """Positioning (2022+ only)."""
    c = p.close
    F, fam = {}, {}
    oi = p.oi_usd
    for n in (7, 30):
        F[f"oichg{n}"] = oi / oi.shift(n)
    F["oi_mcap"] = oi / p.qvol.rolling(30, min_periods=15).mean().replace(0, np.nan)
    for nm in ("top_acct_lsr", "top_pos_lsr", "glob_acct_lsr"):
        x = np.log(p.f[nm].replace(0, np.nan))
        F[f"{nm}_7"] = x.rolling(7, min_periods=4).mean()
        F[f"{nm}_chg"] = x.rolling(7, min_periods=4).mean() - x.rolling(30, min_periods=15).mean()
    F["taker_lsr7"] = np.log(p.taker_lsr.replace(0, np.nan)).rolling(7, min_periods=4).mean()
    for k in F:
        fam[k] = "pos"
    return F, fam


def build(p, with_pos=False):
    u = universe(p, 100, 30)
    F, fam = raw_features(p)
    if with_pos:
        F2, fam2 = pos_features(p)
        F.update(F2); fam.update(fam2)
    names = list(F)
    cols = u.any().to_numpy()
    X = np.empty((len(p.index), int(cols.sum()), len(names)), dtype=np.float32)
    for j, nm in enumerate(names):
        r = xrank(F.pop(nm).replace([np.inf, -np.inf], np.nan), u)
        X[:, :, j] = r.to_numpy(dtype=np.float32)[:, cols]
    return X, names, [fam[n] for n in names], u, np.array(p.coins)[cols]
