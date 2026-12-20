"""AUDIT 4: (i) recompute CAGR / max drawdown / Sharpe of the lead NAV by hand and compare with
fable.metrics; (ii) is the "market-neutral" book really neutral? Daily book return regressed on BTC and on
an equal-weight top-100 alt index; long and short legs separately.
Run: PYTHONUTF8=1 ./.venv/Scripts/python.exe research/audit/a08_beta_and_metrics.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import fable  # noqa: F401,E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fable.data import load_d1x  # noqa: E402
from fable.engine import backtest  # noqa: E402
from fable.xs import universe  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results" / "audit"


def ols(y, x):
    X = np.column_stack([np.ones(len(x)), x])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * (r @ r) / (len(y) - 2))
    return b[1], b[1] / se[1], b[0] * 365


def main():
    p = load_d1x(dev=True)
    w = pd.read_parquet(OUT / "lead_v1_weights_d1.parquet")
    res = backtest(w, p, start="2021-01-01", rebalance="1D")
    m = res.metrics()
    nav = res.nav
    yrs = (nav.index[-1] - nav.index[0]).total_seconds() / (365.25 * 86400)
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (1 / yrs) - 1
    peak = -np.inf
    mdd = 0.0
    for v in nav:
        peak = max(peak, v)
        mdd = min(mdd, v / peak - 1)
    r = nav.pct_change().dropna()
    sh = r.mean() / r.std(ddof=1) * np.sqrt(365)
    print(f"by hand: CAGR {cagr:+.4%} (years {yrs:.4f}) maxDD {mdd:.4%} Sharpe {sh:.4f}")
    print(f"metrics: CAGR {m['cagr']:+.4%} maxDD {m['max_dd']:.4%} Sharpe {m['sharpe']:.4f}")
    # ---- beta
    ret = p.close.pct_change()
    u = universe(p, 100, 30)
    ew = ret.where(u.shift(1).fillna(False)).mean(axis=1)
    br = pd.Series(r.to_numpy(), index=res.positions.index)
    btc = ret["btc"].reindex(br.index)
    alt = ew.reindex(br.index)
    pos, px = res.positions, res.close
    prev = px.shift(1)
    prev.iloc[0] = res.open_px
    pnl = (pos * (px - prev)).fillna(0.0) - res.funding_paid
    navs = pd.Series(nav.iloc[:-1].to_numpy(), index=pos.index)
    lg = pnl.where(pos > 0, 0).sum(axis=1) / navs
    sg = pnl.where(pos < 0, 0).sum(axis=1) / navs
    gl = (pos.clip(lower=0) * prev).sum(axis=1) / navs
    gs = (pos.clip(upper=0) * prev).sum(axis=1) / navs
    print(f"average long exposure {gl.mean():.3f}, short {gs.mean():.3f}, net {float((gl + gs).mean()):+.3f}")
    for name, y in (("book", br), ("long leg", lg), ("short leg", sg)):
        for xn, x in (("BTC", btc), ("EW top-100", alt)):
            ok = y.notna() & x.notna()
            b, t, a = ols(y[ok].to_numpy(), x[ok].to_numpy())
            print(f"{name:9s} on {xn:10s}: beta {b:+.3f} (t {t:+.1f}), alpha {a:+.1%}/yr")
    ok = br.notna() & alt.notna()
    for yname, g in br[ok].groupby(br[ok].index.year):
        b, t, a = ols(g.to_numpy(), alt[ok].loc[g.index].to_numpy())
        print(f"  {yname}: book beta to EW alts {b:+.3f} (t {t:+.1f}); EW alt index return {float((1 + alt.loc[g.index]).prod() - 1):+.0%}")


if __name__ == "__main__":
    main()
