"""R04: the flow-imbalance long-short in the ACCOUNT ENGINE on daily bars, with fees and funding. Dev only."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fable  # noqa: F401,E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fable.checks import fmt  # noqa: E402
from fable.data import load_d1  # noqa: E402
from fable.engine import backtest  # noqa: E402
from fable.research import quantile_weights  # noqa: E402

pd.set_option("display.width", 250, "display.max_rows", 400, "display.max_columns", 40)
p = load_d1(dev=True)
age = p.valid.cumsum()
c, qv = p.close, p.qvol
imb = 2 * p.tbq / qv.replace(0, np.nan) - 1
U100 = (p.liq_rank <= 100) & (age >= 30) & p.valid
U50 = (p.liq_rank <= 50) & (age >= 30) & p.valid
S = "2021-01-01"
defs = {"mean30": imb.rolling(30, min_periods=15).mean(),
        "abn30_180": imb.rolling(30, min_periods=15).mean() - imb.rolling(180, min_periods=60).mean(),
        "mean14": imb.rolling(14, min_periods=7).mean(),
        "mean60": imb.rolling(60, min_periods=30).mean()}


def weekly(w, k=7, off=0):
    keep = (np.arange(len(w)) % k) == off
    return w.where(pd.Series(keep, index=w.index), np.nan, axis=0).ffill().fillna(0.0)


rows = []
for name, f in defs.items():
    for uname, U in (("top100", U100), ("top50", U50)):
        for hold in (7,):
            w = weekly(quantile_weights(f, U, 0.2) / 2, hold)          # gross 1
            for label, kw in (("fees+funding", {}), ("no funding", {"funding": False}), ("2x fees", {"fee": 0.002})):
                m = backtest(w, p, start=S, **kw).metrics()
                rows.append({"def": name, "u": uname, "case": label, "cagr": m["cagr"], "max_dd": m["max_dd"], "calmar": m["calmar"],
                             "sharpe": m["sharpe"], "turn/yr": m["turnover_per_year"], "funding_paid": m["funding_paid"], "fees": m["fees_paid"],
                             **{f"y{k[2:]}": v for k, v in m["per_year"].items()}})
print(pd.DataFrame(rows).round(3).to_string(index=False))

# funding by quintile: what does each side pay?
f = defs["mean30"]
fd = p.fund_1d
print("\nmedian daily funding (bps) by imb30 quintile, top100, by year:")
a = f.where(U100)
rk = a.rank(axis=1, pct=True)
out = {}
for qi in range(5):
    m = (rk > qi / 5) & (rk <= (qi + 1) / 5)
    x = fd.where(m).loc[S:]
    out[f"Q{qi + 1}"] = {"mean_bps_day": x.stack().mean() * 1e4, "median_bps_day": x.stack().median() * 1e4,
                         **{f"mean{y % 100}": g.stack().mean() * 1e4 for y, g in x.groupby(x.index.year)}}
print(pd.DataFrame(out).T.round(2).to_string())
