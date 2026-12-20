"""R10: the flow(+funding) book re-run on the HOURLY panel: signals rebuilt from hourly data, weights
decided at 00:00 UTC, account marked every hour, funding charged at its real settlement hour.
Compared with the daily-bar run. Dev only."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fable  # noqa: F401,E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fable.data import liq_rank_at_close, load_d1, load_h1  # noqa: E402
from fable.engine import backtest  # noqa: E402
from fable.panel import Panel  # noqa: E402
from fable.xs import combo, daily_to_bars, score_book, slots, table, tranche, universe, xrank  # noqa: E402

pd.set_option("display.width", 250, "display.max_columns", 40)
h = load_h1(dev=True, fields=["qvol", "tbq", "fund_charge", "fund_cum"])
print("hourly panel", h.close.shape, flush=True)
g = lambda x: x.resample("1D")
d = {"close": g(h.close).last(), "qvol": g(h.qvol).sum(min_count=1), "tbq": g(h.tbq).sum(min_count=1),
     "valid": g(h.valid).max().astype(bool), "fund_cum": g(h.fund_cum).last(),
     "fund_charge": g(h.f["fund_charge"]).sum(min_count=1).fillna(0.0)}
d["liq_rank"] = liq_rank_at_close(d["qvol"].astype("float64"), d["valid"])
pd_ = Panel({k: (v if k == "valid" else v.astype("float64")) for k, v in d.items()}, "1D")
u = universe(pd_, 100, 30)
imb = 2 * pd_.tbq / pd_.qvol.replace(0, np.nan) - 1
lvl = imb.rolling(30, min_periods=15).mean()
abn = lvl - imb.rolling(180, min_periods=60).mean()
f7 = -(pd_.fund_cum.ffill() - pd_.fund_cum.ffill().shift(7)) / 7
S3 = combo([xrank(lvl, u), xrank(abn, u), xrank(f7, u)])
S2 = combo([xrank(lvl, u), xrank(abn, u)])
rows = []
for name, S in (("flow", S2), ("flow+fund7", S3)):
    for k in (20, 30):
        Wd = tranche(slots(S, k=k), 7)
        r = score_book(Wd, pd_, label=f"{name} K{k} | daily panel rebuilt from hourly")
        rows.append(r)
        wh = daily_to_bars(Wd, h.index, "1h")
        res = backtest(wh, h, start="2021-01-01", rebalance="1D")
        m = res.metrics()
        rows.append({"case": f"{name} K{k} | HOURLY marks", "cagr": m["cagr"], "max_dd": m["max_dd"], "calmar": m["calmar"],
                     "sharpe": m["sharpe"], "turn": m["turnover_per_year"], **{f"y{y[2:]}": v for y, v in m["per_year"].items()}})
        nav = res.nav
        print(f"{name} K{k} hourly: worst hour {nav.pct_change().min():+.2%}, worst 24h {(nav / nav.shift(24) - 1).min():+.2%}, "
              f"max gross seen {m['max_gross_seen']:.2f}", flush=True)
t = table(rows)
print(t[["case", "cagr", "max_dd", "calmar", "sharpe", "turn", "y21", "y22", "y23", "y24", "y25"]].round(3).to_string(index=False))
# the same book on the archive's own daily candles (the panel used so far)
p0 = load_d1(dev=True)
a, b = pd_.close.loc["2021":"2025-12-18"], p0.close.loc["2021":"2025-12-18"]
cc = [c for c in a.columns if c in b.columns]
diff = (a[cc] / b[cc] - 1).abs()
print("daily close from hourly vs archive 1d file: max abs diff", float(diff.max().max()), "cells differing >1e-9:", int((diff > 1e-9).sum().sum()))
ia = (2 * pd_.tbq / pd_.qvol.replace(0, np.nan) - 1).loc["2021":"2025-12-18"]
ib = (2 * p0.tbq / p0.qvol.replace(0, np.nan) - 1).loc["2021":"2025-12-18"]
print("daily taker imbalance from hourly vs archive: max abs diff", float((ia[cc] - ib[cc]).abs().max().max()))
