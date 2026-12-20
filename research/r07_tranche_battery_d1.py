"""R07: single signals and pairs as tranche books (fixed K names a side, 7 overlapping daily tranches),
account engine with fees + funding, daily bars, dev only. Adds luck checks: return without the 5 best
coins, by leg, price vs funding."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fable  # noqa: F401,E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fable.data import load_d1  # noqa: E402
from fable.xs import combo, score_book, slots, table, tranche, universe, xrank  # noqa: E402

pd.set_option("display.width", 280, "display.max_rows", 400, "display.max_columns", 50)
p = load_d1(dev=True)
c, qv = p.close, p.qvol
lr = np.log(c).diff()
imb = 2 * p.tbq / qv.replace(0, np.nan) - 1
fd = p.fund_1d
u = universe(p, 100, 30)
mkt = lr.where(u).mean(axis=1)
vol30 = lr.rolling(30, min_periods=15).std()

F = {}
for n in (7, 14, 30, 60):
    F[f"imb{n}"] = imb.rolling(n, min_periods=n // 2).mean()
F["imbvw30"] = 2 * p.tbq.rolling(30, min_periods=15).sum() / qv.rolling(30, min_periods=15).sum().replace(0, np.nan) - 1
F["imb_abn"] = imb.rolling(30, min_periods=15).mean() - imb.rolling(180, min_periods=60).mean()
for n in (3, 7, 30):
    F[f"-fund{n}"] = -fd.rolling(n, min_periods=max(1, n // 2)).mean()
F["mom30"] = c / c.shift(30) - 1
F["mom90"] = c / c.shift(90) - 1
F["-rev3"] = -(c / c.shift(3) - 1)
F["-rev7"] = -(c / c.shift(7) - 1)
F["near_hi30"] = c / p.high.rolling(30, min_periods=15).max()
F["-vol30"] = -vol30
F["-max30"] = -lr.rolling(30, min_periods=15).max()
F["age"] = p.valid.cumsum().astype(float)
F["-volshock"] = -(qv.rolling(3).mean() / qv.rolling(30, min_periods=15).mean())
F["-turn_tr"] = -(p.trades.rolling(7).mean() / p.trades.rolling(60, min_periods=30).mean())
R = {k: xrank(v, u) for k, v in F.items()}


def book(score, k=20, hold=7, **kw):
    return tranche(slots(score, k=k, **kw), hold)


rows = []
for name in F:
    rows.append(score_book(book(R[name]), p, label=name))
pairs = [("imb30", "-fund30"), ("imb30", "-fund7"), ("imb14", "-fund7"), ("imb30", "imb_abn"), ("imb30", "near_hi30"),
         ("imb30", "mom30"), ("imb30", "-vol30"), ("imb30", "age"), ("imb30", "-rev7"), ("imb30", "-volshock"),
         ("-fund30", "-vol30"), ("-fund30", "mom30")]
for a, b in pairs:
    rows.append(score_book(book(combo([R[a], R[b]])), p, label=f"{a} + {b}"))
rows.append(score_book(book(combo([R["imb30"], R["-fund30"], R["imb_abn"]])), p, label="imb30 + -fund30 + imb_abn"))
rows.append(score_book(book(combo([R["imb30"], R["-fund30"], R["-vol30"]])), p, label="imb30 + -fund30 + -vol30"))
t = table(rows)
t.to_csv("results/r07_tranche_battery_d1.csv", index=False)
cols = ["case", "cagr", "max_dd", "calmar", "sharpe", "turn", "cagr_x5", "top1", "top5", "bot5", "up%", "price", "fund", "long", "short",
        "worst_d", "best_d", "y21", "y22", "y23", "y24", "y25"]
print(t[cols].round(2).to_string(index=False))
for r in rows:
    if r["case"] in ("imb30", "imb30 + -fund30", "-fund30"):
        a = r["_att"]
        print(r["case"], "| best:", [(n, round(a["by_coin"][n], 2)) for n in a["top_names"]], "| worst:", [(n, round(a["by_coin"][n], 2)) for n in a["bot_names"]])
