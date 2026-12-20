import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from wf import *
from fable.checks import load_strategy
from fable.config import FEE_STRESS
pd.set_option("display.width", 250, "display.max_columns", 60)
p = load_d1x(dev=True)
bs, ub = benchmark_score(p)
Wb = book_from_score(bs)
mod = load_strategy("strategies/ml_ridge.py")
Wm = mod.make_weights(p)
print("first non-zero weight row ML:", Wm.index[(Wm.abs().sum(axis=1) > 0).to_numpy().argmax()])
rows = []
for lab, W in (("benchmark", Wb), ("ml_ridge", Wm)):
    rows.append(score_book(W, p, start=SCORE_START, label=lab))
    rows.append(score_book(W, p, start=SCORE_START, label=lab + " 2x fees", fee=FEE_STRESS))
    rows.append(score_book(W.shift(1).fillna(0.0), p, start=SCORE_START, label=lab + " one bar late"))
    for st in ("2022-01-01", "2023-01-01", "2024-01-01", "2025-01-01"):
        rows.append(score_book(W, p, start=st, label=f"{lab} from {st[:4]}"))
t = table(rows)
print(t[["case", "cagr", "max_dd", "calmar", "sharpe", "turn", "cagr_x5", "top1", "price", "fund", "long", "short", "y21", "y22", "y23", "y24", "y25"]].round(3).to_string())
t.to_csv("results/ml/m09_final_card.csv", index=False)
rb = rows[0]["_res"].nav.pct_change(); rm = rows[3 + 4 - 1 + 1]["_res"].nav.pct_change() if False else None
r_m = [r for r in rows if r["case"] == "ml_ridge"][0]["_res"].nav.pct_change()
print("daily return corr ml vs bench:", round(float(r_m.corr(rb)), 3))
