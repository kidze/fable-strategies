import sys, pickle, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from wf import *
pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_rows", 200)
p, X, names, fam, coins, u, fwd = load_all()
idx = p.index; ua = u.to_numpy()
yd = make_target(fwd, u, "demean"); yr = make_target(fwd, u, "rank")
bs, ub = benchmark_score(p)
f3 = [names.index(n) for n in ("imb30", "imb_abn180", "fund7")]
rows = [score_book(book_from_score(bs), p, start=SCORE_START, label="benchmark")]
for lab, fp, y in (("ridge3 dem a1e5", ridge_fp(100000), yd), ("ridge3 dem a100", ridge_fp(100), yd), ("ridge3 rank a100", ridge_fp(100, False), yr)):
    pr, inf = walk_forward(X, y, ua, idx, fp, f3, window=None)
    C = np.array([i[2] for i in inf]); print(lab, "coef per refit (x1e3): mean", (C.mean(0) * 1e3).round(2), "min", (C.min(0) * 1e3).round(2), "max", (C.max(0) * 1e3).round(2))
    s = to_wide(pr, idx, coins, p)
    r = score_book(book_from_score(s), p, start=SCORE_START, label=lab); r["ic"] = oos_ic(s, p, ub).mean(); rows.append(r)
t = table(rows)
print(t[["case", "cagr", "max_dd", "calmar", "sharpe", "turn", "cagr_x5", "ic", "y21", "y22", "y23", "y24", "y25"]].round(3).to_string())
