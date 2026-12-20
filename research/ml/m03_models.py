import sys, time, pickle
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from wf import *
pd.set_option("display.width", 250, "display.max_columns", 60)
p, X, names, fam, coins, u, fwd = load_all()
idx = p.index; ua = u.to_numpy()
yr = make_target(fwd, u, "rank"); yd = make_target(fwd, u, "demean")
fi = [i for i, n in enumerate(names) if fam[i] != "pos"]
bs, ub = benchmark_score(p)
rows = [score_book(book_from_score(bs), p, start=SCORE_START, label="benchmark")]
rows[0]["ic"] = oos_ic(bs, p, ub).mean()
preds = {}
specs = [
    ("ridge_rank_a5000", ridge_fp(5000, False), yr, None),
    ("ridge_dem_a5000", ridge_fp(5000), yd, None),
    ("ridge_dem_a100", ridge_fp(100), yd, None),
    ("ridge_dem_a100000", ridge_fp(100000), yd, None),
    ("ridge_dem_a5000_roll730", ridge_fp(5000), yd, 730),
    ("lgb_rank", lgb_fp(False), yr, None),
    ("lgb_dem", lgb_fp(), yd, None),
]
for nm, fp, y, win in specs:
    t = time.time()
    pr, inf = walk_forward(X, y, ua, idx, fp, fi, window=win)
    s = to_wide(pr, idx, coins, p)
    r = score_book(book_from_score(s), p, start=SCORE_START, label=nm)
    r["ic"] = oos_ic(s, p, ub).mean()
    rows.append(r); preds[nm] = (pr, inf)
    print(nm, round(time.time() - t), flush=True)
t = table(rows)
print(t[["case", "cagr", "max_dd", "calmar", "sharpe", "turn", "cagr_x5", "top1", "price", "fund", "long", "short", "ic", "y21", "y22", "y23", "y24", "y25"]].round(3).to_string())
pickle.dump(preds, open("results/ml/preds_m03.pkl", "wb"))
t.to_csv("results/ml/m03_models.csv", index=False)
