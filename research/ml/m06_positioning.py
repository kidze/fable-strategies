import sys, pickle, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from wf import *
pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_rows", 200)
p, X, names, fam, coins, u, fwd = load_all()
idx = p.index; ua = u.to_numpy()
yd = make_target(fwd, u, "demean")
nopos = [i for i, n in enumerate(names) if fam[i] != "pos"]
allf = list(range(len(names)))
tm = ua & np.isfinite(X[:, :, names.index("oichg7")])        # same training rows for every variant
bs, ub = benchmark_score(p)
S2 = "2022-01-08"
rows = [score_book(book_from_score(bs), p, start=S2, label="benchmark 2022+")]
for mname, fp in (("ridge", ridge_fp(100000)), ("lgb", lgb_fp())):
    for lab, fidx in (("no-pos", nopos), ("with-pos", allf), ("pos only", [i for i in allf if fam[i] == "pos"])):
        t = time.time()
        pr, _ = walk_forward(X, yd, ua, idx, fp, fidx, first="2022-01-01", train_mask=tm)
        s = to_wide(pr, idx, coins, p)
        r = score_book(book_from_score(s), p, start=S2, label=f"{mname} {lab}"); r["ic"] = oos_ic(s, p, ub, "2022-01-01").mean()
        rows.append(r); print(mname, lab, round(time.time() - t), round(r["cagr"], 3), flush=True)
t = table(rows)
print(t[["case", "cagr", "max_dd", "calmar", "sharpe", "turn", "cagr_x5", "price", "fund", "long", "short", "ic", "y22", "y23", "y24", "y25"]].round(3).to_string())
t.to_csv("results/ml/m06_positioning.csv", index=False)
