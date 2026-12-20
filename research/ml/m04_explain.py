import sys, pickle
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from wf import *
pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_rows", 200)
p, X, names, fam, coins, u, fwd = load_all()
idx = p.index
fi = [i for i, n in enumerate(names) if fam[i] != "pos"]
fn = [names[i] for i in fi]
preds = pickle.load(open("results/ml/preds_m03.pkl", "rb"))
for nm in ("ridge_rank_a5000", "ridge_dem_a100000", "lgb_dem", "lgb_rank"):
    inf = preds[nm][1]
    M = np.array([i[2] for i in inf])
    if nm.startswith("lgb"):
        M = M / M.sum(axis=1, keepdims=True)
        s = pd.Series(M.mean(axis=0), index=fn).sort_values(ascending=False)
        print(nm, "mean gain share, top 15\n", s.head(15).round(3).to_string())
        fs = pd.Series({f: s[[n for n in fn if fam[names.index(n)] == f]].sum() for f in set(fam)}); print(fs.round(3).to_dict())
    else:
        # coefficient * feature sd (~0.289) = effect of moving one feature through its full-rank range; mean and sign stability
        c = pd.DataFrame(M, columns=fn)
        s = pd.DataFrame({"mean": c.mean(), "pos_share": (c > 0).mean()}); s["abs"] = s["mean"].abs()
        print(nm, "mean coef (x1e3) top 15\n", (s.sort_values("abs", ascending=False).head(15) * [1e3, 1, 1e3]).round(2).to_string())
        fs = c.abs().T.groupby([fam[names.index(n)] for n in fn]).sum().mean(axis=1); print((fs * 1e3).round(1).to_dict())
# blends with benchmark score
bs, ub = benchmark_score(p)
rb = score_book(book_from_score(bs), p, start=SCORE_START, label="benchmark")
bdaily = rb["_res"].nav.pct_change()
rows = [rb]
for nm in ("ridge_dem_a100000", "lgb_dem", "lgb_rank", "ridge_rank_a5000"):
    s = to_wide(preds[nm][0], idx, coins, p)
    r = score_book(book_from_score(s), p, start=SCORE_START, label=nm)
    r["corr_bench"] = r["_res"].nav.pct_change().corr(bdaily)
    rows.append(r)
    bl = combo([xrank(s, ub), xrank(bs, ub)], need_all=False)
    r = score_book(book_from_score(bl), p, start=SCORE_START, label=nm + " 50/50 bench")
    r["corr_bench"] = r["_res"].nav.pct_change().corr(bdaily); r["ic"] = oos_ic(bl, p, ub).mean()
    rows.append(r)
t = table(rows)
print(t[["case", "cagr", "max_dd", "calmar", "sharpe", "turn", "cagr_x5", "price", "fund", "long", "short", "corr_bench", "ic", "y21", "y22", "y23", "y24", "y25"]].round(3).to_string())
