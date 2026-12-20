import sys, time, pickle
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from wf import *
pd.set_option("display.width", 250, "display.max_columns", 60)
p, X, names, fam, coins, u, fwd = load_all()
idx = p.index
ua = u.to_numpy()
y = make_target(fwd, u, "rank")
fi = [i for i, n in enumerate(names) if fam[i] != "pos"]
print(len(fi), "features")
bs, ub = benchmark_score(p)
bench = score_book(book_from_score(bs), p, start=SCORE_START, label="benchmark 3-term")
ic_b = oos_ic(bs, p, ub)
print("benchmark", {k: round(v, 3) for k, v in bench.items() if isinstance(v, float)}, "IC", ic_b.mean())
res = {"bench": bench}
preds = {}
t = time.time()
for nm, fp, win in [("ridge_a5000_exp", ridge_fp(5000), None)]:
    pr, inf = walk_forward(X, y, ua, idx, fp, fi, window=win)
    print(nm, time.time() - t)
    preds[nm] = (pr, inf)
    s = to_wide(pr, idx, coins, p)
    r = score_book(book_from_score(s), p, start=SCORE_START, label=nm)
    res[nm] = r
    print(nm, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)}, "IC", oos_ic(s, p, ub).mean())
