import sys, pickle, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from wf import *
pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_rows", 200)
p, X, names, fam, coins, u, fwd = load_all()
idx = p.index; ua = u.to_numpy()
yd = make_target(fwd, u, "demean")
base = [i for i, n in enumerate(names) if fam[i] != "pos"]
bs, ub = benchmark_score(p)
rows, preds = [], {}
def run(label, fp, fidx):
    t = time.time()
    pr, inf = walk_forward(X, yd, ua, idx, fp, fidx)
    s = to_wide(pr, idx, coins, p)
    r = score_book(book_from_score(s), p, start=SCORE_START, label=label); r["ic"] = oos_ic(s, p, ub).mean()
    rows.append(r); preds[label] = (pr, inf)
    print(label, round(time.time() - t), round(r["cagr"], 3), round(r["sharpe"], 2), flush=True)
fams = ["momentum", "vol", "liq", "flow", "funding"]
for mname, fp in (("ridge", ridge_fp(100000)), ("lgb", lgb_fp())):
    for f in fams:
        run(f"{mname}_dem drop-{f}", fp, [i for i in base if fam[i] != f])
    run(f"{mname}_dem only flow+funding", fp, [i for i in base if fam[i] in ("flow", "funding")])
# simple extra terms added to the three-term score (equal weight, 4 terms)
imb = 2 * p.tbq / p.qvol.replace(0, np.nan) - 1
lvl = imb.rolling(30, min_periods=15).mean(); abn = lvl - imb.rolling(180, min_periods=60).mean()
fc = p.fund_cum.ffill(); carry = -(fc - fc.shift(7)) / 7
R3 = [xrank(lvl, ub), xrank(abn, ub), xrank(carry, ub)]
extra = {"-prem7": -p.prem_avg.rolling(7, min_periods=4).mean(), "-prem30": -p.prem_avg.rolling(30, min_periods=15).mean(),
         "-premchg": -(p.prem_avg.rolling(3, min_periods=2).mean() - p.prem_avg.rolling(30, min_periods=15).mean()),
         "illiq(-logq30)": -np.log(p.qvol.rolling(30, min_periods=15).mean().replace(0, np.nan)),
         "min30": np.log(p.close).diff().rolling(30, min_periods=15).min()}
for k, f in extra.items():
    s = combo(R3 + [xrank(f, ub)])
    r = score_book(book_from_score(s), p, start=SCORE_START, label=f"bench + {k}"); r["ic"] = oos_ic(s, p, ub).mean()
    rows.append(r); print(k, round(r["cagr"], 3), round(r["sharpe"], 2), flush=True)
    r = score_book(book_from_score(xrank(f, ub)), p, start=SCORE_START, label=f"alone {k}"); r["ic"] = oos_ic(xrank(f, ub), p, ub).mean()
    rows.append(r)
t = table(rows)
print(t[["case", "cagr", "max_dd", "calmar", "sharpe", "turn", "cagr_x5", "price", "fund", "long", "short", "ic", "y21", "y22", "y23", "y24", "y25"]].round(3).to_string())
t.to_csv("results/ml/m05_families.csv", index=False)
pickle.dump(preds, open("results/ml/preds_m05.pkl", "wb"))
