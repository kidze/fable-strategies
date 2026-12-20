import sys; sys.path.insert(0, "research/pos")
from lib import *
from fable.checks import load_strategy
from fable.engine import backtest, align_weights
p = load()
mf = load_strategy("strategies/pos_flow_crowd.py")
# plain flow with the SAME construction (K=20) for a like-for-like comparison: W_CROWD = 0
class Z: pass
import types
def flow_only(panel, k=20):
    m = types.ModuleType("m"); exec(open("strategies/pos_flow_crowd.py", encoding="utf8").read(), m.__dict__)
    m.W_CROWD = 0.0; m.K = k
    return m.make_weights(panel)
def comb(panel, k):
    m = types.ModuleType("m"); exec(open("strategies/pos_flow_crowd.py", encoding="utf8").read(), m.__dict__); m.K = k
    return m.make_weights(panel)
cases = {"flow K20 (same build, w=0)": flow_only(p, 20), "pos_flow_crowd (K20, w=.25)": mf.make_weights(p),
         "lead_flow_v1 (K30)": load_strategy("strategies/lead_flow_v1.py").make_weights(p), "pos_flow_crowd K30": comb(p, 30),
         "pos_crowd_fade": load_strategy("strategies/pos_crowd_fade.py").make_weights(p)}
out = []; navs = {}
for f, W in cases.items():
    W = align_weights(W, p)
    base = score_book(W, p, start="2022-01-01", label=f)
    navs[f] = base["_res"].nav.pct_change().dropna()
    r = {k: v for k, v in base.items() if not k.startswith("_")}
    r["cagr_2xfee"] = backtest(W, p, start="2022-01-01", fee=0.002, rebalance="1D").metrics()["cagr"]
    m = backtest(W.shift(1).fillna(0.0), p, start="2022-01-01", rebalance="1D").metrics(); r["cagr_late1"] = m["cagr"]; r["sh_late1"] = m["sharpe"]
    for s in ("2023-01-01", "2024-01-01", "2025-01-01"):
        mm = backtest(W, p, start=s, rebalance="1D").metrics(); r[f"cagr_{s[:4]}on"] = mm["cagr"]; r[f"dd_{s[:4]}on"] = mm["max_dd"]
    out.append(r)
print(pd.DataFrame(out).set_index("case").T.round(3).to_string())
def cmp(an, bn):
    a, b = navs[an], navs[bn]; d = b - a
    print(f"{bn} minus {an}: t={d.mean()/d.std()*np.sqrt(len(d)):.2f} annual {d.mean()*365*100:.1f}%  dret corr {a.corr(b):.2f}")
    rng = np.random.default_rng(0); n = len(a); bl = 10; A, B = a.values, b.values; ds = []
    for _ in range(2000):
        idx = (rng.integers(0, n - bl, n // bl + 1)[:, None] + np.arange(bl)).ravel()[:n]
        ds.append(B[idx].mean() / B[idx].std() - A[idx].mean() / A[idx].std())
    ds = np.array(ds) * np.sqrt(365)
    print("   sharpe diff point %.2f boot 5-95%%: %.2f..%.2f P(>0)=%.2f" % (np.sqrt(365) * (B.mean() / B.std() - A.mean() / A.std()), *np.percentile(ds, [5, 95]), (ds > 0).mean()))
cmp("flow K20 (same build, w=0)", "pos_flow_crowd (K20, w=.25)")
cmp("lead_flow_v1 (K30)", "pos_flow_crowd K30")
cmp("flow K20 (same build, w=0)", "pos_crowd_fade")
