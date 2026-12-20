"""R13: how the lead flow book and the trend agent's long-flat book sit together (dev, daily marks)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fable  # noqa: F401,E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fable.checks import load_strategy  # noqa: E402
from fable.data import load_d1x  # noqa: E402
from fable.engine import align_weights, backtest, scale_for_dd  # noqa: E402

pd.set_option("display.width", 250)
p = load_d1x(dev=True)
files = sys.argv[1:] or ["strategies/lead_flow_v1.py", "strategies/trend_ens_flat.py"]
W, R, V = {}, {}, {}
for f in files:
    mod = load_strategy(f)
    w = align_weights(mod.make_weights(p), p)
    W[mod.NAME] = w
    res = backtest(w, p, start="2021-01-01", rebalance="1D")
    R[mod.NAME] = res.nav.pct_change().dropna()
    m = res.metrics()
    V[mod.NAME] = R[mod.NAME].std()
    print(f"{mod.NAME:26s} CAGR {m['cagr']:+.1%} DD {m['max_dd']:.1%} Sharpe {m['sharpe']:.2f} vol {V[mod.NAME] * np.sqrt(365):.1%} | "
          + " ".join(f"{y[2:]}:{v:+.0%}" for y, v in m["per_year"].items()))
R = pd.DataFrame(R)
print("\ndaily return correlation\n", R.corr().round(2).to_string())
print("monthly return correlation\n", ((1 + R).resample("ME").prod() - 1).corr().round(2).to_string())
names = list(W)
inv = {n: 1 / V[n] for n in names}
tot = sum(inv.values())
blend = sum(W[n] * (inv[n] / tot) for n in names)
s = scale_for_dd(blend, p, target=0.20, start="2021-01-01", rebalance="1D")
m = backtest(blend, p, start="2021-01-01", rebalance="1D", scale=s).metrics()
print(f"\n1/vol blend {dict((n, round(inv[n] / tot, 2)) for n in names)} x {s:.2f} (20% dev fall): CAGR {m['cagr']:+.1%} DD {m['max_dd']:.1%} "
      f"Calmar {m['calmar']:.2f} Sharpe {m['sharpe']:.2f} gross avg {m['avg_gross']:.2f} | " + " ".join(f"{y[2:]}:{v:+.0%}" for y, v in m["per_year"].items()))
for n in names:
    s1 = scale_for_dd(W[n], p, target=0.20, start="2021-01-01", rebalance="1D")
    m1 = backtest(W[n], p, start="2021-01-01", rebalance="1D", scale=s1).metrics()
    print(f"alone {n:22s} x {s1:.2f}: CAGR {m1['cagr']:+.1%} DD {m1['max_dd']:.1%} Calmar {m1['calmar']:.2f} Sharpe {m1['sharpe']:.2f} | "
          + " ".join(f"{y[2:]}:{v:+.0%}" for y, v in m1["per_year"].items()))
