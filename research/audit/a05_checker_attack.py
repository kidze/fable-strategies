"""AUDIT 3a: reproduce the lead scorecard with fable.checks.validate (no file written), then attack the
look-ahead checker with deliberately leaking strategies:
  L1  close.shift(-1) momentum                      (obvious leak)
  L2  lead + drop coins whose TRADES are zero 1..10 days ahead (survivorship leak through a flow field
      whose zeros survive the checker's multiplicative alterations)
  L3  lead + drop coins whose VALID flag turns False within 30 days ahead (the checker never alters `valid`)
  L4  lead + whole-history z-score of 30d imbalance (full-sample normalisation)
For each: does lookahead_check catch it (default n_cuts=3 as in validate, and n_cuts=12), and what does the
leak do to the engine result.
Run: PYTHONUTF8=1 ./.venv/Scripts/python.exe research/audit/a05_checker_attack.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import fable  # noqa: F401,E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fable.checks import lookahead_check, validate  # noqa: E402
from fable.data import load_d1x  # noqa: E402
from fable.engine import backtest  # noqa: E402
from fable.xs import combo, slots, tranche, universe, xrank  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def lead_score(p, u):
    imb = 2 * p.tbq / p.qvol.replace(0, np.nan) - 1
    lvl = imb.rolling(30, min_periods=15).mean()
    abn = lvl - imb.rolling(180, min_periods=60).mean()
    fc = p.fund_cum.ffill()
    carry = -(fc - fc.shift(7)) / 7
    return combo([xrank(lvl, u), xrank(abn, u), xrank(carry, u)])


def L1(p):
    u = universe(p, 100, 30)
    fut = p.close.shift(-1) / p.close - 1
    return tranche(slots(xrank(fut, u), k=30), 7)


def L2(p):
    u = universe(p, 100, 30)
    alive = pd.DataFrame(True, index=p.index, columns=p.coins)
    for k in range(1, 11):
        alive &= (p.trades.shift(-k).fillna(1.0) > 0)
    return tranche(slots(lead_score(p, u & alive), k=30), 7)


def L3(p):
    u = universe(p, 100, 30)
    alive = pd.DataFrame(True, index=p.index, columns=p.coins)
    for k in range(1, 31):
        alive &= p.valid.shift(-k).fillna(True).astype(bool)
    return tranche(slots(lead_score(p, u & alive), k=30), 7)


def L4(p):
    u = universe(p, 100, 30)
    imb = 2 * p.tbq / p.qvol.replace(0, np.nan) - 1
    lvl = imb.rolling(30, min_periods=15).mean()
    z = (lvl - lvl.stack().mean()) / lvl.stack().std()
    return tranche(slots(combo([xrank(z.where(z.abs() < 2), u), xrank(lvl, u)]), k=30), 7)


def main():
    p = load_d1x(dev=True)
    print("=== validate(strategies/lead_flow_v1.py) on load_d1x(dev=True), write=False")
    card = validate(ROOT / "strategies" / "lead_flow_v1.py", p, write=False)
    a = card["as_submitted"]
    print(f"as submitted: CAGR {a['cagr']:+.2%} maxDD {a['max_dd']:.2%} Sharpe {a['sharpe']:.2f} per year {a['per_year']}")
    base = backtest(pd.read_parquet(ROOT / "results" / "audit" / "lead_v1_weights_d1.parquet"), p, start="2021-01-01", rebalance="1D").metrics()
    print()
    for name, fn in (("L1 close.shift(-1)", L1), ("L2 future trades>0", L2), ("L3 future valid", L3), ("L4 full-sample z", L4)):
        w = fn(p)
        m = backtest(w, p, start="2021-01-01", rebalance="1D").metrics()
        r3 = lookahead_check(fn, p, n_cuts=3, verbose=False)
        r12 = lookahead_check(fn, p, n_cuts=12, seed=1, verbose=False)
        modes = sorted({f["check"].split(" ")[0] for f in r3["failures"]})
        modes12 = sorted({f["check"].split(" ")[0] for f in r12["failures"]})
        print(f"{name:22s}: CAGR {m['cagr']:+.1%} maxDD {m['max_dd']:.1%} Sharpe {m['sharpe']:.2f} | "
              f"checker n_cuts=3 {'CAUGHT ' + str(modes) if not r3['pass'] else 'PASSED (missed)'}; "
              f"n_cuts=12 {'CAUGHT ' + str(modes12) if not r12['pass'] else 'PASSED (missed)'}")
    print(f"(lead as is: CAGR {base['cagr']:+.1%} maxDD {base['max_dd']:.1%} Sharpe {base['sharpe']:.2f})")


if __name__ == "__main__":
    main()
