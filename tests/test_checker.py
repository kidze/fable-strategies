"""The look-ahead checker must catch planted leaks (tests/leaks/*.py) and pass the lead strategy.

  python tests/test_checker.py      (dev data needed)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fable  # noqa: F401,E402

from fable.checks import load_strategy, lookahead_check  # noqa: E402
from fable.data import load_d1x  # noqa: E402

HERE = Path(__file__).resolve().parent


def main():
    p = load_d1x(dev=True, fields=["qvol", "tbq", "fund_cum", "trades"])
    bad = 0
    for f in sorted((HERE / "leaks").glob("leak_*.py")):
        r = lookahead_check(load_strategy(f).make_weights, p, n_cuts=6, verbose=False)
        modes = sorted({x["check"].split(" ")[0] for x in r["failures"]})
        ok = not r["pass"]
        bad += not ok
        print(f"{'PASS' if ok else 'FAIL'} planted leak {f.stem}: caught by {modes}")
    r = lookahead_check(load_strategy(HERE.parent / "strategies" / "lead_flow_v1.py").make_weights, p, n_cuts=6, verbose=False)
    bad += not r["pass"]
    print(f"{'PASS' if r['pass'] else 'FAIL'} clean strategy lead_flow_v1 passes the checker")
    print("ALL PASS" if not bad else f"{bad} FAILED")
    return bad


if __name__ == "__main__":
    raise SystemExit(main())
