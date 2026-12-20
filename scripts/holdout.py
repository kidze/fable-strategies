"""The ONE read of the sealed last 12 months.

Runs only when docs/FREEZE.json exists. FREEZE.json lists the frozen strategy files with their
SHA-256, the size (scale) of each, the blends, and the pass rule; it is committed and pushed BEFORE
this script is run, so nothing can be tuned after seeing the result.

  python scripts/holdout.py            -> results/holdout/holdout.json (+ printed table)

Every candidate is scored as ONE account with hourly marks (daily strategies are placed on the hourly
grid: decided at 00:00 UTC, funding charged at its real settlement hour):
  dev      2021-01-01 .. H      (must reproduce the dev numbers: same weights on full data = no leak)
  holdout  H .. T               (a fresh account opened at H)
  full     2021-01-01 .. T
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fable  # noqa: F401,E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fable.checks import load_strategy  # noqa: E402
from fable.config import DEV_START, FREEZE_FILE, H, REPO  # noqa: E402
from fable.data import load_d1x, load_h1  # noqa: E402
from fable.engine import align_weights, backtest  # noqa: E402
from fable.xs import attribution, daily_to_bars, frozen_pnl, trimmed_cagr  # noqa: E402

OUT = REPO / "results" / "holdout"
KEYS = ("cagr", "total_return", "max_dd", "calmar", "sharpe", "n_trades", "trades_per_week", "turnover_per_year",
        "avg_gross", "max_gross_seen", "fees_paid", "funding_paid", "worst_month", "pct_months_up", "per_year")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(res, with_attr=True) -> dict:
    m = res.metrics()
    out = {k: m[k] for k in KEYS}
    nav = res.nav
    out["worst_24h"] = float((nav / nav.shift(24) - 1).min())
    q = nav.resample("QS").last().pct_change().dropna()
    out["per_quarter"] = {str(k.date()): float(v) for k, v in q.items()}
    if with_attr:
        a = attribution(res)
        out.update({"price": a["price"], "funding": a["funding"], "fees": a["fees"], "long": a["long"], "short": a["short"],
                    "pct_coins_up": a["pct_coins_up"], "n_coins": a["n_coins"], "top1": a["top1"], "top5": a["top5"],
                    "top_names": a["top_names"], "bot_names": a["bot_names"], "cagr_without_5_best": trimmed_cagr(res, a, 5),
                    "total": a["price"] + a["funding"]})
    return out


def verdict(r: dict, rule: dict) -> dict:
    """The pass rule of docs/SPEC.md on the sealed year (each line True/False, then all)."""
    h = r["holdout"]
    lines = {"1 return > 0": h["total_return"] > rule["return_gt"],
             "2 Sharpe >= 0.5": h["sharpe"] >= rule["sharpe_ge"],
             "3 worst fall >= -25%": h["max_dd"] >= rule["max_dd_ge"],
             "4 return > 0 at 2x fees": r["holdout_2x_fees"]["total_return"] > rule["return_2x_fees_gt"],
             "5 return > 0 without 5 best coins": h["cagr_without_5_best"] > rule["return_without_5_best_coins_gt"]}
    lines = {k: bool(v) for k, v in lines.items()}
    few = r["full"]["n_coins"] < rule.get("line5_needs_coins", 10)      # SPEC amendment 1: a book with few coins
    if few:
        lines["5 return > 0 without 5 best coins"] = None                # does not apply
    return {"lines": lines, "concentrated": bool(few), "PASS": bool(all(v for v in lines.values() if v is not None))}


def extras(w, ph, reb, hx) -> dict:
    return {"holdout_2x_fees": summarize(backtest(w, ph, start=hx, rebalance=reb, fee=0.002), with_attr=False),
            "holdout_no_funding": summarize(backtest(w, ph, start=hx, rebalance=reb, funding=False), with_attr=False),
            "holdout_one_day_late": summarize(backtest(w.shift(24).fillna(0.0), ph, start=hx, rebalance=reb), with_attr=False),
            "frozen_positions_full": frozen_pnl(backtest(w, ph, start=DEV_START, rebalance=reb), ph.valid)}


def main():
    if not FREEZE_FILE.exists():
        raise SystemExit("docs/FREEZE.json does not exist: freeze and push first")
    fz = json.loads(FREEZE_FILE.read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    # --dry: rehearsal of this whole script on DEV data only (the "holdout" is the last dev year, already seen);
    # nothing sealed is loaded and the output goes to dry.json. It only proves the script runs end to end.
    dry = "--dry" in sys.argv
    out_name = "dry" if dry else "holdout"
    if not dry and (OUT / "holdout.json").exists() and "--again" not in sys.argv:
        raise SystemExit("the holdout was already read (results/holdout/holdout.json exists)")
    pday = load_d1x(dev=dry)
    ph = load_h1(dev=dry, fields=["fund_charge"])
    pday_dev = load_d1x(dev=True)
    if dry:
        pday_dev = pday_dev.window(None, H - pd.Timedelta(days=365) - pd.Timedelta("1D"))
    hx = H - pd.Timedelta(days=365) if dry else H
    T = ph.index[-1] + pd.Timedelta("1h")
    print(f"{'DRY RUN on dev data  ' if dry else ''}H = {hx}   T = {T}   holdout = {(T - hx).days} days", flush=True)
    weights, results, navs, coins = {}, {}, {}, {}
    rule = fz["pass_rule"]
    for c in fz["candidates"]:
        path = REPO / c["file"]
        if sha(path) != c["sha256"]:
            raise SystemExit(f"{c['file']} changed after the freeze")
        mod = load_strategy(path)
        if getattr(mod, "BAR", "1D") == "1D":
            wd = align_weights(mod.make_weights(pday), pday)
            wd_dev = align_weights(mod.make_weights(pday_dev), pday_dev)
            a, b = wd.loc[wd_dev.index].to_numpy(), wd_dev.to_numpy()
            same = bool(np.allclose(a, b, rtol=1e-9, atol=1e-9))
            w = daily_to_bars(wd, ph.index, "1h")
        else:
            w = align_weights(mod.make_weights(load_h1(dev=False)), ph)
            same = None
        weights[c["name"]] = w                       # size 1: the fund's parts carry their own sizes
        w = w * float(c.get("scale", 1.0))
        reb = getattr(mod, "REBALANCE", None)
        r = {"file": c["file"], "scale": c.get("scale", 1.0), "weights_equal_on_dev_rows": same}
        for seg, (s, e) in {"dev": (DEV_START, hx), "holdout": (hx, None), "full": (DEV_START, None)}.items():
            res = backtest(w, ph, start=s, end=e, rebalance=reb)
            r[seg] = summarize(res)
            navs[f"{c['name']}|{seg}"] = res.nav.resample("1D").last()
            if seg == "holdout":
                coins[c["name"]] = attribution(res)["by_coin"]          # each coin's P&L in the sealed year (NAV fractions)
        r.update(extras(w, ph, reb, hx))
        r["verdict"] = verdict(r, rule)
        results[c["name"]] = r
        hh = r["holdout"]
        print(f"{c['name']:28s} dev CAGR {r['dev']['cagr']:+.1%} DD {r['dev']['max_dd']:.1%} | HOLDOUT return {hh['total_return']:+.1%} "
              f"DD {hh['max_dd']:.1%} Sharpe {hh['sharpe']:.2f} | {'PASS' if r['verdict']['PASS'] else 'FAILED'} "
              f"| weights equal on dev rows: {same}", flush=True)
    for b in fz.get("blends", []):
        w = sum(weights[n] * float(x) for n, x in b["parts"].items())
        r = {"parts": b["parts"]}
        reb = b.get("rebalance", "1D")
        for seg, (s, e) in {"dev": (DEV_START, hx), "holdout": (hx, None), "full": (DEV_START, None)}.items():
            res = backtest(w, ph, start=s, end=e, rebalance=reb)
            r[seg] = summarize(res)
            navs[f"{b['name']}|{seg}"] = res.nav.resample("1D").last()
        r.update(extras(w, ph, reb, hx))
        r["verdict"] = verdict(r, rule)
        results[b["name"]] = r
        hh = r["holdout"]
        print(f"{b['name']:28s} dev CAGR {r['dev']['cagr']:+.1%} DD {r['dev']['max_dd']:.1%} | HOLDOUT return {hh['total_return']:+.1%} "
              f"DD {hh['max_dd']:.1%} Sharpe {hh['sharpe']:.2f} | {'PASS' if r['verdict']['PASS'] else 'FAILED'}", flush=True)
    # market yardsticks for the same window (not strategies: context only)
    c = ph.close
    for name in ("btc", "eth"):
        px = c[name].loc[hx - pd.Timedelta("1h"):]
        navs[f"{name}|buy-and-hold"] = (px / px.iloc[0] * 100_000.0).resample("1D").last()
    pd.DataFrame(navs).to_parquet(OUT / f"nav_daily_{out_name}.parquet")
    pd.DataFrame(coins).to_parquet(OUT / f"by_coin_{out_name}.parquet")
    print("\nPASS RULE (docs/SPEC.md), sealed year")
    for n, r in results.items():
        print(f"  {n:28s} {'PASS  ' if r['verdict']['PASS'] else 'FAILED'} " + "  ".join(f"[{'-' if v is None else 'x' if v else ' '}] {k}" for k, v in r["verdict"]["lines"].items()))
    (OUT / f"{out_name}.json").write_text(json.dumps({"H": str(hx), "T": str(T), "dry_run": dry, "freeze": fz, "results": results},
                                                     indent=1, default=str), encoding="utf-8")
    print("written", OUT / f"{out_name}.json")


if __name__ == "__main__":
    main()
