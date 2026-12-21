"""r16 — a few dev numbers of the frozen books at their registered sizes for the report (hourly marks)."""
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
from fable.xs import attribution, daily_to_bars  # noqa: E402

fz = json.loads(FREEZE_FILE.read_text(encoding="utf-8"))
pday = load_d1x(dev=False)
ph = load_h1(dev=False, fields=["fund_charge"])
out = {}
c = pday.close
u = (pday.liq_rank <= 100) & pday.valid
ew = c.pct_change().where(u.shift(1, fill_value=False)).mean(axis=1)
for cand in fz["candidates"]:
    mod = load_strategy(REPO / cand["file"])
    w = daily_to_bars(align_weights(mod.make_weights(pday), pday), ph.index, "1h") * float(cand["scale"])
    reb = getattr(mod, "REBALANCE", None)
    r = {}
    for seg, s, e in (("dev", DEV_START, H), ("sealed", H, None)):
        base = backtest(w, ph, start=s, end=e, rebalance=reb)
        m = base.metrics()
        a = attribution(base)
        bd = base.nav.resample("1D").last().pct_change().dropna()
        # same calendar day: the account's day d (23:00 to 23:00) against the market's day d (00:00 to 00:00)
        j = pd.concat([bd.rename("b"), ew.reindex(bd.index).rename("m"), c["btc"].pct_change().reindex(bd.index).rename("btc")], axis=1).dropna()
        k = max(1, len(j) // 20)
        r[seg] = {"cagr": m["cagr"], "total_return": m["total_return"], "max_dd": m["max_dd"], "sharpe": m["sharpe"], "calmar": m["calmar"],
                  "trades_per_week": m["trades_per_week"], "turnover": m["turnover_per_year"], "avg_gross": m["avg_gross"],
                  "price": a["price"], "funding": a["funding"], "fees": a["fees"], "n_coins": a["n_coins"], "pct_up": a["pct_coins_up"],
                  "cagr_2x_fees": backtest(w, ph, start=s, end=e, rebalance=reb, fee=0.002).metrics()["cagr"],
                  "cagr_one_day_late": backtest(w.shift(24).fillna(0.0), ph, start=s, end=e, rebalance=reb).metrics()["cagr"],
                  "cagr_no_funding": backtest(w, ph, start=s, end=e, rebalance=reb, funding=False).metrics()["cagr"],
                  "beta_alts": float(np.cov(j.b, j.m)[0, 1] / j.m.var()), "corr_alts": float(j.b.corr(j.m)), "corr_btc": float(j.b.corr(j.btc)),
                  "on_worst_5pct_days": float(j.b[j.m.nsmallest(k).index].mean()), "on_best_5pct_days": float(j.b[j.m.nlargest(k).index].mean()),
                  "alts_return": float((1 + j.m).prod() - 1), "btc_return": float((1 + j.btc).prod() - 1),
                  "years": float((base.nav.index[-1] - base.nav.index[0]) / pd.Timedelta(days=365.25))}
    out[cand["name"]] = r
    print(cand["name"], {k: {x: round(r[k][x], 3) for x in ("beta_alts", "corr_alts", "corr_btc", "on_worst_5pct_days", "on_best_5pct_days", "alts_return", "btc_return")} for k in r})
(REPO / "results" / "holdout" / "r16_dev_extras.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
