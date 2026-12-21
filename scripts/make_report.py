"""Build the report page (results/report/index.html) from the saved results. No backtest is run here.

  python scripts/make_report.py

Inputs: results/holdout/holdout.json, nav_daily_holdout.parquet, by_coin_holdout.parquet,
r15_pass_rule_by_year.csv, r15_parts_by_year.csv, r16_dev_extras.json, results/mark5m/summary.json.
"""
import html
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
HO = REPO / "results" / "holdout"
OUT = REPO / "results" / "report"
MAIN, FUND, TREND, TIMING = "flow-carry-ls-v1", "FUND", "trend-ens-flat", "btcflow-ramp"
NAMES = {MAIN: "Main bet", FUND: "Fund", TREND: "Trend sleeve", TIMING: "Bitcoin-flow timing"}
SUBS = {MAIN: "order flow and funding, long-short", FUND: "blend of all three", TREND: "long-only, flat in bear markets",
        TIMING: "Bitcoin and Ether, long or flat"}
OK = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3 8.6l3.2 3.2L13 4.8" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg>'
NO = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 4l8 8M12 4l-8 8" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round"/></svg>'


def P(x, d=1):
    if x is None or pd.isna(x):
        return ""
    s = f"{abs(x) * 100:.{d}f}%"
    return ("+" if x > 0 else "\u2212" if x < 0 else "") + s


def N(x, d=2):
    return ("\u2212" if x < 0 else "") + f"{abs(x):.{d}f}"


def pill(ok):
    if ok is None:
        return '<span class="pill na">Not applied</span>'
    return f'<span class="pill {"ok" if ok else "no"}">{OK if ok else NO}{"Passed" if ok else "Failed"}</span>'


def mark(text, ok):
    if ok is None:
        return f'<span class="m">{text}</span>'
    return f'<span class="m {"ok" if ok else "no"}">{text}{OK if ok else NO}<span style="position:absolute;left:-9999px">{"pass" if ok else "fail"}</span></span>'


def table(head, rows, hl=()):
    h = "".join(f"<th>{c}</th>" for c in head)
    b = ""
    for i, r in enumerate(rows):
        b += f'<tr{" class=\"hl\"" if i in hl else ""}>' + "".join(f"<td>{c}</td>" for c in r) + "</tr>"
    return f'<table class="t"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>'


def main():
    ho = json.loads((HO / "holdout.json").read_text(encoding="utf-8"))
    R = ho["results"]
    ex = json.loads((HO / "r16_dev_extras.json").read_text(encoding="utf-8"))
    m5 = json.loads((REPO / "results" / "mark5m" / "summary.json").read_text(encoding="utf-8"))["lead_flow_v1"]
    nav = pd.read_parquet(HO / "nav_daily_holdout.parquet")
    byc = pd.read_parquet(HO / "by_coin_holdout.parquet")[MAIN]
    yrs = pd.read_csv(HO / "r15_pass_rule_by_year.csv", index_col=0)
    parts = pd.read_csv(HO / "r15_parts_by_year.csv", index_col=0)
    btc = nav["btc|buy-and-hold"].dropna()
    btc_ret = float(btc.iloc[-1] / btc.iloc[0] - 1)

    # ---- ledger
    led = ""
    for n in (MAIN, FUND, TREND, TIMING):
        v = R[n]["verdict"]
        got = sum(1 for x in v["lines"].values() if x)
        of = sum(1 for x in v["lines"].values() if x is not None)
        led += (f'<tr><td class="st">{pill(v["PASS"])}</td><td>{NAMES[n]}<span class="sub">{got} of {of} lines, {SUBS[n]}</span></td>'
                f'<td class="num">{P(R[n]["holdout"]["total_return"])}</td></tr>')
    led += f'<tr class="ctx"><td class="st"></td><td>Bitcoin, bought and held</td><td class="num">{P(btc_ret)}</td></tr>'

    # ---- pass rule table
    rows = []
    for n in (MAIN, FUND, TREND, TIMING):
        r, h = R[n], R[n]["holdout"]
        L = list(r["verdict"]["lines"].values())
        ex5 = "not applied" if L[4] is None else mark(P(h["cagr_without_5_best"]), L[4])
        rows.append([f'{NAMES[n]}', mark(P(h["total_return"]), L[0]), mark(N(h["sharpe"]), L[1]), mark(P(h["max_dd"]), L[2]),
                     mark(P(r["holdout_2x_fees"]["total_return"]), L[3]), ex5, pill(r["verdict"]["PASS"])])
    t_rule = table(["Book", "1. Return, above 0", "2. Sharpe, at least 0.5", "3. Worst fall, within 25%", "4. At double fees, above 0",
                    "5. Without its 5 best coins, above 0", "Result"], rows)

    # ---- where the money came from (main bet)
    d, s = ex[MAIN]["dev"], ex[MAIN]["sealed"]
    y = d["years"]
    t_source = table(["Main bet, share of the account", "Test years, per year", "Sealed year"],
                     [["From price moves", P(d["price"] / y), P(s["price"])], ["From funding", P(d["funding"] / y), P(s["funding"])],
                      ["Fees paid", P(-d["fees"] / y), P(-s["fees"])],
                      ["Sum of the three", P((d["price"] + d["funding"] - d["fees"]) / y), P(s["price"] + s["funding"] - s["fees"])],
                      ["Return per year, compounded", P(d["cagr"]), P(s["cagr"])]], hl=(3,))

    # ---- every year by the same rule
    lab = {"2021": "2021", "2022": "2022", "2023": "2023", "2024": "2024", "2025": "2025 (to 19 Dec)", "sealed": "Sealed year"}
    rows = []
    for k, r in yrs.iterrows():
        rows.append([lab[str(k)], mark(P(r["return"]), bool(r["L1"])), mark(N(r["sharpe"]), bool(r["L2"])), mark(P(r["max_dd"]), bool(r["L3"])),
                     mark(P(r["ret_2x_fees"]), bool(r["L4"])), P(r["ret_no_funding"]), mark(P(r["cagr_ex5"]), bool(r["L5"])), pill(bool(r["PASS"]))])
    t_years = table(["Year", "1. Return", "2. Sharpe", "3. Worst fall", "4. At double fees", "Without funding", "5. Without its 5 best coins",
                     "By the five lines"], rows, hl=(len(rows) - 1,))

    # ---- parts of the score
    pn = {"flow level (30d)": "Order flow, 30-day level", "flow rise (30d vs 180d)": "Order flow, rise against 180 days",
          "low funding (7d)": "Cheap funding, 7 days", "flow level + rise": "Both order-flow parts",
          "all three (= PRIMARY)": "All three (the main bet)"}
    rows = [[pn[k]] + [P(r[c]) for c in ("2021", "2022", "2023", "2024", "2025", "sealed")] + [P(r["sealed_price"]), P(r["sealed_funding"])]
            for k, r in parts.iterrows()]
    t_parts = table(["Traded alone", "2021", "2022", "2023", "2024", "2025", "Sealed year", "Sealed: from price", "Sealed: from funding"],
                    rows, hl=(len(rows) - 1,))

    # ---- key numbers
    t_key = table(["Main bet at size 1.0", "Test years 2021 to 2025", "Sealed year"], [
        ["Return per year", P(d["cagr"]), P(s["cagr"])],
        ["Worst fall", P(d["max_dd"]), P(s["max_dd"])],
        ["Sharpe", N(d["sharpe"]), N(s["sharpe"])],
        ["Return, marked every 5 minutes", P(m5["dev"]["cagr"]), P(m5["sealed"]["cagr"])],
        ["Worst fall, marked every 5 minutes", P(m5["dev"]["max_dd"]), P(m5["sealed"]["max_dd"])],
        ["At double fees", P(d["cagr_2x_fees"]), P(s["cagr_2x_fees"])],
        ["Filled one day late", P(d["cagr_one_day_late"]), P(s["cagr_one_day_late"])],
        ["Without funding", P(d["cagr_no_funding"]), P(s["cagr_no_funding"])],
        ["Coins traded", f'{d["n_coins"]}', f'{s["n_coins"]}'],
        ["Coins that made money", P(d["pct_up"], 0).lstrip("+"), P(s["pct_up"], 0).lstrip("+")],
        ["Trades per week", f'{d["trades_per_week"]:.0f}', f'{s["trades_per_week"]:.0f}'],
        ["Link to the alt market (beta)", N(d["beta_alts"]), N(s["beta_alts"])],
        ["Average day among the alt market's worst 1 in 20", P(d["on_worst_5pct_days"]), P(s["on_worst_5pct_days"])],
        ["Average day among its best 1 in 20", P(d["on_best_5pct_days"]), P(s["on_best_5pct_days"])],
        ["Bitcoin over the same period", P(d["btc_return"], 0), P(s["btc_return"], 0)],
    ])

    # ---- tried and dropped
    dropped = [
        ("Spot-market order flow added to the score", "Added 3 to 7 points a year on the test years, not significant, and turned negative in 2025."),
        ("Open interest and long/short ratios", "Open interest carries no signal. Fading the crowd adds almost nothing and depends on one coin."),
        ("Machine learning on 73 features, 42 variants", "Best book made 13% a year with a Sharpe of 0.8, under half the simple score."),
        ("Intraday and calendar effects", "Fees eat all of it. One survivor, fading extreme funding before a settlement, breaks when filled an hour late."),
        ("Trend with shorts on the top 50 coins", "Loses. Long-only trend with a bear-market switch is the sleeve that passed."),
        ("Market-wide timing signals, over 700 rules", "None held up, apart from Bitcoin's own order flow (next row)."),
        ("Bitcoin's own order flow as a timer", "Made 30% a year on the test years and lost 3.8% on the sealed year."),
        ("Low volatility, lottery coins, new listings, short-term reversal", "Lose money after costs. Two of these books blew up their account."),
    ]
    t_dropped = '<table class="t"><thead><tr><th>Idea</th><th style="text-align:left">What happened</th></tr></thead><tbody>' + "".join(
        f'<tr><td>{html.escape(a)}</td><td class="wrap2">{html.escape(b)}</td></tr>' for a, b in dropped) + "</tbody></table>"

    # ---- chart data
    full = (nav[f"{MAIN}|full"].dropna() / 100_000.0 - 1.0)
    seal_k = int((full.index < pd.Timestamp("2025-12-20", tz="UTC")).sum()) - 1
    step = pd.Timedelta("1D")
    assert (full.index[1:] - full.index[:-1] == step).all() and not full.isna().any(), "daily series must have no gaps"
    A = {"t0": full.index[0].strftime("%Y-%m-%d"), "g": [round(float(v), 4) for v in full], "seal": seal_k}
    hold = nav[[f"{n}|holdout" for n in (MAIN, FUND, TREND, TIMING)]].dropna(how="all") / 100_000.0 - 1.0
    assert (hold.index[1:] - hold.index[:-1] == step).all()
    days = [(hold.index[0] - step).strftime("%Y-%m-%d")] + [x.strftime("%Y-%m-%d") for x in hold.index]   # day 0 = the value at the seal
    b = (btc / btc.iloc[0] - 1.0)
    bmap = {x.strftime("%Y-%m-%d"): float(v) for x, v in b.items()}
    series = []
    for n, c, k in ((MAIN, "s1", "main"), (FUND, "s2", "fund"), (TREND, "s3", "trend"), (TIMING, "s4", "timing")):
        series.append({"k": k, "name": NAMES[n], "c": c, "v": [0.0] + [round(float(v), 4) for v in hold[f"{n}|holdout"].ffill()]})
    series.append({"k": "btc", "name": "Bitcoin, bought and held", "c": "neutral", "v": [round(bmap.get(t, float("nan")), 4) for t in days]})
    last = None
    for i, v in enumerate(series[-1]["v"]):                      # no gaps in the Bitcoin line
        if v != v:
            series[-1]["v"][i] = last if last is not None else 0.0
        last = series[-1]["v"][i]
    B = {"t0": days[0], "series": series}
    coins = byc[byc.abs() > 1e-9].sort_values(ascending=False)
    C = [[str(k), round(float(v), 5)] for k, v in coins.items()]

    h = R[MAIN]["holdout"]
    top = coins.head(5)
    rest = float(coins.sum() - top.sum())
    coin_text = (f"{top.index[0].upper()} added {P(top.iloc[0]).lstrip('+')} of the account and {top.index[1].upper()} {P(top.iloc[1]).lstrip('+')}. "
                 f"Together that is {P(top.iloc[:2].sum()).lstrip('+')}, more than the whole year's {P(h['total_return']).lstrip('+')}. "
                 f"The next three ({', '.join(x.upper() for x in top.index[2:5])}) added {P(top.iloc[2:5].sum()).lstrip('+')} more. "
                 f"The other {len(coins) - 5} coins together lost {P(abs(rest)).lstrip('+')}, and fees took {P(h['fees']).lstrip('+')}. "
                 f"Without the five best coins the year is a loss of {P(abs(h['cagr_without_5_best'])).lstrip('+')}.")

    legend_b = "".join(f'<span style="color:var(--{sr["c"]})"><i></i><span style="color:var(--ink-2)">{html.escape(sr["name"])}</span></span>' for sr in series)
    fill = {
        "__REPORT_DATE__": "21 December 2026", "__DATA_END__": "20 December 2026, 21:00 UTC", "__LEDGER__": led,
        "__ARIA_A__": f"Line chart. The main bet grew {P(A['g'][-1], 0)} from January 2021 to December 2026, of which {P(h['total_return'])} in the sealed year.",
        "__T_RULE__": t_rule, "__LEGEND_B__": legend_b,
        "__ARIA_B__": "Line chart of the sealed year. " + ", ".join(f"{sr['name']} {P(sr['v'][-1])}" for sr in series) + ".",
        "__N_COINS__": str(len(coins)),
        "__ARIA_C__": f"Bar chart of {len(coins)} coins sorted from best to worst. {top.index[0].upper()} {P(top.iloc[0])} and {top.index[1].upper()} {P(top.iloc[1])} stand far above the rest; the worst coin is {coins.index[-1].upper()} at {P(coins.iloc[-1])}.",
        "__COIN_TEXT__": html.escape(coin_text), "__T_SOURCE__": t_source, "__T_YEARS__": t_years, "__T_PARTS__": t_parts,
        "__T_KEY__": t_key, "__T_DROPPED__": t_dropped,
        "__DATA__": json.dumps({"A": A, "B": B, "C": C}, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"),
    }
    page = (REPO / "scripts" / "report_template.html").read_text(encoding="utf-8")
    for k, v in fill.items():
        assert k in page, k
        page = page.replace(k, v)
    assert "__" not in page.split("<script id=\"data\"")[0].replace("__proto__", ""), "unfilled placeholder"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "index.html").write_bytes(page.encode("utf-8"))
    print("written", OUT / "index.html", f"{len(page) / 1024:.0f} KB | coins {len(coins)} | main bet sealed {P(h['total_return'])} | chart A end {P(A['g'][-1], 0)}")
    print(coin_text)


if __name__ == "__main__":
    main()
