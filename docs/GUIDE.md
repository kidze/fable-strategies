# Researcher guide (read all of it before running anything)

You are one researcher in a small lab hunting for a crypto perpetual-futures strategy that makes money
**from today forward**. The owner trades a small account on Binance USDT perps. He wants at least ~30% a
year, never a fall of 35% from a peak, about one trade a week or more. He has been burned by backtests that
looked great and failed live, so a result you cannot defend is worth less than an honest "nothing here".

## Hard rules

1. **Dev data only.** Load data only with `fable.data.load_d1x(dev=True)`, `load_h1(dev=True, ...)`,
   `load_m5(coins, dev=True)`. Never read `data/sealed`, `data/store`, `data/archive` or `data/tail`
   directly: they hold the sealed last 12 months (from 2025-12-20). One read of sealed data disqualifies
   your work. Dev scoring window: **2021-01-01 to 2025-12-19**.
2. Write only inside `research/<your name>/`, `strategies/<your name>_*.py`, `results/<your name>/`.
   Do not edit `fable/`, `scripts/`, `docs/`, `tests/`. Do not touch any other folder on this machine.
3. No git commits or pushes. No requests to Binance or any exchange API (the data is already here).
   Web search for ideas, papers and formulas is welcome. No scheduled tasks, no background daemons.
4. Machine manners (live trading bots run on this PC): run Python as
   `PYTHONUTF8=1 ./.venv/Scripts/python.exe your_script.py` from `C:\fable-strategies`, `import fable`
   first (it caps threads at 4 and lowers priority), ONE Python process at a time, under ~4 GB RAM
   (five other researchers share this PC). The hourly panel is big: always call
   `load_h1(dev=True, fields=[...], coins=[...], start="2020-10-01")` with only what you need.
   Explore on the daily panel first (it is tiny); most ideas never need more.
5. Count every variant you try. Report the count and the failures, not only the winner.

## Data (Binance USDT-M perps, 677 crypto coins incl. delisted ones, 2020-01 to 2025-12-19 in dev)

`p = load_d1x(dev=True)` daily panel, `p = load_h1(dev=True, fields=[...], ...)` hourly panel. A panel field is a
wide DataFrame: rows = bar OPEN time (UTC), columns = coins (`btc`, `eth`, `1000pepe`, ...). **The value at
row t is what was known at the CLOSE of bar t** (daily bar t closes at 00:00 UTC of the next day).

| field | meaning |
|---|---|
| open high low close | candle; `close` is flat-filled over gaps, NaN before listing |
| volume qvol trades | base volume, quote (USDT) volume, number of trades |
| tbq | taker BUY quote volume (aggressive buys). Taker imbalance = `2*tbq/qvol - 1` |
| valid nvalid | bar TRADED (at least one trade) / number of 5m bars with trades. A zero-trade candle is not a bar |
| rv rvp | realized variance from 5m closes; its up-move part |
| fund_charge | ENGINE ONLY (never a signal): funding rate charged on the position held over the bar |
| fund_cum | SIGNAL: cumulative settled funding known at the close. `fund_cum.diff(n)` = funding of the last n bars |
| fund_last fund_ph | last settled funding rate; the same per hour of its interval |
| oi oi_usd | open interest (contracts / USD), snapshot known at the close (from 2020-09) |
| top_acct_lsr top_pos_lsr | top traders' long/short ratio by accounts / by positions |
| glob_acct_lsr | all accounts' long/short ratio (the crowd) |
| taker_lsr | taker buy/sell volume ratio of the last 5 minutes |
| prem prem_avg | premium index (perp vs index price) at the close / average over the bar |
| sp_close sp_qvol sp_tbq sp_trades | Binance SPOT candle of the same bar (about half the coins have one) |
| liq_rank | liquidity rank from the 30 COMPLETED days before (1 = most traded), point in time |

Coverage: candles, flows, funding and premium exist for the whole dev window. Positioning (`oi`, the three
long/short ratios, `taker_lsr`) covers only ~10% of the top-100 coins in 2021 and ~all of them from 2022
on, so positioning ideas can be scored from 2022 only (say so in your report). Spot fields exist for
about half the coins (most of the liquid ones).

`p.close`, `p.f["close"]`, `p.coins`, `p.index`, `p.listed`, `p.subset(coins)`, `p.window(start, end)`.
`load_m5(["btc", "eth"], dev=True)` gives 5-minute candles (+ `fund_charge`) for a few coins.
BTC, ETH, SOL, BNB, XRP, DOGE have full history; most coins list later and many die (the universe is
survivorship-free, keep it that way: choose coins by a rule known at the time, e.g. `liq_rank <= 50`).

Dead coins (fixed after the audit, 2026-12-21): after a delisting the exchange keeps printing frozen candles
with zero trades and default funding. They are not bars here: `valid` is False, the price is carried flat,
nothing can be bought or sold, and no funding is charged once a coin has not traded for 72 hours. A position
still open when a coin dies stays frozen at its last traded price (= settled there). Seven symbols were
delisted and listed again later under the same name (ctk, cvc, cvx, icp, mavia, slp, tlm): their history has
a dead stretch of months in the middle. Positioning snapshots (`oi`, long/short ratios) are carried forward
with no age limit and can be days old for a coin whose feed stopped. Holes of the public archive
(2022-02-26..28 and 2022-04-01..02 for ~48 coins) are filled from the exchange's REST history
(`scripts/dl_patch.py`).

## The account engine (the only source of performance numbers)

```python
import fable
from fable.data import load_d1x
from fable.engine import backtest
p = load_d1x(dev=True)
res = backtest(weights, p, start="2021-01-01", rebalance="1D")   # weights: DataFrame, same shape rules as fields
m = res.metrics()   # cagr, max_dd, calmar, sharpe, per_year, turnover_per_year, n_trades, funding_paid, ...
```

- `weights[t, coin]` = target position as a fraction of the account, signed (+long, -short), decided at the
  close of bar t and **filled at that close**. One $100k account, marked every bar, 10 bps fee per side,
  every funding settlement charged, gross capped at 5.
- A coin trades only when its weight value changes. `rebalance="1D"` re-sizes every position to its target
  once a day. **Use it for any book that holds positions for days**: without it a losing short keeps its
  contracts while the account shrinks, leverage runs away and the account dies (this killed two of my test
  books: a short in MYX went from 2.5% to 86% of the account in a week in Sept 2025).
- Tests in `tests/test_engine.py` prove the money rules by hand. Do not write your own P&L formula for
  results you report. `fable.research` has quick IC and spread tools for exploring (not money-accurate).

## What a finished candidate looks like

A file `strategies/<your name>_<idea>.py` with

```python
NAME = "short name"
DESCRIPTION = "one or two sentences: what it trades and why it should keep working"
BAR = "1D"            # or "1h": the panel it expects
REBALANCE = "1D"      # or None
def make_weights(panel):        # pure function of the panel: no files, no randomness, no hard-coded dates
    ...
    return weights              # DataFrame [rows = panel.index, columns = coins]
```

checked with

```python
from fable.checks import validate
card = validate("strategies/<file>.py", p)   # determinism, look-ahead test (future data altered), scorecard
```

The look-ahead test must pass. Typical leaks: `shift(-1)`, centered rolling windows, full-sample
normalisation (z-scores, quantiles, ranks over time using the whole history), using `fund_charge` as a
signal, a universe chosen with today's knowledge (hard-coded coin lists of survivors).

A daily strategy can be re-scored with hourly marks (deeper, truer drawdowns) with
`fable.xs.daily_to_bars(daily_weights, hourly_panel.index)` + `backtest(..., hourly_panel, rebalance="1D")`.

For long-short books across many coins use `fable.xs` (`universe`, `xrank`, `combo`, `slots`, `tranche`,
`score_book`, `table`): `score_book` adds the luck checks: `cagr_x5` (CAGR without the 5 best coins), `top1`,
`up%`, price vs funding, long leg vs short leg.

## How to judge (in this order)

1. Passes the look-ahead test and never falls 35% from a peak in dev (at the size you propose).
2. CAGR and Calmar (CAGR / max drawdown) over the whole dev window, as one continuous account.
3. Every calendar year 2021-2025 shown. A candidate carried by one year or one coin is not a candidate.
4. Survives: 2x fees, filled one bar late, starting in 2022/2023/2024/2025, neighbours of every parameter
   (a plateau, not a peak), without its 5 best coins.
5. Has a reason to exist: who is on the other side and why will they keep paying?

Known traps here: (a) rank correlations flatter "low volatility / lottery" effects that vanish in mean
returns; (b) single-coin squeezes (MYX Sept 2025, +1500% in days) make or break quintile books;
(c) extreme negative funding pays huge sums in backtests on coins that are being squeezed or delisted;
(d) 10 bps a side kills anything that turns over the book daily; (e) 2021 is a mania year: an edge that
exists only in 2021 is gone.

## Your final message (this is all the lead reads)

1. What you tested: families, number of variants, which bars. 2. What failed (briefly, with numbers).
3. Up to 3 candidates: file path, the rule in plain words, dev scorecard (CAGR, maxDD, Calmar, Sharpe, per
year, turnover, 2x fees, one bar late, later starts, without the 5 best coins), size used.
4. Weak points you see and what result would prove the idea dead. 5. Ideas you did not get to.
Numbers must come from the engine, on dev data, and be reproducible by running the files you name.
