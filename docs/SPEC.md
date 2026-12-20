# SPEC — rules fixed BEFORE the last 12 months are read

Written and pushed 2026-12-21, before any research agent reported and before the sealed year was opened.

## What is being tested

One question: do the strategies found on 2021-01-01 → 2025-12-19 ("dev") still make money on the
12 months nobody looked at, 2025-12-20 → T (T = end of the downloaded data, 2026-12-20 21:00 UTC)?

- **PRIMARY** (my main bet, named now): `strategies/lead_flow_v1.py` at size 1.0 — market-neutral
  long-short across the 100 most traded Binance perps, long the 30 coins with the most persistent
  aggressive buying and the cheapest funding, short the 30 with the most selling and the dearest funding.
  Its result on the sealed year is the clean, unbiased test.
- **OTHER SLEEVES**: at most 3 more strategy files coming out of the research agents' work. I choose them
  on dev numbers only. Each must pass the look-ahead test and my own re-run, and never fall 35% in dev.
  Size of each = the size that gives a 20% worst fall in dev (hourly marks), gross never above 2.
- **FUND**: one blend, fixed by this rule on dev data only: start with PRIMARY, then add sleeves in order of
  dev Calmar if their dev daily-return correlation with every sleeve already in is below 0.6; weights
  proportional to 1 / dev daily volatility; the whole blend scaled to a 20% worst fall in dev.

The exact files (with SHA-256), sizes and blend weights go into `docs/FREEZE.json`, which is committed
and pushed before `scripts/holdout.py` runs. The script refuses a changed file and refuses to run twice.

## How the money is counted (same for dev and for the sealed year)

One $100,000 account. Targets decided at a bar close are filled at that close. 10 bps fee per side on
every fill. Every funding settlement charged or received. Marked every hour (the pick is re-run with
5-minute marks). Any fall of 35% from a peak = fail. Costs doubled (20 bps) as a stress.

## Pass rule (each book alone, on the sealed year, at its registered size)

1. Return after fees and funding above 0.
2. Sharpe ratio at least 0.5.
3. Worst fall no deeper than 25%.
4. Return still above 0 with doubled fees.
5. Return still above 0 without its 5 best coins (not one lucky coin).

A book that misses any line is reported as FAILED and is not recommended.

## What I will recommend

- PRIMARY fails → I say so plainly. No market-neutral book is recommended.
- Sleeves that pass are recommended as a blend re-weighted by the same 1/volatility rule. That blend is
  chosen after seeing the year, so its sealed-year number flatters it; the number to trust for a blend is
  the pre-set FUND's.
- Nothing passes → the recommendation is "do not trade any of this", with what was learned.
- Going to paper or to real money is the owner's word only.

## What I already knew about the sealed year (contamination, stated up front)

- 2026 was a crash year: Bitcoin fell roughly half. Anything that is net short, or that follows trends
  with shorts, is helped by that, and I know it.
- The owner's two earlier tournaments (kidze-opus, 6 big coins) already read 2024 → 2026-12-16: trend
  with shorts won, carry / macro / machine learning / buying dips failed. So any trend or timing sleeve
  on the big coins belongs to a family I already know worked in this year. Its pass means less.
- I know nothing about how a cross-sectional order-flow book did in 2026. PRIMARY is built to be
  market-neutral (dev correlation with Bitcoin about -0.1), so the crash itself should neither help nor
  hurt it. That is why it is the clean test.
- One year is short: a real edge with Sharpe 1.5 still loses about 1 year in 15, and a dead strategy
  passes line 1-2 about 3 times in 10. A pass is evidence, not proof.

## Proofs required before any number is read out

- Money rules: `tests/test_engine.py` (13 hand-computed cases, engine = independent reference on 40
  random accounts).
- Look-ahead: every candidate through `fable.checks.validate` (future rows deleted / randomised / x3 /
  ÷3 on every field: targets up to the cut must not move).
- The same file gives the same targets on dev data and on full data for every dev day (checked inside
  `scripts/holdout.py`).
- Independent audit by a reviewer who did not write the code (engine re-derived from scratch, data
  timing re-computed from the raw exchange files). Its findings are fixed before the freeze.

## Kill rules for live or paper (my proposal, not an owner rule)

- The paper desk's own stop: closed for good at 35% below its peak.
- Stop adding money and review if the book is down more than 1.5x its worst dev fall, or if a rolling
  12 months is negative.
- Re-check every quarter: if the last 2 years of the paper record add up to a loss, retire it
  (the video's alpha-decay rule).

## Amendments (2026-12-21, after the research agents and the auditor reported, BEFORE the sealed year was opened)

1. **Pass rule line 5 and a book with few coins.** Line 5 removes a book's 5 best coins. A book that trades
   fewer than 10 coins would fail it whatever it earns (take away both coins of a 2-coin book and only the
   fees are left). For such a book line 5 does not apply: it is judged on lines 1-4 and labelled
   "concentrated". Nothing else in the pass rule changes.
2. **Audit fixes applied before the freeze** (independent auditor, `research/audit/`, no bug in the money
   rules, no look-ahead found): zero-trade candles of dead coins are no longer bars; a coin that has not
   traded for 72 hours charges no funding; the archive's holes of 2022-02-26..28 and 2022-04-01..02 are
   filled from the exchange's own history; the look-ahead test now shocks every coin by its own factor,
   switches bars off and zero flows on, and runs 6 cuts (it catches the 3 planted leaks in `tests/leaks/`).
   The dev numbers were re-run on the fixed data before the freeze; the frozen numbers are in
   `docs/FREEZE.json`.
3. **Extra read-outs added to the sealed-year run** (they do not enter the pass rule): the result with no
   funding at all (the auditor's main worry: a third of the dev profit is funding income), one day late,
   Bitcoin and Ether buy-and-hold over the same window, and any profit or loss that came from positions
   frozen in dead coins (must be about zero).
