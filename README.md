# fable-strategies

Lab: find tradable edges on crypto perpetual futures from raw data.

> **Status: retired on 21 December 2026. Research only: nothing here was ever traded, with real money or on paper.**
>
> **Found: no strategy.** The main bet, coins ranked by order flow and funding, long against short, made 24.0% in a sealed last year (worst drop 15.4%, Calmar 1.56), but failed the marks written beforehand: two coins made the whole profit.
> The second bet lost 3.8%. A small trend rule passed its marks with +9.0% (worst drop 8.6%, Calmar 1.04) and was too thin to use: filled one day late it made 2.4%.

The full results are in `results/report/index.html` and `results/holdout/`. The data was local only and is deleted, so the scripts do not run as published.

Started 2026-12-20. Raw input = 5-minute Binance USDT-perp candles plus any free
public data. Everything here is research on historical data and paper results;
nothing in this repo places orders.

Layout (filled in as the work proceeds):

- `fable/`      engine, data access, metrics (the proven parts)
- `scripts/`    data download and research drivers
- `strategies/` frozen strategy files
- `tests/`      proofs: money formula by hand, look-ahead checks, reference replay
- `docs/`       spec, research log, final report
- `data/`       local only (git-ignored)
