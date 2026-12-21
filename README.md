# fable-strategies

Lab: find tradable edges on crypto perpetual futures from raw data.

**Status: retired on 2026-12-21. Never traded, on paper or with real money.** The main
strategy failed its pre-registered test on the sealed final year; see
`results/report/index.html` and `results/holdout/`. The data was local only and is deleted,
so the scripts do not run as published.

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
