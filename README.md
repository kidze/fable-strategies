# fable-strategies

Private lab: find tradable edges on crypto perpetual futures from raw data.

Started 2026-12-21. Raw input = 5-minute Binance USDT-perp candles plus any free
public data. Everything here is research on historical data and paper results;
nothing in this repo places orders.

Layout (filled in as the work proceeds):

- `fable/`      engine, data access, metrics (the proven parts)
- `scripts/`    data download and research drivers
- `strategies/` frozen strategy files
- `tests/`      proofs: money formula by hand, look-ahead checks, reference replay
- `docs/`       spec, research log, final report
- `data/`       local only (git-ignored)
