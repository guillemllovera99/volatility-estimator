# Volatility Estimator (volest)

A small, reproducible tool to compute and compare multiple **realized volatility** measures on the same asset, and quantify how volatility changes **around scheduled macro events** (e.g., CPI releases, FOMC meetings).

This is intentionally a **risk / time-series analytics tool** (not an alpha strategy).

## What it does

### Volatility measures (daily data)
- Computes **log returns**
- Rolling historical volatility (annualized) with configurable windows (default: 20 / 60 / 120 trading days)
- **EWMA volatility** (RiskMetrics-style) to react faster to recent shocks
- Optional realized-vol proxy via sqrt(sum of squared returns) (included as a helper)

### Event-aware volatility (event study)
- Aligns event dates to the nearest available **trading day**
- Builds event windows in trading days (e.g. `[-10, +10]`)
- Computes:
  - pre-event vs post-event annualized volatility
  - volatility ratio (post / pre)
  - max drawdown over the full window

## Data

### Prices
Prices are fetched from **Stooq** (free, no API key). For US ETFs, symbols often look like `spy.us`.

### Event calendar
A small reproducible macro event calendar is committed to:
- `data/external/events_macro.csv`

For the MVP it includes US **CPI** and **FOMC** dates (2019). Extendable.

## Install

From the repo root:

```bash
python -m pip install -e .

