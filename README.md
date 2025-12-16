# Volatility Estimator (volest)

A small, reproducible tool to compute and compare multiple **realized volatility** measures on the same asset, and to quantify how volatility changes **around scheduled macro events** (e.g., CPI releases, central bank meetings).

This repository is intentionally positioned as a **risk / time-series analytics tool** (not an alpha/trading strategy).

## What it does

### Volatility measures (daily data)
- Log returns
- Rolling historical volatility (annualized) with configurable windows (default: 20 / 60 / 120 trading days)
- EWMA volatility (RiskMetrics-style, configurable lambda)

### Event-aware volatility (event study)
- Define an event window in trading days, e.g. `[-10, +10]`
- Compare pre-event vs post-event realized volatility
- Measure volatility jump size and how quickly volatility decays after the event
- Run the same event study across multiple assets to compare which markets price information fastest

## Data
### Prices
By default, prices are fetched from **Stooq** (free, no API key). Daily adjusted close is used where available.

### Event calendar
A small reproducible macro event calendar is kept in:
- `data/external/events_macro.csv`

This avoids fragile scraping and keeps results reproducible.

## Install

Create and activate a Python environment (venv/conda both work), then:

```bash
pip install -e ".[dev]"

