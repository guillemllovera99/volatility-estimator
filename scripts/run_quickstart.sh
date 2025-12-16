#!/usr/bin/env bash
set -e

SYMBOL="spy.us"

echo "Fetching prices..."
volest fetch --symbol $SYMBOL

echo "Computing volatility features..."
volest compute-vol --symbol $SYMBOL --input data/raw/prices/${SYMBOL}.csv

echo "Running event studies..."
volest event-study --symbol $SYMBOL --input data/raw/prices/${SYMBOL}.csv --event-type CPI
volest event-study --symbol $SYMBOL --input data/raw/prices/${SYMBOL}.csv --event-type FOMC

echo "Done. Outputs written to data/processed/features/"
