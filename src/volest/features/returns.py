from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ReturnsConfig:
    """
    Configuration for return computations.
    """
    method: str = "log"          # "log" or "simple"
    price_col: str = "close"     # default column name for price series
    dropna: bool = True


def _validate_price_series(prices: pd.Series) -> pd.Series:
    """
    Validate a single price series: numeric, sorted index, positive prices.
    """
    if not isinstance(prices, pd.Series):
        raise TypeError("prices must be a pandas Series")

    if prices.empty:
        raise ValueError("prices is empty")

    # Ensure index sorted for time series operations
    prices = prices.sort_index()

    # Convert to numeric (coerce bad values to NaN)
    prices = pd.to_numeric(prices, errors="coerce")

    # Prices must be strictly positive for log returns
    if (prices <= 0).any():
        # allow NaNs but not non-positive values
        bad = prices[(prices <= 0) & prices.notna()]
        if not bad.empty:
            raise ValueError("prices contain non-positive values; cannot compute returns safely")

    return prices


def compute_returns(
    prices: pd.Series,
    config: Optional[ReturnsConfig] = None,
    name: str = "ret",
) -> pd.Series:
    """
    Compute returns from a price series.

    Parameters
    ----------
    prices:
        Price series indexed by date/time.
    config:
        ReturnsConfig controlling return type and NA handling.
    name:
        Output series name.

    Returns
    -------
    pd.Series:
        Return series aligned to prices index with the first element NaN.
    """
    cfg = config or ReturnsConfig()
    p = _validate_price_series(prices)

    if cfg.method not in {"log", "simple"}:
        raise ValueError("config.method must be 'log' or 'simple'")

    if cfg.method == "log":
        r = np.log(p).diff()
    else:
        r = p.pct_change()

    r.name = name
    if cfg.dropna:
        r = r.dropna()
    return r


def compute_returns_df(
    df: pd.DataFrame,
    price_col: str = "close",
    method: str = "log",
    dropna: bool = True,
    out_col: str = "ret",
) -> pd.DataFrame:
    """
    Compute returns and return a copy of the input dataframe with an added return column.

    Expects df indexed by date/time.

    Parameters
    ----------
    df:
        DataFrame containing a price column.
    price_col:
        Column name containing prices.
    method:
        "log" or "simple".
    dropna:
        Whether to drop the initial NaN return row.
    out_col:
        Name for the output return column.

    Returns
    -------
    pd.DataFrame:
        Copy of df with returns column added.
    """
    if price_col not in df.columns:
        raise KeyError(f"price_col '{price_col}' not found in dataframe columns: {list(df.columns)}")

    out = df.copy()
    out[out_col] = compute_returns(out[price_col], ReturnsConfig(method=method, dropna=dropna), name=out_col)
    return out
