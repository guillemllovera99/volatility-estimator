from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd
import requests


@dataclass(frozen=True)
class FetchConfig:
    timeout: int = 20
    user_agent: str = "volest/0.1 (+github)"
    cache_dir: Optional[str] = None  # optional local cache (csv)


def _stooq_url(symbol: str) -> str:
    # Stooq uses lower-case symbols in the URL, often with .us for US tickers (e.g., spy.us)
    return f"https://stooq.com/q/d/l/?s={symbol.lower()}&i=d"


def fetch_stooq_daily(symbol: str, cfg: FetchConfig = FetchConfig()) -> pd.DataFrame:
    """
    Fetch daily OHLCV data from Stooq (free, no key).

    Returns a DataFrame indexed by date with columns:
      open, high, low, close, volume

    Notes:
    - Stooq symbols may require suffixes (e.g., 'spy.us', 'eurusd', 'xauusd').
    - We'll keep it explicit in the README/CLI so users know what to pass.
    """
    if not symbol or not isinstance(symbol, str):
        raise ValueError("symbol must be a non-empty string")

    # optional cache: if file exists, load it
    if cfg.cache_dir:
        cache_path = Path(cfg.cache_dir) / f"stooq_{symbol.lower()}.csv"
        if cache_path.exists():
            df = pd.read_csv(cache_path)
            df["date"] = pd.to_datetime(df["date"])
            return _standardize_ohlcv(df)

    headers = {"User-Agent": cfg.user_agent}
    url = _stooq_url(symbol)

    r = requests.get(url, headers=headers, timeout=cfg.timeout)
    r.raise_for_status()

    # Stooq returns CSV with header: Date,Open,High,Low,Close,Volume
    df = pd.read_csv(pd.io.common.StringIO(r.text))
    df.columns = [c.strip().lower() for c in df.columns]
    df = _standardize_ohlcv(df)

    if cfg.cache_dir:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.reset_index().to_csv(cache_path, index=False)

    return df


def _standardize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if "date" not in df.columns:
        raise ValueError("expected a 'date' column from Stooq")
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date")
    df = df.set_index("date")

    # normalize column names we care about
    keep = {}
    for c in ["open", "high", "low", "close", "volume"]:
        if c in df.columns:
            keep[c] = pd.to_numeric(df[c], errors="coerce")
    out = pd.DataFrame(keep, index=df.index)

    if out.empty or "close" not in out.columns:
        raise ValueError("failed to load close prices from fetched data")

    return out


def save_prices(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
    return path
