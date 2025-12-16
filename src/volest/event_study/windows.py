from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd


@dataclass(frozen=True)
class EventWindow:
    pre: int = 10    # trading days before event
    post: int = 10   # trading days after event


def _to_datetime_index(idx: Iterable) -> pd.DatetimeIndex:
    if isinstance(idx, pd.DatetimeIndex):
        return idx
    return pd.to_datetime(pd.Index(idx))


def align_events_to_trading_days(
    price_index: pd.DatetimeIndex,
    events: pd.DataFrame,
    *,
    event_date_col: str = "event_date",
) -> pd.DataFrame:
    """
    Map each event date to the nearest *available* trading day in the price index.

    For daily data, the event date might fall on a weekend/holiday.
    We align by taking the next trading day (forward fill in time).
    """
    if event_date_col not in events.columns:
        raise KeyError(f"events missing '{event_date_col}' column")

    px = _to_datetime_index(price_index).sort_values()
    ev = events.copy()
    ev[event_date_col] = pd.to_datetime(ev[event_date_col]).dt.normalize()

    # merge_asof expects sorted values
    ev = ev.sort_values(event_date_col).reset_index(drop=True)

    # create a helper df from the trading index
    trading = pd.DataFrame({"trading_day": px.normalize().unique()}).sort_values("trading_day")

    aligned = pd.merge_asof(
        ev,
        trading,
        left_on=event_date_col,
        right_on="trading_day",
        direction="forward",
        allow_exact_matches=True,
    )

    # if an event is after the last available trading day, trading_day will be NaN
    return aligned


def build_event_windows(
    price_index: pd.DatetimeIndex,
    aligned_events: pd.DataFrame,
    window: EventWindow = EventWindow(),
    *,
    trading_col: str = "trading_day",
) -> pd.DataFrame:
    """
    For each aligned event, produce start/end trading days for slicing returns/vol.

    Output columns:
      window_start, window_end, event_idx
    where event_idx is the integer position in the trading-day index.
    """
    px = _to_datetime_index(price_index).sort_values()
    trading_days = pd.Index(px.normalize().unique())

    if trading_col not in aligned_events.columns:
        raise KeyError(f"aligned_events missing '{trading_col}' column")

    out = aligned_events.copy()
    out[trading_col] = pd.to_datetime(out[trading_col]).dt.normalize()

    # map trading_day to integer index
    idx_map = pd.Series(range(len(trading_days)), index=trading_days)
    out["event_idx"] = out[trading_col].map(idx_map)

    # compute integer start/end
    out["start_idx"] = (out["event_idx"] - window.pre).clip(lower=0)
    out["end_idx"] = (out["event_idx"] + window.post).clip(upper=len(trading_days) - 1)

    # map back to actual trading dates
    out["window_start"] = out["start_idx"].apply(lambda i: trading_days[int(i)] if pd.notna(i) else pd.NaT)
    out["window_end"] = out["end_idx"].apply(lambda i: trading_days[int(i)] if pd.notna(i) else pd.NaT)

    return out
