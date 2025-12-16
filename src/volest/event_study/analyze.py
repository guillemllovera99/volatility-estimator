from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

from volest.data.load_events import load_events_csv
from volest.event_study.metrics import EventMetricsConfig, compute_event_metrics
from volest.event_study.windows import EventWindow, align_events_to_trading_days, build_event_windows


@dataclass(frozen=True)
class EventStudyConfig:
    pre: int = 10
    post: int = 10
    annualization_factor: int = 252


def run_event_study(
    returns: pd.Series,
    events: pd.DataFrame,
    *,
    pre: int = 10,
    post: int = 10,
    annualization_factor: int = 252,
) -> pd.DataFrame:
    """
    End-to-end event study on a returns series.

    returns: pd.Series indexed by date (daily)
    events:  DataFrame with at least event_date + metadata columns

    Output: event-level table with vol_pre/vol_post/vol_ratio/dd_full.
    """
    px_index = pd.to_datetime(returns.index)
    aligned = align_events_to_trading_days(px_index, events)
    windows = build_event_windows(px_index, aligned, EventWindow(pre=pre, post=post))
    metrics = compute_event_metrics(
        returns,
        windows,
        EventMetricsConfig(pre=pre, post=post, annualization_factor=annualization_factor),
    )
    return metrics


def run_event_study_from_csv(
    returns: pd.Series,
    events_csv: str | Path,
    *,
    pre: int = 10,
    post: int = 10,
    annualization_factor: int = 252,
) -> pd.DataFrame:
    events = load_events_csv(events_csv)
    return run_event_study(
        returns,
        events,
        pre=pre,
        post=post,
        annualization_factor=annualization_factor,
    )


def save_event_study(
    df: pd.DataFrame,
    out_path: str | Path,
    *,
    index: bool = False,
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=index)
    return out_path
