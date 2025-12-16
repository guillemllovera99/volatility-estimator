from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class EventMetricsConfig:
    pre: int = 10
    post: int = 10
    annualization_factor: int = 252


def _annualized_std(x: pd.Series, annualization_factor: int) -> float:
    x = pd.to_numeric(x, errors="coerce").dropna()
    if len(x) < 2:
        return float("nan")
    return float(x.std(ddof=1) * np.sqrt(annualization_factor))


def _max_drawdown_from_returns(r: pd.Series) -> float:
    """
    Max drawdown on a simple equity curve built from returns.
    Returns drawdown as a negative number (e.g. -0.12).
    """
    r = pd.to_numeric(r, errors="coerce").dropna()
    if r.empty:
        return float("nan")
    eq = (1.0 + r).cumprod()
    peak = eq.cummax()
    dd = (eq / peak) - 1.0
    return float(dd.min())


def compute_event_metrics(
    returns: pd.Series,
    events_with_windows: pd.DataFrame,
    cfg: EventMetricsConfig = EventMetricsConfig(),
    *,
    event_date_col: str = "event_date",
    trading_day_col: str = "trading_day",
    start_col: str = "window_start",
    end_col: str = "window_end",
) -> pd.DataFrame:
    """
    Compute pre/post-event metrics for each event.

    We define:
    - pre window: [event_idx - pre, event_idx - 1]
    - post window: [event_idx + 1, event_idx + post]
    - full window: [window_start, window_end]

    Metrics:
    - vol_pre, vol_post (annualized std of returns)
    - vol_ratio (post / pre)
    - dd_full (max drawdown over full window)
    """
    r = returns.sort_index()
    r.index = pd.to_datetime(r.index).normalize()

    out_rows = []
    for _, row in events_with_windows.iterrows():
        ev_day = pd.to_datetime(row.get(trading_day_col, row.get(event_date_col))).normalize()
        w0 = pd.to_datetime(row[start_col]).normalize() if pd.notna(row.get(start_col)) else pd.NaT
        w1 = pd.to_datetime(row[end_col]).normalize() if pd.notna(row.get(end_col)) else pd.NaT

        if pd.isna(ev_day) or pd.isna(w0) or pd.isna(w1):
            continue

        # slice full window
        r_full = r.loc[w0:w1]

        # pre/post slices around the event day (exclude event day itself)
        pre_start = ev_day - pd.tseries.offsets.BDay(cfg.pre)
        pre_end = ev_day - pd.tseries.offsets.BDay(1)
        post_start = ev_day + pd.tseries.offsets.BDay(1)
        post_end = ev_day + pd.tseries.offsets.BDay(cfg.post)

        r_pre = r.loc[pre_start:pre_end]
        r_post = r.loc[post_start:post_end]

        vol_pre = _annualized_std(r_pre, cfg.annualization_factor)
        vol_post = _annualized_std(r_post, cfg.annualization_factor)
        dd_full = _max_drawdown_from_returns(r_full)

        vol_ratio = float("nan")
        if np.isfinite(vol_pre) and vol_pre > 0 and np.isfinite(vol_post):
            vol_ratio = vol_post / vol_pre

        out = dict(row)
        out.update(
            {
                "vol_pre": vol_pre,
                "vol_post": vol_post,
                "vol_ratio": vol_ratio,
                "dd_full": dd_full,
                "n_pre": int(r_pre.dropna().shape[0]),
                "n_post": int(r_post.dropna().shape[0]),
                "n_full": int(r_full.dropna().shape[0]),
            }
        )
        out_rows.append(out)

    return pd.DataFrame(out_rows)
