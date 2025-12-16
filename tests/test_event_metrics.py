import numpy as np
import pandas as pd

from volest.event_study.metrics import compute_event_metrics, EventMetricsConfig
from volest.event_study.windows import EventWindow, align_events_to_trading_days, build_event_windows


def test_event_metrics_columns_present():
    px = pd.bdate_range("2019-01-01", "2019-03-31")
    r = pd.Series(np.random.randn(len(px)) / 100, index=px)

    events = pd.DataFrame(
        {
            "event_type": ["CPI"],
            "region": ["US"],
            "event_date": ["2019-02-09"],  # weekend -> aligns forward
            "description": ["test"],
            "source": ["unit"],
        }
    )

    aligned = align_events_to_trading_days(px, events)
    w = build_event_windows(px, aligned, EventWindow(pre=5, post=5))

    m = compute_event_metrics(r, w, EventMetricsConfig(pre=5, post=5))
    assert not m.empty
    for c in ["vol_pre", "vol_post", "vol_ratio", "dd_full", "n_pre", "n_post", "n_full"]:
        assert c in m.columns


def test_drawdown_is_non_positive():
    px = pd.bdate_range("2019-01-01", "2019-02-28")
    # constant positive returns -> drawdown should be 0
    r = pd.Series(0.001, index=px)

    events = pd.DataFrame(
        {
            "event_type": ["FOMC"],
            "region": ["US"],
            "event_date": ["2019-01-30"],
            "description": ["test"],
            "source": ["unit"],
        }
    )

    aligned = align_events_to_trading_days(px, events)
    w = build_event_windows(px, aligned, EventWindow(pre=5, post=5))

    m = compute_event_metrics(r, w, EventMetricsConfig(pre=5, post=5))
    dd = float(m.loc[0, "dd_full"])
    assert dd <= 0.0
