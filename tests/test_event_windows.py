import pandas as pd

from volest.event_study.windows import EventWindow, align_events_to_trading_days, build_event_windows


def test_align_events_forward_to_next_trading_day():
    px = pd.bdate_range("2019-01-01", "2019-01-31")  # business days
    # pick a Saturday -> should align to next Monday (2019-01-07)
    events = pd.DataFrame(
        {
            "event_type": ["CPI"],
            "region": ["US"],
            "event_date": ["2019-01-05"],
            "description": ["test"],
            "source": ["unit"],
        }
    )

    aligned = align_events_to_trading_days(px, events)
    assert pd.to_datetime(aligned.loc[0, "trading_day"]).normalize() == pd.Timestamp("2019-01-07")


def test_build_event_windows_stays_in_bounds():
    px = pd.bdate_range("2019-01-01", "2019-01-31")
    events = pd.DataFrame(
        {
            "event_type": ["CPI"],
            "region": ["US"],
            "event_date": ["2019-01-02"],
            "description": ["test"],
            "source": ["unit"],
        }
    )
    aligned = align_events_to_trading_days(px, events)
    w = build_event_windows(px, aligned, EventWindow(pre=10, post=10))

    # start should clamp to first trading day
    assert w.loc[0, "window_start"] == px.normalize().unique()[0]
    # end should be within the last trading day
    assert w.loc[0, "window_end"] <= px.normalize().unique()[-1]
