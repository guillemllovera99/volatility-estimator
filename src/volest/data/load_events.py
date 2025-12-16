from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd


REQUIRED_COLS = ["event_type", "region", "event_date", "description", "source"]


def load_events_csv(path: str | Path, *, tz: Optional[str] = None) -> pd.DataFrame:
    """
    Load a macro event calendar CSV.

    Expected columns:
      event_type, region, event_date, description, source

    Notes:
    - We keep this simple and reproducible: a small committed calendar is enough for an MVP.
    - Times can be added later if you decide to move to intraday windows.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"events file not found: {p}")

    df = pd.read_csv(p)
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"events CSV missing required columns: {missing}")

    # Parse dates; keep them as normalized (midnight) timestamps
    df["event_date"] = pd.to_datetime(df["event_date"], errors="coerce").dt.normalize()
    if df["event_date"].isna().any():
        bad_rows = df[df["event_date"].isna()]
        raise ValueError(f"some event_date values could not be parsed:\n{bad_rows}")

    if tz is not None:
        # only localize if naive; normalize keeps it naive by default
        df["event_date"] = df["event_date"].dt.tz_localize(tz)

    # light hygiene
    df["event_type"] = df["event_type"].astype(str).str.strip().str.upper()
    df["region"] = df["region"].astype(str).str.strip().str.upper()

    # stable ordering
    df = df.sort_values(["event_type", "event_date"]).reset_index(drop=True)
    return df


def load_default_events() -> pd.DataFrame:
    """
    Convenience loader for the repo's default calendar.
    """
    default_path = Path(__file__).resolve().parents[3] / "data" / "external" / "events_macro.csv"
    return load_events_csv(default_path)
