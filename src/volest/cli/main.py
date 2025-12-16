from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from volest.data.fetch_prices import fetch_stooq_daily, save_prices
from volest.data.load_events import load_default_events
from volest.event_study.analyze import run_event_study, save_event_study
from volest.features.returns import compute_returns
from volest.features.volatility import ewma_volatility, rolling_volatility


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def cmd_fetch(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    _ensure_dir(out_dir)

    df = fetch_stooq_daily(args.symbol)
    out_path = out_dir / f"{args.symbol.lower()}.csv"
    save_prices(df, out_path)

    print(f"saved: {out_path}")
    return 0


def cmd_compute_vol(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    if not in_path.exists():
        raise FileNotFoundError(f"input CSV not found: {in_path}")

    df = pd.read_csv(in_path, parse_dates=["date"], index_col="date")
    r = compute_returns(df["close"], name="ret")

    windows = tuple(int(w) for w in args.windows)
    vol_roll = rolling_volatility(r, windows=windows)
    vol_ewma = ewma_volatility(r, lam=args.ewma_lambda)

    out = pd.concat([df[["close"]], r, vol_roll, vol_ewma], axis=1)

    out_dir = Path(args.out_dir)
    _ensure_dir(out_dir)
    out_path = out_dir / f"{args.symbol.lower()}_vol.csv"
    out.to_csv(out_path)

    print(f"saved: {out_path}")
    return 0


def cmd_event_study(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    if not in_path.exists():
        raise FileNotFoundError(f"input CSV not found: {in_path}")

    df = pd.read_csv(in_path, parse_dates=["date"], index_col="date")
    r = compute_returns(df["close"], name="ret")

    events = load_default_events()
    if args.event_type:
        events = events[events["event_type"] == args.event_type.upper()].reset_index(drop=True)

    out = run_event_study(r, events, pre=args.pre, post=args.post)

    out_dir = Path(args.out_dir)
    _ensure_dir(out_dir)
    suffix = args.event_type.lower() if args.event_type else "all"
    out_path = out_dir / f"{args.symbol.lower()}_event_study_{suffix}.csv"
    save_event_study(out, out_path)

    print(f"saved: {out_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="volest", description="Volatility estimators + event-aware risk metrics.")
    sub = p.add_subparsers(dest="cmd", required=True)

    # fetch
    f = sub.add_parser("fetch", help="Fetch daily OHLCV from Stooq and save CSV.")
    f.add_argument("--symbol", required=True, help="Stooq symbol, e.g. spy.us")
    f.add_argument("--out-dir", default="data/raw/prices", help="Output directory for CSV")
    f.set_defaults(func=cmd_fetch)

    # compute-vol
    c = sub.add_parser("compute-vol", help="Compute returns + rolling/EWMA volatility from a saved price CSV.")
    c.add_argument("--symbol", required=True, help="Symbol label used in output filenames (e.g. spy.us)")
    c.add_argument("--input", required=True, help="Input CSV path produced by volest fetch")
    c.add_argument("--out-dir", default="data/processed/features", help="Output directory for features CSV")
    c.add_argument("--windows", nargs="+", default=["20", "60", "120"], help="Rolling windows (days)")
    c.add_argument("--ewma-lambda", type=float, default=0.94, help="EWMA decay factor (0,1)")
    c.set_defaults(func=cmd_compute_vol)

    # event-study
    e = sub.add_parser("event-study", help="Run event study around macro events using the repo calendar.")
    e.add_argument("--symbol", required=True, help="Symbol label used in output filenames (e.g. spy.us)")
    e.add_argument("--input", required=True, help="Input CSV path produced by volest fetch")
    e.add_argument("--out-dir", default="data/processed/features", help="Output directory for event study CSV")
    e.add_argument("--event-type", default=None, help="Filter events (e.g. CPI or FOMC). Default: all.")
    e.add_argument("--pre", type=int, default=10, help="Trading days before event")
    e.add_argument("--post", type=int, default=10, help="Trading days after event")
    e.set_defaults(func=cmd_event_study)

    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
