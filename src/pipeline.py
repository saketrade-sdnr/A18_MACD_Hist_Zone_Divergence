from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from zone_features import (
    detect_zone_end_events,
    divergence_sub_area,
    forward_mfe,
    normalized_zone_area,
    zone_duration,
    zone_total_area,
)


def run_pipeline(
    df: pd.DataFrame,
    forward_bars: int = 10,
) -> dict:
    close = df["Close"].values.tolist()
    hist = df["macd_hist"].values.tolist()
    atr = df["atr14"].values.tolist()

    events = detect_zone_end_events(hist, price=close, atr=atr)

    for ev in events:
        idx = ev["idx"]
        direction = -ev["prior_sign"]
        mfe = forward_mfe(close, idx, forward_bars, direction)
        ev["forward_mfe"] = mfe

    return {
        "n_events": len(events),
        "forward_bars": forward_bars,
        "features": {
            "zone_duration": [e["zone_duration"] for e in events],
            "zone_total_area": [e["zone_total_area"] for e in events],
            "normalized_zone_area": [
                e.get("normalized_zone_area", 0.0) for e in events
            ],
            "divergence_sub_area": [e["divergence_sub_area"] for e in events],
        },
        "labels": {
            "forward_mfe": [e["forward_mfe"] for e in events],
            "prior_sign": [e["prior_sign"] for e in events],
        },
        "events_sample": events[:5] if events else [],
    }


def main():
    parser = argparse.ArgumentParser(
        description="A18 MACD Histogram Zone Divergence Pipeline"
    )
    parser.add_argument("--symbol", default="US30", help="Trading symbol")
    parser.add_argument("--timeframe", default="M5", help="Timeframe")
    parser.add_argument(
        "--lookback-days", type=int, default=60, help="Lookback days"
    )
    parser.add_argument(
        "--forward-bars", type=int, default=10, help="Forward MFE window"
    )
    parser.add_argument("--output", help="Save results to JSON file")

    args = parser.parse_args()

    from data_loader import compute_indicators, get_data

    df = get_data(args.symbol, args.timeframe, lookback_days=args.lookback_days)
    if df.empty:
        print("ERROR: No data loaded.")
        sys.exit(1)

    df = compute_indicators(df)
    result = run_pipeline(df, forward_bars=args.forward_bars)

    print(json.dumps(result, indent=2, default=str))

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2, default=str)
        print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
