#!/usr/bin/env python3
"""
Run full A18 univariate test analysis.

Usage:
    python scripts/run_analysis.py --symbol US30 --timeframe M5 --forward-bars 10
    python scripts/run_analysis.py --symbol US30 --timeframe M5 --sweep
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from data_loader import compute_indicators, get_data
from pipeline import run_pipeline
from univariate_test import (
    baseline_binary_signal,
    baseline_zone_duration,
    controlled_contribution_test,
    run_all_tests,
)
from zone_features import detect_zone_end_events, forward_mfe


def run_analysis(
    symbol: str,
    timeframe: str,
    lookback_days: int,
    forward_bars: int,
) -> dict:
    df = get_data(symbol, timeframe, lookback_days=lookback_days)
    if df.empty:
        print("ERROR: No data loaded.")
        sys.exit(1)

    df = compute_indicators(df)
    close = df["Close"].values.tolist()
    hist = df["macd_hist"].values.tolist()
    atr = df["atr14"].values.tolist()

    events = detect_zone_end_events(hist, price=close, atr=atr)
    for ev in events:
        idx = ev["idx"]
        direction = -ev["prior_sign"]
        ev["forward_mfe"] = forward_mfe(close, idx, forward_bars, direction)

    print(f"\nTotal zone-end events: {len(events)}")
    print(f"Forward MFE window: {forward_bars} bars")

    baseline_all = baseline_binary_signal(events)
    print(f"\n--- BASELINE A: Binary Zone-End Signal ---")
    print(f"  Mean MFE: {baseline_all['mean_mfe']:.4f}")
    print(f"  Std MFE:  {baseline_all['std_mfe']:.4f}")
    print(f"  N events: {baseline_all['n_events']}")

    baseline_dur = baseline_zone_duration(events)
    print(f"\n--- BASELINE B: Zone Duration Only ---")
    for k in ["q1_mean", "q2_mean", "q3_mean", "q4_mean", "q4_vs_q1_t_stat", "q4_vs_q1_p_value", "monotonic_trend"]:
        print(f"  {k}: {baseline_dur.get(k, baseline_dur.get('error', 'N/A'))}")

    feature_results = run_all_tests(events)
    print(f"\n--- FEATURE UNIVARIATE TESTS ---")
    for fk, res in feature_results.items():
        if "error" in res:
            print(f"  {fk}: ERROR - {res['error']}")
            continue
        print(f"\n  [{fk}]")
        print(f"    Q1 mean: {res['q1_mean']:.4f}")
        print(f"    Q2 mean: {res['q2_mean']:.4f}")
        print(f"    Q3 mean: {res['q3_mean']:.4f}")
        print(f"    Q4 mean: {res['q4_mean']:.4f}")
        print(f"    Q4 vs Q1 t-stat: {res['q4_vs_q1_t_stat']:.4f}")
        print(f"    Q4 vs Q1 p-value: {res['q4_vs_q1_p_value']:.4f}")
        print(f"    Monotonic: {res['monotonic_trend']}")
        print(f"    N: {res['n_events']}")

    print(f"\n--- CONTROLLED CONTRIBUTION TEST ---")
    if "normalized_zone_area" in feature_results and "divergence_sub_area" in feature_results:
        for ctrl_feat, test_feat in [
            ("divergence_sub_area", "normalized_zone_area"),
            ("normalized_zone_area", "divergence_sub_area"),
        ]:
            for cq in range(4):
                ctrl_res = controlled_contribution_test(
                    events, ctrl_feat, test_feat,
                    control_quartile=cq,
                )
                if "error" in ctrl_res:
                    continue
                print(f"\n  Control={ctrl_feat} (Q{cq+1}), Test={test_feat}:")
                print(f"    N={ctrl_res['n_samples']}")
                print(f"    Q1={ctrl_res['q1_mean']:.4f} Q2={ctrl_res['q2_mean']:.4f} "
                      f"Q3={ctrl_res['q3_mean']:.4f} Q4={ctrl_res['q4_mean']:.4f}")

    result = {
        "symbol": symbol,
        "timeframe": timeframe,
        "lookback_days": lookback_days,
        "forward_bars": forward_bars,
        "n_events": len(events),
        "baseline_binary": baseline_all,
        "baseline_zone_duration": baseline_dur,
        "feature_tests": {fk: res for fk, res in feature_results.items()},
        "date_range": [str(df.index[0]), str(df.index[-1])],
    }

    return result


def sweep_forward_window(
    symbol: str,
    timeframe: str,
    lookback_days: int,
    windows: list[int] | None = None,
) -> dict:
    if windows is None:
        windows = [5, 10, 20, 30, 50]

    results = {}
    for n in windows:
        print(f"\n{'=' * 60}")
        print(f"Sweeping forward_bars = {n}")
        print("=" * 60)
        results[str(n)] = run_analysis(symbol, timeframe, lookback_days, n)

    return results


def main():
    parser = argparse.ArgumentParser(
        description="A18 MACD Hist Zone Divergence Univariate Test"
    )
    parser.add_argument("--symbol", default="US30")
    parser.add_argument("--timeframe", default="M5")
    parser.add_argument("--lookback-days", type=int, default=90)
    parser.add_argument("--forward-bars", type=int, default=10)
    parser.add_argument("--sweep", action="store_true",
                        help="Sweep multiple forward MFE windows")
    parser.add_argument("--output")

    args = parser.parse_args()

    if args.sweep:
        result = sweep_forward_window(
            args.symbol, args.timeframe, args.lookback_days,
        )
    else:
        result = run_analysis(
            args.symbol, args.timeframe, args.lookback_days, args.forward_bars,
        )

    print(f"\n{'=' * 60}")
    print("RAW RESULT (JSON):")
    print(json.dumps(result, indent=2, default=str))

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2, default=str)
        print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
