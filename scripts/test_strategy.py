#!/usr/bin/env python3
"""Backtest A18 Zone Divergence Strategy."""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from data_loader import compute_indicators, get_data
from strategy import format_results, run_strategy


def main():
    print("Loading US30 M5 data...")
    df = get_data("US30", "M5")
    df = compute_indicators(df)
    print(f"Loaded {len(df):,} bars | {df.index[0]} to {df.index[-1]}")

    configs = [
        {"sl_atr": 1.5, "tp_atr": 3.0, "max_duration": 8, "min_total_area": 0.0, "min_divergence_sub_area": 0.0, "min_zone_duration": 3},
        {"sl_atr": 1.5, "tp_atr": 4.0, "max_duration": 8, "min_total_area": 0.0, "min_divergence_sub_area": 0.0, "min_zone_duration": 3},
        {"sl_atr": 1.5, "tp_atr": 5.0, "max_duration": 8, "min_total_area": 0.0, "min_divergence_sub_area": 0.0, "min_zone_duration": 3},
        {"sl_atr": 2.0, "tp_atr": 6.0, "max_duration": 8, "min_total_area": 0.0, "min_divergence_sub_area": 0.0, "min_zone_duration": 3},
        {"sl_atr": 1.5, "tp_atr": 4.0, "max_duration": 12, "min_total_area": 5.0, "min_divergence_sub_area": 0.2, "min_zone_duration": 3},
        {"sl_atr": 1.5, "tp_atr": 4.0, "max_duration": 12, "min_total_area": 0.0, "min_divergence_sub_area": 0.5, "min_zone_duration": 3},
        {"sl_atr": 1.5, "tp_atr": 4.0, "max_duration": 6, "min_total_area": 0.0, "min_divergence_sub_area": 0.0, "min_zone_duration": 3},
        {"sl_atr": 1.0, "tp_atr": 3.0, "max_duration": 8, "min_total_area": 0.0, "min_divergence_sub_area": 0.0, "min_zone_duration": 3},
    ]

    results = {}
    for cfg in configs:
        label = (f"SL={cfg['sl_atr']}TP={cfg['tp_atr']}_"
                 f"dur<={cfg['max_duration']}_"
                 f"area>={cfg['min_total_area']}_"
                 f"div>={cfg['min_divergence_sub_area']}")
        print(f"\n{'#'*60}")
        print(f"Config: {label}")
        print(f"{'#'*60}")
        r = run_strategy(df, **cfg)
        print(format_results(r))
        results[label] = {
            "n_trades": r["n_trades"],
            "total_pnl": round(r["total_pnl"], 2),
            "win_rate": round(r["win_rate"], 4),
            "profit_factor": round(r["profit_factor"], 2),
            "avg_win": round(r["avg_win"], 2),
            "avg_loss": round(r["avg_loss"], 2),
            "max_dd": round(r["max_dd"], 2),
            "sharpe": round(r["sharpe"], 2),
            "sl_atr": r["sl_atr"],
            "tp_atr": r["tp_atr"],
            "max_duration": r["max_duration"],
            "min_total_area": r["min_total_area"],
            "min_divergence_sub_area": r["min_divergence_sub_area"],
        }

    out = Path(__file__).resolve().parent.parent / "results" / "strategy_results.json"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out}")

    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"{'Config':<55} {'Trades':>7} {'WR':>7} {'PF':>7} {'PnL':>10} {'DD':>8} {'Sharpe':>7}")
    print("-" * 101)
    for label, r in sorted(results.items(), key=lambda x: x[1]["profit_factor"], reverse=True):
        pf = f"{r['profit_factor']:.2f}" if r['profit_factor'] < 99 else "INF"
        print(f"{label:<55} {r['n_trades']:>7} {r['win_rate']:>6.1%} {pf:>7} {r['total_pnl']:>+10,.0f} {r['max_dd']:>8,.0f} {r['sharpe']:>7.2f}")
    print("=" * 101)


if __name__ == "__main__":
    main()
