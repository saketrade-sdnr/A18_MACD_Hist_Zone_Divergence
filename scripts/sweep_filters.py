#!/usr/bin/env python3
"""Sweep divergence entry filters to reduce trade frequency."""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from data_loader import compute_indicators, get_data
from strategy import run_divergence_strategy


def main():
    df = get_data("US30", "M5")
    df = compute_indicators(df)
    print(f"Data: {len(df):,} bars")

    configs = [
        # (min_div_bars, min_cum_div_area, max_dur, label)
        (1, 0.0, 999, "baseline"),
        (2, 0.0, 999, "divBars2"),
        (3, 0.0, 999, "divBars3"),
        (5, 0.0, 999, "divBars5"),
        (1, 0.5, 999, "cumDiv0.5"),
        (1, 1.0, 999, "cumDiv1.0"),
        (1, 2.0, 999, "cumDiv2.0"),
        (1, 5.0, 999, "cumDiv5.0"),
        (1, 0.0, 8, "maxDur8"),
        (1, 0.0, 12, "maxDur12"),
        (2, 0.5, 999, "div2_cum0.5"),
        (2, 1.0, 999, "div2_cum1"),
        (3, 1.0, 999, "div3_cum1"),
        (2, 0.5, 12, "div2_cum0.5_max12"),
        (3, 1.0, 12, "div3_cum1_max12"),
    ]

    results = {}
    for b, cum, md, label in configs:
        r = run_divergence_strategy(
            df, sl_atr=2.0, tp_atr=6.0,
            min_divergence_bars=b,
            min_cumulative_div_area=cum,
            max_duration=md,
            min_zone_duration=5,
        )
        n = r["n_trades"]
        yr = n / 9.2
        pf = r["profit_factor"]
        pnl = r["total_pnl"]
        wr = r["win_rate"]
        sharpe = r["sharpe"]
        dd = r["max_dd"]
        results[label] = {
            "div_bars": b, "cum_div": cum, "max_dur": md,
            "trades": n, "trades_per_yr": round(yr, 0),
            "wr": f"{wr:.1%}", "pf": round(pf, 2),
            "pnl": round(pnl, 0), "dd": round(dd, 0),
            "sharpe": round(sharpe, 2),
        }
        print(f"{label:<25} trades={n:>6} ({yr:>5.0f}/yr)  "
              f"WR={wr:.1%}  PF={pf:.2f}  PnL={pnl:>+8,.0f}  DD={dd:>6,.0f}  Sharpe={sharpe:.2f}")

    out = Path(__file__).resolve().parent.parent / "results" / "filter_sweep.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
