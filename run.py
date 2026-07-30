#!/usr/bin/env python3
"""A18 MACD Histogram Zone Divergence — Walk-Forward Validation"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from data_loader import compute_indicators, get_data
from strategy import run_divergence_strategy


PERIODS = [5, 8, 10]


def run_backtest(
    df: pd.DataFrame,
    sl_atr: float = 2.0,
    tp_atr: float = 6.0,
    min_divergence_bars: int = 1,
    min_zone_duration: int = 5,
    min_cumulative_div_area: float = 0.0,
    max_duration: int = 999,
) -> dict:
    return run_divergence_strategy(
        df,
        sl_atr=sl_atr,
        tp_atr=tp_atr,
        max_bars_held=50,
        min_divergence_bars=min_divergence_bars,
        min_zone_duration=min_zone_duration,
        min_cumulative_div_area=min_cumulative_div_area,
        max_duration=max_duration,
    )


def compute_metrics(r: dict) -> dict:
    pnls = np.array([t["pnl"] for t in r["trades"]]) if r["trades"] else np.array([])
    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]
    n = len(pnls)
    wr = len(wins) / n if n > 0 else 0
    pf = abs(wins.sum() / losses.sum()) if len(losses) > 0 and losses.sum() != 0 else (float("inf") if len(wins) > 0 else 0)
    total = float(pnls.sum()) if n > 0 else 0
    eq = np.cumsum(pnls) if n > 0 else np.array([])
    pk = np.maximum.accumulate(eq) if len(eq) > 0 else np.array([])
    dd = float((pk - eq).max()) if len(eq) > 0 else 0
    aw = float(wins.mean()) if len(wins) > 0 else 0
    al = float(losses.mean()) if len(losses) > 0 else 0
    sharpe = float(pnls.mean() / pnls.std(ddof=1) * np.sqrt(252 * 288)) if n > 1 and pnls.std() > 0 else 0
    return {
        "n": n,
        "wr": wr,
        "wr_pct": wr * 100,
        "pf": pf,
        "total_pnl_pts": total,
        "max_dd_pts": dd,
        "avg_win": aw,
        "avg_loss": al,
        "sharpe": sharpe,
    }


def period_stability(df: pd.DataFrame, times: pd.DatetimeIndex, sl_atr: float,
                     tp_atr: float, min_div_bars: int, min_zone_dur: int,
                     min_cum_div_area: float = 0.0, max_dur: int = 999):
    print("=" * 72)
    print("  FIXED-PARAMETER PERIOD STABILITY")
    print("=" * 72)
    print(f"\n  {'Year':<6}{'N':>5}{'WR%':>8}{'PF':>7}{'PnL':>12}{'MaxDD':>10}{'Sharpe':>8}")
    print(f"  {'-' * 60}")

    years = sorted(set(times.year))
    yearly_results = {}
    for year in years:
        mask = times.year == year
        if mask.sum() < 100:
            continue
        df_y = df.loc[mask]
        r = run_backtest(df_y, sl_atr, tp_atr, min_div_bars, min_zone_dur, min_cum_div_area, max_dur)
        m = compute_metrics(r)
        yearly_results[year] = m
        print(f"  {year:<6}{m['n']:>5}{m['wr_pct']:>7.1f}%{m['pf']:>6.2f}"
              f"{m['total_pnl_pts']:>+12,.0f}{m['max_dd_pts']:>10,.0f}{m['sharpe']:>8.2f}")

    n_pos = sum(1 for m in yearly_results.values() if m["total_pnl_pts"] > 0)
    n_yr = len(yearly_results)
    print(f"\n  Profitable years: {n_pos}/{n_yr}")

    # Expanding window
    print(f"\n  Expanding Window:")
    print(f"  {'Window':<16}{'N':>5}{'WR%':>8}{'PF':>7}{'PnL':>12}{'MaxDD':>10}{'Sharpe':>8}")
    print(f"  {'-' * 66}")
    for i in range(1, len(years)):
        y_test = years[i]
        mask_train = times.year < y_test
        mask_test = times.year == y_test
        if mask_test.sum() < 100:
            continue

        r_test = run_backtest(df.loc[mask_test], sl_atr, tp_atr, min_div_bars, min_zone_dur, min_cum_div_area, max_dur)
        m = compute_metrics(r_test)
        label = f"{years[0]}-{y_test - 1} -> {y_test}"
        print(f"  {label:<22}{m['n']:>5}{m['wr_pct']:>7.1f}%{m['pf']:>6.2f}"
              f"{m['total_pnl_pts']:>+12,.0f}{m['max_dd_pts']:>10,.0f}{m['sharpe']:>8.2f}")
    print()


def main():
    parser = argparse.ArgumentParser(description="A18 Divergence Strategy — WFV")
    parser.add_argument("--sl", type=float, default=2.0)
    parser.add_argument("--tp", type=float, default=6.0)
    parser.add_argument("--div-bars", type=int, default=2)
    parser.add_argument("--min-dur", type=int, default=5)
    parser.add_argument("--min-cum-div", type=float, default=0.0)
    parser.add_argument("--max-dur", type=int, default=999)
    parser.add_argument("--wf", "--walkforward", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args()

    print("A18 MACD Histogram Divergence — Walk-Forward Validation")
    print("=" * 72)
    print(f"  Params: SL={args.sl}ATR  TP={args.tp}ATR  "
          f"minDivBars={args.div_bars}  minZoneDur={args.min_dur}  "
          f"minCumDiv={args.min_cum_div}  maxDur={args.max_dur}")

    df = get_data("US30", "M5")
    df = compute_indicators(df)
    times = df.index
    print(f"  Data:   {len(df):,} bars  {times[0]} -> {times[-1]}")

    r = run_backtest(df, sl_atr=args.sl, tp_atr=args.tp,
                     min_divergence_bars=args.div_bars,
                     min_zone_duration=args.min_dur,
                     min_cumulative_div_area=args.min_cum_div,
                     max_duration=args.max_dur)
    m = compute_metrics(r)

    print(f"\n  Full sample: {m['n']} trades  WR={m['wr_pct']:.1f}%  "
          f"PF={m['pf']:.2f}  PnL={m['total_pnl_pts']:+,.0f}pts  "
          f"DD={m['max_dd_pts']:,.0f}pts  Sharpe={m['sharpe']:.2f}")

    if args.wf:
        period_stability(df, times, args.sl, args.tp, args.div_bars, args.min_dur,
                         args.min_cum_div, args.max_dur)

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(exist_ok=True)
        result = {
            "config": {"sl_atr": args.sl, "tp_atr": args.tp,
                       "min_divergence_bars": args.div_bars,
                       "min_zone_duration": args.min_dur},
            "data": {"n_bars": len(df), "start": str(times[0]), "end": str(times[-1])},
            "full_sample": m,
            "trades_sample": r["trades"][:20] if r["trades"] else [],
        }
        with open(out, "w") as f:
            json.dump(result, f, indent=2, default=str)
        print(f"\nSaved: {out}")

    print("\nDone.")


if __name__ == "__main__":
    main()
