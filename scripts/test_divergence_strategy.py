#!/usr/bin/env python3
"""Backtest A18 Fast Divergence Entry Strategy."""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from data_loader import compute_indicators, get_data
from strategy import format_results, run_divergence_strategy


def fmt(r):
    lines = [f"{'='*60}"]
    lines.append("A18 Fast Divergence Entry Strategy")
    lines.append(f"{'='*60}")
    lines.append(f"Signals detected: {r['n_signals']}")
    lines.append(f"Trades taken:     {r['n_trades']}")
    lines.append(f"Total PnL:        {r['total_pnl']:>+.2f} pts")
    lines.append(f"Win Rate:         {r['win_rate']:.1%}")
    lines.append(f"Profit Factor:    {r['profit_factor']:.2f}")
    lines.append(f"Avg Win:          {r['avg_win']:>+.2f} pts")
    lines.append(f"Avg Loss:         {r['avg_loss']:>+.2f} pts")
    lines.append(f"Max DD:           {r['max_dd']:.2f} pts")
    lines.append(f"Sharpe (ann):     {r['sharpe']:.2f}")
    lines.append(f"Params: SL={r['sl_atr']:.1f}ATR, TP={r['tp_atr']:.1f}ATR, "
                 f"min_div_bars={r['min_divergence_bars']}")

    if r["n_trades"] > 0:
        reasons = {}
        for t in r["trades"]:
            rsn = t["exit_reason"] or "UNKNOWN"
            reasons[rsn] = reasons.get(rsn, 0) + 1
        lines.append(f"\nExit breakdown:")
        for rsn, cnt in sorted(reasons.items()):
            lines.append(f"  {rsn}: {cnt}")
        pnls_list = [t["pnl"] for t in r["trades"]]
        lines.append(f"\nBest trade:  {max(pnls_list):>+.2f}")
        lines.append(f"Worst trade: {min(pnls_list):>+.2f}")

    lines.append(f"{'='*60}")
    return "\n".join(lines)


def main():
    df = get_data("US30", "M5")
    df = compute_indicators(df)
    print(f"Loaded {len(df):,} bars | {df.index[0]} to {df.index[-1]}")

    configs = [
        {"sl_atr": 1.5, "tp_atr": 3.0, "min_divergence_bars": 1, "min_zone_duration": 5},
        {"sl_atr": 1.5, "tp_atr": 4.0, "min_divergence_bars": 1, "min_zone_duration": 5},
        {"sl_atr": 2.0, "tp_atr": 6.0, "min_divergence_bars": 1, "min_zone_duration": 5},
        {"sl_atr": 1.5, "tp_atr": 4.0, "min_divergence_bars": 2, "min_zone_duration": 5},
        {"sl_atr": 1.5, "tp_atr": 4.0, "min_divergence_bars": 1, "min_zone_duration": 8},
        {"sl_atr": 1.5, "tp_atr": 4.0, "min_divergence_bars": 1, "min_zone_duration": 3},
        {"sl_atr": 1.0, "tp_atr": 3.0, "min_divergence_bars": 1, "min_zone_duration": 5},
        {"sl_atr": 1.5, "tp_atr": 5.0, "min_divergence_bars": 1, "min_zone_duration": 5},
    ]

    results = {}
    for cfg in configs:
        label = (f"SL={cfg['sl_atr']}TP={cfg['tp_atr']}_"
                 f"divBars={cfg['min_divergence_bars']}_"
                 f"minZoneDur={cfg['min_zone_duration']}")
        print(f"\n{'#'*60}")
        print(f"Config: {label}")
        print(f"{'#'*60}")
        r = run_divergence_strategy(df, **cfg)
        print(fmt(r))
        results[label] = {
            "n_trades": r["n_trades"],
            "total_pnl": round(r["total_pnl"], 2),
            "win_rate": round(r["win_rate"], 4),
            "profit_factor": round(r["profit_factor"], 2),
            "avg_win": round(r["avg_win"], 2),
            "avg_loss": round(r["avg_loss"], 2),
            "max_dd": round(r["max_dd"], 2),
            "sharpe": round(r["sharpe"], 2),
        }

    out = Path(__file__).resolve().parent.parent / "results" / "divergence_strategy_results.json"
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
