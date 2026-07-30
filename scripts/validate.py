#!/usr/bin/env python3
"""Comprehensive A18 Divergence Strategy Validation -- divBars=2"""

import sys
import json
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from data_loader import compute_indicators, get_data
from strategy import run_divergence_strategy


CFG = dict(sl_atr=2.0, tp_atr=6.0, min_divergence_bars=2,
           min_cumulative_div_area=0.0, max_duration=999, min_zone_duration=5)


def metrics(r):
    pnls = np.array([t["pnl"] for t in r["trades"]])
    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]
    n = len(pnls)
    wr = len(wins) / n if n else 0
    pf = abs(wins.sum() / losses.sum()) if len(losses) and losses.sum() else (99 if len(wins) else 0)
    total = float(pnls.sum())
    eq = np.cumsum(pnls)
    dd = float((np.maximum.accumulate(eq) - eq).max())
    sharpe = float(pnls.mean() / pnls.std(ddof=1) * np.sqrt(252 * 288)) if n > 1 and pnls.std() else 0
    return dict(n=n, wr=f"{wr:.1%}", pf=round(pf, 2), pnl=round(total, 0),
                dd=round(dd, 0), sharpe=round(sharpe, 2),
                avg_win=round(float(wins.mean()), 1) if len(wins) else 0,
                avg_loss=round(float(losses.mean()), 1) if len(losses) else 0)


def main():
    print("=" * 72)
    print("  A18 DIVERGENCE STRATEGY -- VALIDATION (divBars=2)")
    print("=" * 72)

    df = get_data("US30", "M5")
    df = compute_indicators(df)
    times = df.index
    print(f"  Data: {len(df):,} bars  {times[0]} -> {times[-1]}")
    print(f"  Config: SL={CFG['sl_atr']}ATR  TP={CFG['tp_atr']}ATR  "
          f"divBars={CFG['min_divergence_bars']}")

    # 1. FULL SAMPLE
    D = "-" * 72
    print(f"\n{D}")
    print("  1. FULL SAMPLE")
    print(D)
    r = run_divergence_strategy(df, **CFG)
    m = metrics(r)
    print(f"  Trades: {m['n']} ({m['n']/9.2:.0f}/yr)  WR={m['wr']}  PF={m['pf']}  "
          f"PnL={m['pnl']:>+8,}pts  DD={m['dd']:,}pts  Sharpe={m['sharpe']}")

    # 2. TRAIN/TEST SPLIT
    print(f"\n{D}")
    print("  2. TRAIN/TEST SPLIT (train 2016-2021, test 2022-2025)")
    print(D)
    train_mask = times.year < 2022
    test_mask = times.year >= 2022
    r_tr = run_divergence_strategy(df.loc[train_mask], **CFG)
    r_te = run_divergence_strategy(df.loc[test_mask], **CFG)
    m_tr = metrics(r_tr)
    m_te = metrics(r_te)
    print(f"  TRAIN (2016-2021): {m_tr['n']} trades  WR={m_tr['wr']}  "
          f"PF={m_tr['pf']}  PnL={m_tr['pnl']:>+8,}  DD={m_tr['dd']:,}  Sharpe={m_tr['sharpe']}")
    print(f"  TEST  (2022-2025): {m_te['n']} trades  WR={m_te['wr']}  "
          f"PF={m_te['pf']}  PnL={m_te['pnl']:>+8,}  DD={m_te['dd']:,}  Sharpe={m_te['sharpe']}")
    degradation = m_te["pf"] / m_tr["pf"] if m_tr["pf"] else 0
    print(f"  PF retention: {degradation:.0%}  {'PASS' if degradation > 0.6 else 'WARN'}")

    # 3. YEARLY BREAKDOWN
    print(f"\n{D}")
    print("  3. YEARLY BREAKDOWN")
    print(D)
    print(f"  {'Year':<6}{'N':>6}{'WR':>7}{'PF':>6}{'PnL':>10}{'DD':>8}{'Sharpe':>8}")
    print(f"  {'-'*55}")
    years = sorted(set(times.year))
    all_positive = True
    for yr in years:
        mask = times.year == yr
        if mask.sum() < 100:
            continue
        r_y = run_divergence_strategy(df.loc[mask], **CFG)
        m_y = metrics(r_y)
        sign = "+" if m_y["pnl"] >= 0 else ""
        print(f"  {yr:<6}{m_y['n']:>6}{m_y['wr']:>7}{m_y['pf']:>6}"
              f"{sign}{m_y['pnl']:>9,}{m_y['dd']:>8,}{m_y['sharpe']:>8}")
        if m_y["pnl"] < 0:
            all_positive = False
    print(f"  {'-'*55}")
    print(f"  All years positive: {all_positive}")

    # 4. EXPANDING WINDOW OOS
    print(f"\n{D}")
    print("  4. EXPANDING WINDOW OOS")
    print(D)
    print(f"  {'Window':<22}{'N':>6}{'WR':>7}{'PF':>6}{'PnL':>10}{'DD':>8}{'Sharpe':>8}")
    print(f"  {'-'*65}")
    ew_positive = 0
    ew_total = 0
    for i in range(1, len(years)):
        y_test = years[i]
        test_mask = times.year == y_test
        if test_mask.sum() < 100:
            continue
        r_ew = run_divergence_strategy(df.loc[test_mask], **CFG)
        m_ew = metrics(r_ew)
        sign = "+" if m_ew["pnl"] >= 0 else ""
        label = f"{years[0]}-{y_test-1} -> {y_test}"
        print(f"  {label:<22}{m_ew['n']:>6}{m_ew['wr']:>7}{m_ew['pf']:>6}"
              f"{sign}{m_ew['pnl']:>9,}{m_ew['dd']:>8,}{m_ew['sharpe']:>8}")
        ew_total += 1
        if m_ew["pnl"] >= 0:
            ew_positive += 1
    print(f"  {'-'*65}")
    print(f"  OOS folds profitable: {ew_positive}/{ew_total}")

    # 5. MONTE CARLO 70/30 SPLITS
    print(f"\n{D}")
    print("  5. MONTE CARLO 70/30 SPLITS (100 runs)")
    print(D)
    np.random.seed(42)
    split_pfs = []
    for _ in range(100):
        split_idx = np.random.randint(len(df) // 3, 2 * len(df) // 3)
        r_mc_tr = run_divergence_strategy(df.iloc[:split_idx], **CFG)
        r_mc_te = run_divergence_strategy(df.iloc[split_idx:], **CFG)
        m_mc_te = metrics(r_mc_te)
        split_pfs.append(m_mc_te["pf"])
    pfs = np.array(split_pfs)
    pct_pos = (pfs >= 1.0).mean()
    print(f"  Mean OOS PF: {pfs.mean():.2f}")
    print(f"  Median OOS PF: {np.median(pfs):.2f}")
    print(f"  Min OOS PF: {pfs.min():.2f}")
    print(f"  Max OOS PF: {pfs.max():.2f}")
    print(f"  % OOS folds PF>=1.0: {pct_pos:.1%}")
    print(f"  Std OOS PF: {pfs.std():.2f}")

    # 6. SUMMARY VERDICT
    print(f"\n{'='*72}")
    print("  VERDICT")
    print("=" * 72)
    checks = [
        ("Full sample PF >= 1.0", m["pf"] >= 1.0),
        ("Train PF >= 1.0", m_tr["pf"] >= 1.0),
        ("Test PF >= 1.0", m_te["pf"] >= 1.0),
        ("PF retention > 60%", degradation > 0.6),
        ("All years positive", all_positive),
        ("EW OOS > 50% profitable", ew_positive / ew_total > 0.5),
        ("Monte Carlo > 50% folds PF>=1", pct_pos > 0.5),
    ]
    passed = sum(1 for _, c in checks if c)
    total_c = len(checks)
    for label, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {label}")
    print(f"  {'-'*36}")
    print(f"  {passed}/{total_c} checks passed  {'PROFITABLE' if passed >= total_c * 0.6 else 'UNCERTAIN'}")


if __name__ == "__main__":
    main()
