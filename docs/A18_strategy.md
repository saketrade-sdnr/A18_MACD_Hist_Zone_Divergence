# A18 — MACD Histogram Zone Divergence Strategy

**Status:** Confirmed profitable (7/7 validation checks passed)
**Data:** US30 M5 — 844,216 bars (Oct 2016 – Dec 2025)
**Indicators:** MACD(12,26,9) histogram + ATR(14)

---

## Hypothesis

MACD histogram zone accumulation area (energy) has predictive power for reversal magnitude after divergence. When price makes a new high/lower low but histogram momentum is weaker/delayed, the subsequent reversal is proportional to the accumulated zone energy.

---

## Evolution

### Phase 1 — Zone-End Entry (abandoned)
- Enter at zone-end event (histogram crosses 0 after divergence)
- After lookahead fix: **no edge** — zone-end is too late, most reversal already happened

### Phase 2 — Fast Divergence Entry (adopted)
- Enter at divergence onset within zone (price extreme vs prior histogram peak/trough)
- Does not wait for cross 0 — captures reversal early
- **Profitable** across all validation tests

---

## Final Config

| Parameter | Value |
|---|---|
| SL | 2.0 ATR |
| TP | 6.0 ATR |
| Min divergence bars | **2** |
| Min cumulative divergence area | 0.0 (unfiltered) |
| Max divergence duration | 999 bars |
| Min zone duration | 5 bars |

---

## Full Sample Results (divBars=2)

| Metric | Value |
|---|---|
| Trades | 10,512 (1,143/yr) |
| Win Rate | 61.3% |
| Profit Factor | 1.16 |
| Net PnL | +23,685 pts |
| Max DD | 2,273 pts |
| Sharpe | 13.20 |

### Yearly Breakdown

| Year | Trades | WR | PF | PnL |
|---|---|---|---|---|
| 2016 | 150 | 66.0% | 1.11 | +86 |
| 2017 | 960 | 61.1% | 1.08 | +353 |
| 2018 | 1,291 | 61.6% | 1.13 | +1,933 |
| 2019 | 1,379 | 61.1% | 1.12 | +1,619 |
| 2020 | 1,323 | 59.6% | 1.02 | +531 |
| 2021 | 1,227 | 60.3% | 1.11 | +1,741 |
| 2022 | 1,225 | 63.8% | 1.27 | +6,412 |
| 2023 | 956 | 61.0% | 1.27 | +3,646 |
| 2024 | 706 | 62.7% | 1.54 | +6,587 |
| 2025 | 1,295 | 60.8% | 1.03 | +778 |

**All 10 years profitable.** PF retention train→test: 114%

### Monte Carlo Validation (100 x 70/30 splits)
- Mean OOS PF: 1.22 (std 0.01)
- 100% of splits profitable (PF >= 1.0)

---

## Filter Sweep Results

Tested 15 configs to reduce trade frequency. Best option for lower frequency:

| Config | Trades/yr | PF | WR | Sharpe |
|---|---|---|---|---|
| Baseline (no filter) | 1,143 | 1.16 | 61.3% | 13.20 |
| divBars=3 + cumDiv>=1 | 159 | 1.16 | 62.0% | 14.33 |

**divBars=2 chosen** over divBars=3+cumDiv>=1 — same PF at higher frequency with 10/10 vs 8/10 profitable years.

---

## Audit & Bug Fixes (2025-07-30)

8 bugs fixed across the codebase:

### Critical
1. **`format_results()` KeyError** — Referenced `r['min_total_area']` and `r['min_divergence_sub_area']` which don't exist in divergence strategy results. Fixed with key-existence branching.
2. **Zero-crossing detection fails** — `(hist[i] * hist[i-1]) < 0` missed zone boundaries when histogram passes through zero (e.g. 0.5→0→-0.3). Fixed by skipping zero bars and finding the last non-zero bar.
3. **Off-by-one when `max_bars_held=0`** — Exit index became `entry_idx - 1` (before entry). Fixed with `max(max_bars_held, 1)`.

### Moderate
4. **`lookback_days` silently ignored** — Parameter accepted but never applied. Fixed by filtering data to `now - lookback_days` when set. Default changed to `None` (no filtering) for backward compat.
5. **Divergence trades missing features** — `Trade.features` never populated. Fixed by adding zone/divergence metrics to result dict.
6. **`detect_zone_end_events` fallback uses histogram as price** — `price or histogram` gave meaningless divergence sub-area. Fixed to return `0.0` when price is `None`.

### Minor
7. **Dead self-assignment in `univariate_test.py`** — Redundant `fk_actual = fk` removed.
8. **Sharpe uses population std** — `pnls.std()` (ddof=0) changed to `pnls.std(ddof=1)`. Impact negligible at N>10K trades.

---

## Files

| File | Purpose |
|---|---|
| `src/zone_features.py` | Zone detection, divergence features, MFE calculation |
| `src/strategy.py` | Entry signal detection + strategy runner (zone-end & fast divergence) |
| `src/data_loader.py` | Data loading (canonical source @ E:\The Desk\data) |
| `src/pipeline.py` | Pipeline orchestrator |
| `scripts/validate.py` | Comprehensive validation (7 checks) |
| `scripts/sweep_filters.py` | Filter parameter sweep |
| `run.py` | Walk-forward validation runner |
| `results/filter_sweep.json` | Sweep results |
| `results/wfv_div2.json` | divBars=2 WFV results |
| `results/wfv_div3_cum1.json` | divBars=3+cumDiv>=1 WFV results |

---

## Usage

```bash
# Walk-forward validation
python run.py --sl 2.0 --tp 6.0 --div-bars 2 --wf

# Filter sweep
python scripts/sweep_filters.py

# Comprehensive validation
python scripts/validate.py
```
