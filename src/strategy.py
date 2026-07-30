from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd

from zone_features import (
    divergence_sub_area,
    normalized_zone_area,
    zone_duration,
    zone_total_area,
)


class Side(Enum):
    LONG = "LONG"
    SHORT = "SHORT"


@dataclass
class Trade:
    entry_time: pd.Timestamp
    entry_price: float
    side: Side
    entry_idx: int
    prior_sign: int = 0
    features: dict[str, float] = field(default_factory=dict)
    exit_time: pd.Timestamp | None = None
    exit_price: float | None = None
    exit_reason: str | None = None
    exit_idx: int | None = None
    pnl: float = 0.0
    bars_held: int = 0
    atr_at_entry: float = 0.0


def detect_entry_signals(
    df: pd.DataFrame,
    hist: list[float],
    atr: list[float],
    close: list[float],
    max_duration: int = 12,
    min_total_area: float = 0.0,
    min_divergence_sub_area: float = 0.0,
    min_zone_duration: int = 3,
) -> list[dict[str, Any]]:
    signals = []
    for i in range(1, len(hist)):
        if hist[i] == 0:
            continue

        last_nz = i - 1
        while last_nz >= 0 and hist[last_nz] == 0:
            last_nz -= 1
        if last_nz < 0 or hist[i] * hist[last_nz] >= 0:
            continue

        prior_idx = last_nz
        dur = zone_duration(hist, prior_idx)
        if dur < min_zone_duration:
            continue
        if dur > max_duration:
            continue

        z_area = zone_total_area(hist, prior_idx)
        if z_area < min_total_area:
            continue

        d_sub = divergence_sub_area(close, hist, prior_idx)
        if d_sub < min_divergence_sub_area:
            continue

        nz_area = normalized_zone_area(hist, prior_idx, atr)

        entry_idx = i + 1
        if entry_idx >= len(df):
            continue

        direction = Side.LONG if hist[prior_idx] < 0 else Side.SHORT
        features = {
            "zone_duration": float(dur),
            "zone_total_area": float(z_area),
            "normalized_zone_area": float(nz_area),
            "divergence_sub_area": float(d_sub),
        }

        signals.append({
            "entry_idx": entry_idx,
            "entry_price": float(df["Open"].iloc[entry_idx]),
            "entry_time": df.index[entry_idx],
            "side": direction,
            "prior_sign": 1 if hist[prior_idx] > 0 else -1,
            "features": features,
            "atr_entry": float(atr[prior_idx]),
        })

    return signals


def run_strategy(
    df: pd.DataFrame,
    sl_atr: float = 1.5,
    tp_atr: float = 4.0,
    max_bars_held: int = 100,
    max_duration: int = 12,
    min_total_area: float = 0.0,
    min_divergence_sub_area: float = 0.0,
    min_zone_duration: int = 3,
) -> dict[str, Any]:
    close = df["Close"].values.tolist()
    hist = df["macd_hist"].values.tolist()
    atr = df["atr14"].values.tolist()
    highs = df["High"].values
    lows = df["Low"].values
    closes_arr = df["Close"].values
    idx = df.index
    n = len(df)

    signals = detect_entry_signals(
        df, hist, atr, close,
        max_duration=max_duration,
        min_total_area=min_total_area,
        min_divergence_sub_area=min_divergence_sub_area,
        min_zone_duration=min_zone_duration,
    )

    trades: list[Trade] = []

    for sig in signals:
        entry_idx = sig["entry_idx"]
        side = sig["side"]
        entry_price = sig["entry_price"]
        sl_dist = sig["atr_entry"] * sl_atr
        tp_dist = sig["atr_entry"] * tp_atr

        if side == Side.LONG:
            sl_price = entry_price - sl_dist
            tp_price = entry_price + tp_dist
        else:
            sl_price = entry_price + sl_dist
            tp_price = entry_price - tp_dist

        trade = Trade(
            entry_time=sig["entry_time"],
            entry_price=entry_price,
            side=side,
            entry_idx=entry_idx,
            prior_sign=sig["prior_sign"],
            features=sig["features"],
            atr_at_entry=sig["atr_entry"],
        )

        end_idx = min(entry_idx + max(max_bars_held, 1), n)
        exited = False

        for j in range(entry_idx + 1, end_idx):
            bar_high = highs[j]
            bar_low = lows[j]

            if side == Side.LONG:
                if bar_low <= sl_price:
                    trade.exit_price = sl_price
                    trade.exit_reason = "SL"
                    trade.exit_idx = j
                    trade.exit_time = idx[j]
                    exited = True
                    break
                if bar_high >= tp_price:
                    trade.exit_price = tp_price
                    trade.exit_reason = "TP"
                    trade.exit_idx = j
                    trade.exit_time = idx[j]
                    exited = True
                    break
            else:
                if bar_high >= sl_price:
                    trade.exit_price = sl_price
                    trade.exit_reason = "SL"
                    trade.exit_idx = j
                    trade.exit_time = idx[j]
                    exited = True
                    break
                if bar_low <= tp_price:
                    trade.exit_price = tp_price
                    trade.exit_reason = "TP"
                    trade.exit_idx = j
                    trade.exit_time = idx[j]
                    exited = True
                    break

        if not exited:
            exit_idx = min(end_idx - 1, n - 1)
            trade.exit_price = float(closes_arr[exit_idx])
            trade.exit_reason = "MAX_BARS"
            trade.exit_idx = exit_idx
            trade.exit_time = idx[exit_idx]

        trade.bars_held = trade.exit_idx - entry_idx
        if side == Side.LONG:
            trade.pnl = trade.exit_price - entry_price
        else:
            trade.pnl = entry_price - trade.exit_price
        trades.append(trade)

    pnls = np.array([t.pnl for t in trades]) if trades else np.array([])
    wins = pnls[pnls > 0] if len(pnls) > 0 else np.array([])
    losses = pnls[pnls <= 0] if len(pnls) > 0 else np.array([])

    result = {
        "n_signals": len(signals),
        "n_trades": len(trades),
        "total_pnl": float(pnls.sum()) if len(pnls) > 0 else 0.0,
        "win_rate": float(len(wins) / len(pnls)) if len(pnls) > 0 else 0.0,
        "profit_factor": float(abs(wins.sum() / losses.sum())) if len(losses) > 0 and losses.sum() != 0 else float("inf") if len(wins) > 0 else 0.0,
        "avg_win": float(wins.mean()) if len(wins) > 0 else 0.0,
        "avg_loss": float(losses.mean()) if len(losses) > 0 else 0.0,
        "sharpe": float(pnls.mean() / pnls.std(ddof=1) * np.sqrt(252 * 288)) if len(pnls) > 1 and pnls.std() > 0 else 0.0,
        "max_dd": float(_compute_max_dd(pnls)) if len(pnls) > 0 else 0.0,
        "sl_atr": sl_atr,
        "tp_atr": tp_atr,
        "max_duration": max_duration,
        "min_total_area": min_total_area,
        "min_divergence_sub_area": min_divergence_sub_area,
        "trades": [
            {
                "entry_time": str(t.entry_time),
                "entry_price": t.entry_price,
                "side": t.side.value,
                "exit_time": str(t.exit_time) if t.exit_time else None,
                "exit_price": t.exit_price,
                "exit_reason": t.exit_reason,
                "pnl": round(t.pnl, 2),
                "bars_held": t.bars_held,
                "features": t.features,
            }
            for t in trades
        ],
    }

    return result


def detect_divergence_signals(
    df: pd.DataFrame,
    hist: list[float],
    atr: list[float],
    close: list[float],
    min_divergence_bars: int = 1,
    min_zone_duration: int = 5,
    min_cumulative_div_area: float = 0.0,
    max_duration: int = 999,
) -> list[dict[str, Any]]:
    signals = []
    in_div = False
    div_start = -1
    zone_sign = 0
    zone_start = -1
    cumulative_area = 0.0
    entered_this_zone = False

    for i in range(1, len(hist)):
        if hist[i] == 0:
            in_div = False; div_start = -1; zone_sign = 0
            cumulative_area = 0.0; entered_this_zone = False
            continue

        cur_sign = 1 if hist[i] > 0 else -1
        if cur_sign != zone_sign:
            zone_sign = cur_sign; zone_start = i
            in_div = False; div_start = -1
            cumulative_area = 0.0; entered_this_zone = False
            continue

        dur = i - zone_start + 1
        if dur < min_zone_duration or dur > max_duration:
            in_div = False
            cumulative_area = 0.0
            continue

        hist_shrinking = abs(hist[i]) < abs(hist[i - 1])
        price_extending = (
            (close[i] > close[i - 1]) if zone_sign > 0
            else (close[i] < close[i - 1])
        )

        if hist_shrinking and price_extending:
            if not in_div:
                in_div = True
                div_start = i
                cumulative_area = abs(hist[i - 1]) - abs(hist[i])
            else:
                cumulative_area += abs(hist[i - 1]) - abs(hist[i])

        else:
            in_div = False
            cumulative_area = 0.0
            entered_this_zone = False
            continue

        if entered_this_zone:
            continue

        div_dur = i - div_start + 1
        if div_dur < min_divergence_bars:
            continue
        if cumulative_area < min_cumulative_div_area:
            continue

        entry_idx = i + 1
        if entry_idx >= len(df):
            continue

        entered_this_zone = True
        signals.append({
            "entry_idx": entry_idx,
            "entry_price": float(df["Open"].iloc[entry_idx]),
            "entry_time": df.index[entry_idx],
            "side": Side.LONG if zone_sign < 0 else Side.SHORT,
            "prior_sign": zone_sign,
            "divergence_start": div_start,
            "divergence_bars": div_dur,
            "divergence_cum_area": cumulative_area,
            "zone_duration": dur,
            "atr_entry": float(atr[i]),
        })

    return signals


def run_divergence_strategy(
    df: pd.DataFrame,
    sl_atr: float = 1.5,
    tp_atr: float = 4.0,
    max_bars_held: int = 50,
    min_divergence_bars: int = 1,
    min_zone_duration: int = 5,
    min_cumulative_div_area: float = 0.0,
    max_duration: int = 999,
) -> dict[str, Any]:
    close = df["Close"].values.tolist()
    hist = df["macd_hist"].values.tolist()
    atr = df["atr14"].values.tolist()
    highs = df["High"].values
    lows = df["Low"].values
    closes_arr = df["Close"].values
    idx = df.index
    n = len(df)

    signals = detect_divergence_signals(
        df, hist, atr, close,
        min_divergence_bars=min_divergence_bars,
        min_zone_duration=min_zone_duration,
        min_cumulative_div_area=min_cumulative_div_area,
        max_duration=max_duration,
    )

    trades: list[Trade] = []

    for sig in signals:
        entry_idx = sig["entry_idx"]
        side = sig["side"]
        entry_price = sig["entry_price"]
        sl_dist = sig["atr_entry"] * sl_atr
        tp_dist = sig["atr_entry"] * tp_atr

        if side == Side.LONG:
            sl_price = entry_price - sl_dist
            tp_price = entry_price + tp_dist
        else:
            sl_price = entry_price + sl_dist
            tp_price = entry_price - tp_dist

        trade = Trade(
            entry_time=sig["entry_time"],
            entry_price=entry_price,
            side=side,
            entry_idx=entry_idx,
            prior_sign=sig["prior_sign"],
            features={
                "zone_duration": float(sig["zone_duration"]),
                "divergence_bars": float(sig["divergence_bars"]),
                "divergence_cum_area": float(sig["divergence_cum_area"]),
            },
            atr_at_entry=sig["atr_entry"],
        )

        end_idx = min(entry_idx + max(max_bars_held, 1), n)
        exited = False

        for j in range(entry_idx + 1, end_idx):
            bar_high = highs[j]
            bar_low = lows[j]

            zone_ended = (hist[j] * sig["prior_sign"]) <= 0

            if side == Side.LONG:
                if bar_low <= sl_price:
                    trade.exit_price = sl_price
                    trade.exit_reason = "SL"
                    trade.exit_idx = j
                    trade.exit_time = idx[j]
                    exited = True
                    break
                if bar_high >= tp_price:
                    trade.exit_price = tp_price
                    trade.exit_reason = "TP"
                    trade.exit_idx = j
                    trade.exit_time = idx[j]
                    exited = True
                    break
                if zone_ended:
                    trade.exit_price = float(closes_arr[j])
                    trade.exit_reason = "ZONE_END"
                    trade.exit_idx = j
                    trade.exit_time = idx[j]
                    exited = True
                    break
            else:
                if bar_high >= sl_price:
                    trade.exit_price = sl_price
                    trade.exit_reason = "SL"
                    trade.exit_idx = j
                    trade.exit_time = idx[j]
                    exited = True
                    break
                if bar_low <= tp_price:
                    trade.exit_price = tp_price
                    trade.exit_reason = "TP"
                    trade.exit_idx = j
                    trade.exit_time = idx[j]
                    exited = True
                    break
                if zone_ended:
                    trade.exit_price = float(closes_arr[j])
                    trade.exit_reason = "ZONE_END"
                    trade.exit_idx = j
                    trade.exit_time = idx[j]
                    exited = True
                    break

        if not exited:
            exit_idx = min(end_idx - 1, n - 1)
            trade.exit_price = float(closes_arr[exit_idx])
            trade.exit_reason = "MAX_BARS"
            trade.exit_idx = exit_idx
            trade.exit_time = idx[exit_idx]

        trade.bars_held = trade.exit_idx - entry_idx
        if side == Side.LONG:
            trade.pnl = trade.exit_price - entry_price
        else:
            trade.pnl = entry_price - trade.exit_price
        trades.append(trade)

    pnls = np.array([t.pnl for t in trades]) if trades else np.array([])
    wins = pnls[pnls > 0] if len(pnls) > 0 else np.array([])
    losses = pnls[pnls <= 0] if len(pnls) > 0 else np.array([])

    result = {
        "n_signals": len(signals),
        "n_trades": len(trades),
        "total_pnl": float(pnls.sum()) if len(pnls) > 0 else 0.0,
        "win_rate": float(len(wins) / len(pnls)) if len(pnls) > 0 else 0.0,
        "profit_factor": float(abs(wins.sum() / losses.sum())) if len(losses) > 0 and losses.sum() != 0 else float("inf") if len(wins) > 0 else 0.0,
        "avg_win": float(wins.mean()) if len(wins) > 0 else 0.0,
        "avg_loss": float(losses.mean()) if len(losses) > 0 else 0.0,
        "sharpe": float(pnls.mean() / pnls.std(ddof=1) * np.sqrt(252 * 288)) if len(pnls) > 1 and pnls.std() > 0 else 0.0,
        "max_dd": float(_compute_max_dd(pnls)) if len(pnls) > 0 else 0.0,
        "sl_atr": sl_atr,
        "tp_atr": tp_atr,
        "min_divergence_bars": min_divergence_bars,
        "min_cumulative_div_area": min_cumulative_div_area,
        "max_duration": max_duration,
        "trades": [
            {
                "entry_time": str(t.entry_time),
                "entry_price": t.entry_price,
                "side": t.side.value,
                "exit_time": str(t.exit_time) if t.exit_time else None,
                "exit_price": t.exit_price,
                "exit_reason": t.exit_reason,
                "pnl": round(t.pnl, 2),
                "bars_held": t.bars_held,
                "features": t.features,
            }
            for t in trades
        ],
    }

    return result


def _compute_max_dd(pnls: np.ndarray) -> float:
    eq = np.cumsum(pnls)
    pk = np.maximum.accumulate(eq)
    return float((pk - eq).max())


def format_results(r: dict[str, Any]) -> str:
    lines = [f"{'='*60}"]
    lines.append("A18 Zone Divergence Strategy")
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
    if "min_divergence_bars" in r:
        lines.append(f"Params: SL={r['sl_atr']:.1f}ATR, TP={r['tp_atr']:.1f}ATR, "
                     f"dur<={r['max_duration']}, "
                     f"divBars>={r.get('min_divergence_bars', '?')}, "
                     f"cumDiv>={r.get('min_cumulative_div_area', '?'):.2f}")
    else:
        lines.append(f"Params: SL={r['sl_atr']:.1f}ATR, TP={r['tp_atr']:.1f}ATR, "
                     f"dur<={r['max_duration']}, area>={r.get('min_total_area', 0):.1f}, "
                     f"div>={r.get('min_divergence_sub_area', 0):.2f}")

    if r["n_trades"] > 0:
        reasons: dict[str, int] = {}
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
