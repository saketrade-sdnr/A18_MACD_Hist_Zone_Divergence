from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATA_LIB = Path(r"E:/The Desk/data")
_SPEC = importlib.util.spec_from_file_location("data_lib", str(DATA_LIB / "data_loader.py"))
_DATA_LIB = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_DATA_LIB)

load_us30_m5 = _DATA_LIB.load_us30_m5
load_us30_m30 = _DATA_LIB.load_us30_m30
load_us100_m5 = _DATA_LIB.load_us100_m5
load_us100_m15 = _DATA_LIB.load_us100_m15


LOADERS = {
    ("US30", "M5"): load_us30_m5,
    ("US30", "M30"): load_us30_m30,
    ("US100", "M5"): load_us100_m5,
    ("US100", "M15"): load_us100_m15,
}


def get_data(
    symbol: str = "US30",
    timeframe: str = "M5",
    lookback_days: int | None = None,
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    loader = LOADERS.get((symbol.upper(), timeframe.upper()))
    if loader is None:
        raise ValueError(f"No loader for {symbol} {timeframe}")

    df = loader(start=start, end=end) if (start or end) else loader()

    if df.empty:
        raise ValueError(f"Empty data for {symbol} {timeframe}")

    df = df.rename(columns={
        "open": "Open", "high": "High", "low": "Low",
        "close": "Close", "volume": "Volume",
    })
    df["Datetime"] = pd.to_datetime(df["datetime"])
    df = df.set_index("Datetime").drop(columns=["datetime"], errors="ignore")
    if df.index.tz is None:
        df.index = df.index.tz_localize("America/New_York", nonexistent="shift_forward", ambiguous="NaT")
        df = df[df.index.notna()]
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="first")]

    if lookback_days and not start:
        cutoff = df.index.max() - pd.Timedelta(days=lookback_days)
        df = df[df.index >= cutoff]

    return df


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    close = df["Close"].values.astype(float)
    high = df["High"].values.astype(float)
    low = df["Low"].values.astype(float)

    ema12 = pd.Series(close).ewm(span=12, adjust=False).mean().values
    ema26 = pd.Series(close).ewm(span=26, adjust=False).mean().values
    macd = ema12 - ema26
    signal = pd.Series(macd).ewm(span=9, adjust=False).mean().values
    df["macd_hist"] = macd - signal

    tr = np.maximum(
        high - low,
        np.maximum(
            np.abs(high - np.roll(close, 1)),
            np.abs(low - np.roll(close, 1)),
        ),
    )
    tr[0] = high[0] - low[0]
    atr = np.full(len(close), np.nan)
    period = 14
    atr[period - 1] = tr[:period].mean()
    for i in range(period, len(close)):
        atr[i] = (atr[i - 1] * (period - 1) + tr[i]) / period
    df["atr14"] = atr

    return df.dropna()


if __name__ == "__main__":
    df = get_data("US30", "M5")
    print(f"Data shape: {df.shape}")
    print(f"Date range: {df.index[0]} to {df.index[-1]}")
    df = compute_indicators(df)
    print(f"With indicators: {df.shape}")
    print("OK")
