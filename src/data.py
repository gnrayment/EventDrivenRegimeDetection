"""
Data acquisition: Dukascopy 1-minute OHLCV via their public HTTP endpoint.

Dukascopy serves historical bi5-encoded tick data at:
  https://datafeed.dukascopy.com/datafeed/{INSTRUMENT}/{YYYY}/{MM:02d}/{DD:02d}/{HH}h_ticks.bi5

For simplicity and reproducibility we use their 1-minute candles which are
decoded without a proprietary JForex installation.  The bi5 format is
documented in the community here:
  https://github.com/ninety47/dukascopy

If you later need true tick data, swap `_fetch_minute_candles` for a bi5
decoder — the rest of the pipeline is identical.
"""

from __future__ import annotations

import io
import struct
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

PAIRS = ["EURUSD", "GBPUSD", "USDJPY"]
BASE_URL = "https://datafeed.dukascopy.com/datafeed"

# Instrument names as Dukascopy expects them
DUKASCOPY_INSTRUMENT = {
    "EURUSD": "EURUSD",
    "GBPUSD": "GBPUSD",
    "USDJPY": "USDJPY",
}

_SESSION = requests.Session()
_SESSION.headers.update({"User-Agent": "Mozilla/5.0 (research; not for commercial use)"})


def load_or_fetch(
    pair: str,
    start: str = "2010-01-01",
    end: str = "2023-12-31",
    cache_dir: str | Path = "data/raw",
    resample: str = "1min",
) -> pd.DataFrame:
    """
    Return a 1-minute OHLCV DataFrame for `pair` over [start, end].

    Data is cached locally as Parquet.  Pass resample='1min' or '5min' etc.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{pair}_{start}_{end}_{resample}.parquet"

    if cache_file.exists():
        return pd.read_parquet(cache_file)

    df = _fetch_range(pair, start, end)
    if resample != "1min":
        df = _resample_ohlcv(df, resample)

    df.to_parquet(cache_file)
    return df


def _fetch_range(pair: str, start: str, end: str) -> pd.DataFrame:
    """Download and concatenate all hourly Dukascopy files for the date range."""
    instrument = DUKASCOPY_INSTRUMENT[pair]
    start_dt = datetime.fromisoformat(start).replace(tzinfo=timezone.utc)
    end_dt = datetime.fromisoformat(end).replace(tzinfo=timezone.utc)

    frames = []
    current = start_dt

    while current < end_dt:
        url = (
            f"{BASE_URL}/{instrument}/"
            f"{current.year}/{current.month - 1:02d}/{current.day:02d}/"
            f"{current.hour:02d}h_ticks.bi5"
        )
        try:
            data = _fetch_bi5(url)
            if data is not None and len(data) > 0:
                frames.append(data)
        except Exception:
            pass  # Skip missing hours (weekends, holidays)

        current += timedelta(hours=1)
        time.sleep(0.05)  # be polite to the server

    if not frames:
        raise RuntimeError(f"No data fetched for {pair} [{start}, {end}]")

    df = pd.concat(frames).sort_index()
    df = df[~df.index.duplicated(keep="first")]
    return df


def _fetch_bi5(url: str) -> pd.DataFrame | None:
    """
    Fetch and decode a single Dukascopy bi5 (LZMA-compressed) tick file.

    Bi5 record format (big-endian):
      uint32 ms_offset_from_hour
      uint32 ask  (×point)
      uint32 bid  (×point)
      float  ask_vol
      float  bid_vol
    → 20 bytes per tick
    """
    import lzma

    resp = _SESSION.get(url, timeout=30)
    if resp.status_code != 200 or len(resp.content) == 0:
        return None

    raw = lzma.decompress(resp.content)
    record_size = 20
    n_records = len(raw) // record_size

    if n_records == 0:
        return None

    # Parse the hour from the URL
    # URL pattern: .../YYYY/MM/DD/HHh_ticks.bi5
    parts = url.split("/")
    hour = int(parts[-1].replace("h_ticks.bi5", ""))
    day = int(parts[-2])
    month = int(parts[-3]) + 1  # Dukascopy months are 0-indexed
    year = int(parts[-4])
    base_ts = datetime(year, month, day, hour, tzinfo=timezone.utc)

    timestamps = []
    asks = []
    bids = []

    point = _get_point(parts[-5])  # instrument name

    for i in range(n_records):
        offset = i * record_size
        rec = raw[offset : offset + record_size]
        ms, ask_raw, bid_raw, ask_vol, bid_vol = struct.unpack(">IIIff", rec)
        ts = base_ts + timedelta(milliseconds=ms)
        timestamps.append(ts)
        asks.append(ask_raw * point)
        bids.append(bid_raw * point)

    mid = [(a + b) / 2 for a, b in zip(asks, bids)]

    df_ticks = pd.DataFrame({"mid": mid, "ask": asks, "bid": bids}, index=pd.DatetimeIndex(timestamps, tz="UTC"))

    # Resample to 1-minute OHLCV from mid price
    ohlcv = df_ticks["mid"].resample("1min").ohlcv()  # type: ignore[attr-defined]
    ohlcv.columns = ["open", "high", "low", "close", "volume"]
    return ohlcv.dropna()


def _get_point(instrument: str) -> float:
    """Return the point value (pip size) for converting raw integers."""
    jpy_pairs = {"USDJPY", "EURJPY", "GBPJPY", "AUDJPY", "CADJPY", "CHFJPY", "NZDJPY"}
    return 1e-3 if instrument in jpy_pairs else 1e-5


def _resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Resample 1-minute OHLCV to a coarser frequency."""
    return df.resample(rule).agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    ).dropna()


def mid_price(df: pd.DataFrame) -> pd.Series:
    """Extract the mid-price series (close of 1-min bars) for the DC engine."""
    return df["close"].rename("mid")
