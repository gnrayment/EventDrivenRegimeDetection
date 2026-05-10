"""
Data acquisition: Dukascopy 1-minute BID candles.

URL pattern (month is 0-indexed):
  https://datafeed.dukascopy.com/datafeed/{INSTRUMENT}/{YYYY}/{MM}/{DD}/BID_candles_min_1.bi5

Record format (big-endian, 24 bytes):
  uint32  seconds from midnight
  uint32  open  (in points)
  uint32  close (in points)
  uint32  low   (in points)
  uint32  high  (in points)
  float32 volume
"""

from __future__ import annotations

import lzma
import struct
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

PAIRS = ["EURUSD", "GBPUSD", "USDJPY"]

_POINT = {"EURUSD": 1e-5, "GBPUSD": 1e-5, "USDJPY": 1e-3}

_BASE = "https://datafeed.dukascopy.com/datafeed"
_RECORD = struct.Struct(">IIIIIf")  # 24 bytes
_RECORD_SIZE = _RECORD.size         # 24

_SESSION = requests.Session()
_SESSION.headers.update({"User-Agent": "Mozilla/5.0 (research)"})


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_or_fetch(
    pair: str,
    start: str = "2010-01-01",
    end: str = "2023-12-31",
    cache_dir: str | Path = "data/raw",
    workers: int = 8,
) -> pd.DataFrame:
    """
    Return a 1-minute OHLCV DataFrame for `pair` over [start, end].
    Data is cached as Parquet; subsequent calls are instant.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{pair}_{start}_{end}.parquet"

    if cache_file.exists():
        return pd.read_parquet(cache_file)

    print(f"Fetching {pair} {start}→{end} …")
    df = _fetch_range(pair, start, end, workers=workers)
    df.to_parquet(cache_file)
    print(f"  Saved {len(df):,} bars to {cache_file}")
    return df


def mid_price(df: pd.DataFrame) -> pd.Series:
    """1-minute mid price (average of bid open+close as a proxy)."""
    return ((df["open"] + df["close"]) / 2).rename("mid")


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------

def _date_range(start: str, end: str):
    d = date.fromisoformat(start)
    end_d = date.fromisoformat(end)
    while d <= end_d:
        yield d
        d += timedelta(days=1)


def _fetch_day(pair: str, d: date, retries: int = 2) -> pd.DataFrame | None:
    """Fetch and decode one day of 1-min candles. Returns None on failure."""
    # Dukascopy months are 0-indexed
    url = (
        f"{_BASE}/{pair}/{d.year}/{d.month - 1:02d}/{d.day:02d}"
        "/BID_candles_min_1.bi5"
    )
    point = _POINT.get(pair, 1e-5)

    for attempt in range(retries + 1):
        try:
            resp = _SESSION.get(url, timeout=20)
            if resp.status_code != 200 or not resp.content:
                return None
            raw = lzma.decompress(resp.content)
        except Exception:
            if attempt < retries:
                time.sleep(1)
                continue
            return None

        n = len(raw) // _RECORD_SIZE
        if n == 0:
            return None

        rows = [_RECORD.unpack_from(raw, i * _RECORD_SIZE) for i in range(n)]
        secs = np.array([r[0] for r in rows], dtype="int64")
        opens  = np.array([r[1] for r in rows], dtype="float64") * point
        closes = np.array([r[2] for r in rows], dtype="float64") * point
        lows   = np.array([r[3] for r in rows], dtype="float64") * point
        highs  = np.array([r[4] for r in rows], dtype="float64") * point
        vols   = np.array([r[5] for r in rows], dtype="float64")

        base_ns = np.datetime64(d, "D").astype("int64") * 86_400_000_000_000
        ts = pd.to_datetime(base_ns + secs * 1_000_000_000, utc=True)

        return pd.DataFrame(
            {"open": opens, "close": closes, "low": lows, "high": highs, "volume": vols},
            index=ts,
        )


def _fetch_range(pair: str, start: str, end: str, workers: int = 8) -> pd.DataFrame:
    days = list(_date_range(start, end))
    frames: list[pd.DataFrame] = []

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_fetch_day, pair, d): d for d in days}
        done = 0
        for fut in as_completed(futures):
            done += 1
            if done % 200 == 0 or done == len(days):
                print(f"  {pair}: {done}/{len(days)} days fetched …", flush=True)
            df = fut.result()
            if df is not None:
                frames.append(df)

    if not frames:
        raise RuntimeError(f"No data fetched for {pair} [{start}→{end}]")

    return (
        pd.concat(frames)
        .sort_index()
        .loc[lambda x: ~x.index.duplicated(keep="first")]
    )
