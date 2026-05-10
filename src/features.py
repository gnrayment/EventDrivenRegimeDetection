"""
Feature construction — two parallel pipelines.

DC features:  derived from the DC event sequence (intrinsic time).
Fixed features: derived from the raw price series on a fixed calendar grid.

Both pipelines return a DataFrame indexed by pd.Timestamp at 1-minute
resolution (the fixed-interval grid), so they can be directly compared.
DC features are forward-filled between events.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .dc_events import DCEvent, events_to_dataframe, extract_dc_events


# ---------------------------------------------------------------------------
# DC feature pipeline
# ---------------------------------------------------------------------------

def build_dc_features(
    prices: pd.Series,
    theta: float,
    rolling_window: int = 10,  # number of events for rolling stats
) -> pd.DataFrame:
    """
    Construct DC-derived features on a 1-minute grid.

    Features per event:
      tmv            : total move value (size of the DC move)
      overshoot_ratio: R = overshoot / tmv
      inter_event_s  : wall-clock seconds between consecutive events
      coastal_count  : price oscillations that did NOT clear θ between events
      event_freq_1h  : rolling events per hour (over last `rolling_window` events)
      roll_tmv_mean  : rolling mean TMV (momentum proxy)
      roll_R_mean    : rolling mean overshoot ratio
    """
    events = extract_dc_events(prices, theta)
    min_events = max(3, rolling_window // 2)
    if len(events) < min_events:
        return pd.DataFrame(index=prices.index)

    df = events_to_dataframe(events).dropna(subset=["overshoot_ratio", "inter_event_time_s"])

    min_p = max(1, rolling_window // 2)
    # Rolling statistics over the last N events (min_periods=half window so early events contribute)
    df["roll_tmv_mean"] = df["tmv"].rolling(rolling_window, min_periods=min_p).mean()
    df["roll_R_mean"] = df["overshoot_ratio"].rolling(rolling_window, min_periods=min_p).mean()

    # Event frequency: events per hour based on rolling inter-event times
    df["event_freq_1h"] = 3600.0 / df["inter_event_time_s"].rolling(rolling_window, min_periods=min_p).mean()

    # Coastal count: aligned by index join (returns Series indexed by event timestamps)
    coastal = _count_coastals(prices, events)
    df["coastal_count"] = coastal.reindex(df.index)

    # Select and rename final features
    feat_cols = [
        "tmv",
        "overshoot_ratio",
        "inter_event_time_s",
        "coastal_count",
        "event_freq_1h",
        "roll_tmv_mean",
        "roll_R_mean",
    ]
    dc_feats = df[feat_cols].copy()

    # Reindex onto 1-minute grid (forward-fill between events)
    dc_feats = dc_feats.reindex(prices.index, method="ffill")
    dc_feats.columns = [f"dc_{c}" for c in dc_feats.columns]
    return dc_feats


def _count_coastals(prices: pd.Series, events: list[DCEvent]) -> pd.Series:
    """
    Count price oscillations between consecutive DC events that do not clear
    the threshold — these are "coastal" oscillations (noise / indecision).
    Returns a Series indexed by the confirming timestamp of each event.
    """
    if len(events) < 2:
        return pd.Series(dtype=float)

    counts = {}
    price_arr = prices.to_numpy()
    ts_arr = prices.index

    for k in range(len(events) - 1):
        e = events[k]
        e_next = events[k + 1]

        # Slice the raw price ticks between these two events
        mask = (ts_arr > e.index) & (ts_arr < e_next.index)
        segment = price_arr[mask]

        if len(segment) < 3:
            counts[e.index] = 0
            continue

        # Count sign changes in the diff (each zero-crossing = micro-oscillation)
        diffs = np.diff(segment)
        sign_changes = int(np.sum(np.diff(np.sign(diffs)) != 0))
        counts[e.index] = sign_changes

    return pd.Series(counts)


# ---------------------------------------------------------------------------
# Fixed-interval feature pipeline
# ---------------------------------------------------------------------------

def build_fixed_features(
    prices: pd.Series,
    short_window: int = 30,    # minutes
    long_window: int = 120,    # minutes
    hurst_window: int = 500,   # minutes (for realised Hurst in features)
) -> pd.DataFrame:
    """
    Construct calendar-time features on the 1-minute grid.

    Features:
      ret_1m       : 1-minute log return
      ret_5m       : 5-minute log return
      realised_vol : rolling std of 1m returns (short_window)
      autocorr_ret : rolling lag-1 autocorrelation of 1m returns
      hurst_est    : rolling Hurst exponent (long_window)
      vol_ratio    : short_vol / long_vol  (vol-of-vol proxy)
    """
    log_ret = np.log(prices).diff()

    feats = pd.DataFrame(index=prices.index)
    feats["ret_1m"] = log_ret
    feats["ret_5m"] = np.log(prices).diff(5)
    feats["realised_vol"] = log_ret.rolling(short_window).std()
    feats["autocorr_ret"] = (
        log_ret.rolling(short_window)
        .apply(lambda x: x.autocorr(lag=1), raw=False)
    )
    feats["hurst_est"] = (
        log_ret.rolling(hurst_window)
        .apply(_hurst_rs, raw=True)
    )
    long_vol = log_ret.rolling(long_window).std()
    feats["vol_ratio"] = feats["realised_vol"] / long_vol.replace(0, np.nan)

    feats.columns = [f"fx_{c}" for c in feats.columns]
    return feats


def _hurst_rs(series: np.ndarray) -> float:
    """
    Compute the Hurst exponent via the R/S method on a 1D array.
    Returns NaN if the series is too short or degenerate.
    """
    n = len(series)
    if n < 20:
        return float("nan")

    # Remove mean
    mean_adj = series - series.mean()
    cumdev = np.cumsum(mean_adj)
    r = cumdev.max() - cumdev.min()
    s = series.std(ddof=1)
    if s == 0 or r == 0:
        return float("nan")
    return float(np.log(r / s) / np.log(n))


# ---------------------------------------------------------------------------
# Combined feature matrix
# ---------------------------------------------------------------------------

def build_feature_matrix(
    prices: pd.Series,
    theta: float,
    label_series: pd.Series | None = None,
) -> pd.DataFrame:
    """
    Return a single aligned DataFrame with both DC and fixed features.
    Optionally joins a label column.
    """
    dc = build_dc_features(prices, theta)
    fx = build_fixed_features(prices)
    combined = pd.concat([dc, fx], axis=1)

    if label_series is not None:
        combined["regime"] = label_series.reindex(combined.index, method="ffill")

    # Drop rows where either feature set is entirely NaN (warm-up period)
    combined.dropna(how="all", inplace=True)
    return combined
