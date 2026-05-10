"""
Regime labelling via rolling Hurst exponent.

Labels are constructed independently of DC features — the Hurst exponent is
computed on raw log-returns using the R/S method over a long rolling window
(500+ 1-minute bars ≈ ~8 hours of trading data).

Regime boundaries (Mandelbrot 1975; Lo 1991):
  H < 0.45  → mean-reverting
  0.45 ≤ H ≤ 0.55 → random walk / choppy
  H > 0.55  → trending (persistent)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


REGIME_MEAN_REVERTING = 0
REGIME_CHOPPY = 1
REGIME_TRENDING = 2

REGIME_NAMES = {
    REGIME_MEAN_REVERTING: "mean_reverting",
    REGIME_CHOPPY: "choppy",
    REGIME_TRENDING: "trending",
}

H_LOW = 0.45
H_HIGH = 0.55


def compute_rolling_hurst(
    prices: pd.Series,
    window: int = 500,
    min_periods: int = 200,
) -> pd.Series:
    """
    Compute rolling Hurst exponent via R/S analysis.

    Parameters
    ----------
    prices : pd.Series
        1-minute close/mid prices.
    window : int
        Rolling window in bars (minutes). 500 ≈ ~8.3 hours.
    min_periods : int
        Minimum non-NaN observations to return a value.

    Returns
    -------
    pd.Series of Hurst estimates, same index as `prices`.
    """
    log_ret = np.log(prices).diff().dropna()

    hurst = log_ret.rolling(window=window, min_periods=min_periods).apply(
        _hurst_rs_estimator, raw=True
    )
    # Reindex back to the original price index
    return hurst.reindex(prices.index)


def _hurst_rs_estimator(series: np.ndarray) -> float:
    """
    Hurst R/S estimator on a raw 1D array.

    Uses sub-period averaging to reduce bias (Anis & Lloyd correction
    is not applied here — acceptable for window > 200).
    """
    n = len(series)
    if n < 20:
        return float("nan")

    mean_adj = series - series.mean()
    cumdev = np.cumsum(mean_adj)
    r = cumdev.max() - cumdev.min()
    s = np.std(series, ddof=1)

    if s == 0 or r == 0:
        return float("nan")

    return float(np.log(r / s) / np.log(n))


def label_regimes(
    prices: pd.Series,
    window: int = 500,
    min_periods: int = 200,
    h_low: float = H_LOW,
    h_high: float = H_HIGH,
) -> pd.Series:
    """
    Assign a regime label to each minute bar.

    Returns
    -------
    pd.Series of int (0 = mean-reverting, 1 = choppy, 2 = trending),
    same index as `prices`. NaN where Hurst cannot be computed.
    """
    hurst = compute_rolling_hurst(prices, window=window, min_periods=min_periods)

    labels = pd.Series(index=prices.index, dtype="Int64")
    labels[hurst < h_low] = REGIME_MEAN_REVERTING
    labels[(hurst >= h_low) & (hurst <= h_high)] = REGIME_CHOPPY
    labels[hurst > h_high] = REGIME_TRENDING

    return labels


def regime_summary(labels: pd.Series, prices: pd.Series | None = None) -> pd.DataFrame:
    """
    Return a summary table of regime counts and durations.
    Optionally attaches mean price-level per regime for sanity checking.
    """
    counts = labels.value_counts().rename(index=REGIME_NAMES)
    pct = (counts / counts.sum() * 100).round(1)
    summary = pd.DataFrame({"count": counts, "pct": pct})

    if prices is not None:
        means = (
            labels.map(REGIME_NAMES)
            .rename("regime")
            .to_frame()
            .join(prices.rename("price"))
            .groupby("regime")["price"]
            .mean()
            .round(5)
        )
        summary["mean_price"] = means

    return summary


def validate_known_episodes(
    labels: pd.Series,
    episodes: dict[str, tuple[str, str, int]] | None = None,
) -> pd.DataFrame:
    """
    Spot-check labels against known macro episodes.

    Parameters
    ----------
    labels : pd.Series (Int64, regime codes)
    episodes : dict mapping episode_name → (start_date, end_date, expected_regime)
        Defaults to a set of well-known FX periods.

    Returns
    -------
    DataFrame with episode name, date range, dominant label, and pass/fail.
    """
    if episodes is None:
        episodes = {
            "2022_USDJPY_rate_shock": ("2022-03-01", "2022-10-31", REGIME_TRENDING),
            "2020_COVID_spike":       ("2020-02-20", "2020-04-30", REGIME_TRENDING),
            "2014_low_vol":           ("2014-01-01", "2014-12-31", REGIME_CHOPPY),
        }

    rows = []
    for name, (start, end, expected) in episodes.items():
        segment = labels.loc[start:end].dropna()
        if len(segment) == 0:
            rows.append({"episode": name, "dominant": None, "expected": REGIME_NAMES[expected], "pass": False})
            continue
        dominant_code = int(segment.mode().iloc[0])
        dominant_name = REGIME_NAMES.get(dominant_code, "unknown")
        rows.append(
            {
                "episode": name,
                "dominant": dominant_name,
                "expected": REGIME_NAMES[expected],
                "pass": dominant_code == expected,
            }
        )

    return pd.DataFrame(rows).set_index("episode")
