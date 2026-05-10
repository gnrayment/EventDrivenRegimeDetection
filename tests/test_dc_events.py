"""Smoke tests for the DC event FSM."""

import pandas as pd
import numpy as np
import pytest

from src.dc_events import extract_dc_events, events_to_dataframe


def _make_prices(values: list[float], freq: str = "1min") -> pd.Series:
    idx = pd.date_range("2020-01-01", periods=len(values), freq=freq, tz="UTC")
    return pd.Series(values, index=idx, name="mid")


def test_no_events_flat_series():
    prices = _make_prices([1.1000] * 100)
    events = extract_dc_events(prices, theta=0.001)
    assert events == []


def test_single_upturn():
    # Prices: drop 0.2% then recover — should fire one downturn then one upturn
    base = 1.1000
    down = base * (1 - 0.002)   # 0.2% drop → fires downturn at theta=0.1%
    up = down * (1 + 0.002)     # 0.2% rise → fires upturn
    prices = _make_prices([base, down, up])
    events = extract_dc_events(prices, theta=0.001)
    assert len(events) >= 1


def test_event_directions_alternate():
    # Zigzag: each move clears theta, so directions must alternate
    theta = 0.001
    p = 1.1000
    vals = [p]
    for _ in range(10):
        p *= (1 + theta * 1.5)
        vals.append(p)
        p *= (1 - theta * 1.5)
        vals.append(p)

    events = extract_dc_events(_make_prices(vals), theta=theta)
    directions = [e.direction for e in events]
    for i in range(1, len(directions)):
        assert directions[i] != directions[i - 1], "Consecutive events must alternate"


def test_overshoot_ratio_non_negative():
    theta = 0.001
    np.random.seed(0)
    prices = _make_prices(list(np.cumprod(1 + np.random.randn(500) * 0.0005) * 1.1))
    events = extract_dc_events(prices, theta=theta)
    for e in events[:-1]:  # last event has NaN
        assert e.overshoot_ratio >= 0.0


def test_dataframe_has_expected_columns():
    theta = 0.001
    np.random.seed(1)
    prices = _make_prices(list(np.cumprod(1 + np.random.randn(1000) * 0.0005) * 1.1))
    events = extract_dc_events(prices, theta=theta)
    df = events_to_dataframe(events)
    expected = {"direction", "extreme_price", "confirm_price", "tmv", "overshoot", "overshoot_ratio", "inter_event_time_s"}
    assert expected.issubset(set(df.columns))
