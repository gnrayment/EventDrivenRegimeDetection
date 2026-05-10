"""
Directional Change (DC) event extraction.

A DC event fires when price moves by threshold θ from the last confirmed
extreme. The series is represented as alternating upturn/downturn events.
The period between a confirmed DC event and the next reversal is the
"overshoot" (OS) phase.

References:
  Glattfelder, Dupuis & Olsen (2011) "Patterns in high-frequency FX data"
  Golub, Glattfelder & Olsen (2016) "The Alpha Engine"
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Iterator

import numpy as np
import pandas as pd


class Mode(Enum):
    UPTURN = auto()   # watching for a downturn DC event
    DOWNTURN = auto() # watching for an upturn DC event


@dataclass
class DCEvent:
    """A single confirmed DC event."""
    index: pd.Timestamp       # timestamp of the confirming tick
    direction: str            # 'up' or 'down'
    extreme_price: float      # price at the previous confirmed extreme
    confirm_price: float      # price that triggered the event
    tmv: float                # |confirm_price - extreme_price| / extreme_price
    # Filled in after the next event is confirmed:
    overshoot: float = 0.0    # excess beyond confirm_price before reversal
    overshoot_ratio: float = 0.0  # overshoot / tmv  (R in the spec)
    inter_event_time: float = 0.0  # seconds to next DC event


def extract_dc_events(
    prices: pd.Series,
    theta: float,
) -> list[DCEvent]:
    """
    Run the DC finite state machine over a price series.

    Parameters
    ----------
    prices : pd.Series
        Mid-prices (or close prices) indexed by pd.Timestamp.
    theta : float
        Threshold as a decimal fraction (e.g. 0.001 for 0.1%).

    Returns
    -------
    list[DCEvent]
        Chronologically ordered DC events with overshoot and inter-event
        time filled in (last event has these fields set to NaN).
    """
    if len(prices) < 2:
        return []

    timestamps = prices.index
    values = prices.to_numpy(dtype=np.float64)

    events: list[DCEvent] = []

    # Initialise FSM from first tick
    extreme_price = values[0]
    extreme_time = timestamps[0]
    mode = Mode.UPTURN  # arbitrary starting mode; first event will correct it

    # Track the running extreme in the OS phase
    os_extreme = values[0]

    for i in range(1, len(values)):
        price = values[i]
        ts = timestamps[i]

        if mode == Mode.UPTURN:
            # Watching for a downturn: price must fall θ from last high
            os_extreme = max(os_extreme, price)
            if price <= extreme_price * (1.0 - theta):
                # DC downturn confirmed
                tmv = (extreme_price - price) / extreme_price
                evt = DCEvent(
                    index=ts,
                    direction="down",
                    extreme_price=extreme_price,
                    confirm_price=price,
                    tmv=tmv,
                )
                events.append(evt)
                # New extreme is the confirm price; mode flips
                extreme_price = price
                extreme_time = ts
                os_extreme = price
                mode = Mode.DOWNTURN

        else:  # DOWNTURN — watching for an upturn
            os_extreme = min(os_extreme, price)
            if price >= extreme_price * (1.0 + theta):
                # DC upturn confirmed
                tmv = (price - extreme_price) / extreme_price
                evt = DCEvent(
                    index=ts,
                    direction="up",
                    extreme_price=extreme_price,
                    confirm_price=price,
                    tmv=tmv,
                )
                events.append(evt)
                extreme_price = price
                extreme_time = ts
                os_extreme = price
                mode = Mode.UPTURN

    # Back-fill overshoot and inter-event time between consecutive events
    for k in range(len(events) - 1):
        e_curr = events[k]
        e_next = events[k + 1]

        # Overshoot: how far price went past confirm_price before reversing
        if e_curr.direction == "down":
            # After a downturn confirm, price can continue falling (overshoot)
            overshoot = max(0.0, e_curr.confirm_price - e_next.extreme_price)
        else:
            overshoot = max(0.0, e_next.extreme_price - e_curr.confirm_price)

        e_curr.overshoot = overshoot
        e_curr.overshoot_ratio = overshoot / e_curr.tmv if e_curr.tmv > 0 else 0.0
        e_curr.inter_event_time = (
            e_next.index - e_curr.index
        ).total_seconds()

    # Last event: set fields to NaN to signal "incomplete"
    if events:
        events[-1].overshoot = float("nan")
        events[-1].overshoot_ratio = float("nan")
        events[-1].inter_event_time = float("nan")

    return events


def events_to_dataframe(events: list[DCEvent]) -> pd.DataFrame:
    """Convert a list of DCEvent objects to a tidy DataFrame."""
    if not events:
        return pd.DataFrame()
    return pd.DataFrame(
        {
            "timestamp": [e.index for e in events],
            "direction": [e.direction for e in events],
            "extreme_price": [e.extreme_price for e in events],
            "confirm_price": [e.confirm_price for e in events],
            "tmv": [e.tmv for e in events],
            "overshoot": [e.overshoot for e in events],
            "overshoot_ratio": [e.overshoot_ratio for e in events],
            "inter_event_time_s": [e.inter_event_time for e in events],
        }
    ).set_index("timestamp")


def run_threshold_sweep(
    prices: pd.Series,
    thetas: list[float] | None = None,
) -> dict[float, pd.DataFrame]:
    """
    Extract DC events for multiple thresholds and return a dict of DataFrames.
    Used for threshold sensitivity analysis (Stage 5).
    """
    if thetas is None:
        thetas = [0.0005, 0.001, 0.0025, 0.005]  # 0.05%, 0.1%, 0.25%, 0.5%
    return {theta: events_to_dataframe(extract_dc_events(prices, theta)) for theta in thetas}
