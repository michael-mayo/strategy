"""Return and momentum analytics for daily price series.

Pure, dependency-light functions that operate on a pandas ``Series`` of
prices (typically adjusted closes). Nothing here touches the network, the
filesystem, or matplotlib, so these functions can be reused by any program
that already holds a price series.

All returns use the *log* convention (``ln(Pt) - ln(Ps)``) so that they are
additive over time and consistent across the whole project.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Trailing windows for momentum, measured in trading days (~21 per month).
TRADING_DAYS_6M = 126
TRADING_DAYS_12M = 252

# Default weights blending the two windows into a single momentum score.
DEFAULT_WEIGHT_6M = 0.5
DEFAULT_WEIGHT_12M = 0.5


def cumulative_log_return(close: pd.Series) -> pd.Series:
    """Cumulative log return relative to the first observed close.

    Returns ``ln(Pt) - ln(P0)``, a series that starts at 0 and places any
    ticker on a common, additive scale regardless of its price level.
    """
    return np.log(close) - np.log(close.iloc[0])


def trailing_log_return(close: pd.Series, periods: int) -> pd.Series:
    """Trailing log return over ``periods`` rows: ``ln(Pt) - ln(P_{t-periods})``.

    The first ``periods`` rows are NaN, as no lookback price exists there.
    """
    log_close = np.log(close)
    return log_close - log_close.shift(periods)


def momentum(
    close: pd.Series,
    weight_6m: float = DEFAULT_WEIGHT_6M,
    weight_12m: float = DEFAULT_WEIGHT_12M,
) -> pd.Series:
    """Blended momentum: a weighted mix of trailing 6m and 12m log returns.

    Defaults to ``0.5 * r_6m + 0.5 * r_12m`` using :data:`TRADING_DAYS_6M`
    and :data:`TRADING_DAYS_12M` as the windows. The result is NaN until at
    least 12 months (:data:`TRADING_DAYS_12M` rows) of history is available.
    """
    return (
        weight_6m * trailing_log_return(close, TRADING_DAYS_6M)
        + weight_12m * trailing_log_return(close, TRADING_DAYS_12M)
    )
