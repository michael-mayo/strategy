"""Data access layer for downloading and caching daily price data.

Exposes a single public function, :func:`download_data`, which fetches
adjusted daily OHLC price data from Yahoo Finance and caches it on disk so
that repeated calls with the same parameters do not hit the network again.
"""

from __future__ import annotations

import time
from datetime import date, timedelta
from pathlib import Path
from typing import NamedTuple

import pandas as pd
import yfinance as yf

# Default universe of tickers to download when none are supplied.
DEFAULT_SYMBOLS = ["QQQ", "TQQQ", "DBMF", "GLD", "VOO", "VGLT"]

# Default years of history. 7 is the longest window over which every ticker
# in DEFAULT_SYMBOLS — including DBMF (inception 2019-05-08) — has full,
# matching history; 8 would predate DBMF's inception.
DEFAULT_YEARS = 7

# Source indicator values returned alongside each ticker's data.
SOURCE_CACHE = "cache"
SOURCE_DOWNLOAD = "download"


class SymbolData(NamedTuple):
    """Price data for one ticker plus where it came from.

    ``source`` is :data:`SOURCE_CACHE` when the data was served from a
    cached CSV, or :data:`SOURCE_DOWNLOAD` when it was fetched fresh from
    Yahoo.
    """

    frame: pd.DataFrame
    source: str


# One CSV per ticker lives here.
CACHE_DIR = Path(__file__).resolve().parent / "data_cache"

# Pause between successive Yahoo requests to avoid rate limiting.
REQUEST_DELAY_SECONDS = 2

# Transient-failure retry policy for a single ticker download.
MAX_DOWNLOAD_ATTEMPTS = 3
# Seconds to wait before each retry; grows with each attempt (backoff).
RETRY_BACKOFF_SECONDS = 5

# Columns we keep from Yahoo's response.
_PRICE_COLUMNS = ["Open", "High", "Low", "Close"]


def _start_date(reference: date, years: int) -> date:
    """Return the start date ``years`` years before ``reference``, floored
    to the first of that month.

    Flooring the day to 1 means, e.g., a raw target of 10 Apr 2019 becomes
    1 Apr 2019. Setting the day to 1 also sidesteps the Feb 29 edge case.
    """
    return reference.replace(year=reference.year - years, day=1)


def _cache_path(symbol: str, years: int, today: date) -> Path:
    """Build the cache filename ``<TICKER>_<Y>_<DATE>.csv`` for a ticker.

    The date component means the file is invalidated whenever the current
    date (or ``years``) changes, forcing a fresh download.
    """
    return CACHE_DIR / f"{symbol}_{years}_{today:%Y-%m-%d}.csv"


def _load_from_cache(path: Path) -> pd.DataFrame:
    """Load a cached CSV back into a DataFrame with a parsed date index."""
    return pd.read_csv(path, index_col=0, parse_dates=True)


def _download_symbol(symbol: str, start: date, end: date) -> pd.DataFrame:
    """Download adjusted daily OHLC data for a single ticker from Yahoo.

    ``auto_adjust=True`` makes Yahoo return split/dividend adjusted prices.

    Yahoo intermittently returns an empty response (or raises) for a valid
    ticker under rate limiting or transient network faults. To ride those
    out, the request is retried up to :data:`MAX_DOWNLOAD_ATTEMPTS` times
    with a linear backoff of :data:`RETRY_BACKOFF_SECONDS` per attempt. The
    last error is re-raised only if every attempt fails.
    """
    last_error: Exception | None = None

    for attempt in range(1, MAX_DOWNLOAD_ATTEMPTS + 1):
        if attempt > 1:
            wait = RETRY_BACKOFF_SECONDS * (attempt - 1)
            print(
                f"  {symbol}: download attempt {attempt - 1} failed "
                f"({last_error}); retrying in {wait}s "
                f"({attempt}/{MAX_DOWNLOAD_ATTEMPTS})..."
            )
            time.sleep(wait)

        try:
            df = yf.download(
                symbol,
                start=start,
                # Yahoo's ``end`` is exclusive, so add a day to include ``today``.
                end=end + timedelta(days=1),
                interval="1d",
                auto_adjust=True,
                progress=False,
            )
        except Exception as exc:  # noqa: BLE001 - retry on any Yahoo/network error
            last_error = exc
            continue

        if df.empty:
            last_error = ValueError(
                f"No data returned from Yahoo for symbol '{symbol}'."
            )
            continue

        # For a single ticker yfinance may return MultiIndex columns; flatten them.
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df.index.name = "Date"
        return df[_PRICE_COLUMNS]

    raise RuntimeError(
        f"Failed to download '{symbol}' after {MAX_DOWNLOAD_ATTEMPTS} "
        f"attempts. Last error: {last_error}"
    )


def download_data(
    symbols: list[str] | None = None,
    years: int = DEFAULT_YEARS,
) -> dict[str, SymbolData]:
    """Download (or load from cache) adjusted daily OHLC price data.

    Parameters
    ----------
    symbols:
        Tickers to fetch. Defaults to :data:`DEFAULT_SYMBOLS`
        (``QQQ, TQQQ, DBMF, GLD, VOO, VGLT``).
    years:
        Number of years of history to retrieve, measured back from today
        (then floored to the first of the month). Defaults to ``7``, the
        longest window over which every ticker in the default universe —
        including DBMF, which launched on 2019-05-08 — has full, matching
        history. (8 years would predate DBMF's inception.)

    Returns
    -------
    dict
        Mapping of ticker symbol to a :class:`SymbolData` named tuple with
        two fields: ``frame`` (a DataFrame of adjusted ``Open``, ``High``,
        ``Low`` and ``Close`` prices indexed by date) and ``source``
        (:data:`SOURCE_CACHE` if served from disk, :data:`SOURCE_DOWNLOAD`
        if fetched fresh from Yahoo).

    Notes
    -----
    Data is cached one file per ticker in ``data_cache/`` and named
    ``<TICKER>_<Y>_<DATE>.csv``. A cached file is reused only when the
    ticker, ``years`` and current date all match; otherwise the data is
    re-downloaded and stale files for that ticker are removed. A
    :data:`REQUEST_DELAY_SECONDS` pause is inserted between successive
    network downloads to avoid rate limiting.
    """
    if symbols is None:
        symbols = list(DEFAULT_SYMBOLS)

    CACHE_DIR.mkdir(exist_ok=True)

    today = date.today()
    start = _start_date(today, years)

    data: dict[str, SymbolData] = {}
    downloaded_any = False

    for symbol in symbols:
        path = _cache_path(symbol, years, today)

        if path.exists():
            data[symbol] = SymbolData(_load_from_cache(path), SOURCE_CACHE)
            continue

        # Space out network requests, but only between actual downloads.
        if downloaded_any:
            time.sleep(REQUEST_DELAY_SECONDS)

        df = _download_symbol(symbol, start, today)
        downloaded_any = True

        # Remove any stale cache files for this ticker before writing.
        for stale in CACHE_DIR.glob(f"{symbol}_*.csv"):
            stale.unlink()

        df.to_csv(path)
        data[symbol] = SymbolData(df, SOURCE_DOWNLOAD)

    return data


def _print_summary(result: dict[str, SymbolData]) -> None:
    """Print a tidy, column-aligned summary table of a download result."""
    headers = ["Ticker", "Rows", "Start", "End", "Source"]
    # Alignment per column: numbers right-justified, text left-justified.
    aligns = ["<", ">", "<", "<", "<"]

    rows = [
        [
            ticker,
            f"{len(item.frame):,}",
            str(item.frame.index.min().date()),
            str(item.frame.index.max().date()),
            item.source,
        ]
        for ticker, item in result.items()
    ]

    widths = [
        max(len(headers[col]), *(len(row[col]) for row in rows))
        for col in range(len(headers))
    ]

    def line(cells: list[str]) -> str:
        return "  ".join(
            f"{cell:{aligns[col]}{widths[col]}}" for col, cell in enumerate(cells)
        )

    print(line(headers))
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print(line(row))


if __name__ == "__main__":
    _print_summary(download_data())
