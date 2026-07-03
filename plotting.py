"""Plotting layer: render return/momentum analytics for a set of tickers.

Each high-level function (:func:`plot_log_prices`, :func:`plot_momentum`)
fetches adjusted closes via :mod:`data_access`, computes a series per ticker
via :mod:`analytics`, and renders them as a line chart saved to a PNG. The
generic :func:`plot_series` helper can be reused directly with any
``{label: Series}`` mapping.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless-safe backend (no display needed under WSL)

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter, StrMethodFormatter

import analytics
from data_access import DEFAULT_YEARS, download_data

# Tickers to display, in fixed order (colours are assigned by this order).
# Same universe as data_access.DEFAULT_SYMBOLS, excluding the leveraged TQQQ.
DEFAULT_TICKERS = ["QQQ", "DBMF", "GLD", "VOO", "VGLT"]

# Colourblind-safe categorical palette (fixed order, never cycled).
_PALETTE = ["#2a78d6", "#1baf7a", "#eda100", "#008300", "#4a3aa7", "#e34948", "#e87ba4"]

# Bold, high-contrast colours for emphasised strategy lines on the equity
# chart — distinct from the categorical palette used for baselines.
_STRATEGY_COLOURS = ["#0b0b0b", "#d1490a"]

DEFAULT_LOG_OUTFILE = "log-prices.png"
DEFAULT_MOMENTUM_OUTFILE = "momentum.png"
DEFAULT_EQUITY_OUTFILE = "equity.png"


def _close_prices(tickers: list[str], years: int) -> dict[str, pd.Series]:
    """Return a ``{ticker: close-price Series}`` map from the data layer."""
    data = download_data(tickers, years=years)
    return {ticker: data[ticker].frame["Close"].dropna() for ticker in tickers}


def plot_series(
    series_by_label: dict[str, pd.Series],
    labels: list[str],
    *,
    title: str,
    ylabel: str,
    outfile: str,
    baseline: float | None = 0.0,
    percent: bool = False,
    y_thousands: bool = False,
) -> str:
    """Plot one line per label with shared styling and save to ``outfile``.

    Parameters
    ----------
    series_by_label:
        Mapping of label to the ``Series`` to plot for it.
    labels:
        Labels to draw, in the order colours from :data:`_PALETTE` are
        assigned. Each line is also direct-labelled at its right-hand end
        so identity never depends on colour alone.
    title, ylabel:
        Chart title and y-axis label.
    outfile:
        Path of the PNG to write.
    baseline:
        If not ``None``, draw a horizontal reference line at this value.
    percent:
        If ``True``, format the y-axis as percentages (values are fractions).
    y_thousands:
        If ``True``, format the y-axis with thousands separators (e.g. for
        currency values). Ignored when ``percent`` is set.

    Returns
    -------
    str
        The path of the saved figure.
    """
    fig, ax = plt.subplots(figsize=(12, 7))

    for i, label in enumerate(labels):
        series = series_by_label[label].dropna()
        if series.empty:
            continue

        colour = _PALETTE[i % len(_PALETTE)]
        ax.plot(series.index, series.values, color=colour, linewidth=1.5, label=label)
        ax.annotate(
            label,
            xy=(series.index[-1], series.iloc[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=colour,
        )

    if baseline is not None:
        ax.axhline(baseline, color="#52514e", linewidth=0.8, alpha=0.6)

    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    elif y_thousands:
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))

    ax.set_title(title)
    ax.set_xlabel("t (date)")
    ax.set_ylabel(ylabel)
    ax.legend(loc="upper left", frameon=False)
    ax.grid(True, color="#000000", alpha=0.08, linewidth=0.6)
    ax.margins(x=0.02)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    fig.tight_layout()
    fig.savefig(outfile, dpi=130)
    plt.close(fig)

    print(f"Saved plot to {outfile}")
    return outfile


def plot_log_prices(
    tickers: list[str] | None = None,
    years: int = DEFAULT_YEARS,
    outfile: str = DEFAULT_LOG_OUTFILE,
) -> str:
    """Plot cumulative log return ``ln(Pt) - ln(P0)`` of close prices.

    Parameters
    ----------
    tickers:
        Symbols to plot, in the order colours are assigned. Defaults to
        :data:`DEFAULT_TICKERS`.
    years:
        Years of history to request from the data layer. Defaults to
        :data:`data_access.DEFAULT_YEARS`.
    outfile:
        Path of the PNG to write. Defaults to ``log-prices.png``.

    Returns
    -------
    str
        The path of the saved figure.
    """
    if tickers is None:
        tickers = list(DEFAULT_TICKERS)

    closes = _close_prices(tickers, years)
    series = {
        ticker: analytics.cumulative_log_return(close)
        for ticker, close in closes.items()
    }

    return plot_series(
        series,
        tickers,
        title=f"Cumulative log return  ln(Pₜ) − ln(P₀)  ·  {years}-year daily close",
        ylabel="ln(Pₜ) − ln(P₀)",
        outfile=outfile,
        baseline=0.0,
    )


def plot_momentum(
    tickers: list[str] | None = None,
    years: int = DEFAULT_YEARS,
    outfile: str = DEFAULT_MOMENTUM_OUTFILE,
) -> str:
    """Plot running momentum (0.5·6m + 0.5·12m log return) per ticker.

    Parameters
    ----------
    tickers:
        Symbols to plot, in the order colours are assigned. Defaults to
        :data:`DEFAULT_TICKERS`.
    years:
        Years of history to request from the data layer. Defaults to
        :data:`data_access.DEFAULT_YEARS`.
    outfile:
        Path of the PNG to write. Defaults to ``momentum.png``.

    Returns
    -------
    str
        The path of the saved figure.
    """
    if tickers is None:
        tickers = list(DEFAULT_TICKERS)

    closes = _close_prices(tickers, years)
    series = {ticker: analytics.momentum(close) for ticker, close in closes.items()}

    return plot_series(
        series,
        tickers,
        title=(
            "Running momentum  0.5·(6-month return) + 0.5·(12-month return)  "
            f"·  {years}-year daily close"
        ),
        ylabel="Momentum (blended trailing log return)",
        outfile=outfile,
        baseline=0.0,
        percent=True,
    )


def plot_equity(
    strategies: dict[str, pd.Series],
    baseline_equities: dict[str, pd.Series] | None = None,
    outfile: str = DEFAULT_EQUITY_OUTFILE,
    initial_balance: float | None = None,
) -> str:
    """Plot one or more strategy equity curves against buy-&-hold baselines.

    Strategies are drawn as bold, high-contrast lines on top (colours from
    :data:`_STRATEGY_COLOURS`) and direct-labelled at their right-hand end;
    each baseline is a thinner coloured line beneath (colours from
    :data:`_PALETTE`, in the order given). A legend identifies every series.

    Parameters
    ----------
    strategies:
        Ordered mapping of strategy label to its daily equity curve.
    baseline_equities:
        Ordered mapping of baseline label to its daily equity curve.
    outfile:
        Path of the PNG to write. Defaults to ``equity.png``.
    initial_balance:
        If given, draw a horizontal reference line at the starting capital.

    Returns
    -------
    str
        The path of the saved figure.
    """
    baseline_equities = baseline_equities or {}
    fig, ax = plt.subplots(figsize=(12, 7))

    for i, (label, series) in enumerate(baseline_equities.items()):
        curve = series.dropna()
        ax.plot(
            curve.index,
            curve.values,
            color=_PALETTE[i % len(_PALETTE)],
            linewidth=1.3,
            alpha=0.85,
            label=label,
        )

    # Strategies on top: bold, high-contrast, direct-labelled.
    for i, (label, series) in enumerate(strategies.items()):
        curve = series.dropna()
        colour = _STRATEGY_COLOURS[i % len(_STRATEGY_COLOURS)]
        ax.plot(curve.index, curve.values, color=colour, linewidth=2.4, label=label, zorder=5 + i)
        ax.annotate(
            label,
            xy=(curve.index[-1], curve.iloc[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            fontweight="bold",
            color=colour,
        )

    if initial_balance is not None:
        ax.axhline(initial_balance, color="#52514e", linewidth=0.8, alpha=0.6)

    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_title("Backtest equity curve  ·  momentum strategies vs buy-&-hold baselines")
    ax.set_xlabel("t (date)")
    ax.set_ylabel("Portfolio value")
    ax.legend(loc="upper left", frameon=False, ncol=2)
    ax.grid(True, color="#000000", alpha=0.08, linewidth=0.6)
    ax.margins(x=0.02)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    fig.tight_layout()
    fig.savefig(outfile, dpi=130)
    plt.close(fig)

    print(f"Saved plot to {outfile}")
    return outfile
