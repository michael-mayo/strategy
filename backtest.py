"""Backtest a single-asset monthly momentum-rotation strategy.

Strategy rules
--------------
* Trading happens only at the **open of the first trading day of each month**.
* On that day the strategy holds the single ticker with the highest momentum
  score (see :func:`analytics.momentum`) measured at the **close of the
  previous trading day**.
* The portfolio is always 100% invested in that one ticker (or, briefly,
  in cash while switching). If the held ticker is unchanged from the month
  before, no trade is made and no fee is paid.
* A flat ``fee`` is charged per order. Switching assets is a sell followed by
  a buy, so it costs two fees; the very first entry costs one.

Substitutions
-------------
The momentum *signal* is always computed on the base universe, but execution
can be redirected via a ``substitutions`` map. For example
``{"QQQ": "TQQQ"}`` keeps ranking on QQQ's momentum but, whenever QQQ is the
pick, holds TQQQ instead. This gives two comparable variants,
``Strategy(QQQ)`` and ``Strategy(TQQQ)``.

Momentum needs 12 months of history, so the simulation begins at the first
month-start for which every ticker in the universe has a defined momentum
score on the prior day — i.e. roughly 12 months into the data.

Baselines
---------
For comparison the same window is also run as simple buy-&-hold portfolios:
one per individual ticker, plus an equally weighted split of the whole
universe. All start from the same balance on the same day as the strategy.

The module is importable: call :func:`run_backtest` to get a
:class:`BacktestResult`, or run it as a script for a printed summary.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import NamedTuple

import numpy as np
import pandas as pd

import analytics
from data_access import DEFAULT_YEARS, download_data

# Same default universe as the charts (data_access.DEFAULT_SYMBOLS minus TQQQ).
DEFAULT_TICKERS = ["QQQ", "DBMF", "GLD", "VOO", "VGLT"]

DEFAULT_BALANCE = 10_000.0
DEFAULT_FEE = 3.0

# Trading days per year, used to annualise daily-return statistics.
_TRADING_DAYS_PER_YEAR = 252


class Trade(NamedTuple):
    """A single executed order."""

    date: pd.Timestamp
    action: str  # "BUY" or "SELL"
    ticker: str
    price: float  # execution price (the day's open)
    shares: float
    fee: float


class Recommendation(NamedTuple):
    """The ticker the strategy would hold given a momentum signal date."""

    as_of: pd.Timestamp  # the close date the signal is read from
    signal_ticker: str  # top-momentum ticker in the base universe
    executed_ticker: str  # what is actually held (after substitutions)
    score: float  # the winning momentum score


@dataclass
class Baseline:
    """A buy-&-hold benchmark: its equity curve and summary statistics."""

    name: str
    equity: pd.Series
    stats: dict[str, float]


@dataclass
class BacktestResult:
    """Everything produced by a backtest run."""

    name: str
    equity: pd.Series  # daily portfolio value over the simulation window
    trades: list[Trade]
    holdings: pd.Series  # ticker held at each monthly rebalance, indexed by date
    stats: dict[str, float]
    baselines: dict[str, Baseline]  # buy-&-hold benchmarks over the same window
    tickers: list[str]
    initial_balance: float
    fee: float
    substitutions: dict[str, str] = field(default_factory=dict)
    # Forward-looking picks (not part of the simulated history).
    recommendation_prev_month: Recommendation | None = None
    recommendation_current: Recommendation | None = None


def _price_frames(
    tickers: list[str], years: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return aligned ``(opens, closes)`` DataFrames for ``tickers``.

    Columns are tickers; rows are the trading days common to all of them.
    """
    data = download_data(tickers, years=years)
    opens = pd.DataFrame({t: data[t].frame["Open"] for t in tickers})
    closes = pd.DataFrame({t: data[t].frame["Close"] for t in tickers})

    common = opens.dropna().index.intersection(closes.dropna().index)
    return opens.loc[common], closes.loc[common]


def _rebalance_dates(index: pd.DatetimeIndex, momentum: pd.DataFrame) -> list:
    """First trading day of each month that has a valid signal on the prior day.

    Months in the 12-month warm-up (where the previous day's momentum is NaN
    for any ticker) are skipped, which is what starts the simulation ~12
    months into the data.
    """
    # First occurrence of each calendar month = first trading day of the month.
    month_starts = index[~index.to_period("M").duplicated()]

    dates = []
    for day in month_starts:
        pos = index.get_loc(day)
        if pos == 0:
            continue  # no previous day to read a signal from
        prev_day = index[pos - 1]
        if momentum.loc[prev_day].isna().any():
            continue  # still in the momentum warm-up period
        dates.append(day)
    return dates


def _performance_stats(equity: pd.Series, initial_balance: float) -> dict[str, float]:
    """Core return/risk statistics computed from a daily equity curve."""
    final = float(equity.iloc[-1])
    total_return = final / initial_balance - 1.0

    span_days = (equity.index[-1] - equity.index[0]).days
    years = span_days / 365.25
    cagr = (final / initial_balance) ** (1.0 / years) - 1.0 if years > 0 else float("nan")

    daily_returns = equity.pct_change().dropna()
    ann_vol = float(daily_returns.std() * np.sqrt(_TRADING_DAYS_PER_YEAR))
    sharpe = (
        float(daily_returns.mean() / daily_returns.std() * np.sqrt(_TRADING_DAYS_PER_YEAR))
        if daily_returns.std() > 0
        else float("nan")
    )

    drawdown = equity / equity.cummax() - 1.0
    max_drawdown = float(drawdown.min())

    # Win rate over calendar months.
    monthly = equity.resample("ME").last().pct_change().dropna()
    monthly_win_rate = float((monthly > 0).mean()) if len(monthly) else float("nan")

    return {
        "initial_balance": initial_balance,
        "final_balance": final,
        "total_return": total_return,
        "cagr": cagr,
        "ann_volatility": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "monthly_win_rate": monthly_win_rate,
        "years": years,
    }


def _buy_hold_equity(
    opens: pd.DataFrame,
    closes: pd.DataFrame,
    weights: dict[str, float],
    start_date: pd.Timestamp,
    initial_balance: float,
    fee: float,
) -> pd.Series:
    """Daily equity of a buy-&-hold portfolio bought at ``start_date`` open.

    Each ticker's target weight of the balance is invested at that day's
    open (one ``fee`` per position) and held unchanged to the end.
    """
    window = closes.loc[start_date:].index
    shares = {
        ticker: (weight * initial_balance - fee) / float(opens.at[start_date, ticker])
        for ticker, weight in weights.items()
    }
    holdings = pd.Series(shares)
    # value_t = sum_i shares_i * close_i,t
    return closes.loc[window, list(weights)].mul(holdings, axis=1).sum(axis=1)


def _single_baseline(
    opens: pd.DataFrame,
    closes: pd.DataFrame,
    ticker: str,
    start_date: pd.Timestamp,
    initial_balance: float,
    fee: float,
) -> Baseline:
    """A single-ticker buy-&-hold baseline."""
    equity = _buy_hold_equity(
        opens, closes, {ticker: 1.0}, start_date, initial_balance, fee
    )
    stats = _performance_stats(equity, initial_balance)
    stats["total_fees"] = fee  # a single buy
    return Baseline(f"B&H {ticker}", equity, stats)


def _build_baselines(
    opens: pd.DataFrame,
    closes: pd.DataFrame,
    tickers: list[str],
    extra: list[str],
    start_date: pd.Timestamp,
    initial_balance: float,
    fee: float,
) -> dict[str, Baseline]:
    """Build the per-ticker, equal-weight, and any extra buy-&-hold baselines.

    ``extra`` tickers get their own single-ticker baseline but are excluded
    from the equal-weight blend (which spans the signal universe only). They
    are appended last so the universe/equal-weight colours stay stable.
    """
    baselines: dict[str, Baseline] = {}

    # One baseline per single ticker (order matches the chart palette).
    for ticker in tickers:
        baselines[f"B&H {ticker}"] = _single_baseline(
            opens, closes, ticker, start_date, initial_balance, fee
        )

    # Equally weighted split across the whole universe.
    weight = 1.0 / len(tickers)
    equity = _buy_hold_equity(
        opens, closes, {t: weight for t in tickers}, start_date, initial_balance, fee
    )
    stats = _performance_stats(equity, initial_balance)
    stats["total_fees"] = fee * len(tickers)  # one buy per ticker
    baselines["B&H EqualWeight"] = Baseline("B&H EqualWeight", equity, stats)

    # Extra buy-&-hold baselines outside the signal universe (e.g. TQQQ).
    for ticker in extra:
        baselines[f"B&H {ticker}"] = _single_baseline(
            opens, closes, ticker, start_date, initial_balance, fee
        )

    return baselines


def _recommendation(
    momentum: pd.DataFrame,
    as_of: pd.Timestamp,
    substitutions: dict[str, str],
) -> Recommendation:
    """Build the recommended holding from the momentum signal on ``as_of``."""
    row = momentum.loc[as_of]
    signal = row.idxmax()
    executed = substitutions.get(signal, signal)
    return Recommendation(as_of, signal, executed, float(row[signal]))


def _live_recommendations(
    momentum: pd.DataFrame,
    substitutions: dict[str, str],
    today: date,
) -> tuple[Recommendation, Recommendation]:
    """Recommendations as of the previous month-end and the latest close.

    The previous month-end pick is what the strategy should currently hold
    (decided at this month's first-trading-day open); the latest-close pick
    previews what the next rebalance would choose.
    """
    valid = momentum.dropna()
    current_date = valid.index[-1]

    # Last available close in the calendar month before ``today``.
    prev_period = pd.Timestamp(today).to_period("M") - 1
    prev_dates = valid.index[valid.index.to_period("M") == prev_period]
    prev_month_end = prev_dates[-1] if len(prev_dates) else current_date

    return (
        _recommendation(valid, prev_month_end, substitutions),
        _recommendation(valid, current_date, substitutions),
    )


def run_backtest(
    tickers: list[str] | None = None,
    years: int = DEFAULT_YEARS,
    initial_balance: float = DEFAULT_BALANCE,
    fee: float = DEFAULT_FEE,
    substitutions: dict[str, str] | None = None,
    extra_baselines: list[str] | None = None,
    name: str = "Strategy",
) -> BacktestResult:
    """Run the monthly momentum-rotation backtest and return the result.

    Parameters
    ----------
    tickers:
        Base universe the momentum signal is ranked over. Defaults to
        :data:`DEFAULT_TICKERS`.
    years:
        Years of history to request from the data layer. Defaults to
        :data:`data_access.DEFAULT_YEARS`.
    initial_balance:
        Starting cash. Defaults to ``10000``.
    fee:
        Flat fee charged per order (buy or sell). Defaults to ``3``.
    substitutions:
        Optional map applied at execution time only: when the signal picks a
        key, the mapped ticker is held instead (e.g. ``{"QQQ": "TQQQ"}``).
        The signal itself is unaffected.
    extra_baselines:
        Optional tickers outside the signal universe to add as single-ticker
        buy-&-hold baselines (e.g. ``["TQQQ"]``). Excluded from the
        equal-weight blend.
    name:
        Label for this run, used in printed summaries and plots.

    Returns
    -------
    BacktestResult
        Equity curve, trade log, monthly holdings, summary statistics, and
        buy-&-hold baselines over the same window.
    """
    if tickers is None:
        tickers = list(DEFAULT_TICKERS)
    substitutions = substitutions or {}
    extra_baselines = extra_baselines or []

    # Download the signal universe plus any substitution targets (needed for
    # execution) and extra baseline tickers, keeping a unique ordered set.
    sub_targets = [t for t in substitutions.values() if t not in tickers]
    baseline_extra = [t for t in extra_baselines if t not in tickers]
    download = list(dict.fromkeys(tickers + sub_targets + baseline_extra))
    opens, closes = _price_frames(download, years)
    index = closes.index

    # Momentum signal is computed on the base universe only.
    momentum = pd.DataFrame({t: analytics.momentum(closes[t]) for t in tickers})

    rebalance_dates = _rebalance_dates(index, momentum)
    if not rebalance_dates:
        raise ValueError(
            "Not enough history to run the backtest: no month has a full "
            "12-month momentum signal. Request more years of data."
        )

    rebalance_set = set(rebalance_dates)
    start_pos = index.get_loc(rebalance_dates[0])

    cash = float(initial_balance)
    shares = 0.0
    held: str | None = None
    trades: list[Trade] = []
    holdings: dict[pd.Timestamp, str] = {}

    equity = pd.Series(index=index[start_pos:], dtype=float)

    for pos in range(start_pos, len(index)):
        day = index[pos]

        if day in rebalance_set:
            prev_day = index[pos - 1]
            pick = momentum.loc[prev_day].idxmax()
            # Redirect execution through the substitution map (if any).
            target = substitutions.get(pick, pick)

            if target != held:
                # Sell the current holding at today's open (if any).
                if held is not None:
                    sell_price = float(opens.at[day, held])
                    cash = shares * sell_price - fee
                    trades.append(Trade(day, "SELL", held, sell_price, shares, fee))
                    shares = 0.0

                # Buy the new target at today's open with all available cash.
                buy_price = float(opens.at[day, target])
                shares = (cash - fee) / buy_price
                trades.append(Trade(day, "BUY", target, buy_price, shares, fee))
                cash = 0.0
                held = target

            holdings[day] = held

        # Mark to market on the day's close.
        equity.iloc[pos - start_pos] = shares * float(closes.at[day, held]) + cash

    stats = _performance_stats(equity, initial_balance)
    stats.update(
        num_orders=len(trades),
        num_position_changes=sum(1 for t in trades if t.action == "BUY"),
        total_fees=sum(t.fee for t in trades),
    )

    baselines = _build_baselines(
        opens, closes, tickers, baseline_extra, index[start_pos], initial_balance, fee
    )

    rec_prev, rec_current = _live_recommendations(momentum, substitutions, date.today())

    return BacktestResult(
        name=name,
        equity=equity,
        trades=trades,
        holdings=pd.Series(holdings, name="held"),
        stats=stats,
        baselines=baselines,
        tickers=list(tickers),
        initial_balance=initial_balance,
        fee=fee,
        substitutions=dict(substitutions),
        recommendation_prev_month=rec_prev,
        recommendation_current=rec_current,
    )


def _comparison_table(entries: list[tuple[str, dict[str, float]]]) -> str:
    """Render a strategy-vs-baselines comparison as an aligned table."""
    headers = ["Strategy / baseline", "Final", "Total", "CAGR", "Vol", "Sharpe", "MaxDD"]
    aligns = ["<", ">", ">", ">", ">", ">", ">"]

    rows = [
        [
            name,
            f"{s['final_balance']:,.0f}",
            f"{s['total_return']:+.0%}",
            f"{s['cagr']:+.1%}",
            f"{s['ann_volatility']:.1%}",
            f"{s['sharpe']:.2f}",
            f"{s['max_drawdown']:.1%}",
        ]
        for name, s in entries
    ]

    widths = [
        max(len(headers[c]), *(len(row[c]) for row in rows))
        for c in range(len(headers))
    ]

    def line(cells: list[str]) -> str:
        return "  ".join(f"{c:{aligns[i]}{widths[i]}}" for i, c in enumerate(cells))

    out = [line(headers), "  ".join("-" * w for w in widths)]
    out += [line(row) for row in rows]
    return "\n".join(out)


def _detail_lines(result: BacktestResult) -> list[str]:
    """The per-strategy vertical statistics block."""
    s = result.stats
    start = result.equity.index[0].date()
    end = result.equity.index[-1].date()

    # Count how many months each ticker was held.
    allocation = result.holdings.value_counts()
    alloc_line = ", ".join(f"{tk} {n}" for tk, n in allocation.items())

    rows = [
        ("Universe", " ".join(result.tickers)),
    ]
    if result.substitutions:
        subs = ", ".join(f"{k}->{v}" for k, v in result.substitutions.items())
        rows.append(("Substitutions", subs))
    rows += [
        ("Period", f"{start} -> {end}  ({s['years']:.1f} yr)"),
        ("Initial balance", f"{s['initial_balance']:,.2f}"),
        ("Final balance", f"{s['final_balance']:,.2f}"),
        ("Total return", f"{s['total_return']:+.1%}"),
        ("CAGR", f"{s['cagr']:+.2%}"),
        ("Annualised volatility", f"{s['ann_volatility']:.2%}"),
        ("Sharpe ratio (rf=0)", f"{s['sharpe']:.2f}"),
        ("Max drawdown", f"{s['max_drawdown']:.1%}"),
        ("Monthly win rate", f"{s['monthly_win_rate']:.1%}"),
        ("Position changes", f"{s['num_position_changes']:.0f}"),
        ("Orders (buys+sells)", f"{s['num_orders']:.0f}"),
        ("Total fees paid", f"{s['total_fees']:,.2f}"),
        ("Months per ticker", alloc_line),
    ]

    label_width = max(len(label) for label, _ in rows)
    header = f"Backtest: {result.name} — single-asset monthly momentum rotation"
    lines = [header, "-" * len(header)]
    lines += [f"{label:<{label_width}}  {value}" for label, value in rows]
    return lines


def format_result(result: BacktestResult) -> str:
    """Render a single :class:`BacktestResult` (detail + its baselines)."""
    lines = _detail_lines(result)
    entries = [(result.name, result.stats)]
    entries += [(b.name, b.stats) for b in result.baselines.values()]
    lines += ["", "Comparison vs buy-&-hold baselines", "-" * 52]
    lines.append(_comparison_table(entries))
    return "\n".join(lines)


def format_results(results: list[BacktestResult]) -> str:
    """Render several strategies: a detail block each, then one comparison.

    Baselines are taken from the first result (they are identical across
    runs on the same universe and window).
    """
    lines: list[str] = []
    for result in results:
        lines += _detail_lines(result)
        lines.append("")

    entries = [(r.name, r.stats) for r in results]
    entries += [(b.name, b.stats) for b in results[0].baselines.values()]
    lines += ["Comparison: strategies vs buy-&-hold baselines", "-" * 52]
    lines.append(_comparison_table(entries))
    return "\n".join(lines)


def format_recommendations(result: BacktestResult) -> str:
    """Render the strategy's current and next-rebalance recommended holdings."""
    header = f"Recommended holding — {result.name}"
    lines = [header, "-" * len(header)]

    rows = [
        ("Now (as of previous month-end)", result.recommendation_prev_month),
        ("Preview (as of latest close)", result.recommendation_current),
    ]
    for label, rec in rows:
        if rec is None:
            continue
        detail = f"top momentum: {rec.signal_ticker} {rec.score:+.1%}"
        if rec.executed_ticker != rec.signal_ticker:
            detail += f", held as {rec.executed_ticker}"
        lines.append(
            f"{label} [{rec.as_of.date()}]:  BUY {rec.executed_ticker}   ({detail})"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    qqq = run_backtest(extra_baselines=["TQQQ"], name="Strategy(QQQ)")
    tqqq = run_backtest(substitutions={"QQQ": "TQQQ"}, name="Strategy(TQQQ)")
    print(format_results([qqq, tqqq]))
    print()
    print(format_recommendations(tqqq))
