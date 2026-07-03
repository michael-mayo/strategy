"""Command-line entry point for the analysis run.

For the chosen ticker universe this produces three charts and a printed
backtest:

* a cumulative log-return chart of close prices,
* a running momentum chart (blended trailing 6m/12m log returns),
* an equity-curve chart of the momentum strategies vs buy-&-hold baselines,
* a backtest summary comparing a base strategy against a leveraged variant
  (execution substitutions from ``--leverage-map``, default ``QQQ=TQQQ``) and
  the buy-&-hold baselines, and
* the chosen strategy's current and next-rebalance recommended holdings.

The actual work lives in the importable modules :mod:`data_access` (data),
:mod:`analytics` (return/momentum maths), :mod:`plotting` (rendering), and
:mod:`backtest` (simulation); this file only wires them to a command line.
"""

from __future__ import annotations

import argparse

import backtest
import plotting


def _parse_tickers(value: str) -> list[str]:
    """Parse a comma-separated ticker list into a clean, upper-cased list."""
    tickers = [t.strip().upper() for t in value.split(",") if t.strip()]
    if not tickers:
        raise argparse.ArgumentTypeError("no tickers given")
    return tickers


def _parse_leverage_map(value: str) -> dict[str, str]:
    """Parse ``FROM=TO,FROM=TO`` into a substitution map (empty string → {}).

    Each entry redirects execution: when the momentum signal picks ``FROM``,
    the strategy holds ``TO`` instead (e.g. ``QQQ=TQQQ``).
    """
    mapping: dict[str, str] = {}
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise argparse.ArgumentTypeError(
                f"invalid mapping '{item}', expected FROM=TO"
            )
        src, dst = (part.strip().upper() for part in item.split("=", 1))
        if not src or not dst:
            raise argparse.ArgumentTypeError(
                f"invalid mapping '{item}', expected FROM=TO"
            )
        mapping[src] = dst
    return mapping


def main(argv: list[str] | None = None) -> None:
    """Parse arguments, generate the plots, and run the backtest."""
    parser = argparse.ArgumentParser(
        description="Plot log prices and momentum, then backtest a momentum strategy."
    )
    parser.add_argument(
        "--tickers",
        type=_parse_tickers,
        default=list(plotting.DEFAULT_TICKERS),
        help="comma-separated ticker universe "
        f"(default: {','.join(plotting.DEFAULT_TICKERS)})",
    )
    parser.add_argument(
        "--plot-log-prices",
        default=plotting.DEFAULT_LOG_OUTFILE,
        help=f"log-price plot filename (default: {plotting.DEFAULT_LOG_OUTFILE})",
    )
    parser.add_argument(
        "--plot-momentum",
        default=plotting.DEFAULT_MOMENTUM_OUTFILE,
        help=f"momentum plot filename (default: {plotting.DEFAULT_MOMENTUM_OUTFILE})",
    )
    parser.add_argument(
        "--plot-equity",
        default=plotting.DEFAULT_EQUITY_OUTFILE,
        help=f"backtest equity-curve plot filename (default: {plotting.DEFAULT_EQUITY_OUTFILE})",
    )
    parser.add_argument(
        "--balance",
        type=float,
        default=backtest.DEFAULT_BALANCE,
        help=f"initial backtest balance (default: {backtest.DEFAULT_BALANCE:g})",
    )
    parser.add_argument(
        "--fee",
        type=float,
        default=backtest.DEFAULT_FEE,
        help=f"flat fee charged per order (default: {backtest.DEFAULT_FEE:g})",
    )
    parser.add_argument(
        "--leverage-map",
        type=_parse_leverage_map,
        default={"QQQ": "TQQQ"},
        help="execution substitutions FROM=TO[,FROM=TO] for the leveraged "
        "variant (default: QQQ=TQQQ; pass '' to disable)",
    )
    args = parser.parse_args(argv)

    plotting.plot_log_prices(tickers=args.tickers, outfile=args.plot_log_prices)
    plotting.plot_momentum(tickers=args.tickers, outfile=args.plot_momentum)

    leverage_map = args.leverage_map
    targets = list(dict.fromkeys(leverage_map.values()))  # unique, ordered

    # Base strategy: hold the picked ticker as-is. Its baselines include a
    # buy-&-hold of each leveraged target so they can be compared directly.
    base_name = f"Strategy({','.join(leverage_map)})" if leverage_map else "Strategy"
    strat_base = backtest.run_backtest(
        tickers=args.tickers,
        initial_balance=args.balance,
        fee=args.fee,
        extra_baselines=targets,
        name=base_name,
    )
    strategies = [strat_base]

    # Leveraged variant: same momentum signal, execution redirected via the map.
    if leverage_map:
        lev_name = f"Strategy({','.join(leverage_map.values())})"
        strategies.append(
            backtest.run_backtest(
                tickers=args.tickers,
                initial_balance=args.balance,
                fee=args.fee,
                substitutions=leverage_map,
                name=lev_name,
            )
        )

    plotting.plot_equity(
        {s.name: s.equity for s in strategies},
        baseline_equities={name: b.equity for name, b in strat_base.baselines.items()},
        outfile=args.plot_equity,
        initial_balance=args.balance,
    )
    print()
    print(backtest.format_results(strategies))

    # Actionable pick for the chosen strategy (the leveraged variant if any).
    print()
    print(backtest.format_recommendations(strategies[-1]))


if __name__ == "__main__":
    main()
