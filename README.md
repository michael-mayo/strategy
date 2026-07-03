# strategy

Small, modular toolkit for downloading adjusted daily price data and
analysing it — cumulative log returns, a blended momentum signal, and a
single-asset momentum-rotation backtest — for a set of ETFs.

## Layout

The code is split into single-responsibility modules so each piece can be
imported and reused independently:

| Module | Responsibility |
|---|---|
| `data_access.py` | Download adjusted daily OHLC prices from Yahoo Finance and cache them on disk. No analysis. |
| `analytics.py` | Pure return/momentum maths over a price `Series`. No I/O, no plotting. |
| `plotting.py` | Fetch + compute + render line charts to PNG. |
| `backtest.py` | Simulate the monthly momentum-rotation strategy and compute statistics. |
| `analyse.py` | Thin command-line entry point that wires the above together. |

Data is cached in `data_cache/` (one CSV per ticker); generated charts are
written to the working directory.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Command-line usage

Generate the charts and run the backtest for the default ticker universe:

```bash
python analyse.py
```

This writes three PNGs (`log-prices.png`, `momentum.png`, `equity.png`) and
prints the backtest comparison plus the recommended holding. Customise the
universe, filenames, and backtest parameters:

```bash
python analyse.py --tickers QQQ,GLD,VGLT --balance 50000 --fee 5 \
                  --plot-log-prices lp.png --plot-momentum mom.png \
                  --plot-equity eq.png
```

| Switch | Default | Meaning |
|---|---|---|
| `--tickers` | `QQQ,DBMF,GLD,VOO,VGLT` | Comma-separated universe (drives all charts and the backtest). |
| `--plot-log-prices` | `log-prices.png` | Log-price chart output path. |
| `--plot-momentum` | `momentum.png` | Momentum chart output path. |
| `--plot-equity` | `equity.png` | Backtest equity-curve chart output path. |
| `--balance` | `10000` | Initial backtest balance. |
| `--fee` | `3` | Flat fee charged per order (buy or sell). |
| `--leverage-map` | `QQQ=TQQQ` | Execution substitutions `FROM=TO[,FROM=TO]` defining the leveraged variant. Pass `''` to disable (run the base strategy only). |

## Use as a library

Each layer is importable on its own.

**Data only** — returns `{symbol: SymbolData(frame, source)}`, where `source`
is `"cache"` or `"download"`:

```python
from data_access import download_data

data = download_data(["QQQ", "GLD"], years=7)
qqq_close = data["QQQ"].frame["Close"]
print(data["QQQ"].source)  # "cache" or "download"
```

**Analytics only** — pure functions on any price `Series`:

```python
import analytics

cum = analytics.cumulative_log_return(qqq_close)   # ln(Pt) - ln(P0)
mom = analytics.momentum(qqq_close)                # 0.5*r_6m + 0.5*r_12m (log)
r6  = analytics.trailing_log_return(qqq_close, analytics.TRADING_DAYS_6M)
```

**Plotting** — high-level helpers, or the generic `plot_series` with your own
`{label: Series}` mapping:

```python
import plotting

plotting.plot_log_prices(tickers=["QQQ", "VOO"], outfile="lp.png")
plotting.plot_momentum(years=5, outfile="mom.png")
```

**Backtest** — returns a `BacktestResult` (equity curve, trade log, monthly
holdings, baselines, recommendations, and a statistics dict):

```python
import backtest
import plotting

result = backtest.run_backtest(tickers=["QQQ", "GLD"], initial_balance=10_000, fee=3)
print(backtest.format_result(result))
print(result.stats["cagr"], result.stats["max_drawdown"])
print(backtest.format_recommendations(result))

# Equity curve: strategies (bold) over their buy-&-hold baselines.
plotting.plot_equity(
    {result.name: result.equity},
    baseline_equities={n: b.equity for n, b in result.baselines.items()},
    outfile="equity.png",
    initial_balance=10_000,
)
```

## Strategy (backtest)

A single-asset monthly momentum rotation:

- Trades only at the **open of the first trading day of each month**.
- Holds the one ticker with the **highest momentum score at the previous
  day's close**; always 100% invested in that ticker.
- If the top-momentum ticker is unchanged, no trade is made (no fee).
- A flat `fee` applies **per order**: switching assets (sell + buy) costs two
  fees; the first entry costs one. Positions are marked to market at the close.
- Because momentum needs 12 months of history, the simulation starts at the
  first month with a full signal — roughly 12 months into the data.

**Variants (substitutions).** The momentum *signal* is always ranked on the
base universe, but execution can be redirected via a `substitutions` map:
`run_backtest(substitutions={"QQQ": "TQQQ"})` keeps ranking on QQQ but holds
the leveraged TQQQ whenever QQQ is picked. `analyse.py` compares a base
strategy against a leveraged variant built from `--leverage-map` (default
`QQQ=TQQQ`), so by default you get **`Strategy(QQQ)`** and **`Strategy(TQQQ)`**.
The map is configurable — e.g. `--leverage-map "QQQ=TQQQ,VOO=SSO"` yields
`Strategy(QQQ,VOO)` vs `Strategy(TQQQ,SSO)`, and each leveraged target also
gets its own `B&H` baseline. Pass `--leverage-map ''` to run the base
strategy alone.

Reported statistics: final balance, total return, CAGR, annualised
volatility, Sharpe (rf=0), max drawdown, monthly win rate, position changes,
order count, total fees, and months held per ticker.

### Recommended holding

`analyse.py` also prints the strategy's actionable pick (for the chosen
`Strategy(TQQQ)` variant):

- **Now** — the ticker to hold this month, from the momentum signal at the
  previous month-end close.
- **Preview** — what the next month's rebalance would pick, from the latest
  available close.

Both are available on the result as `recommendation_prev_month` and
`recommendation_current`, and rendered by `backtest.format_recommendations`.

### Baselines

Over the same window and starting balance, the backtest also runs simple
buy-&-hold benchmarks for comparison:

- one per individual ticker (`B&H QQQ`, `B&H GLD`, …), and
- an equally weighted split of the whole universe (`B&H EqualWeight`).

Each is bought at the strategy's start-date open and held to the end. Their
statistics appear in a comparison table (`result.baselines`), and their
equity curves are overlaid beneath the strategy on the equity chart.

Tickers outside the signal universe can be added as extra single-ticker
baselines via `extra_baselines` (excluded from the equal-weight blend). The
CLI uses this to include `B&H TQQQ`, so the leveraged buy-&-hold can be
compared directly against `Strategy(TQQQ)`.

## Key behaviours

- **Adjusted prices.** Downloads use `auto_adjust=True`, so OHLC values are
  split/dividend adjusted.
- **Caching.** One CSV per ticker named `<TICKER>_<Y>_<DATE>.csv`. A cached
  file is reused only when the ticker, `years`, and current date all match;
  otherwise the data is re-downloaded and stale files for that ticker are
  removed. This means the cache refreshes automatically each day.
- **Date window.** The start date is `years` back from today, floored to the
  first of the month. The default of `years=7` is the longest window over
  which every default ticker — including DBMF (inception 2019-05-08) — has
  full, matching history.
- **Rate limiting.** A 2-second pause separates successive network downloads,
  and each ticker download retries up to 3 times with linear backoff on a
  transient/empty response.
- **Returns convention.** All returns are *log* returns (`ln(Pt) - ln(Ps)`)
  for additivity and consistency across every chart and the momentum signal.

## Default ticker universe

- Data layer (`data_access.DEFAULT_SYMBOLS`): `QQQ, TQQQ, DBMF, GLD, VOO, VGLT`
- Charts (`plotting.DEFAULT_TICKERS`): `QQQ, DBMF, GLD, VOO, VGLT` — the same
  set excluding the leveraged `TQQQ`.
