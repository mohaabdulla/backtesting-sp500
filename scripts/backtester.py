from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def _max_drawdown(cumulative_pnl: pd.Series) -> float:
    running_max = cumulative_pnl.cummax()
    return float((cumulative_pnl - running_max).min())


def backtest(
    prices: pd.DataFrame,
    sp500: pd.DataFrame,
    results_path: str | Path = "results/results.txt",
    plot_path: str | Path = "results/plots/performance_comparison.png",
) -> pd.DataFrame:
    selected = prices["signal"].astype(float)
    strategy_pnl_by_asset = selected * prices["monthly_future_return"]
    strategy_monthly_pnl = strategy_pnl_by_asset.groupby(level="Date").sum()
    strategy_invested = selected.groupby(level="Date").sum()
    strategy_monthly_return = strategy_monthly_pnl.div(strategy_invested).dropna()

    benchmark = sp500.reindex(strategy_monthly_return.index).dropna(subset=["monthly_return"])
    common_dates = strategy_monthly_return.index.intersection(benchmark.index)
    strategy_monthly_pnl = strategy_monthly_pnl.reindex(common_dates)
    strategy_monthly_return = strategy_monthly_return.reindex(common_dates)
    benchmark_monthly_pnl = benchmark.loc[common_dates, "monthly_return"] * 20
    benchmark_monthly_return = benchmark.loc[common_dates, "monthly_return"]

    performance = pd.DataFrame(
        {
            "stock_picking_pnl": strategy_monthly_pnl,
            "sp500_pnl": benchmark_monthly_pnl,
            "stock_picking_return": strategy_monthly_return,
            "sp500_return": benchmark_monthly_return,
        }
    )
    performance["stock_picking_cumulative_pnl"] = performance["stock_picking_pnl"].cumsum()
    performance["sp500_cumulative_pnl"] = performance["sp500_pnl"].cumsum()

    Path(results_path).parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w", encoding="utf-8") as file:
        file.write("Backtesting results\n")
        file.write("===================\n\n")
        file.write(f"Start date: {performance.index.min().date()}\n")
        file.write(f"End date: {performance.index.max().date()}\n")
        file.write(f"Number of months: {len(performance)}\n\n")
        file.write("Stock Picking 20 Strategy\n")
        file.write(f"Total PnL: ${performance['stock_picking_pnl'].sum():.4f}\n")
        file.write(f"Total return: {performance['stock_picking_return'].sum():.4%}\n")
        file.write(
            f"Maximum drawdown (PnL): ${_max_drawdown(performance['stock_picking_cumulative_pnl']):.4f}\n\n"
        )
        file.write("S&P 500 Benchmark ($20 monthly allocation)\n")
        file.write(f"Total PnL: ${performance['sp500_pnl'].sum():.4f}\n")
        file.write(f"Total return: {performance['sp500_return'].sum():.4%}\n")
        file.write(
            f"Maximum drawdown (PnL): ${_max_drawdown(performance['sp500_cumulative_pnl']):.4f}\n"
        )

    fig, ax = plt.subplots(figsize=(12, 6))
    performance["stock_picking_cumulative_pnl"].plot(ax=ax, label="Stock Picking 20")
    performance["sp500_cumulative_pnl"].plot(ax=ax, label="S&P 500 Benchmark")
    ax.set_title("Cumulative PnL: Stock Picking 20 vs S&P 500")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative PnL ($)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    Path(plot_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    return performance
