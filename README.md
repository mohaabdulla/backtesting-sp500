# Backtesting S&P 500 Stock Picking Strategy

This project cleans historical S&P 500 constituent prices, builds a simple momentum signal, and backtests a monthly stock-picking strategy against the S&P 500 benchmark.

The strategy invests `$1` in each of the 20 stocks with the highest trailing 12-month average monthly return. The benchmark invests `$20` in the S&P 500 each month, so both portfolios deploy the same notional amount.

## How to Run

From a clean Python environment:

```bash
pip install -r requirements.txt
python main.py
```

The run creates:

- `results/results.txt`: strategy and benchmark performance metrics.
- `results/outliers.txt`: examples of detected price outliers.
- `results/plots/average_price_by_company.png`: EDA price consistency plot.
- `results/plots/performance_comparison.png`: cumulative PnL comparison.

## Project Structure

```text
data/
  sp500.csv
  stock_prices.csv
notebook/
  analysis.ipynb
scripts/
  memory_reducer.py
  preprocessing.py
  create_signal.py
  backtester.py
  main.py
results/
  plots/
  results.txt
  outliers.txt
```

## Implementation Summary

`memory_reducer.py` loads CSV files and downcasts numeric columns to the smallest safe dtype, using `float32` as the smallest floating-point type.

`preprocessing.py` sorts all time series by date, resamples prices to month-end observations, removes impossible prices outside `$0.10` to `$10,000`, computes historical and future monthly returns, handles return spikes outside `[-50%, +100%]` except during 2008-2009, fills missing values within each ticker, and prepares the S&P 500 benchmark returns.

`create_signal.py` computes each ticker's trailing 12-month average return and marks the top 20 tickers each month.

`backtester.py` calculates monthly PnL without explicit row loops, compares the strategy with a `$20` monthly S&P 500 benchmark allocation, writes summary metrics, and saves the cumulative PnL plot.

`main.py` runs the full pipeline from raw CSV imports to saved results.

## Conclusion

The generated backtest from `python main.py` runs from December 31, 2001 through November 30, 2014. The Stock Picking 20 strategy produces total PnL of `$66.0557` and total return of `330.2785%`, while the S&P 500 benchmark produces total PnL of `$14.7949` and total return of `73.9746%`.

The assignment data contains substantial bad ticks and missing prices, so the performance should be interpreted as a backtesting workflow exercise rather than a production-quality investment result.
