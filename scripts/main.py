from __future__ import annotations

from pathlib import Path
import sys


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from backtester import backtest
from create_signal import create_signal
from memory_reducer import memory_reducer
from preprocessing import preprocessing


def main() -> None:
    paths = {
        "prices": PROJECT_ROOT / "data" / "stock_prices.csv",
        "sp500": PROJECT_ROOT / "data" / "sp500.csv",
    }

    prices, sp500 = memory_reducer(paths)
    prices, sp500 = preprocessing(prices, sp500)
    prices = create_signal(prices)
    backtest(prices, sp500)


if __name__ == "__main__":
    main()
