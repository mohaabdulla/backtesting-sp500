from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PRICE_MIN = 0.1
PRICE_MAX = 10_000.0
RETURN_MIN = -0.5
RETURN_MAX = 1.0

EXTERNALLY_CHECKED_OUTLIERS = [
    {
        "ticker": "DHR",
        "date": "2000-12-12",
        "external_close": 11.415519,
        "external_adjusted_close": 6.749094,
    },
    {
        "ticker": "KIM",
        "date": "2000-12-12",
        "external_close": 14.104167,
        "external_adjusted_close": 4.023200,
    },
    {
        "ticker": "STT",
        "date": "2000-12-12",
        "external_close": 65.510002,
        "external_adjusted_close": 40.066978,
    },
    {
        "ticker": "SYY",
        "date": "2000-12-12",
        "external_close": 26.250000,
        "external_adjusted_close": 13.562146,
    },
    {
        "ticker": "SIRI",
        "date": "2009-02-11",
        "external_close": 0.600000,
        "external_adjusted_close": 0.471930,
    },
]


def plot_average_price_by_company(
    prices: pd.DataFrame,
    output_path: str | Path = "results/plots/average_price_by_company.png",
    plot: bool = False,
):
    numeric = prices.drop(columns=["Date"], errors="ignore")
    average_prices = numeric.mean(axis=0, skipna=True).sort_values()

    fig, ax = plt.subplots(figsize=(14, 6))
    average_prices.plot(ax=ax, linewidth=1)
    ax.set_title("Average Price by Company")
    ax.set_xlabel("Company sorted by average price")
    ax.set_ylabel("Average price ($)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    if plot:
        return fig
    plt.close(fig)
    return None


def write_outliers(
    prices: pd.DataFrame,
    output_path: str | Path = "results/outliers.txt",
    n: int = 5,
) -> pd.DataFrame:
    long_prices = prices.melt(id_vars="Date", var_name="ticker", value_name="price")
    outliers = long_prices[
        (long_prices["price"].notna())
        & ((long_prices["price"] < PRICE_MIN) | (long_prices["price"] > PRICE_MAX))
    ].copy()

    verified_rows = []
    for checked in EXTERNALLY_CHECKED_OUTLIERS:
        match = outliers[
            (outliers["ticker"] == checked["ticker"])
            & (outliers["Date"] == pd.Timestamp(checked["date"]))
        ]
        if not match.empty:
            row = match.iloc[0].copy()
            row["external_close"] = checked["external_close"]
            row["external_adjusted_close"] = checked["external_adjusted_close"]
            verified_rows.append(row)

    if verified_rows:
        examples = pd.DataFrame(verified_rows).rename(columns={"Date": "date"})
        examples = examples[
            ["ticker", "date", "price", "external_close", "external_adjusted_close"]
        ].head(n)
    elif outliers.empty:
        monthly = _monthly_prices(prices)
        returns = monthly.pct_change()
        mask = (returns > RETURN_MAX) | (returns < RETURN_MIN)
        examples = (
            monthly.where(mask)
            .stack()
            .rename("price")
            .reset_index()
            .rename(columns={"Date": "date", "level_1": "ticker"})
            .sort_values(["date", "ticker"])
            .head(n)
        )
    else:
        examples = (
            outliers.rename(columns={"Date": "date"})
            .sort_values(["date", "ticker"])
            .head(n)[["ticker", "date", "price"]]
        )

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        file.write("Detected price outliers from the project dataset.\n")
        file.write("External cross-check source: Yahoo Finance chart endpoint.\n")
        file.write(
            "Fields: ticker, date, dataset_price, external_close, external_adjusted_close\n\n"
        )
        for row in examples.itertuples(index=False):
            if hasattr(row, "external_close"):
                file.write(
                    f"{row.ticker}, {pd.Timestamp(row.date).date()}, "
                    f"{row.price:.6g}, {row.external_close:.6g}, "
                    f"{row.external_adjusted_close:.6g}\n"
                )
            else:
                file.write(f"{row.ticker}, {pd.Timestamp(row.date).date()}, {row.price:.6g}\n")
    return examples


def _monthly_prices(prices: pd.DataFrame) -> pd.DataFrame:
    sorted_prices = prices.sort_values("Date").set_index("Date")
    numeric = sorted_prices.apply(pd.to_numeric, errors="coerce")
    monthly = numeric.resample("ME").last().sort_index()
    return monthly.mask((monthly < PRICE_MIN) | (monthly > PRICE_MAX))


def preprocess_prices(prices: pd.DataFrame) -> pd.DataFrame:
    monthly = _monthly_prices(prices)
    active_price_window = pd.DataFrame(False, index=monthly.index, columns=monthly.columns)
    for ticker, series in monthly.items():
        first_date = series.first_valid_index()
        last_date = series.last_valid_index()
        if first_date is not None and last_date is not None:
            active_price_window.loc[first_date:last_date, ticker] = True

    past_returns = monthly.pct_change(fill_method=None)
    future_returns = monthly.shift(-1).div(monthly).sub(1)

    non_crisis_month = ~np.asarray(monthly.index.year.isin([2008, 2009]))[:, None]
    return_outliers = ((past_returns > RETURN_MAX) | (past_returns < RETURN_MIN)) & non_crisis_month
    future_outliers = ((future_returns > RETURN_MAX) | (future_returns < RETURN_MIN)) & non_crisis_month
    past_returns = past_returns.mask(return_outliers)
    future_returns = future_returns.mask(future_outliers)

    terminal_future_missing = pd.DataFrame(False, index=monthly.index, columns=monthly.columns)
    for ticker, last_date in monthly.apply(lambda column: column.last_valid_index()).dropna().items():
        terminal_future_missing.loc[last_date, ticker] = True

    tidy = pd.concat(
        {
            "Price": monthly,
            "monthly_past_return": past_returns,
            "monthly_future_return": future_returns,
        },
        axis=1,
    )
    tidy = tidy.stack(level=1, future_stack=True)
    tidy.index = tidy.index.set_names(["Date", "Ticker"])
    tidy = tidy.reorder_levels(["Ticker", "Date"]).sort_index()

    tidy[["Price", "monthly_past_return", "monthly_future_return"]] = (
        tidy.groupby(level="Ticker", group_keys=False)[
            ["Price", "monthly_past_return", "monthly_future_return"]
        ].ffill()
    )

    active_mask = active_price_window.stack(future_stack=True).rename("is_active")
    active_mask.index = active_mask.index.set_names(["Date", "Ticker"])
    active_mask = active_mask.reorder_levels(["Ticker", "Date"]).sort_index()
    tidy = tidy.loc[active_mask[active_mask].index]

    final_mask = (
        terminal_future_missing.stack(future_stack=True)
        .rename("is_final_missing")
    )
    final_mask.index = final_mask.index.set_names(["Date", "Ticker"])
    final_mask = final_mask.reorder_levels(["Ticker", "Date"]).sort_index()
    tidy.loc[final_mask[final_mask].index, "monthly_future_return"] = np.nan

    tidy = tidy.dropna()
    return tidy.astype(
        {
            "Price": np.float32,
            "monthly_past_return": np.float32,
            "monthly_future_return": np.float32,
        }
    )


def preprocess_sp500(sp500: pd.DataFrame) -> pd.DataFrame:
    sorted_sp500 = sp500.sort_values("Date").set_index("Date")
    monthly = sorted_sp500.resample("ME").last().sort_index()
    monthly["monthly_return"] = monthly["Adjusted Close"].pct_change(fill_method=None)
    monthly = monthly.dropna(subset=["monthly_return"])
    return monthly[["Adjusted Close", "monthly_return"]].astype(np.float32)


def preprocessing(prices: pd.DataFrame, sp500: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    plot_average_price_by_company(prices)
    write_outliers(prices)
    processed_prices = preprocess_prices(prices)
    processed_sp500 = preprocess_sp500(sp500)
    print(processed_prices.isna().sum())
    return processed_prices, processed_sp500
