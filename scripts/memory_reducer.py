from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _downcast_integer(series: pd.Series) -> pd.Series:
    min_value = series.min()
    max_value = series.max()

    if min_value >= 0:
        if max_value <= np.iinfo(np.uint8).max:
            return series.astype(np.uint8)
        if max_value <= np.iinfo(np.uint16).max:
            return series.astype(np.uint16)
        if max_value <= np.iinfo(np.uint32).max:
            return series.astype(np.uint32)
        return series.astype(np.uint64)

    if np.iinfo(np.int8).min <= min_value and max_value <= np.iinfo(np.int8).max:
        return series.astype(np.int8)
    if np.iinfo(np.int16).min <= min_value and max_value <= np.iinfo(np.int16).max:
        return series.astype(np.int16)
    if np.iinfo(np.int32).min <= min_value and max_value <= np.iinfo(np.int32).max:
        return series.astype(np.int32)
    return series.astype(np.int64)


def reduce_memory_usage(df: pd.DataFrame) -> pd.DataFrame:
    """Return a memory-optimized copy of a DataFrame."""
    optimized = df.copy()

    for column in optimized.columns:
        series = optimized[column]
        if pd.api.types.is_datetime64_any_dtype(series) or not pd.api.types.is_numeric_dtype(series):
            continue

        non_missing = series.dropna()
        if non_missing.empty:
            optimized[column] = series.astype(np.float32)
            continue

        as_integer = np.allclose(non_missing, non_missing.astype(np.int64), equal_nan=True)
        if as_integer and not series.isna().any():
            optimized[column] = _downcast_integer(series)
        else:
            optimized[column] = series.astype(np.float32)

    return optimized


def load_optimized_csv(path: str | Path, **kwargs) -> pd.DataFrame:
    df = pd.read_csv(path, **kwargs)
    return reduce_memory_usage(df)


def memory_reducer(paths: dict[str, str | Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    prices = load_optimized_csv(paths["prices"], parse_dates=["Date"])
    sp500 = load_optimized_csv(paths["sp500"], parse_dates=["Date"])
    return prices, sp500
