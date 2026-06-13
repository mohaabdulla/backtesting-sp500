from __future__ import annotations

import numpy as np
import pandas as pd


def create_signal(prices: pd.DataFrame) -> pd.DataFrame:
    signaled = prices.copy().sort_index()
    signaled["average_return_1y"] = (
        signaled.groupby(level="Ticker")["monthly_past_return"]
        .rolling(window=12, min_periods=12)
        .mean()
        .droplevel(0)
    )

    ranks = signaled.groupby(level="Date")["average_return_1y"].rank(
        method="first", ascending=False
    )
    signaled["signal"] = (ranks <= 20) & signaled["average_return_1y"].notna()
    signaled["average_return_1y"] = signaled["average_return_1y"].astype(np.float32)
    return signaled.dropna(subset=["average_return_1y"])
