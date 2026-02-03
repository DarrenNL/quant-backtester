"""Mock OHLCV bar data for reproducible backtests."""
import numpy as np
import pandas as pd
from typing import Optional


def generate_mock_bars(
    n_days: int = 252,
    n_assets: int = 10,
    seed: Optional[int] = 42,
) -> pd.DataFrame:
    """
    Generate synthetic daily OHLCV bars for n_assets over n_days.
    Multi-index: (date, asset_id); columns: open, high, low, close, volume.
    """
    if seed is not None:
        np.random.seed(seed)
    dates = pd.date_range(end=pd.Timestamp.today(), periods=n_days, freq="B")
    assets = [f"A{i}" for i in range(n_assets)]
    index = pd.MultiIndex.from_product(
        [dates, assets],
        names=["date", "asset_id"],
    )
    # Random walk in log-space for close; then o/h/l/v
    log_ret = np.random.standard_normal((n_days * n_assets,)) * 0.02
    close = 100 * np.exp(np.cumsum(log_ret))
    close = np.clip(close, 1, 1000)
    high = close * (1 + np.abs(np.random.standard_normal(close.shape) * 0.01))
    low = close * (1 - np.abs(np.random.standard_normal(close.shape) * 0.01))
    open_ = np.roll(close, 1)
    open_[::n_assets] = 100
    volume = np.random.randint(10_000, 100_000, size=close.shape)
    return pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        },
        index=index,
    ).sort_index()
