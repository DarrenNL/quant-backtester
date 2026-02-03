"""Volatility estimators (e.g. for strategy or risk)."""
import pandas as pd
import numpy as np


def CloseToCloseVol(close: pd.Series, window: int = 20) -> pd.Series:
    """Annualized volatility from close-to-close returns (e.g. Sinclair-style)."""
    ret = np.log(close / close.shift(1)).dropna()
    return ret.rolling(window).std() * np.sqrt(252)
