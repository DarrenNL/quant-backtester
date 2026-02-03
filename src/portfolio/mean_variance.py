"""
Mean-variance portfolio optimization.
Extracted from MGT595 Quantitative Investing (Week 2) for use with quant-backtester.
"""
from typing import Optional, Tuple, Union

import numpy as np
import pandas as pd


def minimum_variance_portfolio(returns: pd.DataFrame) -> pd.Series:
    """Weights for the minimum-variance portfolio (no risk-free asset)."""
    cov_matrix = returns.cov().values
    inv_cov = np.linalg.inv(cov_matrix)
    ones = np.ones(len(returns.columns))
    w_mvp = inv_cov @ ones / (ones.T @ inv_cov @ ones)
    return pd.Series(w_mvp, index=returns.columns)


def tangent_portfolio(returns: pd.DataFrame, rf: pd.Series) -> pd.Series:
    """Weights for the tangency (max Sharpe) portfolio. Excess returns = returns - rf."""
    excess_returns = returns.sub(rf, axis=0)
    mean_excess = excess_returns.mean().values
    cov_matrix = returns.cov().values
    inv_cov = np.linalg.inv(cov_matrix)
    w_tan = inv_cov @ mean_excess
    w_tan = w_tan / np.sum(w_tan)
    return pd.Series(w_tan, index=returns.columns)


def portfolio_stats(
    mean_ret: Union[pd.Series, np.ndarray],
    weights: Union[pd.Series, np.ndarray],
    cov_matrix: np.ndarray,
) -> Tuple[float, float]:
    """Expected return and volatility of a portfolio. Returns (expected_return, volatility)."""
    weights = np.asarray(weights)
    mean_ret = np.asarray(mean_ret)
    expected_return = float(np.dot(weights, mean_ret))
    variance = float(weights.T @ cov_matrix @ weights)
    volatility = np.sqrt(variance)
    return expected_return, volatility


def simulate_data(
    mean: Union[np.ndarray, pd.Series],
    cov: np.ndarray,
    N: int,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Simulate N draws from multivariate normal with given mean and covariance."""
    if seed is not None:
        np.random.seed(seed)
    mean = np.asarray(mean).flatten()
    return np.random.multivariate_normal(mean, cov, size=N)


def bootstrap_returns(
    returns: pd.DataFrame,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Resample rows of returns with replacement (bootstrap)."""
    if seed is not None:
        np.random.seed(seed)
    data = returns.values
    T, N = data.shape
    sampled_idx = np.random.randint(0, T, size=T)
    simulated = data[sampled_idx, :]
    return pd.DataFrame(
        simulated,
        index=returns.index,
        columns=returns.columns,
    )
