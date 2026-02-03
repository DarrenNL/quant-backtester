"""Unit tests for portfolio module (mean-variance, bootstrap)."""
import numpy as np
import pandas as pd
import pytest
from src.portfolio import (
    minimum_variance_portfolio,
    tangent_portfolio,
    portfolio_stats,
    bootstrap_returns,
    simulate_data,
)


def test_mvp_weights_sum_to_one():
    np.random.seed(42)
    returns = pd.DataFrame(np.random.randn(60, 5) * 0.01, columns=[f"A{i}" for i in range(5)])
    w = minimum_variance_portfolio(returns)
    assert np.isclose(w.sum(), 1.0)


def test_tangent_weights_sum_to_one():
    np.random.seed(42)
    returns = pd.DataFrame(np.random.randn(60, 5) * 0.01, columns=[f"A{i}" for i in range(5)])
    rf = pd.Series(0.001, index=returns.index)
    w = tangent_portfolio(returns, rf)
    assert np.isclose(w.sum(), 1.0)


def test_portfolio_stats_shape():
    mean_ret = np.array([0.01, 0.02, 0.015])
    weights = np.array([0.33, 0.33, 0.34])
    cov = np.eye(3) * 0.01
    er, vol = portfolio_stats(mean_ret, weights, cov)
    assert isinstance(er, float) and isinstance(vol, float)
    assert vol >= 0


def test_bootstrap_returns_shape():
    returns = pd.DataFrame(np.random.randn(20, 3), columns=["X", "Y", "Z"])
    boot = bootstrap_returns(returns, seed=1)
    assert boot.shape == returns.shape
    assert list(boot.columns) == list(returns.columns)


def test_simulate_data_shape_and_moments():
    mean = np.array([0.01, 0.02, 0.015])
    cov = np.eye(3) * 0.01
    N = 5000
    data = simulate_data(mean, cov, N, seed=42)
    assert data.shape == (N, 3)
    sample_mean = data.mean(axis=0)
    np.testing.assert_allclose(sample_mean, mean, atol=0.005)
    sample_cov = np.cov(data.T)
    np.testing.assert_allclose(sample_cov, cov, atol=0.002)


def test_mvp_one_asset_weights_sum_to_one():
    """MVP with single asset: weights sum to 1."""
    returns = pd.DataFrame(np.random.randn(30, 1) * 0.01, columns=["A"])
    w = minimum_variance_portfolio(returns)
    assert np.isclose(w.sum(), 1.0)
    assert len(w) == 1
