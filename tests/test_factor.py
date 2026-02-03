"""Unit tests for factor module (Fama-MacBeth, GRS)."""
import numpy as np
import pandas as pd
import pytest
from src.factor import fit_FM, GRS_test


@pytest.fixture
def small_portfolio_and_factors():
    np.random.seed(42)
    T, N, L = 60, 4, 2
    dates = pd.date_range("2020-01-01", periods=T, freq="ME")
    factors = pd.DataFrame(
        np.random.randn(T, L) * 0.01,
        index=dates,
        columns=["Mkt", "HML"],
    )
    # Portfolios: random loadings + factor exposure
    betas = np.random.randn(N, L) * 0.5 + 1
    ports = factors.values @ betas.T + np.random.randn(T, N) * 0.005
    portfolio_df = pd.DataFrame(ports, index=dates, columns=[f"P{i}" for i in range(N)])
    rf = pd.Series(0.002, index=dates)
    return portfolio_df, factors, rf


def test_fit_fm_returns_four_tuples(small_portfolio_and_factors):
    portfolio_df, factor_df, _ = small_portfolio_and_factors
    beta_df, resid_df, gamma_df, gamma_agg = fit_FM(portfolio_df, factor_df)
    assert beta_df.shape[0] == portfolio_df.shape[1]
    assert resid_df.shape[0] == portfolio_df.shape[0]
    assert "mean" in gamma_agg.index and "tstat" in gamma_agg.index


def test_grs_test_returns_four_values(small_portfolio_and_factors):
    portfolio_df, factor_df, rf = small_portfolio_and_factors
    port_agg, params, grs, grs_pval = GRS_test(portfolio_df, factor_df, rf)
    assert "mean" in port_agg.columns and "sr" in port_agg.columns
    assert 0 <= grs_pval <= 1
    assert grs >= 0


def test_fit_fm_single_portfolio_single_factor():
    """fit_FM and GRS_test with one portfolio and one factor return valid structure."""
    np.random.seed(123)
    dates = pd.date_range("2020-01-01", periods=24, freq="ME")
    factor_df = pd.DataFrame({"Mkt": np.random.randn(24) * 0.01}, index=dates)
    portfolio_df = pd.DataFrame({"P1": factor_df["Mkt"].values + np.random.randn(24) * 0.005}, index=dates)
    beta_df, resid_df, gamma_df, gamma_agg = fit_FM(portfolio_df, factor_df)
    assert beta_df.shape[0] == 1 and beta_df.shape[1] >= 1
    assert resid_df.shape[0] == 24
    assert "mean" in gamma_agg.index


def test_grs_pvalue_in_unit_interval():
    """GRS p-value is always in [0, 1] and stat >= 0."""
    np.random.seed(99)
    T, N, L = 48, 3, 2
    dates = pd.date_range("2019-01-01", periods=T, freq="ME")
    factors = pd.DataFrame(np.random.randn(T, L) * 0.01, index=dates, columns=["Mkt", "HML"])
    betas = np.array([[1.0, 0.5], [1.2, 0.3], [0.8, 0.6]])  # (N, L)
    ports = factors.values @ betas.T + np.random.randn(T, N) * 0.005
    portfolio_df = pd.DataFrame(ports, index=dates, columns=["A", "B", "C"])
    rf = pd.Series(0.002, index=dates)
    _, _, grs, grs_pval = GRS_test(portfolio_df, factors, rf)
    assert 0 <= grs_pval <= 1
    assert grs >= 0
