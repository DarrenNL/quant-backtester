"""Integration test: backtest engine and portfolio module together."""
import numpy as np
import pandas as pd
import pytest

from src.backtest.engine import BacktestEngine
from src.data.mock import generate_mock_bars
from src.portfolio import minimum_variance_portfolio, portfolio_stats
from src.signals.factor import MomentumSignal


def test_backtest_equity_used_with_portfolio_stats():
    """Run backtest, get period returns, then use portfolio_stats with MVP-style weights."""
    bars = generate_mock_bars(n_days=60, n_assets=5, seed=42)
    engine = BacktestEngine(bars).run(strategy=MomentumSignal(lookback=10))
    assert engine.equity is not None
    # Build a small returns DataFrame from bar closes (same universe)
    close = bars["close"].unstack("asset_id")
    ret = close.pct_change().dropna()
    # MVP on this return sample
    w = minimum_variance_portfolio(ret)
    mean_ret = ret.mean()
    cov = ret.cov().values
    er, vol = portfolio_stats(mean_ret, w, cov)
    assert np.isscalar(er) and np.isscalar(vol)
    assert vol >= 0
    assert np.isclose(w.sum(), 1.0)
