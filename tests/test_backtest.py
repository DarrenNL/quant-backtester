"""Unit tests for backtest engine."""
import pandas as pd
import pytest
from src.backtest.engine import BacktestEngine
from src.data.mock import generate_mock_bars
from src.signals.factor import MomentumSignal


def test_engine_run_returns_self():
    bars = generate_mock_bars(n_days=50, n_assets=5, seed=42)
    engine = BacktestEngine(bars)
    out = engine.run(strategy=MomentumSignal(lookback=10))
    assert out is engine


def test_engine_metrics_shape():
    bars = generate_mock_bars(n_days=100, n_assets=5, seed=42)
    engine = BacktestEngine(bars).run(strategy=MomentumSignal(lookback=20))
    m = engine.metrics()
    assert "total_return" in m and "sharpe_ratio" in m and "max_drawdown" in m


def test_engine_equity_series():
    bars = generate_mock_bars(n_days=30, n_assets=3, seed=1)
    engine = BacktestEngine(bars).run(strategy=MomentumSignal(lookback=5))
    assert engine.equity is not None
    assert len(engine.equity) > 0
