# Backtester with Option Pricing and Factor Module

A minimal backtesting framework with option pricing (Black–Scholes + binomial tree), factor/volatility signals, portfolio optimization, and factor-model tools (Fama–MacBeth, GRS).

**Concepts implemented / replicated:** Option pricing (Hull, *Options, Futures, and Other Derivatives*); backtest design inspired by event-driven patterns (zipline/backtrader); portfolio and factor implementations follow standard references. See [Research](#research) for results and references.

## Features

- **Backtest engine:** Vectorized backtester with configurable strategy, universe, and metrics (PnL, Sharpe, drawdown).
- **Option pricing:** Black–Scholes (European) and binomial tree (American); Greeks via finite difference.
- **Signals:** Simple factor (e.g. momentum) and volatility estimator (e.g. close-to-close) for strategy use.
- **Portfolio:** Mean-variance (MVP, tangency), portfolio_stats, bootstrap_returns, simulate_data.
- **Factor:** Fama–MacBeth (fit_FM), GRS test.
- **Data:** Mock data and path-based loaders for Excel factor/industry data (FF factors, industry returns, BAB/QMJ).
- **C++ extension (optional):** Black–Scholes hot path in C++ with Python bindings for speed (see `src/pricing/`).
- **Tests & CI:** Unit tests and GitHub Actions workflow.

## Install

```bash
git clone https://github.com/<DarrenNL>/quant-backtester.git
cd quant-backtester
pip install -r requirements.txt
pip install -e .
```

## Quick start

```python
from src.backtest.engine import BacktestEngine
from src.signals.factor import MomentumSignal
from src.data.mock import generate_mock_bars

bars = generate_mock_bars(n_days=252, n_assets=10)
engine = BacktestEngine(bars)
engine.run(strategy=MomentumSignal(lookback=20))
print(engine.metrics())  # PnL, Sharpe, max drawdown
```

Option pricing:

```python
from src.pricing.black_scholes import black_scholes_call
price = black_scholes_call(S=100, K=100, T=1.0, r=0.05, sigma=0.2)
```

Portfolio (mean-variance, bootstrap):

```python
from src.portfolio import minimum_variance_portfolio, tangent_portfolio, portfolio_stats
# returns: DataFrame (index=dates, columns=assets), rf: Series
w_mvp = minimum_variance_portfolio(returns)
w_tan = tangent_portfolio(returns, rf)
er, vol = portfolio_stats(returns.mean(), w_mvp, returns.cov().values)
```

Factor (Fama–MacBeth, GRS):

```python
from src.factor import fit_FM, GRS_test
# portfolio_df, factor_df: DataFrames (index=dates); rf: Series
beta_df, resid_df, gamma_df, gamma_agg = fit_FM(portfolio_df, factor_df)
port_agg, params, grs, grs_pval = GRS_test(portfolio_df, factor_df, rf)
```

See `notebooks/run_backtest.ipynb` for a full run and one chart/table. Data loaders accept a path to your Excel files (e.g. course or local `data/` folder).

## Design

- **`src/backtest/`** — Backtest engine (vectorized); portfolio state and metrics.
- **`src/pricing/`** — Black–Scholes, binomial tree; optional C++ extension for BS.
- **`src/signals/`** — Factor and volatility signals used by strategies.
- **`src/portfolio/`** — Mean-variance (MVP, tangency), bootstrap, simulate_data.
- **`src/factor/`** — Fama–MacBeth, GRS test.
- **`src/data/`** — Mock data and Excel loaders (FF factors, industry returns, BAB/QMJ).

## Research

- **Option pricing:** Implements Black–Scholes (1973) and Cox–Ross–Rubinstein binomial tree; references Hull, *Options, Futures, and Other Derivatives*.
- **Backtest:** Single-factor momentum strategy on synthetic data; metrics: total return, Sharpe ratio, max drawdown. No transaction costs in default setup; intended for structure demonstration and reproducibility.
- **Portfolio and factor:** Implementations follow standard references and course material (e.g. MGT595 Quantitative Investing); loaders support path-based use with course or local data.
- **Reproducibility:** Run `notebooks/run_backtest.ipynb` to reproduce the summary table and equity curve in the notebook.

## License

MIT.
