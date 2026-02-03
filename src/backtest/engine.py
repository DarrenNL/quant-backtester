"""
Vectorized backtest engine.
Strategy returns weights per asset each period; engine computes PnL and metrics.
"""
from typing import Callable, Optional

import numpy as np
import pandas as pd


class BacktestEngine:
    """
    Vectorized backtester: expects bars with multi-index (date, asset_id)
    and columns open, high, low, close, volume.
    Strategy is a callable(bars_df) -> weights_df (same index, values in [-1, 1] or similar).
    """

    def __init__(self, bars: pd.DataFrame):
        self.bars = bars.sort_index()
        self._weights: Optional[pd.DataFrame] = None
        self._equity: Optional[pd.Series] = None

    def run(
        self,
        strategy: Callable[[pd.DataFrame], pd.DataFrame],
    ) -> "BacktestEngine":
        """Run backtest: strategy(bars) -> weights; then compute equity curve."""
        self._weights = strategy(self.bars)
        # Align weights with bars (same index)
        w = self._weights.reindex_like(self.bars).fillna(0)
        ret = self.bars["close"].unstack("asset_id").pct_change().stack("asset_id")
        ret = ret.reindex(w.index).fillna(0)
        # Portfolio return each period: sum(weight * ret) per date
        period_ret = (w * ret).groupby(level="date").sum()
        dates = self.bars.index.get_level_values("date").unique().sort_values()
        period_ret = period_ret.reindex(dates).fillna(0)
        self._equity = (1 + period_ret).cumprod()
        return self

    def metrics(self) -> dict:
        """Return total return, Sharpe (annualized), max drawdown."""
        if self._equity is None:
            raise RuntimeError("Run backtest first with engine.run(strategy)")
        eq = self._equity
        total_ret = eq.iloc[-1] / eq.iloc[0] - 1 if len(eq) > 1 else 0.0
        ret = eq.pct_change().dropna()
        sharpe = (ret.mean() / ret.std() * np.sqrt(252)) if ret.std() > 0 else 0.0
        cummax = eq.cummax()
        dd = (eq - cummax) / cummax
        max_dd = dd.min()
        return {
            "total_return": total_ret,
            "sharpe_ratio": float(sharpe),
            "max_drawdown": float(max_dd),
        }

    @property
    def equity(self) -> Optional[pd.Series]:
        return self._equity
