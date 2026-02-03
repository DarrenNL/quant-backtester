"""Factor signals for backtest strategies."""
import pandas as pd


class MomentumSignal:
    """
    Simple momentum: weight by past return over lookback.
    Returns DataFrame of weights (same index as bars) for use with BacktestEngine.
    """

    def __init__(self, lookback: int = 20):
        self.lookback = lookback

    def __call__(self, bars: pd.DataFrame) -> pd.DataFrame:
        close = bars["close"].unstack("asset_id")
        ret = close.pct_change(self.lookback)
        # Cross-sectional rank; then demean to long/short
        rank = ret.rank(axis=1, pct=True)
        weight = (rank - rank.mean(axis=1).values.reshape(-1, 1))
        weight = weight / weight.abs().sum(axis=1).values.reshape(-1, 1)
        weight = weight.stack("asset_id").reindex(bars.index).fillna(0)
        return weight
