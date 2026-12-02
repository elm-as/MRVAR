"""Daily simple returns and USD profit-and-loss of the fixed-weight trading book."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.core.mrvar_config import MrvarModelConfig
from src.core.mrvar_contracts import MarketDataBundle, MrvarDataError, TradingBookPnl


def compute_asset_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Return daily simple returns, dropping the first undefined row."""
    returns = prices.pct_change().iloc[1:]
    if not np.isfinite(returns.to_numpy()).all():
        raise MrvarDataError("Non-finite asset returns detected after alignment.")
    return returns


def build_trading_book_pnl(market: MarketDataBundle, model: MrvarModelConfig) -> TradingBookPnl:
    """Aggregate asset returns into daily USD P&L of a constant-mix book.

    Constant-mix (daily rebalanced) weights are used because a trading desk risk limit is set
    on exposure, not on buy-and-hold drift; this keeps the risk factor mix stable over 20 years.

    Returns:
        TradingBookPnl with asset returns, portfolio return, and P&L = notional x return.
    """
    weights = pd.Series(model.weights, dtype=float)
    if not np.isclose(weights.sum(), 1.0):
        raise MrvarDataError(f"Trading-book weights sum to {weights.sum():.4f}, expected 1.0.")
    returns = compute_asset_returns(market.prices_df[list(weights.index)])
    portfolio_return = returns.to_numpy() @ weights.to_numpy()
    port = pd.Series(portfolio_return, index=returns.index, name="portfolio_return")
    pnl = (port * model.notional_usd).rename("pnl_usd")
    return TradingBookPnl(returns_df=returns, pnl_usd=pnl, portfolio_return=port, n_days=len(port))
