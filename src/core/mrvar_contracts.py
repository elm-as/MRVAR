"""Immutable domain contracts and custom exception for MRVAR."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


class MrvarDataError(ValueError):
    """Raised when market data cannot be fetched or fails schema and coverage checks."""


@dataclass(frozen=True)
class MarketDataBundle:
    """Aligned daily adjusted close prices of every trading-book instrument."""

    prices_df: pd.DataFrame
    tickers: tuple[str, ...]


@dataclass(frozen=True)
class TradingBookPnl:
    """Daily asset returns and USD profit-and-loss of the fixed-weight trading book."""

    returns_df: pd.DataFrame
    pnl_usd: pd.Series
    portfolio_return: pd.Series
    n_days: int


@dataclass(frozen=True)
class RiskForecastPanel:
    """One-day-ahead VaR99, VaR97.5 and ES97.5 loss forecasts (positive USD) per model and date."""

    var99_df: pd.DataFrame
    var975_df: pd.DataFrame
    es975_df: pd.DataFrame
    realized_loss: pd.Series
    model_names: tuple[str, ...]


@dataclass(frozen=True)
class VarBacktestRow:
    """Unconditional and conditional coverage backtest of one model's 99% VaR."""

    model_name: str
    n_days: int
    n_exceptions: int
    exception_rate_pct: float
    kupiec_pof_pvalue: float
    christoffersen_ind_pvalue: float
    conditional_coverage_pvalue: float
    red_zone_days_pct: float
    worst_window_exceptions: int


@dataclass(frozen=True)
class EsBacktestRow:
    """Acerbi-Szekely Z2 test of 97.5% Expected Shortfall (FRTB) and regulatory capital proxies."""

    model_name: str
    es_z2_statistic: float
    es_zone: str
    mean_basel25_capital_musd: float
    mean_frtb_es_capital_musd: float


@dataclass(frozen=True)
class StressWindowRow:
    """Exception count of one model during a named historical stress window."""

    window_name: str
    model_name: str
    n_days: int
    n_exceptions: int
    worst_loss_musd: float


@dataclass(frozen=True)
class MrvarEvaluationReport:
    """Aggregated VaR coverage, ES, capital, and stress-window evidence."""

    var_rows: tuple[VarBacktestRow, ...]
    es_rows: tuple[EsBacktestRow, ...]
    stress_rows: tuple[StressWindowRow, ...]
    rolling_exceptions_df: pd.DataFrame
    capital_df: pd.DataFrame
    best_model: str


@dataclass(frozen=True)
class MrvarVisualizationPayload:
    """Read-only bundle consumed by static PNG figures and the Plotly dashboard."""

    pnl: TradingBookPnl
    forecasts: RiskForecastPanel
    evaluation: MrvarEvaluationReport
