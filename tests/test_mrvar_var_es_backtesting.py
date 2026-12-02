"""Tests for MRVAR look-ahead-free forecasts, Basel backtest statistics, and capital monotonicity."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.core.mrvar_config import TRADING_BOOK_WEIGHTS, MrvarModelConfig
from src.core.mrvar_contracts import MarketDataBundle, MrvarDataError
from src.evaluation.basel_backtesting import (
    build_mrvar_evaluation_report,
    classify_basel_zone,
    compute_christoffersen_ind_pvalue,
    compute_es_z2_statistic,
    compute_kupiec_pof_pvalue,
    compute_plus_factor,
)
from src.features.trading_book_pnl import build_trading_book_pnl
from src.ingestion.yahoo_market_loader import align_trading_book_prices
from src.modeling.var_es_forecasters import (
    MODEL_NAMES,
    build_risk_forecast_panel,
    compute_ewma_volatility,
    forecast_historical_simulation,
)

FAST_MODEL = MrvarModelConfig(
    start_date="2010-01-01",
    backtest_start="2012-01-01",
    hs_window=120,
    fhs_window=120,
    garch_window=400,
    garch_refit_every=126,
)


def _build_synthetic_market(n_days: int = 1_000) -> MarketDataBundle:
    """Simulate a regime-switching multi-asset price panel with a volatility burst."""
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2010-01-04", periods=n_days)
    vol = np.where((np.arange(n_days) > 700) & (np.arange(n_days) < 760), 0.035, 0.009)
    common = rng.standard_t(5, n_days) * vol
    cols = {}
    for i, ticker in enumerate(TRADING_BOOK_WEIGHTS):
        idio = rng.normal(0, 0.004, n_days)
        cols[ticker] = 100 * np.exp(np.cumsum(common * (1 - 0.1 * i) + idio))
    prices = pd.DataFrame(cols, index=dates)
    return MarketDataBundle(prices_df=prices, tickers=tuple(prices.columns))


@pytest.fixture(scope="module")
def synthetic_pipeline():
    """Run P&L, forecasts, and evaluation once on synthetic data."""
    pnl = build_trading_book_pnl(_build_synthetic_market(), FAST_MODEL)
    panel = build_risk_forecast_panel(pnl, FAST_MODEL)
    report = build_mrvar_evaluation_report(panel, FAST_MODEL)
    return pnl, panel, report


def test_alignment_forward_fills_fx_and_drops_leading_gaps() -> None:
    """FX holidays are forward-filled while rows before every instrument exists are dropped."""
    idx = pd.bdate_range("2020-01-01", periods=6)
    prices = pd.DataFrame({"SPY": [1, 2, 3, 4, 5, 6.0], "FX": [np.nan, 1.1, np.nan, 1.2, 1.3, 1.4]}, index=idx)
    aligned = align_trading_book_prices(prices, "SPY")
    assert aligned.index[0] == idx[1]
    assert aligned.loc[idx[2], "FX"] == pytest.approx(1.1)


def test_weights_must_sum_to_one() -> None:
    """A mis-specified book is rejected instead of silently scaled."""
    bad = replace(FAST_MODEL, weights={"SPY": 0.5, "EFA": 0.2})
    market = _build_synthetic_market(300)
    with pytest.raises(MrvarDataError):
        build_trading_book_pnl(market, bad)


def test_historical_simulation_uses_only_past_returns() -> None:
    """Changing today's return must not change today's VaR forecast (no look-ahead)."""
    returns = np.random.default_rng(1).normal(0, 0.01, 400)
    model = replace(FAST_MODEL, hs_window=100)
    base = forecast_historical_simulation(returns, model).var99[-1]
    shocked = returns.copy()
    shocked[-1] = -0.5
    assert forecast_historical_simulation(shocked, model).var99[-1] == pytest.approx(base)


def test_ewma_volatility_reacts_to_previous_day_only() -> None:
    """An extreme return at t raises EWMA volatility from t+1 onward."""
    returns = np.full(200, 0.01)
    returns[150] = 0.2
    sigma = compute_ewma_volatility(returns, 0.94)
    assert sigma[150] == pytest.approx(sigma[149], rel=0.05)
    assert sigma[151] > 2 * sigma[150]


def test_kupiec_and_christoffersen_reference_values() -> None:
    """Exact coverage gives p=1; heavy clustering is rejected by the independence test."""
    assert compute_kupiec_pof_pvalue(1000, 10, 0.01) == pytest.approx(1.0)
    assert compute_kupiec_pof_pvalue(1000, 30, 0.01) < 1e-4
    clustered = np.zeros(1000, dtype=int)
    clustered[500:510] = 1
    assert compute_christoffersen_ind_pvalue(clustered) < 1e-4


def test_basel_zone_and_plus_factor_table() -> None:
    """Traffic-light boundaries follow BCBS 1996."""
    assert [classify_basel_zone(n) for n in (4, 5, 9, 10)] == ["green", "yellow", "yellow", "red"]
    assert compute_plus_factor(4) == 0.0
    assert compute_plus_factor(7) == pytest.approx(0.65)
    assert compute_plus_factor(12) == pytest.approx(1.0)


def test_es_z2_is_zero_for_correct_tail_and_negative_when_understated() -> None:
    """Z2 sign convention: understating ES pushes the statistic below zero."""
    rng = np.random.default_rng(3)
    loss = rng.normal(0, 1, 200_000)
    var975, es975 = 1.959964, 2.337803
    z_ok = compute_es_z2_statistic(loss, np.full_like(loss, var975), np.full_like(loss, es975))
    z_low = compute_es_z2_statistic(loss, np.full_like(loss, var975), np.full_like(loss, es975 * 0.6))
    assert abs(z_ok) < 0.05
    assert z_low < -0.5


def test_forecast_panel_alignment_and_positive_losses(synthetic_pipeline) -> None:
    """All models share the same dates, forecasts are positive, and ES >= VaR97.5."""
    _, panel, _ = synthetic_pipeline
    assert panel.model_names == MODEL_NAMES
    assert panel.var99_df.index.equals(panel.realized_loss.index)
    assert (panel.var99_df > 0).all().all()
    assert (panel.es975_df >= panel.var975_df - 1e-6).all().all()


def test_evaluation_report_is_consistent(synthetic_pipeline) -> None:
    """Every model is backtested, the selected model exists, and capital covers the 10-day scaled VaR."""
    _, panel, report = synthetic_pipeline
    assert {r.model_name for r in report.var_rows} == set(MODEL_NAMES)
    assert report.best_model in MODEL_NAMES
    hs_cap = report.capital_df["Historical Simulation 250d | Basel2.5"]
    assert (hs_cap >= panel.var99_df["Historical Simulation 250d"].reindex(hs_cap.index) * np.sqrt(10) - 1e-6).all()
