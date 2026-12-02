"""Rolling one-day-ahead VaR / ES forecasters: HS, age-weighted HS, EWMA, GARCH-t, and filtered HS.

Every forecast for day t uses only returns up to t-1 (strict out-of-sample), and losses are
reported as positive USD amounts so that an exception is simply `realized_loss > VaR`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy import stats

from src.core.mrvar_config import MrvarModelConfig
from src.core.mrvar_contracts import RiskForecastPanel, TradingBookPnl

MODEL_NAMES: tuple[str, ...] = (
    "Historical Simulation 250d",
    "Age-Weighted HS (BRW 0.98)",
    "RiskMetrics EWMA Normal",
    "GARCH(1,1) Student-t",
    "Filtered HS (GARCH)",
)


@dataclass(frozen=True)
class QuantileTriple:
    """VaR99, VaR97.5 and ES97.5 return-loss forecasts aligned on forecast dates."""

    var99: np.ndarray
    var975: np.ndarray
    es975: np.ndarray


def _empirical_triple(windows: np.ndarray, model: MrvarModelConfig) -> QuantileTriple:
    """Compute equally weighted empirical loss quantiles and tail mean for each window row."""
    losses = -windows
    var99 = np.quantile(losses, model.var_level, axis=1)
    var975 = np.quantile(losses, model.es_level, axis=1)
    tail_mask = losses >= var975[:, None]
    es975 = (losses * tail_mask).sum(axis=1) / np.maximum(tail_mask.sum(axis=1), 1)
    return QuantileTriple(var99=var99, var975=var975, es975=es975)


def _weighted_quantile_rows(losses: np.ndarray, weights: np.ndarray, level: float) -> np.ndarray:
    """Row-wise weighted quantile of losses with one shared weight vector."""
    order = np.argsort(losses, axis=1)
    sorted_losses = np.take_along_axis(losses, order, axis=1)
    cum_weights = np.cumsum(weights[order], axis=1)
    idx = (cum_weights < level).sum(axis=1)
    return sorted_losses[np.arange(len(losses)), np.minimum(idx, losses.shape[1] - 1)]


def forecast_historical_simulation(returns: np.ndarray, model: MrvarModelConfig) -> QuantileTriple:
    """Plain historical simulation on the trailing `hs_window` days (Basel minimum one year)."""
    windows = sliding_window_view(returns[:-1], model.hs_window)
    return _empirical_triple(windows, model)


def forecast_age_weighted_hs(returns: np.ndarray, model: MrvarModelConfig) -> QuantileTriple:
    """Boudoukh-Richardson-Whitelaw HS: exponentially decaying weights favour recent days."""
    n = model.hs_window
    ages = np.arange(n)[::-1]
    weights = model.brw_decay**ages * (1 - model.brw_decay) / (1 - model.brw_decay**n)
    losses = -sliding_window_view(returns[:-1], n)
    var99 = _weighted_quantile_rows(losses, weights, model.var_level)
    var975 = _weighted_quantile_rows(losses, weights, model.es_level)
    tail_w = weights[None, :] * (losses >= var975[:, None])
    es975 = (losses * tail_w).sum(axis=1) / np.maximum(tail_w.sum(axis=1), 1e-12)
    return QuantileTriple(var99=var99, var975=var975, es975=es975)


def compute_ewma_volatility(returns: np.ndarray, decay: float) -> np.ndarray:
    """RiskMetrics variance recursion; element t is the volatility forecast for day t from data < t."""
    variance = np.empty(len(returns))
    variance[0] = np.var(returns[:60])
    for t in range(1, len(returns)):
        variance[t] = decay * variance[t - 1] + (1 - decay) * returns[t - 1] ** 2
    return np.sqrt(variance)


def forecast_ewma_normal(returns: np.ndarray, model: MrvarModelConfig) -> QuantileTriple:
    """Gaussian VaR/ES scaled by the RiskMetrics EWMA volatility (lambda = 0.94)."""
    sigma = compute_ewma_volatility(returns, model.ewma_decay)[model.hs_window :]
    z99 = stats.norm.ppf(model.var_level)
    z975 = stats.norm.ppf(model.es_level)
    es_factor = stats.norm.pdf(z975) / (1 - model.es_level)
    return QuantileTriple(var99=z99 * sigma, var975=z975 * sigma, es975=es_factor * sigma)


def _fit_garch_parameters(window: np.ndarray) -> tuple[float, float, float, float]:
    """Fit zero-mean GARCH(1,1) with Student-t innovations; return (omega, alpha, beta, nu) in return units."""
    from arch import arch_model

    fitted = arch_model(window * 100, mean="Zero", vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
    params = fitted.params
    return params["omega"] / 1e4, params["alpha[1]"], params["beta[1]"], params["nu"]


def compute_garch_volatility_path(returns: np.ndarray, model: MrvarModelConfig) -> tuple[np.ndarray, np.ndarray]:
    """Volatility forecast for every day t >= garch_window, refitting parameters every `garch_refit_every` days.

    Returns:
        (sigma, nu) arrays of length len(returns); entries before the first fit are NaN. Each sigma[t]
        is computed from returns strictly before t with parameters estimated on data strictly before
        the refit date, so no look-ahead enters the forecast.
    """
    n = len(returns)
    sigma = np.full(n, np.nan)
    nu = np.full(n, np.nan)
    start = model.garch_window
    variance = np.var(returns[:start])
    for block_start in range(start, n, model.garch_refit_every):
        omega, alpha, beta, dof = _fit_garch_parameters(returns[block_start - model.garch_window : block_start])
        for t in range(block_start, min(block_start + model.garch_refit_every, n)):
            variance = omega + alpha * returns[t - 1] ** 2 + beta * variance
            sigma[t] = np.sqrt(variance)
            nu[t] = dof
    return sigma, nu


def _student_t_triple(sigma: np.ndarray, nu: np.ndarray, model: MrvarModelConfig) -> QuantileTriple:
    """Unit-variance Student-t VaR and closed-form ES scaled by conditional volatility."""
    scale = np.sqrt((nu - 2) / nu)
    q99 = stats.t.ppf(model.var_level, nu)
    q975 = stats.t.ppf(model.es_level, nu)
    tail_prob = 1 - model.es_level
    es_std = stats.t.pdf(q975, nu) / tail_prob * (nu + q975**2) / (nu - 1)
    return QuantileTriple(var99=q99 * scale * sigma, var975=q975 * scale * sigma, es975=es_std * scale * sigma)


def forecast_filtered_hs(returns: np.ndarray, sigma: np.ndarray, model: MrvarModelConfig) -> QuantileTriple:
    """Hull-White / Barone-Adesi filtered HS: rescale trailing standardized residuals by today's GARCH volatility."""
    standardized = returns / sigma
    windows = sliding_window_view(standardized[:-1], model.fhs_window)
    triple = _empirical_triple(windows, model)
    current_sigma = sigma[model.fhs_window :]
    return QuantileTriple(
        var99=triple.var99 * current_sigma,
        var975=triple.var975 * current_sigma,
        es975=triple.es975 * current_sigma,
    )


def _tail_align(triple: QuantileTriple, length: int) -> QuantileTriple:
    """Keep the last `length` forecasts so every model shares the same forecast dates."""
    return QuantileTriple(var99=triple.var99[-length:], var975=triple.var975[-length:], es975=triple.es975[-length:])


def build_risk_forecast_panel(pnl: TradingBookPnl, model: MrvarModelConfig) -> RiskForecastPanel:
    """Run all five forecasters and align them on the common out-of-sample backtest window.

    Returns:
        RiskForecastPanel in USD with one column per model, starting at `backtest_start`.
    """
    returns = pnl.portfolio_return.to_numpy()
    dates = pnl.portfolio_return.index
    sigma, nu = compute_garch_volatility_path(returns, model)
    valid_from = model.garch_window + model.fhs_window
    n_eval = len(returns) - valid_from
    triples = (
        forecast_historical_simulation(returns, model),
        forecast_age_weighted_hs(returns, model),
        forecast_ewma_normal(returns, model),
        _student_t_triple(sigma[valid_from:], nu[valid_from:], model),
        forecast_filtered_hs(returns[model.garch_window :], sigma[model.garch_window :], model),
    )
    aligned = [_tail_align(tr, n_eval) for tr in triples]
    eval_dates = dates[valid_from:]
    keep = eval_dates >= pd.Timestamp(model.backtest_start)

    def to_frame(attr: str) -> pd.DataFrame:
        data = {name: getattr(tr, attr)[keep] * model.notional_usd for name, tr in zip(MODEL_NAMES, aligned)}
        return pd.DataFrame(data, index=eval_dates[keep])

    realized_loss = (-pnl.pnl_usd.loc[eval_dates[keep]]).rename("realized_loss_usd")
    return RiskForecastPanel(
        var99_df=to_frame("var99"),
        var975_df=to_frame("var975"),
        es975_df=to_frame("es975"),
        realized_loss=realized_loss,
        model_names=MODEL_NAMES,
    )
