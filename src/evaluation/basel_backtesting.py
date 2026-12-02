"""Basel VaR backtesting (Kupiec, Christoffersen, traffic light), FRTB ES Z2 test, and capital proxies."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.core.mrvar_config import BASEL_PLUS_FACTORS, STRESS_WINDOWS, MrvarModelConfig
from src.core.mrvar_contracts import (
    EsBacktestRow,
    MrvarEvaluationReport,
    RiskForecastPanel,
    StressWindowRow,
    VarBacktestRow,
)

# Acerbi-Szekely (2014) Z2 thresholds at 97.5% for 250 days: yellow below -0.70, red below -1.80.
ES_Z2_YELLOW = -0.70
ES_Z2_RED = -1.80


def _safe_log(x: float) -> float:
    """Natural log that maps 0 to 0, as required by the 0*log(0) convention of LR tests."""
    return float(np.log(x)) if x > 0 else 0.0


def compute_kupiec_pof_pvalue(n_obs: int, n_exceptions: int, tail_prob: float) -> float:
    """Kupiec proportion-of-failures LR test p-value (H0: exception rate equals tail_prob)."""
    if n_obs == 0:
        return float("nan")
    rate = n_exceptions / n_obs
    log_h0 = (n_obs - n_exceptions) * _safe_log(1 - tail_prob) + n_exceptions * _safe_log(tail_prob)
    log_h1 = (n_obs - n_exceptions) * _safe_log(1 - rate) + n_exceptions * _safe_log(rate)
    return float(stats.chi2.sf(-2 * (log_h0 - log_h1), df=1))


def compute_christoffersen_ind_pvalue(hits: np.ndarray) -> float:
    """Christoffersen Markov independence LR test p-value (H0: exceptions do not cluster)."""
    prev, curr = hits[:-1], hits[1:]
    n00 = int(np.sum((prev == 0) & (curr == 0)))
    n01 = int(np.sum((prev == 0) & (curr == 1)))
    n10 = int(np.sum((prev == 1) & (curr == 0)))
    n11 = int(np.sum((prev == 1) & (curr == 1)))
    pi0 = n01 / max(n00 + n01, 1)
    pi1 = n11 / max(n10 + n11, 1)
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    log_h0 = (n00 + n10) * _safe_log(1 - pi) + (n01 + n11) * _safe_log(pi)
    log_h1 = (
        n00 * _safe_log(1 - pi0) + n01 * _safe_log(pi0) + n10 * _safe_log(1 - pi1) + n11 * _safe_log(pi1)
    )
    return float(stats.chi2.sf(-2 * (log_h0 - log_h1), df=1))


def classify_basel_zone(n_exceptions: int) -> str:
    """Map a 250-day 99% VaR exception count to the Basel green / yellow / red zone."""
    if n_exceptions <= 4:
        return "green"
    if n_exceptions <= 9:
        return "yellow"
    return "red"


def compute_plus_factor(n_exceptions: int) -> float:
    """Basel multiplier add-on: 0 in green, table value in yellow, 1.0 in red."""
    if n_exceptions >= 10:
        return 1.0
    return BASEL_PLUS_FACTORS.get(n_exceptions, 0.0)


def compute_rolling_exceptions(panel: RiskForecastPanel, model: MrvarModelConfig) -> pd.DataFrame:
    """Trailing 250-day exception counts per model (the supervisor's quarterly traffic-light view)."""
    hits = panel.var99_df.lt(panel.realized_loss, axis=0).astype(int)
    return hits.rolling(model.traffic_light_window).sum().dropna()


def _basel25_capital(var_series: pd.Series, plus: pd.Series, model: MrvarModelConfig) -> pd.Series:
    """Basel 2.5 VaR charge: max(VaR_t, (3 + plus) x 60-day mean VaR) scaled to a 10-day horizon."""
    avg_var = var_series.rolling(model.capital_avg_window).mean()
    return np.maximum(var_series, (3.0 + plus) * avg_var) * np.sqrt(model.holding_period_days)


def compute_capital_paths(panel: RiskForecastPanel, rolling_exc: pd.DataFrame, model: MrvarModelConfig) -> pd.DataFrame:
    """Daily Basel 2.5 VaR capital and FRTB-style ES capital (1.5 + plus multiplier) per model, in USD."""
    columns = {}
    for name in panel.model_names:
        plus = rolling_exc[name].reindex(panel.var99_df.index).fillna(0).map(compute_plus_factor)
        columns[f"{name} | Basel2.5"] = _basel25_capital(panel.var99_df[name], plus, model)
        avg_es = panel.es975_df[name].rolling(model.capital_avg_window).mean()
        es_charge = np.maximum(panel.es975_df[name], (1.5 + plus) * avg_es)
        columns[f"{name} | FRTB-ES"] = es_charge * np.sqrt(model.holding_period_days)
    return pd.DataFrame(columns).dropna()


def compute_es_z2_statistic(loss: np.ndarray, var975: np.ndarray, es975: np.ndarray) -> float:
    """Acerbi-Szekely Z2: 1 - sum(L * 1{L > VaR}) / (T * alpha * ES); negative means ES is too low."""
    tail_prob = 0.025
    hits = loss > var975
    return float(1.0 - np.sum(loss * hits / es975) / (len(loss) * tail_prob))


def _classify_es_zone(z2: float) -> str:
    """Translate a Z2 statistic into the FRTB-style traffic-light zone."""
    if z2 < ES_Z2_RED:
        return "red"
    if z2 < ES_Z2_YELLOW:
        return "yellow"
    return "green"


def _build_var_row(name: str, panel: RiskForecastPanel, rolling_exc: pd.DataFrame) -> VarBacktestRow:
    """Coverage statistics and traffic-light exposure of one model."""
    hits = (panel.realized_loss > panel.var99_df[name]).astype(int).to_numpy()
    n_exc = int(hits.sum())
    pof = compute_kupiec_pof_pvalue(len(hits), n_exc, 0.01)
    ind = compute_christoffersen_ind_pvalue(hits)
    lr_cc = stats.chi2.isf(pof, 1) + stats.chi2.isf(ind, 1)
    return VarBacktestRow(
        model_name=name,
        n_days=len(hits),
        n_exceptions=n_exc,
        exception_rate_pct=round(100 * n_exc / len(hits), 3),
        kupiec_pof_pvalue=round(pof, 4),
        christoffersen_ind_pvalue=round(ind, 4),
        conditional_coverage_pvalue=round(float(stats.chi2.sf(lr_cc, 2)), 4),
        red_zone_days_pct=round(100 * float((rolling_exc[name] >= 10).mean()), 2),
        worst_window_exceptions=int(rolling_exc[name].max()),
    )


def _build_es_row(name: str, panel: RiskForecastPanel, capital: pd.DataFrame) -> EsBacktestRow:
    """ES Z2 backtest and average capital of one model."""
    z2 = compute_es_z2_statistic(
        panel.realized_loss.to_numpy(), panel.var975_df[name].to_numpy(), panel.es975_df[name].to_numpy()
    )
    return EsBacktestRow(
        model_name=name,
        es_z2_statistic=round(z2, 4),
        es_zone=_classify_es_zone(z2),
        mean_basel25_capital_musd=round(capital[f"{name} | Basel2.5"].mean() / 1e6, 3),
        mean_frtb_es_capital_musd=round(capital[f"{name} | FRTB-ES"].mean() / 1e6, 3),
    )


def _build_stress_rows(panel: RiskForecastPanel) -> tuple[StressWindowRow, ...]:
    """Exception counts per model inside each named historical stress window."""
    rows = []
    for window_name, (start, end) in STRESS_WINDOWS.items():
        loss = panel.realized_loss.loc[start:end]
        var_slice = panel.var99_df.loc[start:end]
        for name in panel.model_names:
            rows.append(
                StressWindowRow(
                    window_name=window_name,
                    model_name=name,
                    n_days=len(loss),
                    n_exceptions=int((loss > var_slice[name]).sum()),
                    worst_loss_musd=round(float(loss.max()) / 1e6, 3),
                )
            )
    return tuple(rows)


def select_best_model(var_rows: tuple[VarBacktestRow, ...], es_rows: tuple[EsBacktestRow, ...]) -> str:
    """Pick the model with conditional coverage accepted at 5%, green ES zone, and fewest red-zone days.

    Ties and rejected models are ranked by red-zone exposure first, then by distance of the
    exception rate to the 1% target, so a conservative but costly model never wins by default.
    """
    es_zone = {r.model_name: r.es_zone for r in es_rows}

    def sort_key(row: VarBacktestRow) -> tuple:
        rejected = row.conditional_coverage_pvalue < 0.05 or es_zone[row.model_name] != "green"
        return (rejected, row.red_zone_days_pct, abs(row.exception_rate_pct - 1.0))

    return min(var_rows, key=sort_key).model_name


def build_mrvar_evaluation_report(panel: RiskForecastPanel, model: MrvarModelConfig) -> MrvarEvaluationReport:
    """Run every backtest, capital computation, and stress-window audit on the forecast panel."""
    rolling_exc = compute_rolling_exceptions(panel, model)
    capital = compute_capital_paths(panel, rolling_exc, model)
    var_rows = tuple(_build_var_row(name, panel, rolling_exc) for name in panel.model_names)
    es_rows = tuple(_build_es_row(name, panel, capital) for name in panel.model_names)
    return MrvarEvaluationReport(
        var_rows=var_rows,
        es_rows=es_rows,
        stress_rows=_build_stress_rows(panel),
        rolling_exceptions_df=rolling_exc,
        capital_df=capital,
        best_model=select_best_model(var_rows, es_rows),
    )
