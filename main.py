"""End-to-end CLI orchestrator for MRVAR: Market Risk VaR/ES & Basel FRTB Backtesting."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

from src.core.mrvar_config import MrvarPipelineConfig
from src.core.mrvar_contracts import MrvarVisualizationPayload
from src.evaluation.basel_backtesting import build_mrvar_evaluation_report
from src.features.trading_book_pnl import build_trading_book_pnl
from src.ingestion.yahoo_market_loader import load_market_data_bundle
from src.modeling.var_es_forecasters import build_risk_forecast_panel
from src.visualization.mrvar_plotly_dashboard import generate_mrvar_dashboard
from src.visualization.mrvar_static_figures import FIGURE_FILES, render_mrvar_figures


def _serialize_results(payload: MrvarVisualizationPayload, config: MrvarPipelineConfig) -> dict:
    """Serialize data audit, VaR coverage, ES Z2, capital, and stress-window evidence."""
    ev = payload.evaluation
    best_var = next(r for r in ev.var_rows if r.model_name == ev.best_model)
    best_es = next(r for r in ev.es_rows if r.model_name == ev.best_model)
    hs_es = next(r for r in ev.es_rows if r.model_name.startswith("Historical"))
    return {
        "project": "MRVAR",
        "dataset": {
            "source": "Yahoo Finance daily adjusted closes (SPY, EFA, EEM, IEF, TLT, LQD, GC=F, EURUSD=X)",
            "pnl_days": payload.pnl.n_days,
            "first_day": str(payload.pnl.pnl_usd.index[0].date()),
            "last_day": str(payload.pnl.pnl_usd.index[-1].date()),
            "backtest_days": int(len(payload.forecasts.realized_loss)),
            "worst_daily_loss_musd": round(float(payload.forecasts.realized_loss.max()) / 1e6, 3),
        },
        "primary_kpis": {
            "selected_model": ev.best_model,
            "selected_exception_rate_pct": best_var.exception_rate_pct,
            "selected_red_zone_days_pct": best_var.red_zone_days_pct,
            "selected_es_z2": best_es.es_z2_statistic,
            "selected_basel25_capital_musd": best_es.mean_basel25_capital_musd,
            "hs_basel25_capital_musd": hs_es.mean_basel25_capital_musd,
            "capital_saving_vs_hs_pct": round(100 * (1 - best_es.mean_basel25_capital_musd / hs_es.mean_basel25_capital_musd), 2),
        },
        "var_backtest": [asdict(r) for r in ev.var_rows],
        "es_backtest_and_capital": [asdict(r) for r in ev.es_rows],
        "stress_windows": [asdict(r) for r in ev.stress_rows],
        "hyperparameters": asdict(config.model),
        "figures": list(FIGURE_FILES),
    }


def execute_mrvar_pipeline(config: MrvarPipelineConfig) -> dict:
    """Run all six MRVAR stages and export JSON, PNG, and HTML artifacts."""
    print("[1/6] Loading Yahoo Finance multi-asset trading-book prices (2003-2025)...")
    market = load_market_data_bundle(config.paths, config.model)

    print("[2/6] Building constant-mix $100M trading-book daily P&L...")
    pnl = build_trading_book_pnl(market, config.model)

    print("[3/6] Rolling out-of-sample VaR99 / ES97.5 forecasts (HS, BRW, EWMA, GARCH-t, FHS)...")
    forecasts = build_risk_forecast_panel(pnl, config.model)

    print("[4/6] Kupiec / Christoffersen / traffic-light, ES Z2 test & Basel 2.5 / FRTB capital...")
    evaluation = build_mrvar_evaluation_report(forecasts, config.model)

    print("[5/6] Rendering 300 DPI static PNGs & interactive Plotly dashboard...")
    payload = MrvarVisualizationPayload(pnl=pnl, forecasts=forecasts, evaluation=evaluation)
    render_mrvar_figures(payload, config.theme, config.paths.images_dir)
    generate_mrvar_dashboard(payload, config.theme, config.paths.dashboard_html_path)

    print("[6/6] Serializing artifacts/results.json...")
    results = _serialize_results(payload, config)
    config.paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    config.paths.results_json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    """CLI entrypoint for MRVAR."""
    config = MrvarPipelineConfig.create_default(Path(__file__).resolve().parent)
    summary = execute_mrvar_pipeline(config)
    kpis = summary["primary_kpis"]
    print(
        f"Completed MRVAR | Selected={kpis['selected_model']} | Exceptions={kpis['selected_exception_rate_pct']:.3f}% "
        f"| ES Z2={kpis['selected_es_z2']:.3f} | Basel2.5 capital=${kpis['selected_basel25_capital_musd']:.2f}M"
    )


if __name__ == "__main__":
    main()
