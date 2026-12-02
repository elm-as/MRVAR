"""Standalone HTML5 Plotly market-risk dashboard for MRVAR."""

from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.core.mrvar_config import PlotThemeConfig
from src.core.mrvar_contracts import MrvarVisualizationPayload


def generate_mrvar_dashboard(payload: MrvarVisualizationPayload, theme: PlotThemeConfig, output_path: Path) -> Path:
    """Build a self-contained dashboard: P&L vs every model's VaR99 and rolling Basel exceptions."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    panel = payload.forecasts
    rolling = payload.evaluation.rolling_exceptions_df
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=("Daily P&L vs -VaR99 (USD millions)", "Trailing 250-day 99% VaR exceptions (Basel traffic light)"),
    )
    fig.add_trace(
        go.Bar(x=panel.realized_loss.index, y=-panel.realized_loss / 1e6, name="Daily P&L", marker_color="#94A3B8"),
        row=1,
        col=1,
    )
    for name in panel.model_names:
        fig.add_trace(go.Scatter(x=panel.var99_df.index, y=-panel.var99_df[name] / 1e6, name=f"VaR99 {name}", mode="lines"), row=1, col=1)
        fig.add_trace(go.Scatter(x=rolling.index, y=rolling[name], name=f"Exceptions {name}", mode="lines"), row=2, col=1)
    fig.add_hrect(y0=-0.5, y1=4.5, fillcolor="#DCFCE7", opacity=0.5, line_width=0, row=2, col=1)
    fig.add_hrect(y0=4.5, y1=9.5, fillcolor="#FEF3C7", opacity=0.5, line_width=0, row=2, col=1)
    fig.add_hrect(y0=9.5, y1=15, fillcolor="#FEE2E2", opacity=0.5, line_width=0, row=2, col=1)
    fig.update_layout(
        title=f"MRVAR: $100M Multi-Asset Trading Book Market Risk (selected model: {payload.evaluation.best_model})",
        paper_bgcolor=theme.page_bg,
        plot_bgcolor=theme.surface_bg,
        height=900,
        font={"family": "Inter, Segoe UI, sans-serif", "color": theme.navy},
    )
    fig.write_html(output_path, include_plotlyjs="cdn")
    return output_path
