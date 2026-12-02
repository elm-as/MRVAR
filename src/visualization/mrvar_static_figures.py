"""300 DPI static Matplotlib figures for MRVAR P&L vs VaR, Basel traffic light, and capital/ES evidence."""

from __future__ import annotations

from pathlib import Path
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.core.mrvar_config import PlotThemeConfig
from src.core.mrvar_contracts import MrvarVisualizationPayload

FIGURE_FILES: tuple[str, ...] = (
    "mrvar_pnl_var_exceptions.png",
    "mrvar_basel_traffic_light.png",
    "mrvar_capital_es_backtest.png",
)


def _style_axis(ax: plt.Axes, theme: PlotThemeConfig) -> None:
    """Apply clean risk-report styling."""
    ax.set_facecolor(theme.surface_bg)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.45, color="#CBD5E1")


def _model_colors(theme: PlotThemeConfig) -> tuple[str, ...]:
    """Stable colour per model across every figure."""
    return (theme.slate, theme.teal, theme.amber, theme.violet, theme.navy)


def _plot_pnl_vs_var(payload: MrvarVisualizationPayload, theme: PlotThemeConfig, out_path: Path) -> None:
    """Daily P&L against plain HS and the selected model's VaR99, full sample and COVID zoom."""
    panel = payload.forecasts
    best = payload.evaluation.best_model
    pnl = -panel.realized_loss / 1e6
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 8.2), facecolor=theme.page_bg, gridspec_kw={"height_ratios": [1.5, 1]})
    windows = ((panel.var99_df.index[0], panel.var99_df.index[-1]), ("2020-02-01", "2020-06-30"))
    for ax, (start, end) in zip(axes, windows):
        loss = panel.realized_loss.loc[start:end]
        ax.bar(loss.index, -loss / 1e6, width=1.0, color="#94A3B8", alpha=0.7, label="Daily P&L")
        hs = panel.var99_df["Historical Simulation 250d"].loc[start:end] / 1e6
        chosen = panel.var99_df[best].loc[start:end] / 1e6
        ax.plot(hs.index, -hs, color=theme.amber, linewidth=1.2, label="-VaR99 Historical Simulation 250d")
        ax.plot(chosen.index, -chosen, color=theme.navy, linewidth=1.2, label=f"-VaR99 {best}")
        exc = loss > panel.var99_df[best].loc[start:end]
        ax.scatter(loss.index[exc], -loss[exc] / 1e6, color=theme.crimson, s=14, zorder=5, label="Exception (selected model)")
        ax.set_ylabel("USD millions")
        _style_axis(ax, theme)
    axes[0].set_title(f"$100M Multi-Asset Trading Book: Daily P&L vs 99% VaR ({len(pnl):,} days, 2008-2025)", fontweight="bold", color=theme.navy)
    axes[1].set_title("COVID-19 Crash Zoom (Feb-Jun 2020)", fontweight="bold", color=theme.navy, fontsize=10)
    axes[0].legend(loc="lower left", fontsize=8, ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=theme.dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_traffic_light(payload: MrvarVisualizationPayload, theme: PlotThemeConfig, out_path: Path) -> None:
    """Trailing 250-day exception counts per model on the Basel green / yellow / red bands."""
    rolling = payload.evaluation.rolling_exceptions_df
    fig, ax = plt.subplots(figsize=(13.5, 5.0), facecolor=theme.page_bg)
    ax.axhspan(-0.5, 4.5, color="#DCFCE7", alpha=0.7)
    ax.axhspan(4.5, 9.5, color="#FEF3C7", alpha=0.7)
    ax.axhspan(9.5, max(14.0, rolling.max().max() + 1.5), color="#FEE2E2", alpha=0.7)
    for name, color in zip(rolling.columns, _model_colors(theme)):
        ax.plot(rolling.index, rolling[name], color=color, linewidth=1.4, label=name)
    ax.text(rolling.index[5], 2.0, "GREEN (0-4)", color="#166534", fontweight="bold", fontsize=8)
    ax.text(rolling.index[5], 7.0, "YELLOW (5-9)", color="#92400E", fontweight="bold", fontsize=8)
    ax.text(rolling.index[5], 11.0, "RED (10+)", color="#991B1B", fontweight="bold", fontsize=8)
    ax.set_ylabel("Exceptions in trailing 250 days")
    ax.set_title("Basel Traffic-Light Backtest of 99% VaR (rolling 250-day window)", fontweight="bold", color=theme.navy)
    ax.legend(loc="upper right", fontsize=8, ncol=2, frameon=False)
    _style_axis(ax, theme)
    fig.tight_layout()
    fig.savefig(out_path, dpi=theme.dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_capital_and_es(payload: MrvarVisualizationPayload, theme: PlotThemeConfig, out_path: Path) -> None:
    """Average Basel 2.5 / FRTB-ES capital and ES Z2 statistic per model."""
    es_rows = payload.evaluation.es_rows
    names = [r.model_name.replace(" (", "\n(") for r in es_rows]
    x_pos = np.arange(len(es_rows))
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.0), facecolor=theme.page_bg)
    axes[0].bar(x_pos - 0.2, [r.mean_basel25_capital_musd for r in es_rows], width=0.4, color=theme.navy, label="Basel 2.5 VaR capital")
    axes[0].bar(x_pos + 0.2, [r.mean_frtb_es_capital_musd for r in es_rows], width=0.4, color=theme.teal, label="FRTB ES 97.5% capital")
    axes[0].set_ylabel("Mean 10-day capital (USD millions)")
    axes[0].set_title("Average Market-Risk Capital per $100M Book", fontweight="bold", color=theme.navy)
    axes[0].legend(frameon=False, fontsize=8)
    z2 = [r.es_z2_statistic for r in es_rows]
    axes[1].bar(x_pos, z2, color=[theme.crimson if v < -0.7 else theme.teal for v in z2], width=0.55)
    axes[1].axhline(-0.70, color=theme.amber, linestyle="--", linewidth=1.2, label="Yellow threshold -0.70")
    axes[1].axhline(-1.80, color=theme.crimson, linestyle="--", linewidth=1.2, label="Red threshold -1.80")
    axes[1].axhline(0.0, color=theme.slate, linewidth=0.8)
    axes[1].set_title("Acerbi-Szekely Z2 Test of 97.5% Expected Shortfall", fontweight="bold", color=theme.navy)
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.set_xticks(x_pos)
        ax.set_xticklabels(names, fontsize=7.5)
        _style_axis(ax, theme)
    fig.tight_layout()
    fig.savefig(out_path, dpi=theme.dpi, bbox_inches="tight")
    plt.close(fig)


def render_mrvar_figures(payload: MrvarVisualizationPayload, theme: PlotThemeConfig, images_dir: Path) -> tuple[Path, ...]:
    """Render all three static MRVAR figures and return their paths."""
    images_dir.mkdir(parents=True, exist_ok=True)
    plotters = (_plot_pnl_vs_var, _plot_traffic_light, _plot_capital_and_es)
    paths = tuple(images_dir / name for name in FIGURE_FILES)
    for plotter, path in zip(plotters, paths):
        plotter(payload, theme, path)
    return paths
