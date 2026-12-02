"""Frozen configuration dataclasses and Basel market-risk constants for MRVAR."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# Multi-asset trading book: equities, sovereign & credit duration, COMEX gold futures, and EUR/USD FX.
TRADING_BOOK_WEIGHTS: dict[str, float] = {
    "SPY": 0.25,
    "EFA": 0.10,
    "EEM": 0.10,
    "IEF": 0.15,
    "TLT": 0.10,
    "LQD": 0.15,
    "GC=F": 0.10,
    "EURUSD=X": 0.05,
}

# Basel Committee traffic-light plus factors for 250-day 99% VaR exceptions (BCBS 1996, Table 2).
BASEL_PLUS_FACTORS: dict[int, float] = {5: 0.40, 6: 0.50, 7: 0.65, 8: 0.75, 9: 0.85}

STRESS_WINDOWS: dict[str, tuple[str, str]] = {
    "GFC 2008-09": ("2008-09-01", "2009-03-31"),
    "Euro Debt 2011": ("2011-07-01", "2011-12-31"),
    "COVID 2020": ("2020-02-15", "2020-05-31"),
    "Rates Shock 2022": ("2022-01-01", "2022-12-31"),
}


@dataclass(frozen=True)
class MrvarPathConfig:
    """Filesystem paths for cached market data, artifacts, and figures."""

    project_root: Path
    raw_dir: Path
    artifacts_dir: Path
    images_dir: Path
    prices_csv_path: Path
    results_json_path: Path
    dashboard_html_path: Path


@dataclass(frozen=True)
class MrvarModelConfig:
    """Risk-engine parameters: confidence levels, windows, decay factors, and GARCH refit cadence."""

    start_date: str = "2003-12-01"
    end_date: str = "2025-12-31"
    backtest_start: str = "2008-01-01"
    notional_usd: float = 100_000_000.0
    var_level: float = 0.99
    es_level: float = 0.975
    hs_window: int = 250
    fhs_window: int = 250
    garch_window: int = 750
    garch_refit_every: int = 21
    brw_decay: float = 0.98
    ewma_decay: float = 0.94
    traffic_light_window: int = 250
    capital_avg_window: int = 60
    holding_period_days: int = 10
    weights: dict[str, float] = field(default_factory=lambda: dict(TRADING_BOOK_WEIGHTS))


@dataclass(frozen=True)
class PlotThemeConfig:
    """Institutional trading-floor risk palette."""

    page_bg: str = "#F7F8FA"
    surface_bg: str = "#FFFFFF"
    navy: str = "#0F2942"
    teal: str = "#0F766E"
    amber: str = "#B45309"
    crimson: str = "#B91C1C"
    slate: str = "#475569"
    violet: str = "#6D28D9"
    dpi: int = 300


@dataclass(frozen=True)
class MrvarPipelineConfig:
    """Master immutable configuration for MRVAR."""

    paths: MrvarPathConfig
    model: MrvarModelConfig
    theme: PlotThemeConfig

    @classmethod
    def create_default(cls, root_dir: Path) -> MrvarPipelineConfig:
        """Build default frozen configuration anchored at project root."""
        root = root_dir.resolve()
        raw_dir = root / "data" / "raw"
        artifacts_dir = root / "artifacts"
        paths = MrvarPathConfig(
            project_root=root,
            raw_dir=raw_dir,
            artifacts_dir=artifacts_dir,
            images_dir=root / "images",
            prices_csv_path=raw_dir / "yahoo_trading_book_prices.csv",
            results_json_path=artifacts_dir / "results.json",
            dashboard_html_path=artifacts_dir / "dashboard.html",
        )
        return cls(paths=paths, model=MrvarModelConfig(), theme=PlotThemeConfig())
