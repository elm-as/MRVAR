"""Yahoo Finance daily adjusted-close ingestion with local raw-file caching."""

from __future__ import annotations

import pandas as pd

from src.core.mrvar_config import MrvarModelConfig, MrvarPathConfig
from src.core.mrvar_contracts import MarketDataBundle, MrvarDataError

MIN_TRADING_DAYS = 2_000


def _download_prices(model: MrvarModelConfig) -> pd.DataFrame:
    """Download adjusted closes for every trading-book ticker from Yahoo Finance."""
    import yfinance as yf

    tickers = list(model.weights)
    try:
        raw = yf.download(
            tickers,
            start=model.start_date,
            end=model.end_date,
            auto_adjust=True,
            progress=False,
        )
    except Exception as exc:
        raise MrvarDataError(f"Yahoo Finance download failed: {exc}") from exc
    if raw is None or raw.empty:
        raise MrvarDataError("Yahoo Finance returned an empty price frame.")
    prices = raw["Close"].copy()
    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    prices.index.name = "date"
    empty = [t for t in tickers if t not in prices.columns or prices[t].notna().sum() == 0]
    if empty:
        # Yahoo intermittently drops a ticker; refusing to cache avoids a silently corrupted raw file.
        raise MrvarDataError(f"Yahoo Finance returned no prices for {empty}; retry the download.")
    return prices[tickers]


def align_trading_book_prices(prices: pd.DataFrame, anchor_ticker: str) -> pd.DataFrame:
    """Keep US exchange days of the anchor ticker and forward-fill FX quotes on those days.

    Args:
        prices: raw adjusted closes, one column per ticker, possibly with holiday gaps.
        anchor_ticker: instrument whose trading calendar defines a valid risk day.

    Returns:
        Gap-free price frame restricted to anchor trading days; leading rows with any
        missing instrument are dropped so every model sees a complete book.
    """
    if anchor_ticker not in prices.columns:
        raise MrvarDataError(f"Anchor ticker {anchor_ticker} missing from price frame.")
    filled = prices.sort_index().ffill(limit=3)
    on_calendar = filled.loc[filled[anchor_ticker].notna()]
    return on_calendar.dropna(how="any")


def load_market_data_bundle(paths: MrvarPathConfig, model: MrvarModelConfig) -> MarketDataBundle:
    """Load cached or freshly downloaded trading-book prices and validate coverage."""
    if paths.prices_csv_path.exists() and paths.prices_csv_path.stat().st_size > 0:
        prices = pd.read_csv(paths.prices_csv_path, index_col="date", parse_dates=["date"])
    else:
        prices = _download_prices(model)
        paths.raw_dir.mkdir(parents=True, exist_ok=True)
        prices.to_csv(paths.prices_csv_path)

    missing = [t for t in model.weights if t not in prices.columns]
    if missing:
        raise MrvarDataError(f"Missing tickers in cached prices: {missing}")
    aligned = align_trading_book_prices(prices[list(model.weights)], "SPY")
    if len(aligned) < MIN_TRADING_DAYS:
        raise MrvarDataError(f"Only {len(aligned)} aligned trading days (< {MIN_TRADING_DAYS}).")
    return MarketDataBundle(prices_df=aligned, tickers=tuple(aligned.columns))
