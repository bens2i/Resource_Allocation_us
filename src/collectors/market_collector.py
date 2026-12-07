"""Historical U.S. ETF and market data collector via yfinance (Adj Close)."""

from __future__ import annotations

import logging
import re
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


def _safe_filename(ticker: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", ticker).strip("_")


def _is_cache_fresh(cache_path: Path, ttl_hours: float) -> bool:
    if not cache_path.exists() or ttl_hours <= 0:
        return False
    age_seconds = time.time() - cache_path.stat().st_mtime
    return age_seconds < ttl_hours * 3600.0


def _read_cache(cache_path: Path) -> pd.DataFrame:
    df = pd.read_csv(cache_path, parse_dates=["date"])
    if df.empty or "date" not in df.columns or "adj_close" not in df.columns:
        raise ValueError(f"Invalid market cache file: {cache_path}")
    df["adj_close"] = pd.to_numeric(df["adj_close"], errors="coerce")
    df = df.dropna(subset=["date", "adj_close"])
    df = df[df["adj_close"] > 0].drop_duplicates(subset=["date"], keep="last")
    df = df.sort_values("date").set_index("date")
    if df.empty:
        raise ValueError(f"Market cache has no valid rows: {cache_path}")
    return df[["adj_close"]]


def _write_cache_atomic(df: pd.DataFrame, cache_path: Path) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
    out = df[["adj_close"]].copy().sort_index()
    out.index.name = "date"
    out.reset_index().to_csv(tmp_path, index=False, date_format="%Y-%m-%d")
    tmp_path.replace(cache_path)


def _extract_adj_close(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if raw is None or raw.empty:
        raise RuntimeError(f"yfinance returned empty DataFrame for '{ticker}'.")

    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        level0 = df.columns.get_level_values(0)
        if "Adj Close" in level0:
            series = df["Adj Close"]
        elif "Close" in level0:
            series = df["Close"]
        else:
            raise RuntimeError(f"Adj Close/Close column not found for '{ticker}'.")
        if isinstance(series, pd.DataFrame):
            series = series.iloc[:, 0]
    else:
        if "Adj Close" in df.columns:
            series = df["Adj Close"]
        elif "Close" in df.columns:
            series = df["Close"]
        else:
            raise RuntimeError(f"Adj Close/Close column not found for '{ticker}'.")

    idx = pd.to_datetime(series.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)

    out = pd.DataFrame({"adj_close": pd.to_numeric(series.values, errors="coerce")}, index=idx)
    out.index.name = "date"
    out = out.dropna(subset=["adj_close"])
    out = out[out["adj_close"] > 0]
    out = out[~out.index.duplicated(keep="last")].sort_index()
    if out.empty:
        raise RuntimeError(f"No positive adjusted prices returned for '{ticker}'.")
    return out


def _download_ticker(ticker: str, start_date: date, end_date: date) -> pd.DataFrame:
    raw = yf.download(
        ticker,
        start=start_date.strftime("%Y-%m-%d"),
        end=(end_date + timedelta(days=1)).strftime("%Y-%m-%d"),
        auto_adjust=False,
        progress=False,
        threads=False,
    )
    return _extract_adj_close(raw, ticker)


def fetch_market_ticker(
    ticker: str,
    window_years: int,
    cache_dir: Path,
    cache_ttl_hours: float = 24.0,
    end_date: date | None = None,
) -> pd.DataFrame:
    """Fetch adjusted total-return prices via yfinance with incremental caching & fallback."""
    ref_end = end_date or date.today()
    req_start = date(ref_end.year - window_years, ref_end.month, 1) - timedelta(days=95)
    cache_path = Path(cache_dir) / f"market_{_safe_filename(ticker)}.csv"

    cached_df: pd.DataFrame | None = None
    if cache_path.exists():
        try:
            cached_df = _read_cache(cache_path)
        except Exception as exc:
            logger.warning("Corrupted market cache for '%s': %s", ticker, exc)
            cached_df = None

    if cached_df is not None and _is_cache_fresh(cache_path, cache_ttl_hours):
        logger.info("Using fresh market cache for '%s' (%d sessions).", ticker, len(cached_df))
        return cached_df

    try:
        if cached_df is not None and not cached_df.empty:
            inc_start = max(req_start, cached_df.index.max().date() - timedelta(days=15))
            inc_df = _download_ticker(ticker, inc_start, ref_end)
            overlap = cached_df.index.intersection(inc_df.index)
            needs_full_refresh = False
            if len(overlap) > 0:
                ratios = (inc_df.loc[overlap, "adj_close"] / cached_df.loc[overlap, "adj_close"]).dropna()
                if not ratios.empty and (ratios - 1.0).abs().max() > 1e-4:
                    needs_full_refresh = True
            if needs_full_refresh:
                logger.info("Retroactive dividend/split adjustment detected for '%s'; refreshing full window.", ticker)
                combined = _download_ticker(ticker, req_start, ref_end)
            else:
                combined = pd.concat([cached_df, inc_df])
                combined = combined[~combined.index.duplicated(keep="last")].sort_index()
        else:
            combined = _download_ticker(ticker, req_start, ref_end)

        _write_cache_atomic(combined, cache_path)
        logger.info("Ticker '%s' updated: %d sessions.", ticker, len(combined))
        return combined
    except Exception as exc:
        if cached_df is not None and not cached_df.empty:
            logger.warning(
                "Failed to fetch '%s' via yfinance (%s). Falling back to cache at %s.",
                ticker,
                exc,
                cache_path,
            )
            return cached_df
        raise RuntimeError(
            f"Failed to fetch '{ticker}' via yfinance and no valid cache exists at {cache_path}: {exc}"
        ) from exc


def collect_all_market(
    config: dict[str, Any],
    cache_dir: Path,
    end_date: date | None = None,
) -> dict[str, pd.DataFrame]:
    """Collect adjusted price history for every ticker in config['market_tickers']."""
    window_years = int(config["window_years"])
    ttl = float(config["cache_ttl_hours"])
    results: dict[str, pd.DataFrame] = {}

    for item in config["market_tickers"]:
        ticker = item["ticker"]
        results[ticker] = fetch_market_ticker(
            ticker=ticker,
            window_years=window_years,
            cache_dir=cache_dir,
            cache_ttl_hours=ttl,
            end_date=end_date,
        )
    return results
