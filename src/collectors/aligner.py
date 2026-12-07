"""Synchronize daily and monthly macro/market series into a unified monthly grid."""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from src.collectors.manual_loader import generate_manual_monthly_returns


def _to_month_end_index(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return idx.to_period("M").to_timestamp(how="end").normalize()


def _annualized_pct_daily_to_monthly_return(df: pd.DataFrame) -> pd.Series:
    """Convert daily annualized rate in % (e.g., DTB3, DFF) to compounded monthly decimal return."""
    s = df["value"].astype(float).sort_index() / 100.0
    monthly_ann = s.resample("ME").mean().dropna()
    monthly_ann = monthly_ann.clip(lower=-0.99)
    monthly_ret = (1.0 + monthly_ann) ** (1.0 / 12.0) - 1.0
    monthly_ret.index = _to_month_end_index(monthly_ret.index)
    return monthly_ret


def _price_index_to_monthly_inflation(df: pd.DataFrame) -> pd.Series:
    """Convert monthly price index level (CPIAUCSL, PCEPILFE) to monthly inflation decimal."""
    s = df["value"].astype(float).sort_index()
    s.index = _to_month_end_index(s.index)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    ret = s.pct_change().dropna()
    return ret


def _daily_yield_to_month_end_decimal(df: pd.DataFrame) -> pd.Series:
    """Convert daily annualized yield % (DGS10) to month-end decimal yield level."""
    s = df["value"].astype(float).sort_index() / 100.0
    monthly = s.resample("ME").last().dropna()
    monthly.index = _to_month_end_index(monthly.index)
    return monthly


def _daily_price_to_monthly_return(series: pd.Series) -> pd.Series:
    """Convert daily adjusted price series to monthly total return (last trading day of month)."""
    s = series.astype(float).sort_index()
    monthly_level = s.resample("ME").last().dropna()
    monthly_level.index = _to_month_end_index(monthly_level.index)
    ret = monthly_level.pct_change().dropna()
    return ret


def align_macro_monthly(
    fred_data: dict[str, pd.DataFrame],
    window_years: int,
    end_date: date | None = None,
) -> pd.DataFrame:
    """Align CPI, Core PCE, Fed Funds, 3M T-Bill, and 10Y Treasury on a clean monthly grid."""
    required = ("cpi", "core_pce", "fed_funds", "tbill_3m", "treasury_10y")
    missing = [k for k in required if k not in fred_data]
    if missing:
        raise ValueError(f"Missing FRED series for alignment: {missing}")

    cpi_m = _price_index_to_monthly_inflation(fred_data["cpi"]).rename("cpi")
    pce_m = _price_index_to_monthly_inflation(fred_data["core_pce"]).rename("core_pce")
    fed_m = _annualized_pct_daily_to_monthly_return(fred_data["fed_funds"]).rename("fed_funds")
    tbill_m = _annualized_pct_daily_to_monthly_return(fred_data["tbill_3m"]).rename("tbill_3m")
    t10y_m = _daily_yield_to_month_end_decimal(fred_data["treasury_10y"]).rename("treasury_10y_yield")

    macro = pd.concat([cpi_m, pce_m, fed_m, tbill_m, t10y_m], axis=1, join="inner").sort_index()

    if end_date is not None:
        cutoff = pd.Timestamp(end_date).to_period("M").to_timestamp(how="end").normalize()
        macro = macro[macro.index <= cutoff]

    max_months = int(window_years) * 12
    if len(macro) > max_months:
        macro = macro.iloc[-max_months:]

    if macro.empty:
        raise ValueError("Macroeconomic monthly alignment produced an empty DataFrame.")
    if not np.isfinite(macro.to_numpy(dtype=float)).all():
        raise ValueError("Aligned macroeconomic series contains NaN or Inf.")

    macro.index.name = "date"
    return macro


def align_all_assets(
    config: dict[str, Any],
    fred_data: dict[str, pd.DataFrame],
    market_data: dict[str, pd.DataFrame],
    manual_df: pd.DataFrame,
    end_date: date | None = None,
) -> dict[str, Any]:
    """Synchronize FRED macro, sovereign 3M T-Bills, U.S. ETFs, and manual assets."""
    window_years = int(config["window_years"])
    seed = int(config["monte_carlo"]["seed"])

    macro_monthly = align_macro_monthly(fred_data, window_years=window_years, end_date=end_date)
    macro_idx = macro_monthly.index

    individual_returns: dict[str, pd.Series] = {}
    assets_meta: dict[str, dict[str, Any]] = {}

    # 1. Sovereign 3-Month U.S. T-Bill Cash Ladder (direct from FRED DTB3)
    cash_cfg = config["treasury_cash_asset"]
    cash_id = str(cash_cfg["asset_id"])
    tbill_series = macro_monthly["tbill_3m"].astype(float).copy()
    tbill_series.name = cash_id
    individual_returns[cash_id] = tbill_series

    latest_tbill_label: str | None = None
    if "tbill_3m" in fred_data and not fred_data["tbill_3m"].empty:
        last_val = float(fred_data["tbill_3m"]["value"].astype(float).sort_index().iloc[-1])
        latest_tbill_label = f"{last_val:.2f}% p.a."

    assets_meta[cash_id] = {
        "asset_id": cash_id,
        "name": str(cash_cfg["name"]),
        "asset_class": str(cash_cfg["asset_class"]),
        "currency": "USD",
        "liquidity_days": int(cash_cfg["liquidity_days"]),
        "tax_rate": float(cash_cfg["tax_rate"]),
        "source": "FRED",
        "months_history": int(len(tbill_series)),
        "current_yield_label": latest_tbill_label,
        "methodology_note": (
            "Compounded monthly total return derived directly from FRED 3-Month U.S. Treasury Bill "
            "secondary market rate (DTB3). Federal ordinary tax applied; exempt from state/local tax."
        ),
    }

    # 2. U.S. & International ETFs (yfinance Adj Close total returns)
    for item in config["market_tickers"]:
        ticker = str(item["ticker"])
        asset_id = ticker
        if ticker not in market_data:
            raise ValueError(f"Missing market data for '{ticker}'.")
        m_df = market_data[ticker]
        m_sorted = m_df["adj_close"].astype(float).sort_index().dropna()
        latest_price = float(m_sorted.iloc[-1]) if not m_sorted.empty else None
        latest_price_date = str(m_sorted.index[-1].date()) if not m_sorted.empty else None

        m_ret = _daily_price_to_monthly_return(m_df["adj_close"])
        m_ret = m_ret.reindex(macro_idx).dropna()

        if m_ret.empty or not np.isfinite(m_ret.to_numpy(dtype=float)).all():
            raise ValueError(f"Invalid monthly return series for market ticker '{ticker}'.")
        m_ret.name = asset_id
        individual_returns[asset_id] = m_ret
        assets_meta[asset_id] = {
            "asset_id": asset_id,
            "ticker": ticker,
            "name": str(item["name"]),
            "asset_class": str(item["asset_class"]),
            "currency": str(item["currency"]),
            "liquidity_days": int(item["liquidity_days"]),
            "tax_rate": float(item["tax_rate"]),
            "source": "MARKET",
            "months_history": int(len(m_ret)),
            "latest_price": latest_price,
            "latest_price_date": latest_price_date,
            "methodology_note": None,
        }

    # 3. Manual Assets (Residential Rental Real Estate, HYSA, Private Credit / CD)
    manual_returns = generate_manual_monthly_returns(manual_df, macro_monthly, seed=seed)
    for _, row in manual_df.iterrows():
        asset_id = str(row["asset_id"])
        s = manual_returns[asset_id]
        individual_returns[asset_id] = s
        assets_meta[asset_id] = {
            "asset_id": asset_id,
            "name": str(row["name"]),
            "asset_class": str(row["asset_class"]),
            "currency": "USD",
            "liquidity_days": int(row["liquidity_days"]),
            "tax_rate": float(row["tax_rate"]),
            "source": "MANUAL",
            "months_history": int(len(s)),
            "methodology_note": None,
        }

    # 4. Strictly aligned return matrix (common intersection across all assets, zero NaN/Inf)
    aligned_returns = pd.concat(individual_returns.values(), axis=1, join="inner").sort_index()
    aligned_returns.index.name = "date"
    if aligned_returns.empty:
        raise ValueError("Common monthly intersection across all assets is empty.")
    if not np.isfinite(aligned_returns.to_numpy(dtype=float)).all():
        raise ValueError("Aligned returns matrix contains NaN or Inf.")

    return {
        "macro_monthly": macro_monthly,
        "individual_returns": individual_returns,
        "aligned_returns": aligned_returns,
        "assets_meta": assets_meta,
    }
