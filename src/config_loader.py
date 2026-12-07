"""Configuration loader and strict schema validator for config.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ALLOWED_CLASSES: frozenset[str] = frozenset(
    {
        "US_TREASURY",
        "CORPORATE_BOND",
        "MUNI_BOND",
        "PRIVATE_CREDIT",
        "US_EQUITY_ETF",
        "INTL_EQUITY_ETF",
        "REIT",
        "COMMODITIES",
        "REAL_ESTATE",
        "INDIVIDUAL_STOCK",
    }
)

ALLOWED_RETURN_TYPES: frozenset[str] = frozenset(
    {
        "FIXED_ANNUAL",
        "INDEXED_TBILL",
        "INDEXED_CPI",
        "INDEXED_PCE",
        "RENTAL_PROPERTY",
    }
)

REQUIRED_TOP_KEYS: tuple[str, ...] = (
    "window_years",
    "base_currency",
    "cache_ttl_hours",
    "risk_free_tax_rate",
    "benchmark_asset_id",
    "monte_carlo",
    "fred_series",
    "treasury_cash_asset",
    "market_tickers",
)

REQUIRED_FRED_SERIES: tuple[str, ...] = (
    "cpi",
    "core_pce",
    "fed_funds",
    "tbill_3m",
    "treasury_10y",
)


def get_project_root() -> Path:
    """Return the project root directory portably (Windows & Linux)."""
    return Path(__file__).resolve().parent.parent


def validate_config(config: dict[str, Any]) -> dict[str, Any]:
    """Validate structure and required values of config.yaml."""
    if not isinstance(config, dict):
        raise ValueError("config.yaml must contain a valid YAML mapping.")

    missing = [k for k in REQUIRED_TOP_KEYS if k not in config]
    if missing:
        raise ValueError(f"Missing required keys in config.yaml: {missing}")

    if not isinstance(config["window_years"], int) or config["window_years"] <= 0:
        raise ValueError("window_years must be a positive integer.")

    if not isinstance(config["base_currency"], str) or not config["base_currency"].strip():
        raise ValueError("base_currency must be a non-empty string.")

    if not isinstance(config["cache_ttl_hours"], (int, float)) or config["cache_ttl_hours"] < 0:
        raise ValueError("cache_ttl_hours must be numeric >= 0.")

    rf_tax = config["risk_free_tax_rate"]
    if not isinstance(rf_tax, (int, float)) or not (0.0 <= float(rf_tax) <= 1.0):
        raise ValueError("risk_free_tax_rate must be in [0.0, 1.0].")

    if not isinstance(config["benchmark_asset_id"], str) or not config["benchmark_asset_id"].strip():
        raise ValueError("benchmark_asset_id must be a non-empty string.")

    mc = config["monte_carlo"]
    if not isinstance(mc, dict):
        raise ValueError("monte_carlo must be a dictionary.")
    for key in ("n_simulations", "accumulation_horizon_years", "seed"):
        if key not in mc or not isinstance(mc[key], int):
            raise ValueError(f"monte_carlo.{key} must be an integer.")
    if mc["n_simulations"] <= 0 or mc["accumulation_horizon_years"] <= 0:
        raise ValueError("monte_carlo.n_simulations and accumulation_horizon_years must be > 0.")

    fred = config["fred_series"]
    if not isinstance(fred, dict):
        raise ValueError("fred_series must be a dictionary.")
    for key in REQUIRED_FRED_SERIES:
        val = fred.get(key)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"fred_series.{key} must be a non-empty FRED series ID string.")

    cash = config["treasury_cash_asset"]
    if not isinstance(cash, dict):
        raise ValueError("treasury_cash_asset must be a dictionary.")
    if not isinstance(cash.get("asset_id"), str) or not cash["asset_id"].strip():
        raise ValueError("treasury_cash_asset.asset_id must be a non-empty string.")
    if cash.get("asset_class") not in ALLOWED_CLASSES:
        raise ValueError(f"Invalid treasury_cash_asset.asset_class: {cash.get('asset_class')}")
    if not isinstance(cash.get("tax_rate"), (int, float)) or not (0.0 <= float(cash["tax_rate"]) <= 1.0):
        raise ValueError("treasury_cash_asset.tax_rate must be in [0.0, 1.0].")
    if not isinstance(cash.get("liquidity_days"), int) or cash["liquidity_days"] < 0:
        raise ValueError("treasury_cash_asset.liquidity_days must be an integer >= 0.")

    tickers = config["market_tickers"]
    if not isinstance(tickers, list) or len(tickers) == 0:
        raise ValueError("market_tickers must be a non-empty list.")

    seen_tickers: set[str] = set()
    for item in tickers:
        if not isinstance(item, dict):
            raise ValueError("Each item in market_tickers must be a dictionary.")
        ticker = item.get("ticker")
        if not isinstance(ticker, str) or not ticker.strip():
            raise ValueError("Item in market_tickers missing valid 'ticker'.")
        if ticker in seen_tickers:
            raise ValueError(f"Duplicate ticker '{ticker}' in market_tickers.")
        seen_tickers.add(ticker)

        asset_class = item.get("asset_class")
        if asset_class not in ALLOWED_CLASSES:
            raise ValueError(
                f"Invalid asset_class '{asset_class}' for '{ticker}'. "
                f"Allowed: {sorted(ALLOWED_CLASSES)}"
            )
        tax_rate = item.get("tax_rate")
        if not isinstance(tax_rate, (int, float)) or not (0.0 <= float(tax_rate) <= 1.0):
            raise ValueError(f"Invalid tax_rate for '{ticker}': {tax_rate}")
        liq = item.get("liquidity_days")
        if not isinstance(liq, int) or liq < 0:
            raise ValueError(f"Invalid liquidity_days for '{ticker}': {liq}")
        if item.get("currency") != "USD":
            raise ValueError(f"currency must be 'USD' for '{ticker}'.")

    return config


def load_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load and validate config.yaml from a custom path or the project root."""
    path = Path(config_path) if config_path is not None else get_project_root() / "config.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    return validate_config(raw)
