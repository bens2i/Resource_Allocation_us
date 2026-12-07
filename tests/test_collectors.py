"""Unit tests for config loader, FRED/market cache fallback, manual CSV, and aligner."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.collectors.aligner import align_all_assets
from src.collectors.fred_collector import fetch_fred_series
from src.collectors.manual_loader import generate_manual_monthly_returns, load_manual_assets
from src.collectors.market_collector import fetch_market_ticker
from src.config_loader import load_config, validate_config


def test_load_project_config_valid():
    cfg = load_config()
    assert cfg["window_years"] >= 20
    assert cfg["base_currency"] == "USD"
    assert cfg["risk_free_tax_rate"] == pytest.approx(0.22)
    assert cfg["benchmark_asset_id"] == "SPY"
    assert len(cfg["market_tickers"]) >= 18


def test_validate_config_rejects_invalid_class():
    cfg = load_config()
    cfg["market_tickers"][0]["asset_class"] = "CRYPTO_MEME"
    with pytest.raises(ValueError, match="Invalid asset_class"):
        validate_config(cfg)


def test_manual_loader_rejects_null_and_bad_class(tmp_path: Path):
    bad_csv = tmp_path / "bad_manual.csv"
    bad_csv.write_text(
        "asset_id,name,asset_class,return_type,annual_rate_or_spread,gross_rental_yield,"
        "estimated_appreciation,vacancy_and_costs,estimated_volatility,liquidity_days,tax_rate\n"
        "A1,Test Asset,UNKNOWN_CLASS,FIXED_ANNUAL,0.05,0,0,0,0.02,10,0.15\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="outside closed list"):
        load_manual_assets(bad_csv)


def test_fred_collector_fallback_to_cache_on_network_error(tmp_path: Path, monkeypatch):
    cache_path = tmp_path / "fred_cpi.csv"
    pd.DataFrame(
        {"date": ["2024-01-01", "2024-02-01", "2024-03-01"], "value": [308.4, 309.7, 310.9]}
    ).to_csv(cache_path, index=False)

    def _fail(*args, **kwargs):
        raise RuntimeError("Simulated FRED outage")

    monkeypatch.setattr("src.collectors.fred_collector._download_fred_csv", _fail)

    df = fetch_fred_series(
        name="cpi",
        series_id="CPIAUCSL",
        window_years=10,
        cache_dir=tmp_path,
        cache_ttl_hours=0,
    )
    assert len(df) == 3
    assert df["value"].iloc[-1] == pytest.approx(310.9)


def test_fred_collector_raises_without_cache(tmp_path: Path, monkeypatch):
    def _fail(*args, **kwargs):
        raise RuntimeError("Simulated FRED outage")

    monkeypatch.setattr("src.collectors.fred_collector._download_fred_csv", _fail)
    with pytest.raises(RuntimeError, match="no valid cache"):
        fetch_fred_series("cpi", "CPIAUCSL", 10, cache_dir=tmp_path, cache_ttl_hours=0)


def test_market_collector_fallback_to_cache_on_error(tmp_path: Path, monkeypatch):
    cache_path = tmp_path / "market_SPY.csv"
    pd.DataFrame(
        {"date": ["2024-01-31", "2024-02-29"], "adj_close": [482.5, 507.2]}
    ).to_csv(cache_path, index=False)

    def _fail(*args, **kwargs):
        raise RuntimeError("Simulated yfinance outage")

    monkeypatch.setattr("src.collectors.market_collector._download_ticker", _fail)

    df = fetch_market_ticker("SPY", 10, cache_dir=tmp_path, cache_ttl_hours=0)
    assert len(df) == 2
    assert df["adj_close"].iloc[-1] == pytest.approx(507.2)


def test_align_all_assets_synthetic():
    dates_m = pd.date_range("2020-01-31", periods=36, freq="ME")
    dates_d = pd.date_range("2020-01-01", "2022-12-31", freq="B")

    cpi_idx = 250.0 * np.cumprod(np.full(len(dates_m), 1.003))
    pce_idx = 110.0 * np.cumprod(np.full(len(dates_m), 1.0025))

    fred_data = {
        "cpi": pd.DataFrame({"value": cpi_idx}, index=dates_m),
        "core_pce": pd.DataFrame({"value": pce_idx}, index=dates_m),
        "fed_funds": pd.DataFrame({"value": np.full(len(dates_d), 3.0)}, index=dates_d),
        "tbill_3m": pd.DataFrame({"value": np.full(len(dates_d), 3.2)}, index=dates_d),
        "treasury_10y": pd.DataFrame({"value": np.full(len(dates_d), 4.0)}, index=dates_d),
    }

    rng = np.random.default_rng(7)
    spy_prices = 300.0 * np.cumprod(1.0 + rng.normal(0.0004, 0.01, len(dates_d)))
    market_data = {"SPY": pd.DataFrame({"adj_close": spy_prices}, index=dates_d)}

    manual_df = pd.DataFrame(
        [
            {
                "asset_id": "RESIDENTIAL_REAL_ESTATE",
                "name": "U.S. Residential Rental Property",
                "asset_class": "REAL_ESTATE",
                "return_type": "RENTAL_PROPERTY",
                "annual_rate_or_spread": 0.0,
                "gross_rental_yield": 0.06,
                "estimated_appreciation": 0.035,
                "vacancy_and_costs": 0.025,
                "estimated_volatility": 0.08,
                "liquidity_days": 180,
                "tax_rate": 0.15,
            }
        ]
    )

    cfg = {
        "window_years": 20,
        "base_currency": "USD",
        "cache_ttl_hours": 24,
        "risk_free_tax_rate": 0.22,
        "benchmark_asset_id": "SPY",
        "monte_carlo": {"n_simulations": 200, "accumulation_horizon_years": 10, "seed": 42},
        "fred_series": {
            "cpi": "CPIAUCSL",
            "core_pce": "PCEPILFE",
            "fed_funds": "DFF",
            "tbill_3m": "DTB3",
            "treasury_10y": "DGS10",
        },
        "treasury_cash_asset": {
            "asset_id": "US_TBILL_3M",
            "name": "3-Month T-Bills",
            "asset_class": "US_TREASURY",
            "liquidity_days": 1,
            "tax_rate": 0.22,
        },
        "market_tickers": [
            {
                "ticker": "SPY",
                "name": "SPDR S&P 500 ETF",
                "asset_class": "US_EQUITY_ETF",
                "currency": "USD",
                "liquidity_days": 2,
                "tax_rate": 0.15,
            }
        ],
    }

    aligned = align_all_assets(cfg, fred_data, market_data, manual_df, end_date=date(2022, 12, 31))
    assert not aligned["macro_monthly"].empty
    assert set(aligned["aligned_returns"].columns) == {"US_TBILL_3M", "SPY", "RESIDENTIAL_REAL_ESTATE"}
    assert np.isfinite(aligned["aligned_returns"].to_numpy(dtype=float)).all()
    gen = generate_manual_monthly_returns(manual_df, aligned["macro_monthly"], seed=42)
    assert len(gen["RESIDENTIAL_REAL_ESTATE"]) == len(aligned["macro_monthly"])
