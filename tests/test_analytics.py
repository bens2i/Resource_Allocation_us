"""Unit tests for returns, risk metrics, portfolio optimization, and Monte Carlo."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analytics.monte_carlo import simulate_portfolio_monte_carlo
from src.analytics.optimizer import optimize_both_regimes
from src.analytics.returns import (
    annualize_return,
    compute_net_annual_return,
    compute_net_monthly_returns,
    compute_real_return_fisher,
)
from src.analytics.risk import (
    compute_all_assets_metrics,
    compute_drawdown_stats,
    compute_omega_ratio,
    compute_var_cvar_95,
)


def test_fisher_and_net_monthly_identity():
    r_m = pd.Series([0.01] * 24)
    r_nom_aa = annualize_return(r_m)
    r_net_aa = compute_net_annual_return(r_nom_aa, 0.15)
    r_net_m = compute_net_monthly_returns(r_m, 0.15)
    assert annualize_return(r_net_m) == pytest.approx(r_net_aa, rel=1e-9)

    real = compute_real_return_fisher(0.10, 0.03)
    assert real == pytest.approx((1.10 / 1.03) - 1.0, rel=1e-12)


def test_drawdown_var_cvar_and_omega():
    series = np.array([0.05, -0.10, -0.05, 0.04, 0.06, 0.08, -0.02, 0.03])
    max_dd, rec_m = compute_drawdown_stats(series)
    assert max_dd < -0.14
    assert rec_m >= 3

    var95, cvar95 = compute_var_cvar_95(series)
    assert cvar95 <= var95

    omega = compute_omega_ratio(series, np.full_like(series, 0.003))
    assert omega > 1.0


def test_optimizer_both_regimes_and_monte_carlo():
    rng = np.random.default_rng(123)
    idx = pd.date_range("2018-01-31", periods=60, freq="ME")
    macro = pd.DataFrame(
        {
            "cpi": np.full(60, 0.0025),
            "core_pce": np.full(60, 0.0022),
            "fed_funds": np.full(60, 0.003),
            "tbill_3m": np.full(60, 0.003),
            "treasury_10y_yield": np.full(60, 0.04),
        },
        index=idx,
    )
    ret_df = pd.DataFrame(
        {
            "US_TBILL_3M": macro["tbill_3m"].values,
            "SPY": rng.normal(0.009, 0.042, 60),
            "IEF": rng.normal(0.0035, 0.018, 60),
            "MUB": rng.normal(0.003, 0.012, 60),
            "PRIVATE_CREDIT_CD": rng.normal(0.0055, 0.005, 60),
            "RESIDENTIAL_REAL_ESTATE": rng.normal(0.0065, 0.022, 60),
        },
        index=idx,
    )
    meta = {
        "US_TBILL_3M": {"name": "T-Bills", "asset_class": "US_TREASURY", "liquidity_days": 1, "tax_rate": 0.22},
        "SPY": {"name": "S&P 500", "asset_class": "US_EQUITY_ETF", "liquidity_days": 2, "tax_rate": 0.15},
        "IEF": {"name": "7-10Y Treas", "asset_class": "US_TREASURY", "liquidity_days": 2, "tax_rate": 0.22},
        "MUB": {"name": "Muni", "asset_class": "MUNI_BOND", "liquidity_days": 2, "tax_rate": 0.00},
        "PRIVATE_CREDIT_CD": {"name": "CD", "asset_class": "PRIVATE_CREDIT", "liquidity_days": 90, "tax_rate": 0.22},
        "RESIDENTIAL_REAL_ESTATE": {"name": "Home", "asset_class": "REAL_ESTATE", "liquidity_days": 180, "tax_rate": 0.15},
    }

    metrics = compute_all_assets_metrics(
        {c: ret_df[c] for c in ret_df.columns},
        macro,
        meta,
        risk_free_tax_rate=0.22,
        benchmark_asset_id="SPY",
        include_extra_metrics=True,
    )
    assert len(metrics) == 6
    assert (metrics["risk_score_0_100"] >= 0.0).all()
    assert (metrics["risk_score_0_100"] <= 100.0).all()

    opt = optimize_both_regimes(
        ret_df,
        macro,
        meta,
        n_frontier_points=10,
        risk_free_tax_rate=0.22,
        benchmark_asset_id="SPY",
    )
    for regime in ("with_real_estate", "without_real_estate"):
        for pname, pdata in opt[regime]["portfolios"].items():
            w = pdata["weights"]
            assert abs(sum(w.values()) - 1.0) < 1e-6
            assert all(v >= 0.0 for v in w.values())
            assert w["PRIVATE_CREDIT_CD"] <= 0.205
            if regime == "without_real_estate":
                assert w["RESIDENTIAL_REAL_ESTATE"] == 0.0

    mc = simulate_portfolio_monte_carlo(
        opt["real_returns_matrix"],
        opt["without_real_estate"]["portfolios"]["balanced"]["weights"],
        n_simulations=300,
        horizon_years=10,
        seed=42,
    )
    assert len(mc["percentiles"]["p50"]) == 11
    assert len(mc["prob_negative_by_year"]) == 10
    assert np.isfinite(mc["percentiles"]["p50"]).all()
