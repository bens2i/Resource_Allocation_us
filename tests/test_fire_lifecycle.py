"""Unit tests for the FIRE simulator and Life-Cycle spending curve rules."""

from __future__ import annotations

import pytest

from src.analytics.fire_lifecycle import (
    build_spending_curve,
    children_addon,
    get_fire_lifecycle_config,
    monthly_real_spending,
    simulate_fire,
    stage_factor,
)


def test_stage_factors_exact_boundaries():
    assert stage_factor(28) == 0.75
    assert stage_factor(34) == 0.75
    assert stage_factor(35) == 1.00
    assert stage_factor(54) == 1.00
    assert stage_factor(55) == 0.80
    assert stage_factor(69) == 0.80
    assert stage_factor(70) == 0.70
    assert stage_factor(79) == 0.70
    assert stage_factor(80) == 0.85
    assert stage_factor(95) == 0.85


def test_children_addon_and_empty_nest_trigger():
    assert children_addon(40, 35, 0, 5) == 0.0
    assert children_addon(40, 35, 1, 5) == 0.25  # youngest is 10
    assert children_addon(52, 35, 2, 5) == 0.45  # youngest is 22
    assert children_addon(53, 35, 2, 5) == 0.00  # youngest turns 23 -> Empty Nest!
    assert children_addon(40, 35, 4, 3) == 0.60  # 3+ children


def test_monthly_spending_lifecycle_vs_fixed():
    assert monthly_real_spending(6000, 40, 35, 1, 5, regime="fixed") == pytest.approx(6000.0)
    assert monthly_real_spending(6000, 40, 35, 1, 5, regime="lifecycle") == pytest.approx(7500.0)
    assert monthly_real_spending(6000, 72, 35, 1, 5, regime="lifecycle") == pytest.approx(4200.0)


def test_simulate_fire_runs_and_config_valid():
    res = simulate_fire(
        current_age=35,
        fire_age=55,
        life_expectancy=95,
        initial_wealth=500000.0,
        base_monthly_spending=6000.0,
        mu_monthly_real=0.0045,
        vol_monthly_real=0.025,
        num_children=1,
        youngest_child_age=5,
        regime="lifecycle",
        monthly_contribution=2500.0,
        n_simulations=300,
        seed=42,
    )
    assert 0.0 <= res["ruin_risk_pct"] <= 1.0
    assert 0.005 <= res["swr_annual"] <= 0.15
    assert res["principal_drawdown_monthly_income"] >= res["perpetual_monthly_income"]
    assert len(res["trajectory"]["ages"]) == 61

    curve = build_spending_curve(35, 95, 6000.0, 1, 5, "lifecycle")
    assert len(curve) == 61

    cfg = get_fire_lifecycle_config()
    assert cfg["empty_nest_age"] == 23
    assert len(cfg["empirical_basis"]) == 4
