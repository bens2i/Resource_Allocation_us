"""FIRE Simulator & Life-Cycle Spending Curve Model (U.S. Empirical Framework)."""

from __future__ import annotations

from typing import Any

import numpy as np

LIFECYCLE_STAGES: tuple[dict[str, Any], ...] = (
    {"name": "Building (Early Career)", "min_age": 0, "max_age": 34, "factor": 0.75},
    {"name": "Peak Earning & Family", "min_age": 35, "max_age": 54, "factor": 1.00},
    {"name": "Active Retirement (Go-Go)", "min_age": 55, "max_age": 69, "factor": 0.80},
    {"name": "Relaxed Retirement (Slow-Go)", "min_age": 70, "max_age": 79, "factor": 0.70},
    {"name": "Longevity & Healthcare (No-Go)", "min_age": 80, "max_age": 130, "factor": 0.85},
)

CHILDREN_ADDON: dict[int, float] = {
    0: 0.00,
    1: 0.25,
    2: 0.45,
    3: 0.60,  # 3 or more children
}

EMPTY_NEST_AGE: int = 23


def stage_factor(age: int) -> float:
    """Return age-stage spending multiplier."""
    if age < 35:
        return 0.75
    if age <= 54:
        return 1.00
    if age <= 69:
        return 0.80
    if age <= 79:
        return 0.70
    return 0.85


def stage_name(age: int) -> str:
    """Return descriptive life-cycle stage name for a given age."""
    if age < 35:
        return "Building (Early Career)"
    if age <= 54:
        return "Peak Earning & Family"
    if age <= 69:
        return "Active Retirement (Go-Go)"
    if age <= 79:
        return "Relaxed Retirement (Slow-Go)"
    return "Longevity & Healthcare (No-Go)"


def children_addon(
    age: int,
    current_age: int,
    num_children: int,
    youngest_child_age: int,
) -> float:
    """Compute children spending add-on with automatic Empty Nest trigger at age 23."""
    if num_children <= 0:
        return 0.00
    youngest_age_in_year = youngest_child_age + (age - current_age)
    if youngest_age_in_year >= EMPTY_NEST_AGE:
        return 0.00
    if num_children == 1:
        return 0.25
    if num_children == 2:
        return 0.45
    return 0.60


def monthly_real_spending(
    base_spending: float,
    age: int,
    current_age: int,
    num_children: int = 0,
    youngest_child_age: int = 0,
    regime: str = "lifecycle",
) -> float:
    """Compute projected real monthly spending at a given age."""
    if base_spending < 0.0:
        raise ValueError("base_spending must be >= 0.")
    if regime == "fixed":
        return float(base_spending)
    if regime != "lifecycle":
        raise ValueError(f"Invalid spending regime: '{regime}'. Use 'lifecycle' or 'fixed'.")

    f_stage = stage_factor(age)
    add_kids = children_addon(age, current_age, num_children, youngest_child_age)
    return float(base_spending * f_stage * (1.0 + add_kids))


def build_spending_curve(
    current_age: int,
    life_expectancy: int,
    base_spending: float,
    num_children: int = 0,
    youngest_child_age: int = 0,
    regime: str = "lifecycle",
) -> list[dict[str, Any]]:
    """Build annual schedule of real monthly spending from current_age to life_expectancy."""
    if life_expectancy <= current_age:
        raise ValueError("life_expectancy must be greater than current_age.")

    curve: list[dict[str, Any]] = []
    for age in range(current_age, life_expectancy + 1):
        f_stage = stage_factor(age) if regime == "lifecycle" else 1.0
        add_c = (
            children_addon(age, current_age, num_children, youngest_child_age)
            if regime == "lifecycle"
            else 0.0
        )
        spending = monthly_real_spending(
            base_spending=base_spending,
            age=age,
            current_age=current_age,
            num_children=num_children,
            youngest_child_age=youngest_child_age,
            regime=regime,
        )
        curve.append(
            {
                "age": int(age),
                "stage": stage_name(age),
                "stage_factor": float(f_stage),
                "children_addon": float(add_c),
                "monthly_real_spending": float(spending),
            }
        )
    return curve


def _simulate_ruin_probability(
    initial_wealth: float,
    current_age: int,
    fire_age: int,
    life_expectancy: int,
    monthly_spending_by_year: list[float],
    monthly_contribution: float,
    mu_monthly_real: float,
    vol_monthly_real: float,
    z_matrix: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Run stochastic accumulation + drawdown wealth simulation."""
    n_sim, _ = z_matrix.shape
    total_years = life_expectancy - current_age
    wealth = np.full(n_sim, float(initial_wealth), dtype=float)
    ruined = np.zeros(n_sim, dtype=bool)
    yearly_wealth = np.zeros((n_sim, total_years + 1), dtype=float)
    yearly_wealth[:, 0] = wealth

    month_ptr = 0
    for y_idx in range(total_years):
        age_year = current_age + y_idx
        in_drawdown = age_year >= fire_age
        spend_m = monthly_spending_by_year[y_idx]
        for _ in range(12):
            r_m = np.clip(mu_monthly_real + vol_monthly_real * z_matrix[:, month_ptr], -0.95, None)
            if in_drawdown:
                wealth = wealth * (1.0 + r_m) - spend_m
                newly_ruined = wealth <= 0.0
                ruined |= newly_ruined
                wealth = np.where(ruined, 0.0, wealth)
            else:
                wealth = np.maximum(0.0, wealth * (1.0 + r_m) + monthly_contribution)
            month_ptr += 1
        yearly_wealth[:, y_idx + 1] = wealth

    return float(np.mean(ruined)), yearly_wealth


def simulate_fire(
    current_age: int,
    fire_age: int,
    life_expectancy: int,
    initial_wealth: float,
    base_monthly_spending: float,
    mu_monthly_real: float,
    vol_monthly_real: float,
    num_children: int = 0,
    youngest_child_age: int = 0,
    regime: str = "lifecycle",
    monthly_contribution: float = 0.0,
    n_simulations: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run full FIRE simulation with Ruin Risk, Safe Withdrawal Rate (SWR), and Income comparison."""
    if life_expectancy <= current_age:
        raise ValueError("life_expectancy must be greater than current_age.")
    if fire_age < current_age or fire_age >= life_expectancy:
        raise ValueError("fire_age must be between current_age and life_expectancy - 1.")
    if initial_wealth < 0.0 or base_monthly_spending <= 0.0:
        raise ValueError("initial_wealth >= 0 and base_monthly_spending > 0 are required.")

    curve = build_spending_curve(
        current_age=current_age,
        life_expectancy=life_expectancy,
        base_spending=base_monthly_spending,
        num_children=num_children,
        youngest_child_age=youngest_child_age,
        regime=regime,
    )
    spending_by_year = [row["monthly_real_spending"] for row in curve]

    total_years = life_expectancy - current_age
    total_months = total_years * 12
    rng = np.random.default_rng(int(seed))
    z = rng.standard_normal((int(n_simulations), total_months))

    ruin_risk, yearly_wealth = _simulate_ruin_probability(
        initial_wealth=initial_wealth,
        current_age=current_age,
        fire_age=fire_age,
        life_expectancy=life_expectancy,
        monthly_spending_by_year=spending_by_year,
        monthly_contribution=monthly_contribution,
        mu_monthly_real=mu_monthly_real,
        vol_monthly_real=vol_monthly_real,
        z_matrix=z,
    )

    p10 = np.percentile(yearly_wealth, 10, axis=0)
    p50 = np.percentile(yearly_wealth, 50, axis=0)
    p90 = np.percentile(yearly_wealth, 90, axis=0)

    idx_fire = fire_age - current_age
    wealth_at_fire = float(p50[idx_fire])

    drawdown_years = life_expectancy - fire_age
    drawdown_months = drawdown_years * 12
    z_fire = z[:, idx_fire * 12 : idx_fire * 12 + drawdown_months]
    shape_factors = [
        spending_by_year[y] / base_monthly_spending for y in range(idx_fire, total_years)
    ]

    low, high = 0.005, 0.15
    for _ in range(22):
        mid = 0.5 * (low + high)
        test_spending = [(1.0 * mid / 12.0) * f for f in shape_factors]
        ruin_mid, _ = _simulate_ruin_probability(
            initial_wealth=1.0,
            current_age=fire_age,
            fire_age=fire_age,
            life_expectancy=life_expectancy,
            monthly_spending_by_year=test_spending,
            monthly_contribution=0.0,
            mu_monthly_real=mu_monthly_real,
            vol_monthly_real=vol_monthly_real,
            z_matrix=z_fire,
        )
        if ruin_mid <= 0.05:
            low = mid
        else:
            high = mid
    swr_annual = float(low)

    r_real_m = max(float(mu_monthly_real), 0.0)
    perpetual_monthly_income = float(wealth_at_fire * r_real_m)
    if r_real_m > 1e-9:
        pmt_factor = r_real_m / (1.0 - (1.0 + r_real_m) ** (-drawdown_months))
        principal_drawdown_monthly_income = float(wealth_at_fire * pmt_factor)
    else:
        principal_drawdown_monthly_income = float(wealth_at_fire / max(drawdown_months, 1))

    return {
        "spending_regime": regime,
        "ruin_risk_pct": float(ruin_risk),
        "swr_annual": swr_annual,
        "median_wealth_at_fire": wealth_at_fire,
        "perpetual_monthly_income": perpetual_monthly_income,
        "principal_drawdown_monthly_income": principal_drawdown_monthly_income,
        "trajectory": {
            "ages": [row["age"] for row in curve],
            "p10": [float(x) for x in p10],
            "p50": [float(x) for x in p50],
            "p90": [float(x) for x in p90],
            "monthly_real_spending": [row["monthly_real_spending"] for row in curve],
        },
    }


def get_fire_lifecycle_config() -> dict[str, Any]:
    """Export official FIRE model parameters and U.S. empirical references to the frontend."""
    return {
        "stages": list(LIFECYCLE_STAGES),
        "children_addon": {str(k): v for k, v in CHILDREN_ADDON.items()},
        "empty_nest_age": EMPTY_NEST_AGE,
        "defaults": {
            "current_age": 35,
            "fire_age": 55,
            "life_expectancy": 95,
            "initial_wealth": 500000.0,
            "monthly_contribution": 2500.0,
            "base_monthly_spending": 6000.0,
            "num_children": 1,
            "youngest_child_age": 5,
            "spending_regime": "lifecycle",
        },
        "empirical_basis": [
            {
                "author": "Franco Modigliani (Nobel Laureate in Economics)",
                "work": "The Life-Cycle Hypothesis of Saving",
                "summary": (
                    "Households smooth lifetime consumption by accumulating assets during peak "
                    "earning years and drawing down wealth systematically throughout retirement."
                ),
            },
            {
                "author": "Pierre-Olivier Gourinchas & Jonathan A. Parker (2002)",
                "work": "Consumption over the Life Cycle (Econometrica)",
                "summary": (
                    "Empirically documents the 'hump-shaped' U.S. household consumption profile, "
                    "peaking around ages 40–50 due to family composition and child-rearing costs."
                ),
            },
            {
                "author": "David Blanchett (Morningstar, 2014)",
                "work": "Estimating the True Cost of Retirement (Retirement Spending Smile)",
                "summary": (
                    "Demonstrates the U.S. 'Retirement Spending Smile': inflation-adjusted spending "
                    "declines in early and mid-retirement (Go-Go to Slow-Go), then edges up after age 80 due to healthcare."
                ),
            },
            {
                "author": "U.S. Bureau of Labor Statistics (BLS)",
                "work": "Consumer Expenditure Survey (CES) by Age Group",
                "summary": (
                    "Confirms across U.S. households that spending peaks in ages 45–54 (housing, education, dependents), "
                    "declines noticeably in ages 65–74, and shifts heavily toward healthcare & long-term care past age 75–80."
                ),
            },
        ],
    }
