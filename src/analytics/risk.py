"""Intrinsic, tail-risk, and efficiency ratio metrics per asset (U.S. market)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.analytics.returns import (
    annualize_return,
    compute_net_annual_return,
    compute_net_monthly_returns,
    compute_real_return_fisher,
)

METRICS_SUMMARY_COLUMNS: tuple[str, ...] = (
    "asset_id",
    "name",
    "asset_class",
    "months_history",
    "nominal_return_aa",
    "net_return_aa",
    "real_return_aa",
    "volatility_aa",
    "downside_deviation_aa",
    "max_drawdown",
    "recovery_months",
    "var_95_monthly",
    "cvar_95_monthly",
    "inflation_risk_pct",
    "sharpe_ratio",
    "sortino_ratio",
    "liquidity_days",
    "risk_score_0_100",
)


def compute_volatility_aa(r_monthly: pd.Series | np.ndarray) -> float:
    """volatility_aa = std(r_monthly) * sqrt(12)."""
    arr = np.asarray(r_monthly, dtype=float)
    if arr.size < 2:
        return 0.0
    return float(np.std(arr, ddof=1) * np.sqrt(12.0))


def compute_downside_deviation_aa(
    r_monthly: pd.Series | np.ndarray,
    rf_monthly: pd.Series | np.ndarray,
) -> float:
    """downside_deviation_aa = sqrt(mean(minimum(r_monthly - rf_monthly, 0)^2)) * sqrt(12)."""
    r = np.asarray(r_monthly, dtype=float)
    rf = np.asarray(rf_monthly, dtype=float)
    if r.size == 0 or r.size != rf.size:
        raise ValueError("Return and risk-free series must have the same non-empty length.")
    diff = np.minimum(r - rf, 0.0)
    return float(np.sqrt(np.mean(diff**2)) * np.sqrt(12.0))


def compute_drawdown_stats(r_monthly: pd.Series | np.ndarray) -> tuple[float, int]:
    """Compute max_drawdown and longest consecutive recovery_months below previous peak."""
    arr = np.asarray(r_monthly, dtype=float)
    if arr.size == 0:
        return 0.0, 0
    wealth = np.concatenate(([1.0], np.cumprod(1.0 + arr)))
    peaks = np.maximum.accumulate(wealth)
    drawdowns = (wealth / peaks) - 1.0
    max_dd = float(np.min(drawdowns))

    underwater = wealth[1:] < (peaks[1:] - 1e-12)
    max_run = 0
    current_run = 0
    for is_below in underwater:
        if is_below:
            current_run += 1
            if current_run > max_run:
                max_run = current_run
        else:
            current_run = 0

    return max_dd, int(max_run)


def compute_var_cvar_95(r_monthly: pd.Series | np.ndarray) -> tuple[float, float]:
    """Compute monthly 95% VaR (5th percentile) and 95% CVaR / Expected Shortfall."""
    arr = np.asarray(r_monthly, dtype=float)
    if arr.size == 0:
        return 0.0, 0.0
    var_95 = float(np.percentile(arr, 5.0))
    tail = arr[arr <= var_95]
    cvar_95 = float(np.mean(tail)) if tail.size > 0 else var_95
    return var_95, cvar_95


def compute_inflation_risk_pct(
    r_monthly_net: pd.Series | np.ndarray,
    cpi_monthly: pd.Series | np.ndarray,
) -> float:
    """Proportion of months where after-tax return lagged monthly CPI."""
    r = np.asarray(r_monthly_net, dtype=float)
    cpi = np.asarray(cpi_monthly, dtype=float)
    if r.size == 0 or r.size != cpi.size:
        raise ValueError("Net return and CPI series must have the same non-empty length.")
    return float(np.mean(r < cpi))


def compute_sharpe_ratio(
    net_return_aa: float,
    rf_net_aa: float,
    volatility_aa: float,
) -> float:
    """sharpe_ratio = (net_return_aa - rf_net_aa) / volatility_aa (0.0 if vol == 0)."""
    if volatility_aa <= 1e-12:
        return 0.0
    return float((net_return_aa - rf_net_aa) / volatility_aa)


def compute_sortino_ratio(
    net_return_aa: float,
    rf_net_aa: float,
    downside_deviation_aa: float,
) -> float:
    """sortino_ratio = (net_return_aa - rf_net_aa) / downside_deviation_aa (0.0 if 0)."""
    if downside_deviation_aa <= 1e-12:
        return 0.0
    return float((net_return_aa - rf_net_aa) / downside_deviation_aa)


def compute_lpm1_aa(
    r_monthly: pd.Series | np.ndarray,
    threshold_monthly: pd.Series | np.ndarray | float,
) -> float:
    """Annualized First-Order Lower Partial Moment (mean shortfall below T-Bill — Omega risk axis)."""
    r = np.asarray(r_monthly, dtype=float)
    thr = np.asarray(threshold_monthly, dtype=float)
    if r.size == 0:
        return 0.0
    shortfall = np.maximum(thr - r, 0.0)
    return float(np.mean(shortfall) * 12.0)


def compute_omega_ratio(
    r_monthly: pd.Series | np.ndarray,
    threshold_monthly: pd.Series | np.ndarray | float,
    max_cap: float = 10.0,
) -> float:
    """Omega Ratio (Keating & Shadwick, 2002): sum(max(r - L, 0)) / sum(max(L - r, 0)).

    Captures the entire return distribution including skewness and fat tails.
    Capped to [0.0, max_cap] for finite JSON serialization.
    """
    r = np.asarray(r_monthly, dtype=float)
    thr = np.asarray(threshold_monthly, dtype=float)
    if r.size == 0:
        return 0.0
    diff = r - thr
    gains = float(np.sum(np.maximum(diff, 0.0)))
    losses = float(np.sum(np.maximum(-diff, 0.0)))
    if losses <= 1e-12:
        return float(max_cap) if gains > 1e-12 else 1.0
    return float(min(gains / losses, max_cap))


def compute_beta(
    r_monthly: pd.Series | np.ndarray,
    benchmark_monthly: pd.Series | np.ndarray,
) -> float:
    """Market Beta relative to S&P 500 benchmark (SPY)."""
    r = np.asarray(r_monthly, dtype=float)
    b = np.asarray(benchmark_monthly, dtype=float)
    if r.size < 2 or r.size != b.size:
        return 0.0
    var_b = float(np.var(b, ddof=1))
    if var_b <= 1e-12:
        return 0.0
    cov_rb = float(np.cov(r, b, ddof=1)[0, 1])
    return float(cov_rb / var_b)


def compute_treynor_ratio(
    net_return_aa: float,
    rf_net_aa: float,
    beta: float,
) -> float:
    """Treynor Ratio: (net_return_aa - rf_net_aa) / beta (0.0 if |beta| < 0.05)."""
    if abs(beta) < 0.05:
        return 0.0
    return float((net_return_aa - rf_net_aa) / beta)


def compute_modigliani_m2(
    sharpe_ratio: float,
    rf_net_aa: float,
    benchmark_vol_aa: float,
) -> float:
    """Modigliani Risk-Adjusted Performance (M²): rf + Sharpe * vol_benchmark."""
    if benchmark_vol_aa <= 1e-12:
        return float(rf_net_aa)
    return float(rf_net_aa + sharpe_ratio * benchmark_vol_aa)


def compute_asset_metrics(
    asset_id: str,
    r_monthly_nominal: pd.Series,
    macro_monthly: pd.DataFrame,
    meta: dict[str, Any],
    risk_free_tax_rate: float = 0.22,
    benchmark_monthly: pd.Series | None = None,
) -> dict[str, Any]:
    """Compute return, risk, and efficiency metrics (Omega, Sharpe, Sortino, Treynor, M²)."""
    common = r_monthly_nominal.index.intersection(macro_monthly.index)
    if len(common) < 2:
        raise ValueError(f"Asset '{asset_id}' has fewer than 2 months aligned with macro.")

    r_nom = r_monthly_nominal.loc[common].astype(float)
    tbill_m = macro_monthly.loc[common, "tbill_3m"].astype(float)
    cpi_m = macro_monthly.loc[common, "cpi"].astype(float)

    tax_rate = float(meta["tax_rate"])
    liquidity_days = int(meta["liquidity_days"])

    r_net = compute_net_monthly_returns(r_nom, tax_rate)
    rf_net_m = compute_net_monthly_returns(tbill_m, risk_free_tax_rate)

    nominal_return_aa = annualize_return(r_nom)
    net_return_aa = compute_net_annual_return(nominal_return_aa, tax_rate)
    cpi_aa = annualize_return(cpi_m)
    real_return_aa = compute_real_return_fisher(net_return_aa, cpi_aa)

    rf_aa = annualize_return(tbill_m)
    rf_net_aa = compute_net_annual_return(rf_aa, risk_free_tax_rate)

    vol_aa = compute_volatility_aa(r_nom)
    downside_aa = compute_downside_deviation_aa(r_net, rf_net_m)
    max_dd, recovery_months = compute_drawdown_stats(r_nom)
    var_95, cvar_95 = compute_var_cvar_95(r_nom)
    infl_risk = compute_inflation_risk_pct(r_net, cpi_m)
    sharpe = compute_sharpe_ratio(net_return_aa, rf_net_aa, vol_aa)
    sortino = compute_sortino_ratio(net_return_aa, rf_net_aa, downside_aa)
    omega = compute_omega_ratio(r_net, rf_net_m)
    lpm1_aa = compute_lpm1_aa(r_net, rf_net_m)

    beta = 0.0
    bench_vol_aa = 0.0
    if benchmark_monthly is not None and not benchmark_monthly.empty:
        common_b = r_nom.index.intersection(benchmark_monthly.index)
        if len(common_b) >= 2:
            b_slice = benchmark_monthly.loc[common_b].astype(float)
            beta = compute_beta(r_nom.loc[common_b], b_slice)
            bench_vol_aa = compute_volatility_aa(b_slice)
    treynor = compute_treynor_ratio(net_return_aa, rf_net_aa, beta)
    modigliani_m2 = compute_modigliani_m2(sharpe, rf_net_aa, bench_vol_aa)

    return {
        "asset_id": asset_id,
        "name": str(meta["name"]),
        "asset_class": str(meta["asset_class"]),
        "months_history": int(len(r_nom)),
        "nominal_return_aa": nominal_return_aa,
        "net_return_aa": net_return_aa,
        "real_return_aa": real_return_aa,
        "volatility_aa": vol_aa,
        "downside_deviation_aa": downside_aa,
        "max_drawdown": max_dd,
        "recovery_months": recovery_months,
        "var_95_monthly": var_95,
        "cvar_95_monthly": cvar_95,
        "inflation_risk_pct": infl_risk,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "omega_ratio": omega,
        "lpm1_aa": lpm1_aa,
        "beta_sp500": beta,
        "treynor_ratio": treynor,
        "modigliani_m2": modigliani_m2,
        "liquidity_days": liquidity_days,
        "tax_rate": tax_rate,
    }


def compute_all_assets_metrics(
    individual_returns: dict[str, pd.Series],
    macro_monthly: pd.DataFrame,
    assets_meta: dict[str, dict[str, Any]],
    risk_free_tax_rate: float = 0.22,
    benchmark_asset_id: str = "SPY",
    include_extra_metrics: bool = False,
) -> pd.DataFrame:
    """Consolidate metrics across all assets and compute normalized risk_score_0_100."""
    benchmark_s = individual_returns.get(benchmark_asset_id)
    rows = []
    for asset_id, series in individual_returns.items():
        rows.append(
            compute_asset_metrics(
                asset_id=asset_id,
                r_monthly_nominal=series,
                macro_monthly=macro_monthly,
                meta=assets_meta[asset_id],
                risk_free_tax_rate=risk_free_tax_rate,
                benchmark_monthly=benchmark_s,
            )
        )

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("No assets available for metric calculation.")

    # risk_score_0_100: 40% Vol + 25% Max DD + 20% CVaR 95% + 15% Illiquidity
    max_vol = float(df["volatility_aa"].max())
    vol_norm = df["volatility_aa"] / max_vol if max_vol > 1e-12 else 0.0

    abs_dd = df["max_drawdown"].abs()
    max_dd_val = float(abs_dd.max())
    dd_norm = abs_dd / max_dd_val if max_dd_val > 1e-12 else 0.0

    neg_cvar = (-df["cvar_95_monthly"]).clip(lower=0.0)
    max_cvar = float(neg_cvar.max())
    cvar_norm = neg_cvar / max_cvar if max_cvar > 1e-12 else 0.0

    iliq_pen = (df["liquidity_days"].astype(float) / 180.0).clip(upper=1.0)

    df["risk_score_0_100"] = (
        100.0 * (0.40 * vol_norm + 0.25 * dd_norm + 0.20 * cvar_norm + 0.15 * iliq_pen)
    ).clip(0.0, 100.0)

    extra_cols = ("omega_ratio", "lpm1_aa", "beta_sp500", "treynor_ratio", "modigliani_m2")
    out_cols = list(METRICS_SUMMARY_COLUMNS) + (list(extra_cols) if include_extra_metrics else [])

    numeric_cols = [c for c in out_cols if c not in ("asset_id", "name", "asset_class")]
    if not np.isfinite(df[numeric_cols].to_numpy(dtype=float)).all():
        raise ValueError("Final asset metrics contain NaN or Inf.")

    return df[out_cols].reset_index(drop=True)
