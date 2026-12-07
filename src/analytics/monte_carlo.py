"""Multivariate Monte Carlo Simulation via Cholesky Decomposition."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _safe_cholesky(cov_matrix: np.ndarray) -> np.ndarray:
    """Robust Cholesky decomposition for positive semi-definite covariance matrices."""
    cov = np.asarray(cov_matrix, dtype=float)
    cov = 0.5 * (cov + cov.T)
    n = cov.shape[0]
    try:
        return np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals_clipped = np.maximum(eigvals, 1e-12)
        cov_psd = eigvecs @ np.diag(eigvals_clipped) @ eigvecs.T
        cov_psd = 0.5 * (cov_psd + cov_psd.T) + np.eye(n) * 1e-12
        return np.linalg.cholesky(cov_psd)


def simulate_portfolio_monte_carlo(
    real_returns_df: pd.DataFrame,
    weights: dict[str, float],
    n_simulations: int = 2000,
    horizon_years: int = 20,
    seed: int = 42,
    initial_wealth: float = 100.0,
    mu_monthly_override: np.ndarray | None = None,
    cov_monthly_override: np.ndarray | None = None,
    asset_ids_override: list[str] | None = None,
) -> dict[str, Any]:
    """Project real wealth accumulation via multivariate Cholesky Monte Carlo.

    Returns real percentiles (P10, P25, P50, P75, P90) and annual probability of
    negative cumulative real return (illustrating short-term risk vs. long-term convergence).
    """
    asset_ids = list(asset_ids_override) if asset_ids_override is not None else list(real_returns_df.columns)
    w = np.array([float(weights.get(aid, 0.0)) for aid in asset_ids], dtype=float)
    if abs(float(np.sum(w)) - 1.0) >= 1e-6:
        raise ValueError(f"Monte Carlo weights sum differs from 1.0: {np.sum(w)}")

    if mu_monthly_override is not None and cov_monthly_override is not None:
        mu_m = np.asarray(mu_monthly_override, dtype=float)
        cov_m = np.asarray(cov_monthly_override, dtype=float)
    else:
        mu_m = real_returns_df[asset_ids].mean(axis=0).to_numpy(dtype=float)
        cov_m = real_returns_df[asset_ids].cov(ddof=1).to_numpy(dtype=float)
    if not (np.isfinite(mu_m).all() and np.isfinite(cov_m).all()):
        raise ValueError("Monte Carlo parameters contain NaN or Inf.")

    chol = _safe_cholesky(cov_m)
    n_assets = len(asset_ids)
    n_months = int(horizon_years) * 12

    rng = np.random.default_rng(int(seed))
    z = rng.standard_normal((int(n_simulations), n_months, n_assets))
    mu_p = float(np.dot(mu_m, w))
    chol_w = chol.T @ w
    port_monthly_returns = mu_p + np.tensordot(z, chol_w, axes=([2], [0]))
    port_monthly_returns = np.clip(port_monthly_returns, -0.95, None)

    growth_factors = np.cumprod(1.0 + port_monthly_returns, axis=1)
    wealth_paths = initial_wealth * growth_factors

    years = list(range(0, horizon_years + 1))
    p10 = [float(initial_wealth)]
    p25 = [float(initial_wealth)]
    p50 = [float(initial_wealth)]
    p75 = [float(initial_wealth)]
    p90 = [float(initial_wealth)]
    prob_negative_by_year: list[dict[str, Any]] = []

    for year in range(1, horizon_years + 1):
        month_idx = year * 12 - 1
        snap = wealth_paths[:, month_idx]
        q10, q25, q50, q75, q90 = np.percentile(snap, [10, 25, 50, 75, 90])
        p10.append(float(q10))
        p25.append(float(q25))
        p50.append(float(q50))
        p75.append(float(q75))
        p90.append(float(q90))

        prob_neg = float(np.mean(snap < initial_wealth))
        prob_negative_by_year.append(
            {
                "year": year,
                "prob_negative_real_return": prob_neg,
                "median_real": float(q50),
                "p10_real": float(q10),
                "p90_real": float(q90),
            }
        )

    return {
        "base_wealth": float(initial_wealth),
        "n_simulations": int(n_simulations),
        "horizon_years": int(horizon_years),
        "years": years,
        "percentiles": {
            "p10": p10,
            "p25": p25,
            "p50": p50,
            "p75": p75,
            "p90": p90,
        },
        "prob_negative_by_year": prob_negative_by_year,
    }


def run_monte_carlo_all_regimes(
    real_returns_matrix: pd.DataFrame,
    opt_results: dict[str, Any],
    n_simulations: int = 2000,
    horizon_years: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Monte Carlo simulations for all suggested portfolios & criteria in both regimes."""
    output: dict[str, Any] = {}
    for regime in ("with_real_estate", "without_real_estate"):
        reg_data = opt_results[regime]
        elig_ids = reg_data.get("eligible_assets", list(real_returns_matrix.columns))
        mu_map = reg_data.get("mu_monthly_map")
        cov_mat = reg_data.get("cov_monthly_matrix")
        mu_vec = (
            np.array([mu_map[aid] for aid in elig_ids], dtype=float)
            if mu_map is not None
            else None
        )

        def _run_bundle(portfolios_dict: dict[str, Any]) -> dict[str, Any]:
            res_bundle: dict[str, Any] = {}
            for idx, (port_name, port_data) in enumerate(portfolios_dict.items()):
                res_bundle[port_name] = simulate_portfolio_monte_carlo(
                    real_returns_df=real_returns_matrix,
                    weights=port_data["weights"],
                    n_simulations=n_simulations,
                    horizon_years=horizon_years,
                    seed=seed + idx,
                    initial_wealth=100.0,
                    mu_monthly_override=mu_vec,
                    cov_monthly_override=cov_mat,
                    asset_ids_override=elig_ids if (mu_vec is not None and cov_mat is not None) else None,
                )
            return res_bundle

        by_index: dict[str, Any] = {}
        opt_by_idx = reg_data.get("optimizations_by_index", {})
        for crit_key, crit_bundle in opt_by_idx.items():
            if crit_key == "modigliani" and "sharpe" in by_index:
                by_index[crit_key] = by_index["sharpe"]
            else:
                by_index[crit_key] = _run_bundle(crit_bundle["portfolios"])

        default_mc = by_index.get("omega") or _run_bundle(reg_data["portfolios"])
        output[regime] = {
            **default_mc,
            "_by_index": by_index,
        }
    return output
