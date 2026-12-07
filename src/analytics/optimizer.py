"""Portfolio Optimization & Efficient Frontier across With vs. Without Real Estate regimes."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.analytics.returns import (
    annualize_return,
    compute_monthly_real_returns,
    compute_net_annual_return,
    compute_net_monthly_returns,
    compute_real_return_fisher,
)
from src.analytics.risk import (
    compute_beta,
    compute_downside_deviation_aa,
    compute_drawdown_stats,
    compute_lpm1_aa,
    compute_modigliani_m2,
    compute_omega_ratio,
    compute_sharpe_ratio,
    compute_sortino_ratio,
    compute_treynor_ratio,
    compute_var_cvar_95,
    compute_volatility_aa,
)

PRIVATE_CREDIT_CAP: float = 0.20  # Maximum combined weight for Bank/CD/Private Credit

TARGET_VOL_PROFILES: dict[str, dict[str, float]] = {
    "conservative": {"min_vol": 0.025, "target_vol": 0.038, "max_single": 0.50},
    "balanced": {"min_vol": 0.068, "target_vol": 0.088, "max_single": 0.45},
    "aggressive": {"min_vol": 0.120, "target_vol": 0.148, "max_single": 0.65},
}

OPTIMIZATION_CRITERIA_META: dict[str, dict[str, str]] = {
    "omega": {
        "title": "Omega Ratio (Ω)",
        "when_to_use": (
            "Best overall criterion: evaluates the entire empirical return distribution "
            "(skewness and crash tail risk) without assuming a symmetric bell curve. "
            "Ideal for avoiding assets with fat left-tail drawdowns relative to 3-Month T-Bills."
        ),
    },
    "sharpe": {
        "title": "Sharpe Ratio",
        "when_to_use": (
            "Classic Markowitz benchmark: maximizes excess after-tax real return above 3-Month T-Bills "
            "per unit of total annualized volatility. Great standardized reference when symmetric variance captures risk."
        ),
    },
    "sortino": {
        "title": "Sortino Ratio",
        "when_to_use": (
            "Pure downside focus: does not penalize strong upside rallies, measuring risk solely from "
            "months that lag 3-Month T-Bills. Ideal for investors comfortable with upside volatility."
        ),
    },
    "treynor": {
        "title": "Treynor Ratio",
        "when_to_use": (
            "Systematic equity risk focus (Beta vs. S&P 500): favors diversified allocations that deliver "
            "strong real returns with lower sensitivity to U.S. equity market drawdowns."
        ),
    },
    "modigliani": {
        "title": "Modigliani Measure (M²)",
        "when_to_use": (
            "Translates the Sharpe Ratio directly into annualized % return scaled to S&P 500 volatility. "
            "Mathematically shares the exact Sharpe optimum (positive linear transform) for intuitive benchmark comparison."
        ),
    },
}


def _clean_weights(w: np.ndarray) -> np.ndarray:
    """Zero out tiny numerical noise and normalize weights to sum exactly to 1.0."""
    w_clean = np.where(w < 1e-6, 0.0, w)
    total = float(np.sum(w_clean))
    if total <= 0.0:
        return np.ones_like(w_clean) / len(w_clean)
    return w_clean / total


def _project_psd(mat: np.ndarray, min_eig: float = 1e-8) -> np.ndarray:
    """Project symmetric matrix onto the nearest positive semi-definite matrix."""
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals_clipped = np.maximum(eigvals, min_eig)
    psd = eigvecs @ np.diag(eigvals_clipped) @ eigvecs.T
    return 0.5 * (psd + psd.T)


def build_net_real_returns_matrix(
    aligned_returns: pd.DataFrame,
    macro_monthly: pd.DataFrame,
    assets_meta: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Convert aligned nominal returns into after-tax real monthly returns (Fisher)."""
    common = aligned_returns.index.intersection(macro_monthly.index)
    cpi_m = macro_monthly.loc[common, "cpi"]
    cols: dict[str, pd.Series] = {}
    for asset_id in aligned_returns.columns:
        tax = float(assets_meta[asset_id]["tax_rate"])
        r_net = compute_net_monthly_returns(aligned_returns.loc[common, asset_id], tax)
        cols[asset_id] = compute_monthly_real_returns(r_net, cpi_m)
    df = pd.DataFrame(cols, index=common)
    if not np.isfinite(df.to_numpy(dtype=float)).all():
        raise ValueError("After-tax real returns matrix contains NaN or Inf.")
    return df


def build_full_real_returns_panel(
    individual_returns: dict[str, pd.Series],
    macro_monthly: pd.DataFrame,
    assets_meta: dict[str, dict[str, Any]],
    asset_order: list[str],
) -> pd.DataFrame:
    """Build full after-tax real return panel preserving up to 240 months per asset."""
    cols: dict[str, pd.Series] = {}
    for aid in asset_order:
        s = individual_returns[aid]
        common = s.index.intersection(macro_monthly.index)
        tax = float(assets_meta[aid]["tax_rate"])
        r_net = compute_net_monthly_returns(s.loc[common], tax)
        cols[aid] = compute_monthly_real_returns(r_net, macro_monthly.loc[common, "cpi"])
    return pd.DataFrame(cols, index=macro_monthly.index)


def _safe_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    corr = df.corr(min_periods=12).fillna(0.0)
    vals = corr.to_numpy(dtype=float).copy()
    np.fill_diagonal(vals, 1.0)
    vals = np.clip(vals, -1.0, 1.0)
    out = pd.DataFrame(vals, index=df.columns, columns=df.columns)
    if not np.isfinite(out.to_numpy(dtype=float)).all():
        raise ValueError("Correlation matrix contains NaN or Inf.")
    return out


def _safe_pairwise_covariance(df: pd.DataFrame) -> np.ndarray:
    """Compute pairwise monthly covariance preserving maximum history per pair + PSD."""
    cov_df = df.cov(min_periods=12).fillna(0.0)
    cov_raw = cov_df.to_numpy(dtype=float, copy=True)
    for i, col in enumerate(df.columns):
        s = df[col].dropna()
        cov_raw[i, i] = float(s.var(ddof=1)) if len(s) > 1 else 1e-8
    return _project_psd(cov_raw, min_eig=1e-9)


def _solve_min_variance(
    cov_ann: np.ndarray,
    target_return: float | None = None,
    mu_ann: np.ndarray | None = None,
    max_weight: float = 1.0,
) -> np.ndarray:
    n = cov_ann.shape[0]
    cap = max(max_weight, 1.0 / n + 1e-6)
    reg_cov = cov_ann + np.eye(n) * 1e-9
    x0 = np.ones(n, dtype=float) / n
    bounds = [(0.0, cap)] * n
    constraints: list[dict[str, Any]] = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    if target_return is not None and mu_ann is not None:
        constraints.append({"type": "eq", "fun": lambda w: float(np.dot(w, mu_ann) - target_return)})

    def obj(w: np.ndarray) -> float:
        return float(w @ reg_cov @ w)

    def jac(w: np.ndarray) -> np.ndarray:
        return 2.0 * (reg_cov @ w)

    res = minimize(
        obj,
        x0,
        method="SLSQP",
        jac=jac,
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 600},
    )
    if res.success and np.isfinite(res.x).all():
        return _clean_weights(res.x)

    if target_return is not None and mu_ann is not None:
        order = np.argsort(mu_ann)[::-1]
        w = np.zeros(n, dtype=float)
        rem = 1.0
        for idx in order:
            alloc = min(cap, rem)
            w[idx] = alloc
            rem -= alloc
            if rem <= 1e-9:
                break
        return _clean_weights(w)
    return x0


def _solve_max_sharpe(
    mu_ann: np.ndarray,
    cov_ann: np.ndarray,
    rf_real: float,
    max_weight: float = 1.0,
) -> np.ndarray:
    n = len(mu_ann)
    cap = max(max_weight, 1.0 / n + 1e-6)
    reg_cov = cov_ann + np.eye(n) * 1e-9
    bounds = [(0.0, cap)] * n
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    def neg_sharpe(w: np.ndarray) -> float:
        ret = float(np.dot(w, mu_ann))
        vol = float(np.sqrt(max(w @ reg_cov @ w, 1e-12)))
        return -(ret - rf_real) / vol

    best_w = np.ones(n, dtype=float) / n
    best_val = neg_sharpe(best_w)

    starts = [best_w, _solve_min_variance(cov_ann, max_weight=cap)]
    top_idx = np.argsort(mu_ann)[::-1][: min(4, n)]
    for idx in top_idx:
        v = np.full(n, (1.0 - min(cap, 0.5)) / max(n - 1, 1), dtype=float)
        v[idx] = min(cap, 0.5)
        v = v / np.sum(v)
        starts.append(v)

    for x0 in starts:
        res = minimize(
            neg_sharpe,
            x0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-12, "maxiter": 600},
        )
        if res.success and np.isfinite(res.x).all():
            w_cand = _clean_weights(res.x)
            val = neg_sharpe(w_cand)
            if val < best_val:
                best_val = val
                best_w = w_cand

    return _clean_weights(best_w)


def _compute_portfolio_stats(
    weights_sub: np.ndarray,
    eligible_ids: list[str],
    all_ids: list[str],
    real_returns_aligned_sub: pd.DataFrame,
    mu_monthly_sub: np.ndarray,
    cov_monthly_sub: np.ndarray,
    rf_real_m: pd.Series,
    rf_real_aa: float,
    benchmark_asset_id: str = "SPY",
) -> dict[str, Any]:
    cov_ann_sub = cov_monthly_sub * 12.0
    mu_p_m = float(np.dot(weights_sub, mu_monthly_sub))
    var_p_m = float(max(weights_sub @ cov_monthly_sub @ weights_sub, 0.0))
    vol_p_m = float(np.sqrt(var_p_m))
    vol_ann = float(np.sqrt(max(weights_sub @ cov_ann_sub @ weights_sub, 0.0)))
    ret_real_aa = float((1.0 + mu_p_m) ** 12.0 - 1.0)

    port_m = pd.Series(
        real_returns_aligned_sub.to_numpy(dtype=float) @ weights_sub,
        index=real_returns_aligned_sub.index,
    )
    downside_aa = compute_downside_deviation_aa(port_m, rf_real_m)
    max_dd, recovery_months = compute_drawdown_stats(port_m)
    var_95, cvar_95 = compute_var_cvar_95(port_m)
    sharpe = compute_sharpe_ratio(ret_real_aa, rf_real_aa, vol_ann)
    sortino = compute_sortino_ratio(ret_real_aa, rf_real_aa, downside_aa)
    omega = compute_omega_ratio(port_m, rf_real_m)
    lpm1_aa = compute_lpm1_aa(port_m, rf_real_m)

    beta = 0.0
    bench_vol_aa = 0.0
    if benchmark_asset_id in real_returns_aligned_sub.columns:
        b_s = real_returns_aligned_sub[benchmark_asset_id].astype(float)
        beta = compute_beta(port_m, b_s)
        bench_vol_aa = compute_volatility_aa(b_s)
    treynor = compute_treynor_ratio(ret_real_aa, rf_real_aa, beta)
    modigliani_m2 = compute_modigliani_m2(sharpe, rf_real_aa, bench_vol_aa)

    if vol_ann > 1e-12:
        mcr_sub = (cov_ann_sub @ weights_sub) / vol_ann
        rc_sub = weights_sub * mcr_sub
        pcr_sub = rc_sub / vol_ann
    else:
        mcr_sub = np.zeros_like(weights_sub)
        pcr_sub = np.zeros_like(weights_sub)

    full_weights: dict[str, float] = {aid: 0.0 for aid in all_ids}
    full_mcr: dict[str, float] = {aid: 0.0 for aid in all_ids}
    full_pcr: dict[str, float] = {aid: 0.0 for aid in all_ids}

    for idx, aid in enumerate(eligible_ids):
        full_weights[aid] = float(weights_sub[idx])
        full_mcr[aid] = float(mcr_sub[idx])
        full_pcr[aid] = float(pcr_sub[idx])

    return {
        "weights": full_weights,
        "real_return_aa": float(ret_real_aa),
        "volatility_aa": float(vol_ann),
        "downside_deviation_aa": float(downside_aa),
        "lpm1_aa": float(lpm1_aa),
        "omega_ratio": float(omega),
        "sharpe_ratio": float(sharpe),
        "sortino_ratio": float(sortino),
        "beta_sp500": float(beta),
        "treynor_ratio": float(treynor),
        "modigliani_m2": float(modigliani_m2),
        "max_drawdown": float(max_dd),
        "recovery_months": int(recovery_months),
        "var_95_monthly": float(var_95),
        "cvar_95_monthly": float(cvar_95),
        "mu_monthly_real": float(mu_p_m),
        "vol_monthly_real": float(vol_p_m),
        "marginal_risk_contribution": full_mcr,
        "percentage_risk_contribution": full_pcr,
    }


def _solve_target_volatility(
    mu_ann: np.ndarray,
    cov_ann: np.ndarray,
    target_vol: float,
    private_credit_idx: list[int],
    private_credit_cap: float = PRIVATE_CREDIT_CAP,
    max_single_weight: float = 0.60,
) -> np.ndarray:
    """Maximize expected real return subject to volatility <= target_vol and private credit cap."""
    n = len(mu_ann)
    cap = max(max_single_weight, 1.0 / n + 1e-6)
    reg_cov = cov_ann + np.eye(n) * 1e-9
    bounds = [(0.0, cap)] * n
    ones_n = np.ones(n, dtype=float)
    priv_mask = np.zeros(n, dtype=float)
    if private_credit_idx:
        priv_mask[private_credit_idx] = 1.0

    non_priv_count = n - len(private_credit_idx)
    apply_priv_cap = (
        len(private_credit_idx) > 0
        and non_priv_count >= 1
        and (non_priv_count * cap + private_credit_cap >= 1.0 - 1e-6)
    )

    constraints: list[dict[str, Any]] = [
        {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: ones_n},
        {
            "type": "ineq",
            "fun": lambda w: (target_vol**2) - float(w @ reg_cov @ w),
            "jac": lambda w: -2.0 * (reg_cov @ w),
        },
    ]
    if apply_priv_cap:
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda w: private_credit_cap - float(np.dot(priv_mask, w)),
                "jac": lambda w: -priv_mask,
            }
        )

    def neg_return(w: np.ndarray) -> float:
        return -float(np.dot(w, mu_ann))

    def neg_return_jac(w: np.ndarray) -> np.ndarray:
        return -mu_ann

    min_var_constraints: list[dict[str, Any]] = [
        {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: ones_n}
    ]
    if apply_priv_cap:
        min_var_constraints.append(
            {
                "type": "ineq",
                "fun": lambda w: private_credit_cap - float(np.dot(priv_mask, w)),
                "jac": lambda w: -priv_mask,
            }
        )

    res_mv = minimize(
        lambda w: float(w @ reg_cov @ w),
        np.ones(n, dtype=float) / n,
        method="SLSQP",
        jac=lambda w: 2.0 * (reg_cov @ w),
        bounds=bounds,
        constraints=min_var_constraints,
        options={"ftol": 1e-11, "maxiter": 300},
    )
    x_mv = _clean_weights(res_mv.x) if res_mv.success and np.isfinite(res_mv.x).all() else np.ones(n) / n

    mv_vol = float(np.sqrt(max(x_mv @ reg_cov @ x_mv, 0.0)))
    if mv_vol >= target_vol - 1e-6:
        return x_mv

    starts = [x_mv]
    top_idx = np.argsort(mu_ann)[::-1][: min(3, n)]
    for idx in top_idx:
        for alpha in (0.35, 0.75):
            cand = (1.0 - alpha) * x_mv
            cand[idx] += alpha
            cand = np.minimum(cand, cap)
            if apply_priv_cap:
                p_sum = float(np.sum(cand[private_credit_idx]))
                if p_sum > private_credit_cap:
                    cand[private_credit_idx] *= private_credit_cap / p_sum
            s = float(np.sum(cand))
            if s > 0:
                starts.append(cand / s)

    best_w = x_mv
    best_ret = float(np.dot(x_mv, mu_ann))

    for x0 in starts:
        res = minimize(
            neg_return,
            x0,
            method="SLSQP",
            jac=neg_return_jac,
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-11, "maxiter": 300},
        )
        if res.success and np.isfinite(res.x).all():
            w_cand = _clean_weights(res.x)
            vol_cand = float(np.sqrt(max(w_cand @ reg_cov @ w_cand, 0.0)))
            priv_cand = float(np.sum(w_cand[private_credit_idx])) if apply_priv_cap else 0.0
            if vol_cand <= target_vol + 2e-3 and (not apply_priv_cap or priv_cand <= private_credit_cap + 2e-3):
                r_cand = float(np.dot(w_cand, mu_ann))
                if r_cand > best_ret:
                    best_ret = r_cand
                    best_w = w_cand

    return _clean_weights(best_w)


def _solve_banded_criterion(
    criterion: str,
    mu_ann: np.ndarray,
    cov_ann: np.ndarray,
    rf_real_aa: float,
    real_returns_aligned_sub: pd.DataFrame,
    rf_real_m: pd.Series,
    beta_vec: np.ndarray,
    min_vol: float,
    max_vol: float,
    private_credit_idx: list[int],
    private_credit_cap: float = PRIVATE_CREDIT_CAP,
    max_single_weight: float = 0.60,
    fast_mode: bool = False,
    warm_start: np.ndarray | None = None,
) -> np.ndarray:
    """Optimize portfolio weights for a chosen criterion within a volatility band (analytic gradients)."""
    n = len(mu_ann)
    cap = max(max_single_weight, 1.0 / n + 1e-6)
    reg_cov = cov_ann + np.eye(n) * 1e-9
    bounds = [(0.0, cap)] * n
    ones_n = np.ones(n, dtype=float)
    priv_mask = np.zeros(n, dtype=float)
    if private_credit_idx:
        priv_mask[private_credit_idx] = 1.0

    non_priv_count = n - len(private_credit_idx)
    apply_priv_cap = (
        len(private_credit_idx) > 0
        and non_priv_count >= 1
        and (non_priv_count * cap + private_credit_cap >= 1.0 - 1e-6)
    )

    R_mat = real_returns_aligned_sub.to_numpy(dtype=float)
    T_obs = float(R_mat.shape[0])
    rf_arr = rf_real_m.to_numpy(dtype=float)
    # Require beating at least 0% real (CPI preservation) when after-tax T-Bills have negative real return
    opt_rf_aa = max(rf_real_aa, 0.0)
    opt_thr_arr = np.maximum(rf_arr, 0.0)

    def _port_vol(w: np.ndarray) -> float:
        return float(np.sqrt(max(w @ reg_cov @ w, 0.0)))

    base_constraints: list[dict[str, Any]] = [
        {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: ones_n}
    ]
    if apply_priv_cap:
        base_constraints.append(
            {
                "type": "ineq",
                "fun": lambda w: private_credit_cap - float(np.dot(priv_mask, w)),
                "jac": lambda w: -priv_mask,
            }
        )

    res_mv = minimize(
        lambda w: float(w @ reg_cov @ w),
        np.ones(n, dtype=float) / n,
        method="SLSQP",
        jac=lambda w: 2.0 * (reg_cov @ w),
        bounds=bounds,
        constraints=base_constraints,
        options={"ftol": 1e-11, "maxiter": 250},
    )
    x_mv = _clean_weights(res_mv.x) if res_mv.success and np.isfinite(res_mv.x).all() else np.ones(n) / n
    mv_vol = _port_vol(x_mv)

    x_anchor_maxret = _solve_target_volatility(
        mu_ann=mu_ann,
        cov_ann=cov_ann,
        target_vol=max_vol,
        private_credit_idx=private_credit_idx,
        private_credit_cap=private_credit_cap,
        max_single_weight=max_single_weight,
    )
    max_feasible_vol = _port_vol(x_anchor_maxret)
    eff_min_vol = min(min_vol, max_feasible_vol * 0.92) if min_vol > mv_vol else 0.0

    constraints = list(base_constraints) + [
        {
            "type": "ineq",
            "fun": lambda w: (max_vol**2) - float(w @ reg_cov @ w),
            "jac": lambda w: -2.0 * (reg_cov @ w),
        },
    ]
    if eff_min_vol > 1e-4:
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda w: float(w @ reg_cov @ w) - (eff_min_vol**2),
                "jac": lambda w: 2.0 * (reg_cov @ w),
            }
        )

    def objective_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        ret = float(np.dot(w, mu_ann))
        exc = ret - opt_rf_aa
        cov_w = reg_cov @ w
        var = max(float(np.dot(w, cov_w)), 1e-12)
        vol = float(np.sqrt(var))

        if criterion in ("sharpe", "modigliani"):
            val = -exc / vol
            d_vol = cov_w / vol
            grad = -(mu_ann * vol - exc * d_vol) / var
            return val, grad

        if criterion == "omega":
            diff = (R_mat @ w) - opt_thr_arr
            eps = 1e-4
            s = np.sqrt(diff * diff + eps * eps)
            gains = float(np.sum(0.5 * (diff + s)))
            losses = float(np.sum(0.5 * (-diff + s)))
            denom = max(losses, 1e-6)
            raw_omega = gains / denom
            if raw_omega < 12.0 and losses > 1e-6:
                ratio_ds = diff / s
                d_gains = R_mat.T @ (0.5 * (1.0 + ratio_ds))
                d_losses = R_mat.T @ (0.5 * (-1.0 + ratio_ds))
                d_omega = (d_gains * losses - gains * d_losses) / (losses * losses)
            else:
                d_omega = np.zeros(n, dtype=float)
            val = -(min(raw_omega, 12.0) + 4.0 * exc)
            grad = -(d_omega + 4.0 * mu_ann)
            return val, grad

        if criterion == "sortino":
            diff = (R_mat @ w) - opt_thr_arr
            eps = 1e-5
            s = np.sqrt(diff * diff + eps * eps)
            neg = 0.5 * (-diff + s)
            ds_sq = float(np.mean(neg * neg)) * 12.0
            downside = float(np.sqrt(max(ds_sq, 1e-12)))
            denom = max(downside, 1e-4)
            if downside > 1e-4:
                d_neg_ddiff = 0.5 * (-1.0 + diff / s)
                d_ds = (12.0 / (T_obs * downside)) * (R_mat.T @ (neg * d_neg_ddiff))
                grad = -(mu_ann * downside - exc * d_ds) / (downside * downside)
            else:
                grad = -mu_ann / denom
            return -(exc / denom), grad

        if criterion == "treynor":
            port_beta = float(np.dot(w, beta_vec))
            abs_b = abs(port_beta)
            denom = max(abs_b, 0.12)
            if abs_b > 0.12:
                d_denom = (1.0 if port_beta >= 0.0 else -1.0) * beta_vec
                grad = -(mu_ann * denom - exc * d_denom) / (denom * denom)
            else:
                grad = -mu_ann / denom
            return -(exc / denom), grad

        return -ret, -mu_ann

    if fast_mode:
        starts = [x_anchor_maxret]
        if warm_start is not None:
            starts.insert(0, warm_start)
        max_iter_slsqp = 80
    else:
        starts = [x_anchor_maxret, x_mv]
        top_idx = np.argsort(mu_ann)[::-1][: min(3, n)]
        for idx in top_idx:
            cand = 0.45 * x_mv
            cand[idx] += 0.55
            cand = np.minimum(cand, cap)
            if apply_priv_cap:
                p_sum = float(np.sum(cand[private_credit_idx]))
                if p_sum > private_credit_cap:
                    cand[private_credit_idx] *= private_credit_cap / p_sum
            s = float(np.sum(cand))
            if s > 0:
                starts.append(cand / s)
        max_iter_slsqp = 160

    best_w = x_anchor_maxret
    best_obj = objective_and_grad(best_w)[0]

    for x0 in starts:
        res = minimize(
            objective_and_grad,
            x0,
            method="SLSQP",
            jac=True,
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-8, "maxiter": max_iter_slsqp},
        )
        if res.success and np.isfinite(res.x).all():
            w_cand = _clean_weights(res.x)
            vol_cand = _port_vol(w_cand)
            priv_cand = float(np.sum(w_cand[private_credit_idx])) if apply_priv_cap else 0.0
            if (
                vol_cand <= max_vol + 3e-3
                and vol_cand >= max(eff_min_vol - 3e-3, 0.0)
                and (not apply_priv_cap or priv_cand <= private_credit_cap + 2e-3)
            ):
                val = objective_and_grad(w_cand)[0]
                if val < best_obj:
                    best_obj = val
                    best_w = w_cand

    return _clean_weights(best_w)


def optimize_regime(
    real_returns_aligned: pd.DataFrame,
    macro_monthly: pd.DataFrame,
    assets_meta: dict[str, dict[str, Any]],
    include_real_estate: bool,
    real_returns_full: pd.DataFrame | None = None,
    n_frontier_points: int = 25,
    risk_free_tax_rate: float = 0.22,
    benchmark_asset_id: str = "SPY",
    exclude_individual_stocks: bool = True,
) -> dict[str, Any]:
    """Run multi-criterion portfolio optimization across broad asset building blocks."""
    all_ids = list(real_returns_aligned.columns)
    eligible_ids = []
    for aid in all_ids:
        cls = assets_meta[aid]["asset_class"]
        if not include_real_estate and cls == "REAL_ESTATE":
            continue
        if exclude_individual_stocks and cls == "INDIVIDUAL_STOCK":
            continue
        eligible_ids.append(aid)

    if len(eligible_ids) < 2:
        eligible_ids = [
            aid for aid in all_ids if include_real_estate or assets_meta[aid]["asset_class"] != "REAL_ESTATE"
        ]

    if len(eligible_ids) < 2:
        raise ValueError("At least 2 eligible assets are required for portfolio optimization.")

    aligned_sub = real_returns_aligned[eligible_ids]
    common = aligned_sub.index.intersection(macro_monthly.index)
    aligned_sub = aligned_sub.loc[common]

    est_panel = real_returns_full[eligible_ids] if real_returns_full is not None else aligned_sub

    tbill_full = macro_monthly["tbill_3m"]
    cpi_full = macro_monthly["cpi"]
    rf_real_aa = compute_real_return_fisher(
        compute_net_annual_return(annualize_return(tbill_full), risk_free_tax_rate),
        annualize_return(cpi_full),
    )

    tbill_common = macro_monthly.loc[common, "tbill_3m"]
    cpi_common = macro_monthly.loc[common, "cpi"]
    rf_real_common = compute_monthly_real_returns(
        compute_net_monthly_returns(tbill_common, risk_free_tax_rate), cpi_common
    )

    mu_monthly = np.array(
        [float(est_panel[aid].dropna().mean()) for aid in eligible_ids],
        dtype=float,
    )
    mu_ann = (1.0 + mu_monthly) ** 12.0 - 1.0
    cov_monthly = _safe_pairwise_covariance(est_panel)
    cov_ann = cov_monthly * 12.0

    if not (np.isfinite(mu_ann).all() and np.isfinite(cov_ann).all()):
        raise ValueError("Expected returns vector or covariance matrix contains NaN/Inf.")

    private_credit_idx = [
        i for i, aid in enumerate(eligible_ids) if assets_meta[aid]["asset_class"] == "PRIVATE_CREDIT"
    ]

    w_unconstrained_sharpe = _solve_max_sharpe(mu_ann, cov_ann, rf_real_aa, max_weight=1.0)
    unconstrained_sharpe = _compute_portfolio_stats(
        w_unconstrained_sharpe,
        eligible_ids,
        all_ids,
        aligned_sub,
        mu_monthly,
        cov_monthly,
        rf_real_common,
        rf_real_aa,
        benchmark_asset_id=benchmark_asset_id,
    )

    if benchmark_asset_id in aligned_sub.columns:
        bench_s = aligned_sub[benchmark_asset_id].astype(float)
        beta_vec = np.array(
            [compute_beta(aligned_sub[aid].astype(float), bench_s) for aid in eligible_ids],
            dtype=float,
        )
    else:
        beta_vec = np.ones(len(eligible_ids), dtype=float)

    optimizations_by_index: dict[str, Any] = {}
    for crit_key, crit_meta in OPTIMIZATION_CRITERIA_META.items():
        if crit_key == "modigliani" and "sharpe" in optimizations_by_index:
            crit_portfolios = optimizations_by_index["sharpe"]["portfolios"]
        else:
            crit_portfolios = {}
            for prof_key, prof in TARGET_VOL_PROFILES.items():
                w_opt = _solve_banded_criterion(
                    criterion=crit_key,
                    mu_ann=mu_ann,
                    cov_ann=cov_ann,
                    rf_real_aa=rf_real_aa,
                    real_returns_aligned_sub=aligned_sub,
                    rf_real_m=rf_real_common,
                    beta_vec=beta_vec,
                    min_vol=prof["min_vol"],
                    max_vol=prof["target_vol"],
                    private_credit_idx=private_credit_idx,
                    private_credit_cap=PRIVATE_CREDIT_CAP,
                    max_single_weight=prof["max_single"],
                )
                stats_p = _compute_portfolio_stats(
                    w_opt,
                    eligible_ids,
                    all_ids,
                    aligned_sub,
                    mu_monthly,
                    cov_monthly,
                    rf_real_common,
                    rf_real_aa,
                    benchmark_asset_id=benchmark_asset_id,
                )
                stats_p["target_vol_aa"] = float(prof["target_vol"])
                crit_portfolios[prof_key] = stats_p

        optimizations_by_index[crit_key] = {
            "index": crit_key,
            "title": crit_meta["title"],
            "when_to_use": crit_meta["when_to_use"],
            "portfolios": crit_portfolios,
        }

    def _build_criterion_frontier(crit_key: str, n_pts: int = 16) -> list[dict[str, Any]]:
        R_mat = aligned_sub.to_numpy(dtype=float)
        rf_arr = rf_real_common.to_numpy(dtype=float)
        pts: list[dict[str, Any]] = []
        vol_cap_max = min(float(np.sqrt(max(np.max(np.diag(cov_ann)), 1e-6))), 0.22)
        grid = np.linspace(0.015, vol_cap_max, n_pts)
        prev_w: np.ndarray | None = None
        for tv in grid:
            if crit_key in ("sharpe", "modigliani"):
                w_p = _solve_target_volatility(
                    mu_ann=mu_ann,
                    cov_ann=cov_ann,
                    target_vol=float(tv),
                    private_credit_idx=private_credit_idx,
                    private_credit_cap=PRIVATE_CREDIT_CAP,
                    max_single_weight=0.65,
                )
            else:
                w_p = _solve_banded_criterion(
                    criterion=crit_key,
                    mu_ann=mu_ann,
                    cov_ann=cov_ann,
                    rf_real_aa=rf_real_aa,
                    real_returns_aligned_sub=aligned_sub,
                    rf_real_m=rf_real_common,
                    beta_vec=beta_vec,
                    min_vol=max(0.0, float(tv) - 0.015),
                    max_vol=float(tv),
                    private_credit_idx=private_credit_idx,
                    private_credit_cap=PRIVATE_CREDIT_CAP,
                    max_single_weight=0.65,
                    fast_mode=True,
                    warm_start=prev_w,
                )
            prev_w = w_p
            port_m_arr = R_mat @ w_p
            vol_p = float(np.sqrt(max(w_p @ cov_ann @ w_p, 0.0)))
            ret_p = float(np.dot(w_p, mu_ann))
            lpm1_p = compute_lpm1_aa(port_m_arr, rf_arr)
            downside_p = compute_downside_deviation_aa(port_m_arr, rf_arr)
            omega_p = compute_omega_ratio(port_m_arr, rf_arr)
            sharpe_p = compute_sharpe_ratio(ret_p, rf_real_aa, vol_p)
            sortino_p = compute_sortino_ratio(ret_p, rf_real_aa, downside_p)
            beta_p = float(np.dot(w_p, beta_vec))
            pts.append(
                {
                    "real_return_aa": ret_p,
                    "volatility_aa": vol_p,
                    "lpm1_aa": lpm1_p,
                    "downside_deviation_aa": downside_p,
                    "beta_sp500": beta_p,
                    "omega_ratio": omega_p,
                    "sharpe_ratio": sharpe_p,
                    "sortino_ratio": sortino_p,
                }
            )
        for p_stat in optimizations_by_index[crit_key]["portfolios"].values():
            pts.append(
                {
                    "real_return_aa": float(p_stat["real_return_aa"]),
                    "volatility_aa": float(p_stat["volatility_aa"]),
                    "lpm1_aa": float(p_stat["lpm1_aa"]),
                    "downside_deviation_aa": float(p_stat["downside_deviation_aa"]),
                    "beta_sp500": float(p_stat["beta_sp500"]),
                    "omega_ratio": float(p_stat["omega_ratio"]),
                    "sharpe_ratio": float(p_stat["sharpe_ratio"]),
                    "sortino_ratio": float(p_stat["sortino_ratio"]),
                }
            )
        x_key = (
            "lpm1_aa"
            if crit_key == "omega"
            else "downside_deviation_aa"
            if crit_key == "sortino"
            else "beta_sp500"
            if crit_key == "treynor"
            else "volatility_aa"
        )
        pts.sort(key=lambda pt: pt[x_key])
        envelope: list[dict[str, Any]] = []
        best_r = -1e9
        for pt in pts:
            if pt["real_return_aa"] >= best_r - 1e-4:
                envelope.append(pt)
                best_r = max(best_r, pt["real_return_aa"])
        return envelope if len(envelope) >= 2 else pts

    for crit_key in OPTIMIZATION_CRITERIA_META:
        if crit_key == "modigliani" and "sharpe" in optimizations_by_index:
            optimizations_by_index[crit_key]["frontier_curve"] = optimizations_by_index["sharpe"][
                "frontier_curve"
            ]
        else:
            optimizations_by_index[crit_key]["frontier_curve"] = _build_criterion_frontier(
                crit_key, n_pts=min(n_frontier_points, 10)
            )

    default_portfolios = optimizations_by_index["omega"]["portfolios"]

    frontier_practical: list[dict[str, Any]] = []
    vol_max_practical = float(np.sqrt(max(np.max(np.diag(cov_ann)), 1e-6)))
    vol_grid = np.linspace(0.012, min(vol_max_practical, 0.22), n_frontier_points)
    for tv in vol_grid:
        w_p = _solve_target_volatility(
            mu_ann=mu_ann,
            cov_ann=cov_ann,
            target_vol=float(tv),
            private_credit_idx=private_credit_idx,
            private_credit_cap=PRIVATE_CREDIT_CAP,
            max_single_weight=0.65,
        )
        vol_p = float(np.sqrt(max(w_p @ cov_ann @ w_p, 0.0)))
        ret_p = float(np.dot(w_p, mu_ann))
        sharpe_p = compute_sharpe_ratio(ret_p, rf_real_aa, vol_p)
        weights_dict = {aid: 0.0 for aid in all_ids}
        for i, aid in enumerate(eligible_ids):
            weights_dict[aid] = float(w_p[i])
        frontier_practical.append(
            {
                "real_return_aa": ret_p,
                "volatility_aa": vol_p,
                "sharpe_ratio": sharpe_p,
                "weights": weights_dict,
            }
        )
    frontier_practical.sort(key=lambda pt: pt["volatility_aa"])

    w_unconstrained_min = _solve_min_variance(cov_ann, max_weight=1.0)
    r_front_min = float(np.dot(w_unconstrained_min, mu_ann))
    r_front_max = float(np.max(mu_ann))
    frontier_theoretical: list[dict[str, Any]] = []
    targets = (
        np.linspace(r_front_min, r_front_max, n_frontier_points)
        if r_front_max - r_front_min > 1e-6
        else np.array([r_front_min])
    )
    for target in targets:
        w_pt = _solve_min_variance(cov_ann, target_return=float(target), mu_ann=mu_ann, max_weight=1.0)
        vol_pt = float(np.sqrt(max(w_pt @ cov_ann @ w_pt, 0.0)))
        ret_pt = float(np.dot(w_pt, mu_ann))
        sharpe_pt = compute_sharpe_ratio(ret_pt, rf_real_aa, vol_pt)
        weights_dict = {aid: 0.0 for aid in all_ids}
        for i, aid in enumerate(eligible_ids):
            weights_dict[aid] = float(w_pt[i])
        frontier_theoretical.append(
            {
                "real_return_aa": ret_pt,
                "volatility_aa": vol_pt,
                "sharpe_ratio": sharpe_pt,
                "weights": weights_dict,
            }
        )

    # Mandatory weight validation across ALL 5 optimization criteria
    for crit_key, crit_obj in optimizations_by_index.items():
        for port_name, cart in crit_obj["portfolios"].items():
            weights = cart["weights"]
            total = sum(weights.values())
            if abs(total - 1.0) >= 1e-6:
                raise ValueError(f"Invalid weight sum in '{crit_key}/{port_name}': {total}")
            if any(v < 0.0 for v in weights.values()):
                raise ValueError(f"Negative weight detected in '{crit_key}/{port_name}'.")
            if not include_real_estate:
                for aid, w_val in weights.items():
                    if assets_meta[aid]["asset_class"] == "REAL_ESTATE" and w_val != 0.0:
                        raise ValueError(
                            f"REAL_ESTATE asset '{aid}' has weight {w_val} in Without Real Estate regime."
                        )

    corr_df = _safe_correlation_matrix(est_panel)

    return {
        "regime": "with_real_estate" if include_real_estate else "without_real_estate",
        "eligible_assets": eligible_ids,
        "rf_real_aa": float(rf_real_aa),
        "private_credit_cap": float(PRIVATE_CREDIT_CAP),
        "unconstrained_sharpe": unconstrained_sharpe,
        "mu_monthly_map": {aid: float(mu_monthly[i]) for i, aid in enumerate(eligible_ids)},
        "cov_monthly_matrix": cov_monthly,
        "portfolios": default_portfolios,
        "optimizations_by_index": optimizations_by_index,
        "efficient_frontier": frontier_practical,
        "theoretical_frontier": frontier_theoretical,
        "correlation_matrix": {
            "assets": list(corr_df.columns),
            "values": corr_df.to_numpy(dtype=float).tolist(),
        },
    }


def optimize_both_regimes(
    aligned_returns: pd.DataFrame,
    macro_monthly: pd.DataFrame,
    assets_meta: dict[str, dict[str, Any]],
    individual_returns: dict[str, pd.Series] | None = None,
    n_frontier_points: int = 25,
    risk_free_tax_rate: float = 0.22,
    benchmark_asset_id: str = "SPY",
) -> dict[str, Any]:
    """Run complete optimization across both With Real Estate and Without Real Estate regimes."""
    real_matrix = build_net_real_returns_matrix(aligned_returns, macro_monthly, assets_meta)
    real_full = (
        build_full_real_returns_panel(
            individual_returns=individual_returns,
            macro_monthly=macro_monthly,
            assets_meta=assets_meta,
            asset_order=list(aligned_returns.columns),
        )
        if individual_returns is not None
        else real_matrix
    )
    return {
        "real_returns_matrix": real_matrix,
        "real_returns_full": real_full,
        "with_real_estate": optimize_regime(
            real_returns_aligned=real_matrix,
            macro_monthly=macro_monthly,
            assets_meta=assets_meta,
            include_real_estate=True,
            real_returns_full=real_full,
            n_frontier_points=n_frontier_points,
            risk_free_tax_rate=risk_free_tax_rate,
            benchmark_asset_id=benchmark_asset_id,
        ),
        "without_real_estate": optimize_regime(
            real_returns_aligned=real_matrix,
            macro_monthly=macro_monthly,
            assets_meta=assets_meta,
            include_real_estate=False,
            real_returns_full=real_full,
            n_frontier_points=n_frontier_points,
            risk_free_tax_rate=risk_free_tax_rate,
            benchmark_asset_id=benchmark_asset_id,
        ),
    }
