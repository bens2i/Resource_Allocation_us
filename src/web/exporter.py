"""Final validation and export of docs/data.json, docs/data.js, and output/metrics_summary.csv."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.analytics.risk import METRICS_SUMMARY_COLUMNS


def _assert_no_nan_or_inf(obj: Any, path: str = "root") -> None:
    """Recursively assert absolute absence of NaN, Inf, or -Inf in the JSON payload."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float ({obj}) found at {path}.")
    elif isinstance(obj, (np.floating, np.integer)):
        if not math.isfinite(float(obj)):
            raise ValueError(f"Non-finite numeric value ({obj}) found at {path}.")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nan_or_inf(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            _assert_no_nan_or_inf(item, f"{path}[{i}]")


def _validate_portfolio_regimes(
    opt_results: dict[str, Any],
    assets_meta: dict[str, dict[str, Any]],
) -> None:
    """Validate portfolio weights across both With and Without Real Estate regimes."""
    for regime in ("with_real_estate", "without_real_estate"):
        if regime not in opt_results:
            raise ValueError(f"Missing required regime: {regime}")
        portfolios = opt_results[regime]["portfolios"]
        for port_name, cart in portfolios.items():
            weights = cart["weights"]
            total = sum(float(v) for v in weights.values())
            if abs(total - 1.0) >= 1e-6:
                raise ValueError(f"Invalid weight sum in {regime}.{port_name}: {total}")
            if any(float(v) < 0.0 for v in weights.values()):
                raise ValueError(f"Negative weight detected in {regime}.{port_name}.")
            if regime == "without_real_estate":
                for aid, w_val in weights.items():
                    if assets_meta[aid]["asset_class"] == "REAL_ESTATE" and float(w_val) != 0.0:
                        raise ValueError(
                            f"REAL_ESTATE asset '{aid}' has weight {w_val} != 0 in without_real_estate."
                        )


def build_web_payload(
    config: dict[str, Any],
    macro_summary: dict[str, Any],
    metrics_df: pd.DataFrame,
    assets_meta: dict[str, dict[str, Any]],
    opt_results: dict[str, Any],
    monte_carlo_results: dict[str, Any],
    fire_config: dict[str, Any],
    aligned_months: int,
    macro_monthly: pd.DataFrame | None = None,
    individual_returns: dict[str, pd.Series] | None = None,
    real_estate_defaults: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble and strictly validate the complete JSON payload for the static web dashboard."""
    _validate_portfolio_regimes(opt_results, assets_meta)

    extra_cols = [
        c
        for c in ("omega_ratio", "lpm1_aa", "beta_sp500", "treynor_ratio", "modigliani_m2")
        if c in metrics_df.columns
    ]
    asset_records = metrics_df[list(METRICS_SUMMARY_COLUMNS) + extra_cols].to_dict(orient="records")
    for rec in asset_records:
        for k, v in list(rec.items()):
            if isinstance(v, (np.floating,)):
                rec[k] = float(v)
            elif isinstance(v, (np.integer,)):
                rec[k] = int(v)
        aid = rec["asset_id"]
        meta_a = assets_meta[aid]
        rec["tax_rate"] = float(meta_a["tax_rate"])
        if meta_a.get("latest_price") is not None:
            rec["latest_price"] = round(float(meta_a["latest_price"]), 2)
        if meta_a.get("latest_price_date"):
            rec["latest_price_date"] = str(meta_a["latest_price_date"])
        if meta_a.get("current_yield_label"):
            rec["current_yield_label"] = str(meta_a["current_yield_label"])
        if meta_a.get("methodology_note"):
            rec["methodology_note"] = str(meta_a["methodology_note"])

    regimes_payload: dict[str, Any] = {}
    for regime in ("with_real_estate", "without_real_estate"):
        reg = opt_results[regime]
        cov_mat = reg.get("cov_monthly_matrix")
        mu_map = reg.get("mu_monthly_map")
        mc_reg = monte_carlo_results[regime]
        mc_default = {k: v for k, v in mc_reg.items() if k != "_by_index"}
        mc_by_index = mc_reg.get("_by_index", {})
        regimes_payload[regime] = {
            "eligible_assets": reg["eligible_assets"],
            "rf_real_aa": float(reg["rf_real_aa"]),
            "private_credit_cap": float(reg.get("private_credit_cap", 0.20)),
            "unconstrained_sharpe": reg.get("unconstrained_sharpe"),
            "mu_monthly_map": {k: float(v) for k, v in mu_map.items()} if mu_map else {},
            "cov_monthly": cov_mat.tolist() if cov_mat is not None else [],
            "portfolios": reg["portfolios"],
            "optimizations_by_index": reg.get("optimizations_by_index", {}),
            "efficient_frontier": reg["efficient_frontier"],
            "theoretical_frontier": reg.get("theoretical_frontier", []),
            "correlation_matrix": reg["correlation_matrix"],
            "monte_carlo": mc_default,
            "monte_carlo_by_index": mc_by_index,
        }

    monthly_series: dict[str, Any] | None = None
    if macro_monthly is not None and individual_returns is not None:
        dates = [str(d.date()) for d in macro_monthly.index]
        assets_series: dict[str, list[float | None]] = {}
        for aid, s in individual_returns.items():
            reindexed = s.reindex(macro_monthly.index)
            assets_series[aid] = [
                None if pd.isna(val) else round(float(val), 8) for val in reindexed.values
            ]
        monthly_series = {
            "dates": dates,
            "tbill_3m": [round(float(v), 8) for v in macro_monthly["tbill_3m"].values],
            "cpi": [round(float(v), 8) for v in macro_monthly["cpi"].values],
            "assets": assets_series,
        }

    payload: dict[str, Any] = {
        "metadata": {
            "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "window_years": int(config["window_years"]),
            "base_currency": str(config["base_currency"]),
            "risk_free_tax_rate": float(config["risk_free_tax_rate"]),
            "benchmark_asset_id": str(config["benchmark_asset_id"]),
            "macro_start_date": str(macro_summary["start_date"]),
            "macro_end_date": str(macro_summary["end_date"]),
            "macro_months": int(macro_summary["macro_months"]),
            "aligned_portfolio_months": int(aligned_months),
            "n_simulations_mc": int(config["monte_carlo"]["n_simulations"]),
            "mc_horizon_years": int(config["monte_carlo"]["accumulation_horizon_years"]),
            "seed": int(config["monte_carlo"]["seed"]),
        },
        "macro": macro_summary,
        "real_estate_defaults": real_estate_defaults
        or {
            "asset_id": "RESIDENTIAL_REAL_ESTATE",
            "gross_rental_yield": 0.06,
            "estimated_appreciation": 0.035,
            "vacancy_and_costs": 0.025,
            "estimated_volatility": 0.08,
            "tax_rate": 0.15,
            "liquidity_days": 180,
        },
        "assets": asset_records,
        "monthly_series": monthly_series,
        "regimes": regimes_payload,
        "fire_config": fire_config,
    }

    _assert_no_nan_or_inf(payload)
    return payload


def export_outputs(
    metrics_df: pd.DataFrame,
    payload: dict[str, Any],
    csv_output_path: Path,
    json_output_path: Path,
) -> None:
    """Export output/metrics_summary.csv, docs/data.json, and offline fallback docs/data.js."""
    missing = [c for c in METRICS_SUMMARY_COLUMNS if c not in metrics_df.columns]
    if missing:
        raise ValueError(f"Missing columns for metrics_summary.csv: {missing}")

    num_cols = [c for c in METRICS_SUMMARY_COLUMNS if c not in ("asset_id", "name", "asset_class")]
    if not np.isfinite(metrics_df[num_cols].to_numpy(dtype=float)).all():
        raise ValueError("metrics_summary.csv contains NaN or Inf.")

    _assert_no_nan_or_inf(payload)

    csv_path = Path(csv_output_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_df[list(METRICS_SUMMARY_COLUMNS)].to_csv(csv_path, index=False, encoding="utf-8")

    json_path = Path(json_output_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    json_path.write_text(json_text, encoding="utf-8")

    js_fallback_path = json_path.with_name("data.js")
    js_fallback_path.write_text(
        "// Auto-generated from data.json for direct file:// offline browser support\n"
        f"window.__DASHBOARD_DATA__ = {json_text};\n",
        encoding="utf-8",
    )
