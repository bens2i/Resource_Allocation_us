"""Main orchestrator for the U.S. Capital Allocation, Risk & Life-Cycle FIRE pipeline."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics.fire_lifecycle import get_fire_lifecycle_config
from src.analytics.monte_carlo import run_monte_carlo_all_regimes
from src.analytics.optimizer import optimize_both_regimes
from src.analytics.returns import compute_macro_summary
from src.analytics.risk import compute_all_assets_metrics
from src.collectors.aligner import align_all_assets
from src.collectors.fred_collector import collect_all_fred
from src.collectors.manual_loader import load_manual_assets
from src.collectors.market_collector import collect_all_market
from src.config_loader import get_project_root, load_config
from src.web.exporter import build_web_payload, export_outputs

logger = logging.getLogger(__name__)


def run_pipeline(root_dir: Path | None = None) -> dict:
    """Execute end-to-end pipeline: collect -> align -> compute -> validate -> export."""
    root = Path(root_dir) if root_dir is not None else get_project_root()
    config_path = root / "config.yaml"
    manual_csv = root / "data" / "manual_assets.csv"
    cache_dir = root / "data" / "cache"
    csv_out = root / "output" / "metrics_summary.csv"
    json_out = root / "docs" / "data.json"

    logger.info("1/6 Loading and validating configuration (%s)...", config_path)
    config = load_config(config_path)
    if os.getenv("FORCE_REFRESH", "").strip().lower() in ("1", "true", "yes"):
        logger.info("FORCE_REFRESH enabled: forcing incremental refresh against live sources (cache fallback preserved).")
        config["cache_ttl_hours"] = 0
    rf_tax = float(config["risk_free_tax_rate"])
    bench_id = str(config["benchmark_asset_id"])

    logger.info("2/6 Collecting U.S. historical series (FRED, Yahoo Finance, and Manual CSV)...")
    fred_data = collect_all_fred(config, cache_dir=cache_dir)
    market_data = collect_all_market(config, cache_dir=cache_dir)
    manual_df = load_manual_assets(manual_csv)

    logger.info("3/6 Aligning all series onto a %d-year monthly grid...", config["window_years"])
    aligned = align_all_assets(
        config=config,
        fred_data=fred_data,
        market_data=market_data,
        manual_df=manual_df,
    )
    macro_monthly = aligned["macro_monthly"]
    individual_returns = aligned["individual_returns"]
    aligned_returns = aligned["aligned_returns"]
    assets_meta = aligned["assets_meta"]

    logger.info("4/6 Computing U.S. macro summary and asset risk/return/efficiency metrics...")
    macro_summary = compute_macro_summary(
        macro_monthly,
        risk_free_tax_rate=rf_tax,
        fred_data=fred_data,
    )
    metrics_df = compute_all_assets_metrics(
        individual_returns=individual_returns,
        macro_monthly=macro_monthly,
        assets_meta=assets_meta,
        risk_free_tax_rate=rf_tax,
        benchmark_asset_id=bench_id,
        include_extra_metrics=True,
    )

    logger.info("5/6 Optimizing portfolios (With vs. Without Real Estate) and running Monte Carlo...")
    opt_results = optimize_both_regimes(
        aligned_returns=aligned_returns,
        macro_monthly=macro_monthly,
        assets_meta=assets_meta,
        individual_returns=individual_returns,
        risk_free_tax_rate=rf_tax,
        benchmark_asset_id=bench_id,
    )
    mc_cfg = config["monte_carlo"]
    monte_carlo_results = run_monte_carlo_all_regimes(
        real_returns_matrix=opt_results["real_returns_matrix"],
        opt_results=opt_results,
        n_simulations=int(mc_cfg["n_simulations"]),
        horizon_years=int(mc_cfg["accumulation_horizon_years"]),
        seed=int(mc_cfg["seed"]),
    )
    fire_config = get_fire_lifecycle_config()

    re_rows = manual_df[manual_df["asset_class"] == "REAL_ESTATE"]
    real_estate_defaults = None
    if not re_rows.empty:
        r0 = re_rows.iloc[0]
        real_estate_defaults = {
            "asset_id": str(r0["asset_id"]),
            "gross_rental_yield": float(r0["gross_rental_yield"]),
            "estimated_appreciation": float(r0["estimated_appreciation"]),
            "vacancy_and_costs": float(r0["vacancy_and_costs"]),
            "estimated_volatility": float(r0["estimated_volatility"]),
            "tax_rate": float(r0["tax_rate"]),
            "liquidity_days": int(r0["liquidity_days"]),
        }

    logger.info("6/6 Validating and exporting %s and %s...", csv_out, json_out)
    payload = build_web_payload(
        config=config,
        macro_summary=macro_summary,
        metrics_df=metrics_df,
        assets_meta=assets_meta,
        opt_results=opt_results,
        monte_carlo_results=monte_carlo_results,
        fire_config=fire_config,
        aligned_months=len(aligned_returns),
        macro_monthly=macro_monthly,
        individual_returns=individual_returns,
        real_estate_defaults=real_estate_defaults,
    )
    export_outputs(
        metrics_df=metrics_df,
        payload=payload,
        csv_output_path=csv_out,
        json_output_path=json_out,
    )

    logger.info(
        "Pipeline completed successfully! %d assets processed (%s to %s).",
        len(metrics_df),
        macro_summary["start_date"],
        macro_summary["end_date"],
    )
    return payload


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    run_pipeline()


if __name__ == "__main__":
    main()
