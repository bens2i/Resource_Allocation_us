"""Integrity, guardrail, and mathematical sanity validation tests."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.analytics.monte_carlo import run_monte_carlo_all_regimes
from src.analytics.optimizer import optimize_both_regimes
from src.analytics.risk import METRICS_SUMMARY_COLUMNS, compute_all_assets_metrics
from src.collectors.aligner import align_all_assets
from src.collectors.fred_collector import collect_all_fred
from src.collectors.manual_loader import load_manual_assets
from src.collectors.market_collector import collect_all_market
from src.config_loader import ALLOWED_CLASSES, get_project_root, load_config

FORBIDDEN_AI_TOKENS = (
    "google-genai",
    "google.genai",
    "openai",
    "anthropic",
    "langchain",
    "llama_index",
)


def test_zero_ai_llm_dependencies_in_repo():
    root = get_project_root()
    req_text = (root / "requirements.txt").read_text(encoding="utf-8").lower()
    for token in FORBIDDEN_AI_TOKENS:
        assert token not in req_text, f"Forbidden AI dependency in requirements.txt: {token}"

    for py_file in (root / "src").rglob("*.py"):
        content = py_file.read_text(encoding="utf-8").lower()
        for token in FORBIDDEN_AI_TOKENS:
            assert token not in content, f"Forbidden AI reference '{token}' in {py_file}"


def test_manual_csv_schema_integrity():
    root = get_project_root()
    df = load_manual_assets(root / "data" / "manual_assets.csv")
    assert not df.isna().any().any()
    assert set(df["asset_class"]).issubset(ALLOWED_CLASSES)
    assert df["asset_id"].is_unique


def test_end_to_end_cached_data_sanity_and_portfolio_weights():
    root = get_project_root()
    cache_dir = root / "data" / "cache"
    if not (cache_dir / "fred_cpi.csv").exists():
        return

    cfg = load_config(root / "config.yaml")
    rf_tax = float(cfg["risk_free_tax_rate"])
    bench_id = str(cfg["benchmark_asset_id"])

    fred = collect_all_fred(cfg, cache_dir=cache_dir)
    market = collect_all_market(cfg, cache_dir=cache_dir)
    manual_df = load_manual_assets(root / "data" / "manual_assets.csv")

    aligned = align_all_assets(cfg, fred, market, manual_df)
    assert np.isfinite(aligned["macro_monthly"].to_numpy(dtype=float)).all()
    assert np.isfinite(aligned["aligned_returns"].to_numpy(dtype=float)).all()

    metrics_df = compute_all_assets_metrics(
        aligned["individual_returns"],
        aligned["macro_monthly"],
        aligned["assets_meta"],
        risk_free_tax_rate=rf_tax,
        benchmark_asset_id=bench_id,
    )
    num_cols = [c for c in metrics_df.columns if c not in ("asset_id", "name", "asset_class")]
    assert np.isfinite(metrics_df[num_cols].to_numpy(dtype=float)).all()

    opt = optimize_both_regimes(
        aligned["aligned_returns"],
        aligned["macro_monthly"],
        aligned["assets_meta"],
        individual_returns=aligned["individual_returns"],
        risk_free_tax_rate=rf_tax,
        benchmark_asset_id=bench_id,
    )
    for regime in ("with_real_estate", "without_real_estate"):
        corr = np.array(opt[regime]["correlation_matrix"]["values"])
        assert np.isfinite(corr).all()
        for port_name, cart in opt[regime]["portfolios"].items():
            weights = cart["weights"]
            assert abs(sum(weights.values()) - 1.0) < 1e-6, f"Weights {regime}/{port_name}"
            assert all(w >= 0.0 for w in weights.values())
            if regime == "without_real_estate":
                for aid, w_val in weights.items():
                    if aligned["assets_meta"][aid]["asset_class"] == "REAL_ESTATE":
                        assert w_val == 0.0

    mc = run_monte_carlo_all_regimes(
        opt["real_returns_matrix"],
        opt,
        n_simulations=300,
        horizon_years=10,
        seed=42,
    )
    for regime in ("with_real_estate", "without_real_estate"):
        for port_name in ("conservative", "balanced", "aggressive"):
            p50 = mc[regime][port_name]["percentiles"]["p50"]
            assert np.isfinite(p50).all()


def test_exported_artifacts_valid_json_and_csv():
    root = get_project_root()
    csv_path = root / "output" / "metrics_summary.csv"
    json_path = root / "docs" / "data.json"
    if not (csv_path.exists() and json_path.exists()):
        return

    df = pd.read_csv(csv_path, encoding="utf-8")
    assert list(df.columns) == list(METRICS_SUMMARY_COLUMNS)
    assert len(df) >= 14
    num_cols = [c for c in METRICS_SUMMARY_COLUMNS if c not in ("asset_id", "name", "asset_class")]
    assert np.isfinite(df[num_cols].to_numpy(dtype=float)).all()

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    for key in ("metadata", "macro", "assets", "regimes", "fire_config", "monthly_series"):
        assert key in payload
    assert payload["metadata"]["base_currency"] == "USD"
    assets_map = {a["asset_id"]: a for a in payload["assets"]}
    assert "SPY" in assets_map and assets_map["SPY"].get("latest_price", 0) > 0
    assert "VTI" in assets_map and assets_map["VTI"].get("latest_price", 0) > 0
    assert "AGG" in assets_map and assets_map["AGG"].get("latest_price", 0) > 0
    assert "US_TBILL_3M" in assets_map
    assert "MUB" in assets_map and assets_map["MUB"]["tax_rate"] == 0.0
    assert "GLD" in assets_map
    assert "VNQ" in assets_map
    assert "RESIDENTIAL_REAL_ESTATE" in assets_map
    assert assets_map["SPY"]["months_history"] >= 350

    assert set(payload["regimes"].keys()) == {"with_real_estate", "without_real_estate"}
    for regime in ("with_real_estate", "without_real_estate"):
        reg = payload["regimes"][regime]
        assert set(reg["portfolios"].keys()) == {"conservative", "balanced", "aggressive"}
        assert set(reg["monte_carlo"].keys()) == {"conservative", "balanced", "aggressive"}
        assert set(reg.get("monte_carlo_by_index", {}).keys()) == {
            "omega",
            "sharpe",
            "sortino",
            "treynor",
            "modigliani",
        }
        assert set(reg["optimizations_by_index"].keys()) == {
            "omega",
            "sharpe",
            "sortino",
            "treynor",
            "modigliani",
        }
        assert reg.get("unconstrained_sharpe") is not None
        assert "mu_monthly_map" in reg and len(reg["mu_monthly_map"]) == len(reg["eligible_assets"])
        assert "cov_monthly" in reg and len(reg["cov_monthly"]) == len(reg["eligible_assets"])
        asset_class_map = {a["asset_id"]: a["asset_class"] for a in payload["assets"]}
        for port_name, cart in reg["portfolios"].items():
            weights = cart["weights"]
            assert abs(sum(weights.values()) - 1.0) < 1e-6
            assert all(w >= 0.0 for w in weights.values())
            priv_sum = sum(w for aid, w in weights.items() if asset_class_map.get(aid) == "PRIVATE_CREDIT")
            assert priv_sum <= 0.205, f"Private credit exceeded 20% cap in {regime}/{port_name}: {priv_sum}"
            if regime == "without_real_estate":
                assert weights.get("RESIDENTIAL_REAL_ESTATE", 0.0) == 0.0
