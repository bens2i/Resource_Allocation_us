"""Loader, validator, and deterministic monthly return generator for manual assets (CSV)."""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from src.config_loader import ALLOWED_CLASSES, ALLOWED_RETURN_TYPES

REQUIRED_COLUMNS: tuple[str, ...] = (
    "asset_id",
    "name",
    "asset_class",
    "return_type",
    "annual_rate_or_spread",
    "gross_rental_yield",
    "estimated_appreciation",
    "vacancy_and_costs",
    "estimated_volatility",
    "liquidity_days",
    "tax_rate",
)

FLOAT_COLUMNS: tuple[str, ...] = (
    "annual_rate_or_spread",
    "gross_rental_yield",
    "estimated_appreciation",
    "vacancy_and_costs",
    "estimated_volatility",
    "tax_rate",
)


def load_manual_assets(csv_path: Path | str) -> pd.DataFrame:
    """Load and strictly validate data/manual_assets.csv."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Manual assets CSV not found: {path}")

    df = pd.read_csv(path, encoding="utf-8")
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in {path.name}: {missing_cols}")

    df = df[list(REQUIRED_COLUMNS)].copy()

    if df.empty:
        raise ValueError(f"{path.name} contains no manual assets.")

    null_counts = df.isna().sum()
    cols_with_nulls = null_counts[null_counts > 0].to_dict()
    if cols_with_nulls:
        raise ValueError(f"Null values are not allowed in {path.name}: {cols_with_nulls}")

    for col in ("asset_id", "name", "asset_class", "return_type"):
        df[col] = df[col].astype(str)
        if (df[col].str.strip() == "").any():
            raise ValueError(f"Column '{col}' contains empty values in {path.name}.")

    if df["asset_id"].str.contains(r"\s", regex=True).any():
        bad = df.loc[df["asset_id"].str.contains(r"\s", regex=True), "asset_id"].tolist()
        raise ValueError(f"asset_id must not contain whitespace: {bad}")

    if df["asset_id"].duplicated().any():
        dups = df.loc[df["asset_id"].duplicated(), "asset_id"].tolist()
        raise ValueError(f"Duplicate asset_id in {path.name}: {dups}")

    invalid_classes = set(df["asset_class"]) - ALLOWED_CLASSES
    if invalid_classes:
        raise ValueError(
            f"Asset class(es) outside closed list in {path.name}: {sorted(invalid_classes)}. "
            f"Allowed: {sorted(ALLOWED_CLASSES)}"
        )

    invalid_types = set(df["return_type"]) - ALLOWED_RETURN_TYPES
    if invalid_types:
        raise ValueError(
            f"Invalid return_type in {path.name}: {sorted(invalid_types)}. "
            f"Allowed: {sorted(ALLOWED_RETURN_TYPES)}"
        )

    for col in FLOAT_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[col].isna().any() or not np.isfinite(df[col].to_numpy(dtype=float)).all():
            raise ValueError(f"Numeric column '{col}' contains NaN or Inf in {path.name}.")

    liq = pd.to_numeric(df["liquidity_days"], errors="coerce")
    if liq.isna().any() or not np.isfinite(liq.to_numpy(dtype=float)).all():
        raise ValueError(f"Column 'liquidity_days' contains invalid values in {path.name}.")
    if (liq < 0).any() or ((liq % 1) != 0).any():
        raise ValueError("liquidity_days must be an integer >= 0.")
    df["liquidity_days"] = liq.astype(int)

    if (df["tax_rate"] < 0.0).any() or (df["tax_rate"] > 1.0).any():
        raise ValueError("tax_rate must be within [0.0, 1.0].")
    if (df["estimated_volatility"] < 0.0).any():
        raise ValueError("estimated_volatility must be >= 0.0.")

    return df.reset_index(drop=True)


def _apply_estimated_volatility(
    base_returns: np.ndarray,
    target_annual_vol: float,
    asset_id: str,
    seed: int,
) -> np.ndarray:
    """Add deterministic zero-mean orthogonal noise to match target annual volatility."""
    n = len(base_returns)
    if target_annual_vol <= 0.0 or n < 3:
        return base_returns.copy()

    target_monthly_std = target_annual_vol / np.sqrt(12.0)
    current_std = float(np.std(base_returns, ddof=1))
    if current_std >= target_monthly_std:
        return base_returns.copy()

    asset_seed = (seed + zlib.crc32(asset_id.encode("utf-8"))) % (2**32)
    rng = np.random.default_rng(asset_seed)
    noise = rng.standard_normal(n)
    noise = noise - np.mean(noise)

    centered_base = base_returns - np.mean(base_returns)
    base_norm_sq = float(np.dot(centered_base, centered_base))
    if base_norm_sq > 1e-18:
        noise = noise - (float(np.dot(noise, centered_base)) / base_norm_sq) * centered_base
        noise = noise - np.mean(noise)

    noise_std = float(np.std(noise, ddof=1))
    if noise_std <= 1e-12:
        return base_returns.copy()

    needed_std = float(np.sqrt(max(target_monthly_std**2 - current_std**2, 0.0)))
    scaled_noise = noise * (needed_std / noise_std)
    adjusted = base_returns + scaled_noise
    return np.clip(adjusted, -0.95, None)


def generate_manual_monthly_returns(
    manual_df: pd.DataFrame,
    macro_monthly: pd.DataFrame,
    seed: int = 42,
) -> dict[str, pd.Series]:
    """Generate deterministic monthly nominal return series for each manual asset."""
    idx = macro_monthly.index
    tbill = macro_monthly["tbill_3m"].to_numpy(dtype=float)
    cpi = macro_monthly["cpi"].to_numpy(dtype=float)
    pce = macro_monthly["core_pce"].to_numpy(dtype=float)
    n = len(idx)

    series_map: dict[str, pd.Series] = {}
    for _, row in manual_df.iterrows():
        asset_id = str(row["asset_id"])
        ret_type = str(row["return_type"])
        rate_or_spread = float(row["annual_rate_or_spread"])
        rental_yield = float(row["gross_rental_yield"])
        appreciation = float(row["estimated_appreciation"])
        vacancy = float(row["vacancy_and_costs"])
        vol_est = float(row["estimated_volatility"])

        if ret_type == "FIXED_ANNUAL":
            r_m = (1.0 + rate_or_spread) ** (1.0 / 12.0) - 1.0
            base = np.full(n, r_m, dtype=float)
        elif ret_type == "INDEXED_TBILL":
            base = tbill * rate_or_spread
        elif ret_type == "INDEXED_CPI":
            spread_m = (1.0 + rate_or_spread) ** (1.0 / 12.0) - 1.0
            base = (1.0 + cpi) * (1.0 + spread_m) - 1.0
        elif ret_type == "INDEXED_PCE":
            spread_m = (1.0 + rate_or_spread) ** (1.0 / 12.0) - 1.0
            base = (1.0 + pce) * (1.0 + spread_m) - 1.0
        elif ret_type == "RENTAL_PROPERTY":
            r_annual = rate_or_spread + rental_yield + appreciation - vacancy
            r_m = (1.0 + r_annual) ** (1.0 / 12.0) - 1.0
            base = np.full(n, r_m, dtype=float)
        else:
            raise ValueError(f"Unsupported return_type: {ret_type}")

        final_arr = _apply_estimated_volatility(base, vol_est, asset_id=asset_id, seed=seed)
        if not np.isfinite(final_arr).all():
            raise ValueError(f"Generated series for manual asset '{asset_id}' contains NaN/Inf.")
        series_map[asset_id] = pd.Series(final_arr, index=idx, name=asset_id, dtype=float)

    return series_map
