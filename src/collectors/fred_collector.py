"""Public FRED (Federal Reserve Economic Data) collector with incremental CSV cache."""

from __future__ import annotations

import io
import logging
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import requests

logger = logging.getLogger(__name__)

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; USResourceAllocationDashboard/1.0)",
    "Accept": "text/csv,text/plain,*/*",
}


def _is_cache_fresh(cache_path: Path, ttl_hours: float) -> bool:
    if not cache_path.exists() or ttl_hours <= 0:
        return False
    age_seconds = time.time() - cache_path.stat().st_mtime
    return age_seconds < ttl_hours * 3600.0


def _read_cache(cache_path: Path) -> pd.DataFrame:
    df = pd.read_csv(cache_path, parse_dates=["date"])
    if df.empty or "date" not in df.columns or "value" not in df.columns:
        raise ValueError(f"Invalid FRED cache file: {cache_path}")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["date", "value"]).drop_duplicates(subset=["date"], keep="last")
    df = df.sort_values("date").set_index("date")
    if df.empty:
        raise ValueError(f"FRED cache contains no valid observations: {cache_path}")
    return df[["value"]]


def _write_cache_atomic(df: pd.DataFrame, cache_path: Path) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
    out = df[["value"]].copy().sort_index()
    out.index.name = "date"
    out.reset_index().to_csv(tmp_path, index=False, date_format="%Y-%m-%d")
    tmp_path.replace(cache_path)


def _download_fred_csv(
    series_id: str,
    start_date: date,
    end_date: date,
    timeout: int = 30,
    retries: int = 3,
) -> pd.DataFrame:
    params = {
        "id": series_id,
        "cosd": start_date.strftime("%Y-%m-%d"),
        "coed": end_date.strftime("%Y-%m-%d"),
    }
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(FRED_CSV_URL, params=params, headers=HTTP_HEADERS, timeout=timeout)
            if resp.status_code != 200:
                raise RuntimeError(f"FRED returned HTTP {resp.status_code} for series '{series_id}'.")
            text = resp.text.strip()
            if not text or "," not in text:
                raise RuntimeError(f"FRED returned empty or malformed CSV for '{series_id}'.")

            raw = pd.read_csv(io.StringIO(text))
            if raw.shape[1] < 2:
                raise RuntimeError(f"Unexpected FRED CSV column count for '{series_id}'.")

            date_col = raw.columns[0]
            val_col = raw.columns[1]
            df = pd.DataFrame(
                {
                    "date": pd.to_datetime(raw[date_col], errors="coerce"),
                    "value": pd.to_numeric(raw[val_col], errors="coerce"),
                }
            )
            df = df.dropna(subset=["date", "value"]).drop_duplicates(subset=["date"], keep="last")
            df = df.sort_values("date").set_index("date")
            if df.empty:
                raise RuntimeError(f"No valid numeric observations parsed from FRED for '{series_id}'.")
            return df[["value"]]
        except Exception as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(1.5 * attempt)

    raise RuntimeError(f"Failed to download FRED series '{series_id}': {last_exc}") from last_exc


def fetch_fred_series(
    name: str,
    series_id: str,
    window_years: int,
    cache_dir: Path,
    cache_ttl_hours: float = 24.0,
    end_date: date | None = None,
) -> pd.DataFrame:
    """Fetch a FRED series with incremental CSV caching and resilient cache fallback."""
    ref_end = end_date or date.today()
    # Fetch extra 18 months so YoY inflation / pct_change covers the full window_years cleanly
    req_start = date(ref_end.year - window_years - 2, ref_end.month, 1)
    cache_path = Path(cache_dir) / f"fred_{name}.csv"

    cached_df: pd.DataFrame | None = None
    if cache_path.exists():
        try:
            cached_df = _read_cache(cache_path)
        except Exception as exc:
            logger.warning("Corrupted FRED cache for '%s': %s", name, exc)
            cached_df = None

    if cached_df is not None and _is_cache_fresh(cache_path, cache_ttl_hours):
        logger.info("Using fresh FRED cache for '%s' (%s: %d rows).", name, series_id, len(cached_df))
        return cached_df

    try:
        if cached_df is not None and not cached_df.empty:
            # Refresh last 90 days to capture CPI/PCE revisions
            inc_start = max(req_start, cached_df.index.max().date() - timedelta(days=90))
            inc_df = _download_fred_csv(series_id, inc_start, ref_end)
            combined = pd.concat([cached_df, inc_df])
            combined = combined[~combined.index.duplicated(keep="last")].sort_index()
        else:
            combined = _download_fred_csv(series_id, req_start, ref_end)

        _write_cache_atomic(combined, cache_path)
        logger.info("FRED series '%s' (%s) updated: %d observations.", name, series_id, len(combined))
        return combined
    except Exception as exc:
        if cached_df is not None and not cached_df.empty:
            logger.warning(
                "Failed to fetch FRED '%s' (%s): %s. Falling back to cached data at %s.",
                name,
                series_id,
                exc,
                cache_path,
            )
            return cached_df
        raise RuntimeError(
            f"Failed to fetch FRED '{name}' ({series_id}) and no valid cache exists at {cache_path}: {exc}"
        ) from exc


def collect_all_fred(
    config: dict[str, Any],
    cache_dir: Path,
    end_date: date | None = None,
) -> dict[str, pd.DataFrame]:
    """Collect all required FRED series specified in config['fred_series']."""
    window_years = int(config["window_years"])
    ttl = float(config["cache_ttl_hours"])
    results: dict[str, pd.DataFrame] = {}

    for name, series_id in config["fred_series"].items():
        results[name] = fetch_fred_series(
            name=name,
            series_id=series_id,
            window_years=window_years,
            cache_dir=cache_dir,
            cache_ttl_hours=ttl,
            end_date=end_date,
        )
    return results
