"""Nominal, after-tax (net), and real (Fisher Equation) return calculations & macro summary."""

from __future__ import annotations

import numpy as np
import pandas as pd


def annualize_return(r_monthly: pd.Series | np.ndarray) -> float:
    """Compute compounded annualized growth rate (CAGR) from monthly returns."""
    arr = np.asarray(r_monthly, dtype=float)
    if arr.size == 0:
        raise ValueError("Empty return series for annualization.")
    if not np.isfinite(arr).all():
        raise ValueError("Return series contains NaN or Inf.")
    growth = float(np.prod(1.0 + arr))
    if growth <= 0.0:
        return -1.0
    return float(growth ** (12.0 / arr.size) - 1.0)


def compute_net_annual_return(nominal_return_aa: float, tax_rate: float) -> float:
    """Apply effective federal tax rate to positive annualized returns."""
    if not (0.0 <= tax_rate <= 1.0):
        raise ValueError(f"Invalid tax_rate: {tax_rate}")
    if nominal_return_aa <= 0.0 or tax_rate == 0.0:
        return float(nominal_return_aa)
    return float(nominal_return_aa * (1.0 - tax_rate))


def compute_net_monthly_returns(
    r_monthly_nominal: pd.Series,
    tax_rate: float,
) -> pd.Series:
    """Derive after-tax monthly return series preserving exact annualization identity.

    Ensures annualize_return(r_monthly_net) == compute_net_annual_return(r_nom_aa, tax_rate)
    without distorting monthly volatility with phantom tax-drag on unrealized swings.
    """
    if not (0.0 <= tax_rate <= 1.0):
        raise ValueError(f"Invalid tax_rate: {tax_rate}")
    s = r_monthly_nominal.astype(float).copy()
    if tax_rate == 0.0 or s.empty:
        return s

    r_nom_aa = annualize_return(s)
    r_net_aa = compute_net_annual_return(r_nom_aa, tax_rate)
    if r_nom_aa <= 0.0 or abs(r_nom_aa - r_net_aa) < 1e-15:
        return s

    drag_factor = ((1.0 + r_nom_aa) / (1.0 + r_net_aa)) ** (1.0 / 12.0)
    net = (1.0 + s) / drag_factor - 1.0
    net.name = s.name
    return net


def compute_real_return_fisher(net_return_aa: float, cpi_aa: float) -> float:
    """Fisher Equation: ((1 + net_return_aa) / (1 + cpi_aa)) - 1."""
    if 1.0 + cpi_aa <= 0.0:
        raise ValueError(f"Invalid annualized CPI for Fisher equation: {cpi_aa}")
    return float(((1.0 + net_return_aa) / (1.0 + cpi_aa)) - 1.0)


def compute_monthly_real_returns(
    r_monthly_net: pd.Series,
    cpi_monthly: pd.Series,
) -> pd.Series:
    """Monthly real return via Fisher Equation: (1 + r_net_m) / (1 + cpi_m) - 1."""
    common = r_monthly_net.index.intersection(cpi_monthly.index)
    if len(common) == 0:
        raise ValueError("No overlapping dates between net returns and monthly CPI.")
    res = (1.0 + r_monthly_net.loc[common].astype(float)) / (
        1.0 + cpi_monthly.loc[common].astype(float)
    ) - 1.0
    res.name = r_monthly_net.name
    return res


def compute_macro_summary(
    macro_monthly: pd.DataFrame,
    risk_free_tax_rate: float = 0.22,
    fred_data: dict[str, pd.DataFrame] | None = None,
) -> dict[str, float | int | str]:
    """Compute live U.S. macro indicators, 12-month trailing metrics, and full-window averages."""
    if macro_monthly.empty:
        raise ValueError("macro_monthly is empty.")

    tail12 = macro_monthly.iloc[-12:] if len(macro_monthly) >= 12 else macro_monthly
    cpi_12m = float(np.prod(1.0 + tail12["cpi"].to_numpy(dtype=float)) - 1.0)
    core_pce_12m = float(np.prod(1.0 + tail12["core_pce"].to_numpy(dtype=float)) - 1.0)
    fed_funds_12m = float(np.prod(1.0 + tail12["fed_funds"].to_numpy(dtype=float)) - 1.0)
    tbill_3m_12m = float(np.prod(1.0 + tail12["tbill_3m"].to_numpy(dtype=float)) - 1.0)

    fed_funds_current_aa = fed_funds_12m
    fed_funds_ref_date = str(macro_monthly.index[-1].date())
    tbill_3m_current_aa = tbill_3m_12m
    tbill_3m_ref_date = str(macro_monthly.index[-1].date())
    treasury_10y_current_aa = float(macro_monthly["treasury_10y_yield"].iloc[-1])
    treasury_10y_ref_date = str(macro_monthly.index[-1].date())

    if fred_data:
        if "fed_funds" in fred_data and not fred_data["fed_funds"].empty:
            s_ff = fred_data["fed_funds"]["value"].astype(float).sort_index()
            fed_funds_current_aa = float(s_ff.iloc[-1]) / 100.0
            fed_funds_ref_date = str(s_ff.index[-1].date())
        if "tbill_3m" in fred_data and not fred_data["tbill_3m"].empty:
            s_tb = fred_data["tbill_3m"]["value"].astype(float).sort_index()
            tbill_3m_current_aa = float(s_tb.iloc[-1]) / 100.0
            tbill_3m_ref_date = str(s_tb.index[-1].date())
        if "treasury_10y" in fred_data and not fred_data["treasury_10y"].empty:
            s_10y = fred_data["treasury_10y"]["value"].astype(float).sort_index()
            treasury_10y_current_aa = float(s_10y.iloc[-1]) / 100.0
            treasury_10y_ref_date = str(s_10y.index[-1].date())

    real_rate_12m = compute_real_return_fisher(tbill_3m_current_aa, cpi_12m)
    yield_spread_10y_3m = float(treasury_10y_current_aa - tbill_3m_current_aa)

    cpi_aa = annualize_return(macro_monthly["cpi"])
    core_pce_aa = annualize_return(macro_monthly["core_pce"])
    fed_funds_aa = annualize_return(macro_monthly["fed_funds"])
    tbill_3m_aa = annualize_return(macro_monthly["tbill_3m"])
    tbill_3m_net_aa = compute_net_annual_return(tbill_3m_aa, risk_free_tax_rate)
    tbill_3m_real_net_aa = compute_real_return_fisher(tbill_3m_net_aa, cpi_aa)

    return {
        "cpi_12m": cpi_12m,
        "core_pce_12m": core_pce_12m,
        "fed_funds_current_aa": fed_funds_current_aa,
        "fed_funds_ref_date": fed_funds_ref_date,
        "fed_funds_12m": fed_funds_12m,
        "tbill_3m_current_aa": tbill_3m_current_aa,
        "tbill_3m_ref_date": tbill_3m_ref_date,
        "tbill_3m_12m": tbill_3m_12m,
        "treasury_10y_current_aa": treasury_10y_current_aa,
        "treasury_10y_ref_date": treasury_10y_ref_date,
        "yield_spread_10y_3m": yield_spread_10y_3m,
        "real_rate_12m": real_rate_12m,
        "cpi_aa": cpi_aa,
        "core_pce_aa": core_pce_aa,
        "fed_funds_aa": fed_funds_aa,
        "tbill_3m_aa": tbill_3m_aa,
        "tbill_3m_net_aa": tbill_3m_net_aa,
        "tbill_3m_real_net_aa": tbill_3m_real_net_aa,
        "start_date": str(macro_monthly.index[0].date()),
        "end_date": str(macro_monthly.index[-1].date()),
        "macro_months": int(len(macro_monthly)),
    }
