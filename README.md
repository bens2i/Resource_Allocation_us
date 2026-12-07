# U.S. Capital Allocation, Risk & Life-Cycle FIRE Dashboard

A 100% deterministic, zero-backend JAMstack quantitative finance dashboard built for the **U.S. market**, combining up to **35 years** (1991–2026) of public **FRED** macroeconomic data and **Yahoo Finance** ETF total returns with institutional risk/efficiency metrics, multi-criterion portfolio optimization, Cholesky Monte Carlo simulations, and a browser-only **Life-Cycle FIRE Simulator**.

> **Disclaimer:** Strictly for educational and statistical purposes. Not investment, financial, or tax advice.

## Key Features

1. **Tab 1 — U.S. Macro Snapshot & Asset Comparison:**
   - Live macro KPI cards from FRED: **CPI-U (12m YoY)**, **Core PCE (12m Fed Gauge)**, **Effective Fed Funds Rate (EFFR)**, **3-Month T-Bill Yield**, **10-Year Treasury Yield (with 10Y–3M spread)**, and **Real Risk-Free Rate (Fisher)**.
   - 23 core assets spanning U.S. Equities (`SPY`, `VTI`, `MDY`, `IWM`, `QQQ`, `VYM`), International Equities (`EFA`, `EEM`), U.S. Treasuries & TIPS (`US_TBILL_3M`, `SHY`, `IEF`, `TLT`, `TIP`), Broad/Corporate Bonds (`AGG`, `LQD`, `HYG`), Federal Tax-Free Munis (`MUB`), U.S. REITs (`VNQ`), Commodities (`GLD`, `DBC`), Residential Rental Real Estate, High-Yield Savings, and Brokered CD / Private Credit.
   - Interactive trailing window slider (`12m` to `420m` / 35y), live closing `Price` column, scatter plot, searchable/sortable metrics table featuring **Omega Ratio (Ω)**, Sharpe, Sortino, Treynor (vs. S&P 500), and Modigliani M².
2. **Tab 2 — Optimal Allocation & Adaptive Efficient Frontier:**
   - Global regime toggle: **`With Real Estate`** vs. **`Without Real Estate`**.
   - Live client-side Real Estate assumptions editor (gross rental yield, appreciation, vacancy/expenses, tax rate, volatility).
   - 5 optimization criteria (**Omega Ω**, **Sharpe**, **Sortino**, **Treynor**, **Modigliani M²**) across Conservative (3.5% vol), Balanced (8.5% vol), and Aggressive (14.5% vol) targets with a **20% Private Credit cap**.
   - Practical USD dollar allocation table, adaptive Efficient Frontier, Capital Weights vs. Risk Contribution (PCR/MCR), and Historical Correlation Matrix.
3. **Tab 3 — Build Your Own Portfolio:**
   - Custom asset weight sliders, one-click copy/normalize tools, side-by-side ratio comparison, frontier plotting (`◆`), and direct integration into Tab 5 (FIRE Simulator).
4. **Tab 4 — Multivariate Monte Carlo (Cholesky):**
   - 2,000 correlated inflation-adjusted wealth paths (`P10`–`P90`), annual probability of negative real return, and convergence table across 1–20 year horizons.
5. **Tab 5 — Client-Side FIRE Simulator & Life-Cycle Spending Curve:**
   - Models retirement ruin risk, Safe Withdrawal Rate (SWR ≤ 5% ruin), Perpetual vs. Principal Drawdown income, and empirical U.S. life-cycle spending multipliers + children add-on with automatic Empty Nest trigger at age 23.
6. **Companion Educational Guide (`docs/educational.html`):**
   - Plain-English explanations of all macro indicators, efficiency ratios, tax-smart rebalancing, private credit caps, and empirical retirement research (Modigliani, Gourinchas & Parker, David Blanchett / Morningstar, U.S. BLS Consumer Expenditure Survey).

## Quick Start

```bash
pip install -r requirements.txt
python src/main.py
pytest -v
```

Open `docs/index.html` directly in your browser (supports offline `file://` mode via `docs/data.js` as well as GitHub Pages hosting).

## Automation

`.github/workflows/update_data.yml` refreshes FRED and Yahoo Finance data Monday–Friday at `21:30 UTC` (after NYSE/NASDAQ close), runs `pytest -q`, commits updated payloads, and deploys `docs/` to GitHub Pages.
