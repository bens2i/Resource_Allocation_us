# GEMINI.md — U.S. Capital Allocation, Risk & Life-Cycle FIRE Dashboard

## 1. Project Objective & Scope

### Objective
Build a 100% deterministic, static JAMstack financial analytics dashboard (zero backend cost, total browser privacy) adapted for the **U.S. market in English**, structured in 4 layers:
1. **Data Collection & 20-Year History:** Fetch and incrementally cache 20-year historical series of U.S. macroeconomic indicators via **FRED** (CPI-U, Core PCE, Effective Federal Funds Rate, 3-Month T-Bill, 10-Year Treasury Yield), U.S. & International ETFs via **Yahoo Finance** (`yfinance` `Adj Close`), and manual assets (`data/manual_assets.csv` — Residential Rental Real Estate, High-Yield Savings/MMF, Private Credit/Brokered CDs).
2. **Quantitative Analytics Engine:** Compute intrinsic, tail-risk, and efficiency metrics (Omega Ω, Sharpe, Sortino, Treynor, Modigliani M²) after U.S. effective taxes and CPI inflation (Fisher Equation); run portfolio optimization & Efficient Frontier across two regimes (**`With Real Estate`** vs. **`Without Real Estate`**) with a 20% Private Credit cap; project real wealth via multivariate **Monte Carlo (Cholesky)**; and power an interactive **FIRE & Life-Cycle Spending Curve** model.
3. **Static Web Application (`docs/`):** Export `docs/data.json` (plus `docs/data.js` offline fallback) powering a 5-tab interactive dashboard (`docs/index.html`, `docs/styles.css`, `docs/app.js`) and a companion Educational Guide (`docs/educational.html`).
4. **Automation & Deployment:** GitHub Actions workflow (`.github/workflows/update_data.yml`) scheduled after NYSE/NASDAQ close (`30 21 * * 1-5` UTC) to refresh market data, run `pytest`, commit updated payloads, and deploy to GitHub Pages.

### Out of Scope
- Any runtime AI/LLM APIs or SDKs (`google-genai`, `openai`, `anthropic`, `langchain`, etc.). Everything runs via deterministic mathematics.
- Dynamic backends, external databases, or transmitting personal user data to servers.
- Individual tax-lot brokerage accounting (uses configurable effective federal tax rates: 15% LTCG/Qualified Dividends, 22% Ordinary Income, 0% Tax-Exempt Municipal Bonds).

### Objective Success Criteria
1. Run `python src/main.py` cleanly, updating `data/cache/`, `output/metrics_summary.csv`, `docs/data.json`, and `docs/data.js`.
2. Open `docs/index.html` with all 5 interactive tabs working (`With Real Estate` / `Without Real Estate` toggle, editable real estate assumptions, custom portfolio builder, Monte Carlo, and real-time client-side FIRE simulator).
3. Pass 100% of `pytest` unit and validation tests with 0 failures.
4. Finish with a clean local `git commit`.

---

## 2. Tech Stack & Guardrails

- **Python 3.12+:** `pandas`, `numpy`, `scipy`, `requests`, `yfinance`, `pyyaml`, `pytest`.
- **Frontend (`docs/`):** Vanilla HTML5, responsive CSS3 (mobile-first), ES6+ JavaScript, `Plotly.js` via CDN (no Node/React build step).
- **Analytics:** Privacy-first GoatCounter (`https://bens2i.goatcounter.com/count`) in `docs/index.html` and `docs/educational.html`.
- **Cross-Platform:** Use `pathlib.Path` everywhere for Windows (PowerShell) and Linux (GitHub Actions Ubuntu) compatibility.

---

## 3. Asset Classes (Closed List) & U.S. Tax Assumptions

Allowed values for `asset_class`:
- `US_TREASURY` (22% federal ordinary income; state-tax-exempt)
- `MUNI_BOND` (0% federal tax-exempt)
- `PRIVATE_CREDIT` (22% federal ordinary income; **capped at 20% total** in optimizer)
- `US_EQUITY_ETF` (15% long-term capital gains / qualified dividends)
- `INTL_EQUITY_ETF` (15% long-term capital gains / qualified dividends)
- `REIT` (22% ordinary REIT dividend income)
- `COMMODITIES` (22% marginal rate; collectibles capped at 28%)
- `REAL_ESTATE` (15% effective rate after depreciation / LTCG)
- `INDIVIDUAL_STOCK` (excluded from auto-optimizer to avoid idiosyncratic risk)

---

## 4. Mandatory Formulas & Life-Cycle FIRE Rules

- **Fisher Real Return:** `real_return_aa = ((1 + net_return_aa) / (1 + cpi_aa)) - 1`
- **Risk-Free Benchmark:** 3-Month U.S. T-Bill (`DTB3`) net of 22% federal tax.
- **Market Benchmark:** S&P 500 (`SPY`) for Beta, Treynor Ratio, and Modigliani M².
- **Risk Score (0–100):** `40% Vol + 25% Max DD + 20% CVaR 95% + 15% Illiquidity (min(liquidity_days / 180, 1.0))`
- **Life-Cycle Spending Multipliers:**
  - `< 35` (Building): `0.75×`
  - `35–54` (Peak Earning & Family): `1.00×`
  - `55–69` (Active Retirement / Go-Go): `0.80×`
  - `70–79` (Relaxed Retirement / Slow-Go): `0.70×`
  - `≥ 80` (Longevity & Healthcare / No-Go): `0.85×`
- **Children Add-on & Empty Nest Trigger (Age 23):**
  - `0` children: `+0%`; `1` child: `+25%`; `2` children: `+45%`; `3+` children: `+60%` while youngest child age `< 23`; drops to `0%` automatically at age `23`.
