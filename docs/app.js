/* 100% Deterministic Client-Side Engine: Historical Window, Plotly Charts, Portfolio Builder & FIRE Simulator */
(() => {
  "use strict";

  const STATE = {
    data: null,
    originalDataSnapshot: null,
    activeTab: "tab-1",
    regime: "with_real_estate",
    monthsWindow: 240,
    assetScope: "ALL",
    searchQuery: "",
    optIndex: "omega", // omega | sharpe | sortino | treynor | modigliani
    area2Port: "balanced",
    recipeAmount: 100000,
    customWeights: {},
    reCustomActive: false,
    area3Port: "balanced",
    mcInitialCapital: 100000,
    sortCol: "real_return_aa",
    sortAsc: false,
    fireRegime: "lifecycle",
  };

  const PORT_LABELS = {
    conservative: "Conservative (Target Vol 3.8%)",
    balanced: "Balanced (Target Vol 8.8%)",
    aggressive: "Aggressive (Target Vol 14.8%)",
  };

  const PORT_DESCRIPTIONS = {
    conservative: "Low drawdown profile (~3.8% p.a. vol) — inflation-beating preservation anchored in U.S. Treasuries, Munis & defensive assets.",
    balanced: "Balanced real growth (~8.8% p.a. vol) — blends U.S. & Int'l equities with Treasuries, Gold, and real assets.",
    aggressive: "Long-term compounding (~14.8% p.a. vol) — equity-heavy growth allocation built for 10–20+ year horizons.",
  };

  const CLASS_COLORS = {
    US_TREASURY: "#0284c7",
    CORPORATE_BOND: "#0ea5e9",
    MUNI_BOND: "#0d9488",
    PRIVATE_CREDIT: "#059669",
    US_EQUITY_ETF: "#2563eb",
    INTL_EQUITY_ETF: "#7c3aed",
    REIT: "#db2777",
    COMMODITIES: "#ca8a04",
    REAL_ESTATE: "#d97706",
    INDIVIDUAL_STOCK: "#dc2626",
  };

  const CLASS_ROLE = {
    US_TREASURY: "Sovereign Safety / Duration & Inflation Hedge",
    CORPORATE_BOND: "Broad / Corporate Fixed Income Yield",
    MUNI_BOND: "Federal Tax-Free Fixed Income",
    PRIVATE_CREDIT: "Cash / Bank Credit & Short Yield",
    US_EQUITY_ETF: "Core U.S. Equity Growth",
    INTL_EQUITY_ETF: "Global Geographic Diversification",
    REIT: "Listed Real Estate / Dividend Income",
    COMMODITIES: "Store of Value / Inflation & Macro Hedge",
    REAL_ESTATE: "Physical Real Asset / Rental Cash Flow",
    INDIVIDUAL_STOCK: "Single-Company Equity",
  };

  function getPlotlyConfig() {
    return { responsive: true, displayModeBar: window.innerWidth > 768 };
  }

  function adjustAxisForMobile(axis) {
    if (!axis) return axis;
    const next = {
      ...axis,
      tickfont: { ...(axis.tickfont || {}), size: 11 },
      automargin: true,
    };
    if (typeof axis.title === "string") {
      next.title = { text: axis.title, font: { size: 11 } };
    } else if (axis.title && typeof axis.title === "object") {
      next.title = { ...axis.title, font: { ...(axis.title.font || {}), size: 11 } };
    }
    return next;
  }

  function getResponsivePlotlyLayout(baseLayout) {
    if (window.innerWidth > 768) {
      return baseLayout;
    }

    const mobileLayout = {
      ...baseLayout,
      font: { ...(baseLayout.font || {}), size: 11 },
      margin: { l: 46, r: 12, t: 40, b: 70 },
      legend: {
        ...(baseLayout.legend || {}),
        orientation: "h",
        y: -0.25,
        x: 0,
        font: { size: 11 },
      },
    };

    if (typeof baseLayout.title === "string") {
      mobileLayout.title = { text: baseLayout.title, font: { size: 14 } };
    } else if (baseLayout.title && typeof baseLayout.title === "object") {
      mobileLayout.title = {
        ...baseLayout.title,
        font: { ...(baseLayout.title.font || {}), size: 14 },
      };
    }

    if (baseLayout.xaxis) mobileLayout.xaxis = adjustAxisForMobile(baseLayout.xaxis);
    if (baseLayout.yaxis) mobileLayout.yaxis = adjustAxisForMobile(baseLayout.yaxis);
    if (baseLayout.yaxis2) mobileLayout.yaxis2 = adjustAxisForMobile(baseLayout.yaxis2);

    return mobileLayout;
  }

  // U.S. English Formatters
  const fmtPct = (v, dec = 2) =>
    `${(Number(v) * 100).toLocaleString("en-US", {
      minimumFractionDigits: dec,
      maximumFractionDigits: dec,
    })}%`;

  const fmtNum = (v, dec = 2) =>
    Number(v).toLocaleString("en-US", {
      minimumFractionDigits: dec,
      maximumFractionDigits: dec,
    });

  const fmtUSD = (v) =>
    Number(v).toLocaleString("en-US", {
      style: "currency",
      currency: "USD",
      maximumFractionDigits: 0,
    });

  const fmtPriceUSD = (v) =>
    Number(v).toLocaleString("en-US", {
      style: "currency",
      currency: "USD",
      minimumFractionDigits: 2,
      maximumFractionDigits: 2,
    });

  const fmtDateUS = (isoStr) => {
    if (!isoStr || typeof isoStr !== "string") return "";
    const parts = isoStr.slice(0, 10).split("-");
    if (parts.length !== 3) return isoStr;
    return `${parts[1]}/${parts[2]}/${parts[0]}`;
  };

  const fmtWindowText = (m) => {
    const yrs = m / 12;
    const yrsText = Number.isInteger(yrs)
      ? `${yrs} ${yrs === 1 ? "year" : "years"}`
      : `${yrs.toFixed(1)} years`;
    return `${m} months (${yrsText})`;
  };

  // Deterministic PRNG (Mulberry32) + Box-Muller
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function generateGaussianMatrix(nSim, nSteps, seed = 42) {
    const rng = mulberry32(seed);
    const total = nSim * nSteps;
    const out = new Float64Array(total);
    for (let i = 0; i < total; i += 2) {
      let u1 = rng();
      let u2 = rng();
      if (u1 < 1e-12) u1 = 1e-12;
      const r = Math.sqrt(-2.0 * Math.log(u1));
      const theta = 2.0 * Math.PI * u2;
      out[i] = r * Math.cos(theta);
      if (i + 1 < total) out[i + 1] = r * Math.sin(theta);
    }
    return out;
  }

  function percentileSorted(sortedArr, p) {
    const n = sortedArr.length;
    if (n === 0) return 0;
    const idx = (p / 100) * (n - 1);
    const lo = Math.floor(idx);
    const hi = Math.ceil(idx);
    if (lo === hi) return sortedArr[lo];
    return sortedArr[lo] + (sortedArr[hi] - sortedArr[lo]) * (idx - lo);
  }

  // ---------------------------------------------------------------------------
  // Client-Side Window Metric Recalculation (exact mirror of risk.py/returns.py)
  // ---------------------------------------------------------------------------
  function annualizeArr(arr) {
    if (!arr.length) return 0;
    let prod = 1.0;
    for (let i = 0; i < arr.length; i++) prod *= 1.0 + arr[i];
    if (prod <= 0) return -1.0;
    return Math.pow(prod, 12.0 / arr.length) - 1.0;
  }

  function netAnnual(rNomAa, taxRate) {
    if (rNomAa <= 0 || taxRate <= 0) return rNomAa;
    return rNomAa * (1.0 - taxRate);
  }

  function netMonthlySeries(arr, taxRate) {
    if (taxRate <= 0 || !arr.length) return arr.slice();
    const rNomAa = annualizeArr(arr);
    const rNetAa = netAnnual(rNomAa, taxRate);
    if (rNomAa <= 0 || Math.abs(rNomAa - rNetAa) < 1e-15) return arr.slice();
    const drag = Math.pow((1.0 + rNomAa) / (1.0 + rNetAa), 1.0 / 12.0);
    return arr.map((r) => (1.0 + r) / drag - 1.0);
  }

  function stdSample(arr) {
    const n = arr.length;
    if (n < 2) return 0;
    let sum = 0;
    for (let i = 0; i < n; i++) sum += arr[i];
    const mean = sum / n;
    let sq = 0;
    for (let i = 0; i < n; i++) {
      const d = arr[i] - mean;
      sq += d * d;
    }
    return Math.sqrt(sq / (n - 1));
  }

  function computeOmegaArr(rArr, thrArr, maxCap = 10.0) {
    if (!rArr.length) return 0;
    let gains = 0;
    let losses = 0;
    for (let i = 0; i < rArr.length; i++) {
      const diff = rArr[i] - thrArr[i];
      if (diff > 0) gains += diff;
      else losses += -diff;
    }
    if (losses <= 1e-12) return gains > 1e-12 ? maxCap : 1.0;
    return Math.min(gains / losses, maxCap);
  }

  function computeBetaArr(rArr, bArr) {
    const n = rArr.length;
    if (n < 2 || n !== bArr.length) return 0;
    let mr = 0;
    let mb = 0;
    for (let i = 0; i < n; i++) {
      mr += rArr[i];
      mb += bArr[i];
    }
    mr /= n;
    mb /= n;
    let cov = 0;
    let varB = 0;
    for (let i = 0; i < n; i++) {
      const db = bArr[i] - mb;
      cov += (rArr[i] - mr) * db;
      varB += db * db;
    }
    if (varB <= 1e-12) return 0;
    return cov / varB;
  }

  function computeWindowAssetsMetrics(monthsWindow) {
    const sm = STATE.data.monthly_series;
    const baseAssets = STATE.data.assets;
    const rfTax = Number(STATE.data.metadata?.risk_free_tax_rate ?? 0.22);
    const benchId = STATE.data.metadata?.benchmark_asset_id || "SPY";

    const filteredBase =
      STATE.regime === "without_real_estate"
        ? baseAssets.filter((a) => a.asset_class !== "REAL_ESTATE")
        : baseAssets;

    if (!sm || !sm.dates || !sm.dates.length) {
      return filteredBase;
    }

    const totalLen = sm.dates.length;
    const win = Math.min(Math.max(12, monthsWindow), totalLen);
    const startIdx = totalLen - win;
    const rfSliceAll = sm.tbill_3m.slice(startIdx);
    const cpiSliceAll = sm.cpi.slice(startIdx);
    const benchRawAll = sm.assets[benchId] ? sm.assets[benchId].slice(startIdx) : null;

    const rows = filteredBase.map((base) => {
      const rawSeries = sm.assets[base.asset_id];
      if (!rawSeries) return base;

      const rNom = [];
      const rfM = [];
      const cpiM = [];
      const benchAligned = [];
      const rForBeta = [];
      for (let i = 0; i < win; i++) {
        const val = rawSeries[startIdx + i];
        if (val !== null && val !== undefined && Number.isFinite(val)) {
          rNom.push(val);
          rfM.push(rfSliceAll[i]);
          cpiM.push(cpiSliceAll[i]);
          if (benchRawAll && benchRawAll[i] !== null && benchRawAll[i] !== undefined && Number.isFinite(benchRawAll[i])) {
            rForBeta.push(val);
            benchAligned.push(benchRawAll[i]);
          }
        }
      }
      if (rNom.length < 2) return base;

      const taxRate = Number(base.tax_rate ?? 0.15);
      const rNet = netMonthlySeries(rNom, taxRate);
      const rfNetM = netMonthlySeries(rfM, rfTax);

      const retNomAa = annualizeArr(rNom);
      const retNetAa = netAnnual(retNomAa, taxRate);
      const cpiAa = annualizeArr(cpiM);
      const retRealAa = (1.0 + retNetAa) / (1.0 + cpiAa) - 1.0;

      const rfAa = annualizeArr(rfM);
      const rfNetAa = netAnnual(rfAa, rfTax);

      const volAa = stdSample(rNom) * Math.sqrt(12.0);

      let ddSqSum = 0;
      for (let i = 0; i < rNet.length; i++) {
        const diff = Math.min(rNet[i] - rfNetM[i], 0.0);
        ddSqSum += diff * diff;
      }
      const downsideAa = Math.sqrt(ddSqSum / rNet.length) * Math.sqrt(12.0);

      let wealth = 1.0;
      let peak = 1.0;
      let maxDd = 0.0;
      let maxRun = 0;
      let curRun = 0;
      for (let i = 0; i < rNom.length; i++) {
        wealth *= 1.0 + rNom[i];
        if (wealth > peak) peak = wealth;
        const dd = wealth / peak - 1.0;
        if (dd < maxDd) maxDd = dd;
        if (wealth < peak - 1e-12) {
          curRun += 1;
          if (curRun > maxRun) maxRun = curRun;
        } else {
          curRun = 0;
        }
      }

      const sorted = rNom.slice().sort((a, b) => a - b);
      const var95 = percentileSorted(sorted, 5);
      let tailSum = 0;
      let tailCount = 0;
      for (let i = 0; i < sorted.length; i++) {
        if (sorted[i] <= var95) {
          tailSum += sorted[i];
          tailCount += 1;
        }
      }
      const cvar95 = tailCount > 0 ? tailSum / tailCount : var95;

      let belowCpi = 0;
      for (let i = 0; i < rNet.length; i++) {
        if (rNet[i] < cpiM[i]) belowCpi += 1;
      }
      const inflRisk = belowCpi / rNet.length;

      const sharpe = volAa > 1e-12 ? (retNetAa - rfNetAa) / volAa : 0.0;
      const sortino = downsideAa > 1e-12 ? (retNetAa - rfNetAa) / downsideAa : 0.0;
      const omega = computeOmegaArr(rNet, rfNetM);
      const beta = computeBetaArr(rForBeta, benchAligned);
      const benchVolAa = benchAligned.length >= 2 ? stdSample(benchAligned) * Math.sqrt(12.0) : 0.0;
      const treynor = Math.abs(beta) >= 0.05 ? (retNetAa - rfNetAa) / beta : 0.0;
      const modiglianiM2 = rfNetAa + sharpe * benchVolAa;

      return {
        ...base,
        months_history: rNom.length,
        nominal_return_aa: retNomAa,
        net_return_aa: retNetAa,
        real_return_aa: retRealAa,
        volatility_aa: volAa,
        downside_deviation_aa: downsideAa,
        max_drawdown: maxDd,
        recovery_months: maxRun,
        var_95_monthly: var95,
        cvar_95_monthly: cvar95,
        inflation_risk_pct: inflRisk,
        omega_ratio: omega,
        sharpe_ratio: sharpe,
        sortino_ratio: sortino,
        beta_sp500: beta,
        treynor_ratio: treynor,
        modigliani_m2: modiglianiM2,
      };
    });

    const maxVol = Math.max(...rows.map((r) => r.volatility_aa), 0);
    const maxDd = Math.max(...rows.map((r) => Math.abs(r.max_drawdown)), 0);
    const maxNegCvar = Math.max(...rows.map((r) => Math.max(0, -r.cvar_95_monthly)), 0);

    rows.forEach((r) => {
      const volNorm = maxVol > 1e-12 ? r.volatility_aa / maxVol : 0;
      const ddNorm = maxDd > 1e-12 ? Math.abs(r.max_drawdown) / maxDd : 0;
      const cvarNorm = maxNegCvar > 1e-12 ? Math.max(0, -r.cvar_95_monthly) / maxNegCvar : 0;
      const iliqPen = Math.min(r.liquidity_days / 180.0, 1.0);
      r.risk_score_0_100 = Math.min(
        100,
        Math.max(0, 100 * (0.4 * volNorm + 0.25 * ddNorm + 0.2 * cvarNorm + 0.15 * iliqPen))
      );
    });

    return rows;
  }

  // Exact Life-Cycle FIRE Spending Rules
  function stageFactor(age) {
    if (age < 35) return 0.75;
    if (age <= 54) return 1.0;
    if (age <= 69) return 0.8;
    if (age <= 79) return 0.7;
    return 0.85;
  }

  function childrenAddon(age, currentAge, numChildren, youngestAge) {
    if (numChildren <= 0) return 0.0;
    const youngestInYear = youngestAge + (age - currentAge);
    if (youngestInYear >= 23) return 0.0;
    if (numChildren === 1) return 0.25;
    if (numChildren === 2) return 0.45;
    return 0.6;
  }

  function monthlyRealSpending(baseSpend, age, currentAge, numChildren, youngestAge, regime) {
    if (regime === "fixed") return baseSpend;
    return baseSpend * stageFactor(age) * (1 + childrenAddon(age, currentAge, numChildren, youngestAge));
  }

  async function loadDashboardData() {
    try {
      const resp = await fetch("./data.json", { cache: "no-store" });
      if (resp.ok) return await resp.json();
    } catch (_) {
      // Fallback for direct file:// opening
    }
    if (window.__DASHBOARD_DATA__) return window.__DASHBOARD_DATA__;
    throw new Error(
      "Could not load docs/data.json. Run `python src/main.py` or serve the docs/ folder via HTTP."
    );
  }

  function getActiveRegimeData() {
    return STATE.data.regimes[STATE.regime];
  }

  function getActiveOptBundle() {
    const reg = getActiveRegimeData();
    const map = reg.optimizations_by_index || {};
    if (map[STATE.optIndex]) return map[STATE.optIndex];
    return {
      index: "omega",
      title: "Omega Ratio (Ω)",
      when_to_use: "Default criterion: evaluates the full empirical return distribution (skewness and crash tails).",
      portfolios: reg.portfolios,
    };
  }

  function getActivePortfolios() {
    return getActiveOptBundle().portfolios;
  }

  function formatSelectedIndexBadge(cart) {
    const idx = STATE.optIndex;
    if (idx === "sharpe") return `Sharpe ${fmtNum(cart.sharpe_ratio)}`;
    if (idx === "sortino") return `Sortino ${fmtNum(cart.sortino_ratio)}`;
    if (idx === "treynor") return `Treynor ${fmtNum(cart.treynor_ratio ?? 0)}`;
    if (idx === "modigliani") return `M² ${fmtPct(cart.modigliani_m2 ?? 0)}`;
    return `Omega (Ω) ${fmtNum(cart.omega_ratio ?? 1, 2)}`;
  }

  function updateRegimeBadges() {
    const label =
      STATE.regime === "with_real_estate"
        ? "Regime: With Real Estate"
        : "Regime: Without Real Estate";
    document.querySelectorAll("[data-regime-badge]").forEach((el) => {
      el.textContent = label;
    });
  }

  // ---------------------------------------------------------------------------
  // TAB 1: Macro Overview & Assets
  // ---------------------------------------------------------------------------
  function renderMacroCards() {
    const m = STATE.data.macro;
    const meta = STATE.data.metadata;
    const winYears = meta.window_years || 20;
    document.getElementById("meta-subtitle").textContent =
      `Up to ${winYears}-year U.S. historical dataset (${fmtDateUS(meta.macro_start_date)} to ${fmtDateUS(meta.macro_end_date)} • ${meta.macro_months} months) • Last updated: ${fmtDateUS(meta.updated_at)}`;

    const ffCurrent = m.fed_funds_current_aa ?? m.fed_funds_12m;
    const tbCurrent = m.tbill_3m_current_aa ?? m.tbill_3m_12m;
    const t10Current = m.treasury_10y_current_aa ?? 0;
    const spread = m.yield_spread_10y_3m ?? (t10Current - tbCurrent);

    const ffRef = m.fed_funds_ref_date ? `As of ${fmtDateUS(m.fed_funds_ref_date)}` : "Latest";
    const tbRef = m.tbill_3m_ref_date ? `As of ${fmtDateUS(m.tbill_3m_ref_date)}` : "Latest";
    const t10Ref = m.treasury_10y_ref_date ? `As of ${fmtDateUS(m.treasury_10y_ref_date)}` : "Latest";

    const cards = [
      {
        label: "U.S. CPI (12m YoY)",
        val: fmtPct(m.cpi_12m),
        sub: `${winYears}y Avg: ${fmtPct(m.cpi_aa)} p.a.`,
      },
      {
        label: "Core PCE (12m Fed)",
        val: fmtPct(m.core_pce_12m),
        sub: `${winYears}y Avg: ${fmtPct(m.core_pce_aa)} p.a.`,
      },
      {
        label: "Fed Funds Rate (EFFR)",
        val: fmtPct(ffCurrent),
        sub: `${ffRef} • 12m Comp.: ${fmtPct(m.fed_funds_12m)}`,
      },
      {
        label: "3-Month T-Bill Yield",
        val: fmtPct(tbCurrent),
        sub: `${tbRef} • Risk-Free Benchmark`,
      },
      {
        label: "10-Year Treasury Yield",
        val: fmtPct(t10Current),
        sub: `${t10Ref} • 10Y–3M: ${spread >= 0 ? "+" : ""}${fmtPct(spread)}`,
      },
      {
        label: "Real Risk-Free Rate",
        val: fmtPct(m.real_rate_12m),
        sub: "3M T-Bill adjusted for 12m CPI (Fisher)",
        cls: "kpi-accent",
      },
    ];

    document.getElementById("macro-cards").innerHTML = cards
      .map(
        (c) => `
        <div class="kpi-card ${c.cls || ""}">
          <div class="kpi-label">${c.label}</div>
          <div class="kpi-value">${c.val}</div>
          <div class="kpi-sub">${c.sub}</div>
        </div>`
      )
      .join("");
  }

  // ---------------------------------------------------------------------------
  // Client-Side Real Estate Assumptions Recalculation (Tab 1 + Tab 2 + FIRE)
  // ---------------------------------------------------------------------------
  function solveTargetVolJS(muAnn, covAnn, targetVol, privIdx, privCap, maxSingle) {
    const n = muAnn.length;
    const cap = Math.max(maxSingle, 1 / n + 1e-6);

    function projectConstraints(wIn) {
      const w = wIn.slice();
      for (let iter = 0; iter < 12; iter++) {
        for (let i = 0; i < n; i++) w[i] = Math.min(cap, Math.max(0, w[i]));
        let privSum = 0;
        for (let k = 0; k < privIdx.length; k++) privSum += w[privIdx[k]];
        if (privSum > privCap && privSum > 1e-12) {
          const ratio = privCap / privSum;
          for (let k = 0; k < privIdx.length; k++) w[privIdx[k]] *= ratio;
        }
        let s = 0;
        for (let i = 0; i < n; i++) s += w[i];
        if (s <= 1e-12) {
          for (let i = 0; i < n; i++) w[i] = 1 / n;
        } else {
          const diff = 1.0 - s;
          const free = [];
          for (let i = 0; i < n; i++) {
            const isPriv = privIdx.includes(i);
            if (diff > 0) {
              if (w[i] < cap - 1e-9 && (!isPriv || privSum < privCap - 1e-9)) free.push(i);
            } else {
              if (w[i] > 1e-9) free.push(i);
            }
          }
          if (free.length > 0) {
            const delta = diff / free.length;
            for (let k = 0; k < free.length; k++) w[free[k]] += delta;
          } else {
            for (let i = 0; i < n; i++) w[i] /= s;
          }
        }
      }
      let s = 0;
      for (let i = 0; i < n; i++) {
        if (w[i] < 1e-5) w[i] = 0;
        s += w[i];
      }
      for (let i = 0; i < n; i++) w[i] = s > 0 ? w[i] / s : 1 / n;
      return w;
    }

    function portStats(w) {
      let r = 0;
      for (let i = 0; i < n; i++) r += w[i] * muAnn[i];
      let v2 = 0;
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) v2 += w[i] * covAnn[i][j] * w[j];
      }
      return { ret: r, vol: Math.sqrt(Math.max(v2, 0)) };
    }

    let wMin = projectConstraints(new Array(n).fill(1 / n));
    for (let step = 0; step < 180; step++) {
      const grad = new Array(n).fill(0);
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) grad[i] += 2 * covAnn[i][j] * wMin[j];
      }
      const lr = 0.25 / (1 + step * 0.03);
      wMin = projectConstraints(wMin.map((wi, i) => wi - lr * grad[i]));
    }

    let bestW = wMin.slice();
    let bestRet = portStats(wMin).ret;
    const lambdas = [0.2, 0.6, 1.5, 4.0, 12.0, 35.0, 100.0];

    for (let li = 0; li < lambdas.length; li++) {
      const lam = lambdas[li];
      let w = wMin.slice();
      for (let step = 0; step < 260; step++) {
        const grad = new Array(n).fill(0);
        for (let i = 0; i < n; i++) {
          let covWi = 0;
          for (let j = 0; j < n; j++) covWi += covAnn[i][j] * w[j];
          grad[i] = muAnn[i] - lam * covWi;
        }
        const lr = 0.35 / (1 + step * 0.025);
        w = projectConstraints(w.map((wi, i) => wi + lr * grad[i]));
      }
      const st = portStats(w);
      if (st.vol <= targetVol + 0.0015) {
        if (st.ret > bestRet) {
          bestRet = st.ret;
          bestW = w.slice();
        }
      } else {
        let lo = 0;
        let hi = 1;
        for (let b = 0; b < 18; b++) {
          const mid = 0.5 * (lo + hi);
          const wm = wMin.map((v, i) => (1 - mid) * v + mid * w[i]);
          if (portStats(wm).vol <= targetVol) lo = mid;
          else hi = mid;
        }
        const wEdge = projectConstraints(wMin.map((v, i) => (1 - lo) * v + lo * w[i]));
        const stEdge = portStats(wEdge);
        if (stEdge.vol <= targetVol + 0.002 && stEdge.ret > bestRet) {
          bestRet = stEdge.ret;
          bestW = wEdge;
        }
      }
    }
    return bestW;
  }

  function applyRealEstateInputsClientSide(isReset = false) {
    const def = STATE.originalDataSnapshot.real_estate_defaults || {
      asset_id: "RESIDENTIAL_REAL_ESTATE",
      gross_rental_yield: 0.06,
      estimated_appreciation: 0.035,
      vacancy_and_costs: 0.025,
      estimated_volatility: 0.08,
      tax_rate: 0.15,
    };
    const reId = def.asset_id || "RESIDENTIAL_REAL_ESTATE";

    if (isReset) {
      document.getElementById("re-yield").value = (def.gross_rental_yield * 100).toFixed(1);
      document.getElementById("re-appreciation").value = (def.estimated_appreciation * 100).toFixed(1);
      document.getElementById("re-vacancy").value = (def.vacancy_and_costs * 100).toFixed(1);
      document.getElementById("re-tax").value = (def.tax_rate * 100).toFixed(1);
      document.getElementById("re-vol").value = (def.estimated_volatility * 100).toFixed(1);
      STATE.data = JSON.parse(JSON.stringify(STATE.originalDataSnapshot));
      STATE.reCustomActive = false;
      updateRealEstateSummaryBanner();
      renderAllAreas();
      return;
    }

    const yieldAa = Math.max(0, (parseFloat(document.getElementById("re-yield").value) || 0) / 100);
    const appAa = (parseFloat(document.getElementById("re-appreciation").value) || 0) / 100;
    const vacAa = Math.max(0, (parseFloat(document.getElementById("re-vacancy").value) || 0) / 100);
    const taxRate = Math.min(1, Math.max(0, (parseFloat(document.getElementById("re-tax").value) || 0) / 100));
    const volAa = Math.max(0.005, (parseFloat(document.getElementById("re-vol").value) || 8) / 100);

    STATE.data = JSON.parse(JSON.stringify(STATE.originalDataSnapshot));
    STATE.reCustomActive = true;

    const sm = STATE.data.monthly_series;
    const origSeries = STATE.originalDataSnapshot.monthly_series.assets[reId];
    if (!origSeries || !origSeries.length) return;

    const origMean = origSeries.reduce((a, b) => a + b, 0) / origSeries.length;
    const origStd = stdSample(origSeries) || 1e-6;
    const rAnnualNom = yieldAa + appAa - vacAa;
    const rMonthlyTarget = Math.pow(Math.max(1 + rAnnualNom, 0.05), 1 / 12) - 1;
    const stdMonthlyTarget = volAa / Math.sqrt(12);

    const newNomSeries = origSeries.map((v) => {
      const z = (v - origMean) / origStd;
      return Math.max(-0.95, rMonthlyTarget + z * stdMonthlyTarget);
    });
    sm.assets[reId] = newNomSeries;

    const reRec = STATE.data.assets.find((a) => a.asset_id === reId);
    if (reRec) {
      reRec.tax_rate = taxRate;
      const recalculated = computeWindowAssetsMetrics(sm.dates.length).find((a) => a.asset_id === reId);
      if (recalculated) Object.assign(reRec, recalculated);
    }

    const reg = STATE.data.regimes.with_real_estate;
    const elig = reg.eligible_assets;
    const reIdx = elig.indexOf(reId);
    if (reIdx >= 0) {
      const netRe = netMonthlySeries(newNomSeries, taxRate);
      const realRe = netRe.map((r, t) => (1 + r) / (1 + sm.cpi[t]) - 1);
      const muReM = realRe.reduce((a, b) => a + b, 0) / realRe.length;
      const stdReM = stdSample(realRe);
      const origStdReM = Math.sqrt(Math.max(reg.cov_monthly[reIdx][reIdx], 1e-12));
      const scaleVol = origStdReM > 1e-12 ? stdReM / origStdReM : 1.0;

      reg.mu_monthly_map[reId] = muReM;
      for (let j = 0; j < elig.length; j++) {
        if (j === reIdx) {
          reg.cov_monthly[reIdx][reIdx] = stdReM * stdReM;
        } else {
          reg.cov_monthly[reIdx][j] *= scaleVol;
          reg.cov_monthly[j][reIdx] = reg.cov_monthly[reIdx][j];
        }
      }

      const muAnn = elig.map((id) => Math.pow(1 + reg.mu_monthly_map[id], 12) - 1);
      const covAnn = reg.cov_monthly.map((row) => row.map((v) => v * 12));
      const assetsById = {};
      STATE.data.assets.forEach((a) => (assetsById[a.asset_id] = a));
      const privIdx = [];
      elig.forEach((id, i) => {
        if (assetsById[id]?.asset_class === "PRIVATE_CREDIT") privIdx.push(i);
      });

      const profiles = [
        { key: "conservative", targetVol: 0.038, maxSingle: 0.50 },
        { key: "balanced", targetVol: 0.088, maxSingle: 0.45 },
        { key: "aggressive", targetVol: 0.148, maxSingle: 0.65 },
      ];

      profiles.forEach(({ key, targetVol, maxSingle }) => {
        const w = solveTargetVolJS(muAnn, covAnn, targetVol, privIdx, reg.private_credit_cap || 0.2, maxSingle);
        let muP = 0;
        for (let i = 0; i < elig.length; i++) muP += w[i] * reg.mu_monthly_map[elig[i]];
        let varM = 0;
        for (let i = 0; i < elig.length; i++) {
          for (let j = 0; j < elig.length; j++) varM += w[i] * reg.cov_monthly[i][j] * w[j];
        }
        const volM = Math.sqrt(Math.max(varM, 0));
        const volA = volM * Math.sqrt(12);
        const retA = Math.pow(1 + muP, 12) - 1;
        const sharpe = volA > 1e-12 ? (retA - reg.rf_real_aa) / volA : 0;

        const weightsMap = {};
        const mcrMap = {};
        const pcrMap = {};
        elig.forEach((id, i) => {
          weightsMap[id] = w[i];
          let covWi = 0;
          for (let j = 0; j < elig.length; j++) covWi += covAnn[i][j] * w[j];
          const mcr = volA > 1e-12 ? covWi / volA : 0;
          mcrMap[id] = mcr;
          pcrMap[id] = volA > 1e-12 ? (w[i] * mcr) / volA : 0;
        });

        Object.assign(reg.portfolios[key], {
          weights: weightsMap,
          real_return_aa: retA,
          volatility_aa: volA,
          sharpe_ratio: sharpe,
          mu_monthly_real: muP,
          vol_monthly_real: volM,
          marginal_risk_contribution: mcrMap,
          percentage_risk_contribution: pcrMap,
        });
      });
    }

    if (reg.optimizations_by_index) {
      Object.keys(reg.optimizations_by_index).forEach((k) => {
        reg.optimizations_by_index[k].portfolios = reg.portfolios;
      });
    }

    updateRealEstateSummaryBanner();
    renderAllAreas();
  }

  function updateRealEstateSummaryBanner() {
    const card = document.getElementById("re-editor-card");
    if (!card) return;
    card.classList.toggle("hidden", STATE.regime !== "with_real_estate");
    if (STATE.regime !== "with_real_estate") return;

    const reRec = STATE.data.assets.find((a) => a.asset_class === "REAL_ESTATE");
    const summaryEl = document.getElementById("re-live-summary");
    if (!reRec || !summaryEl) return;
    const balW = (STATE.data.regimes.with_real_estate.portfolios.balanced.weights[reRec.asset_id] || 0) * 100;
    const aggW = (STATE.data.regimes.with_real_estate.portfolios.aggressive.weights[reRec.asset_id] || 0) * 100;
    summaryEl.innerHTML =
      `<strong>Simulated Rental Property:</strong> Nominal Return <strong>${fmtPct(reRec.nominal_return_aa)} p.a.</strong> • ` +
      `After-Tax <strong>${fmtPct(reRec.net_return_aa)} p.a.</strong> • ` +
      `Real above CPI <strong>${fmtPct(reRec.real_return_aa)} p.a.</strong> • Volatility <strong>${fmtPct(reRec.volatility_aa)}</strong> → ` +
      `Suggested Optimal Weight: <strong>${fmtNum(balW, 1)}%</strong> in Balanced and <strong>${fmtNum(aggW, 1)}%</strong> in Aggressive.`;
  }

  function renderArea1() {
    const win = STATE.monthsWindow;
    const winLabel = fmtWindowText(win);
    const sm = STATE.data.monthly_series;
    let rangeStr = "";
    if (sm && sm.dates && sm.dates.length >= win) {
      const startD = sm.dates[sm.dates.length - win];
      const endD = sm.dates[sm.dates.length - 1];
      rangeStr = ` (${fmtDateUS(startD)} to ${fmtDateUS(endD)})`;
    }

    document.getElementById("months-window-label").textContent = winLabel;
    document.getElementById("scatter-title").textContent =
      `Scatter Plot: Risk (Annualized Volatility) × After-Tax Real Return — ${winLabel}`;
    document.getElementById("scatter-subtitle").textContent =
      `Metrics computed over the trailing ${winLabel}${rangeStr}, net of U.S. federal tax assumptions and deflated by CPI-U (Fisher Equation).`;
    document.getElementById("table-title").textContent =
      `Asset Risk, Return & Efficiency Comparison — Trailing ${winLabel}`;

    const allAssets = computeWindowAssetsMetrics(win);

    const byClass = {};
    allAssets.forEach((a) => {
      if (!byClass[a.asset_class]) byClass[a.asset_class] = [];
      byClass[a.asset_class].push(a);
    });

    const traces = Object.entries(byClass).map(([cls, items]) => ({
      type: "scatter",
      mode: "markers+text",
      name: cls.replace(/_/g, " "),
      x: items.map((a) => a.volatility_aa * 100),
      y: items.map((a) => a.real_return_aa * 100),
      text: items.map((a) => a.asset_id),
      textposition: "top center",
      textfont: { size: 10, color: "#334155" },
      marker: {
        size: items.map((a) => 11 + a.risk_score_0_100 * 0.24),
        color: CLASS_COLORS[cls] || "#2563eb",
        opacity: 0.88,
        line: { width: 1.5, color: "#ffffff" },
      },
      customdata: items.map((a) => [
        a.name,
        a.months_history,
        fmtPct(a.net_return_aa),
        fmtPct(a.max_drawdown),
        fmtNum(a.omega_ratio ?? 1, 2),
        fmtNum(a.sharpe_ratio),
        fmtNum(a.risk_score_0_100, 1),
      ]),
      hovertemplate:
        "<b>%{customdata[0]}</b> (%{customdata[1]} months)<br>" +
        "Annualized Vol: %{x:.2f}%<br>" +
        "After-Tax Real Ret.: %{y:.2f}%<br>" +
        "After-Tax Nominal: %{customdata[2]}<br>" +
        "Max Drawdown: %{customdata[3]}<br>" +
        "Omega: %{customdata[4]} | Sharpe: %{customdata[5]} | Risk Score: %{customdata[6]}<extra></extra>",
    }));

    Plotly.newPlot(
      "chart-scatter",
      traces,
      getResponsivePlotlyLayout({
        margin: { l: 58, r: 24, t: 18, b: 54 },
        xaxis: { title: `Annualized Volatility (%) — ${win}m window`, gridcolor: "#e2e8f0", zeroline: true },
        yaxis: { title: `After-Tax Real Return p.a. (%) — ${win}m window`, gridcolor: "#e2e8f0", zeroline: true },
        legend: { orientation: "h", y: -0.24 },
        paper_bgcolor: "transparent",
        plot_bgcolor: "transparent",
      }),
      getPlotlyConfig()
    );

    renderAssetsTable(allAssets);
  }

  function renderAssetsTable(assetsInput) {
    const baseList = [...(assetsInput || computeWindowAssetsMetrics(STATE.monthsWindow))];
    const q = (STATE.searchQuery || "").trim().toLowerCase();

    let assets = baseList;
    if (STATE.assetScope === "BONDS_CASH") {
      assets = assets.filter(
        (a) =>
          a.asset_class === "US_TREASURY" ||
          a.asset_class === "CORPORATE_BOND" ||
          a.asset_class === "MUNI_BOND" ||
          a.asset_class === "PRIVATE_CREDIT"
      );
    } else if (STATE.assetScope === "EQUITIES") {
      assets = assets.filter(
        (a) => a.asset_class === "US_EQUITY_ETF" || a.asset_class === "INTL_EQUITY_ETF"
      );
    } else if (STATE.assetScope === "REAL_ASSETS") {
      assets = assets.filter(
        (a) =>
          a.asset_class === "REIT" ||
          a.asset_class === "COMMODITIES" ||
          a.asset_class === "REAL_ESTATE"
      );
    }

    const statusEl = document.getElementById("asset-search-status");
    if (q.length > 0) {
      assets = baseList.filter(
        (a) =>
          a.asset_id.toLowerCase().includes(q) ||
          a.name.toLowerCase().includes(q) ||
          a.asset_class.toLowerCase().includes(q) ||
          (a.current_yield_label || "").toLowerCase().includes(q)
      );
      statusEl.textContent = `Search active: ${assets.length} asset(s) found.`;
    } else {
      statusEl.textContent = `Showing ${assets.length} of ${baseList.length} core building blocks.`;
    }

    const col = STATE.sortCol;
    const asc = STATE.sortAsc ? 1 : -1;

    assets.sort((a, b) => {
      const va = a[col];
      const vb = b[col];
      if (typeof va === "string" || typeof vb === "string") {
        return String(va || "").localeCompare(String(vb || ""), "en-US") * asc;
      }
      const na = va === null || va === undefined ? -1 : Number(va);
      const nb = vb === null || vb === undefined ? -1 : Number(vb);
      return (na - nb) * asc;
    });

    document.querySelectorAll("#assets-table thead th").forEach((th) => {
      th.classList.remove("sorted-asc", "sorted-desc");
      if (th.dataset.sort === col) {
        th.classList.add(STATE.sortAsc ? "sorted-asc" : "sorted-desc");
      }
    });

    const tbody = document.getElementById("assets-tbody");
    if (!assets.length) {
      tbody.innerHTML = `<tr><td colspan="20" style="text-align:center;padding:18px;color:#64748b">No assets matched "${STATE.searchQuery}".</td></tr>`;
      return;
    }
    tbody.innerHTML = assets
      .map((a) => {
        const riskCls =
          a.risk_score_0_100 < 30 ? "risk-low" : a.risk_score_0_100 < 60 ? "risk-med" : "risk-high";
        const realCls = a.real_return_aa >= 0 ? "val-pos" : "val-neg";
        const om = Number(a.omega_ratio ?? 1.0);
        const omCls = om >= 1.25 ? "omega-good" : om >= 1.0 ? "omega-mid" : "omega-low";
        const taxPct = Math.round(Number(a.tax_rate ?? 0) * 100);
        const extraSub = a.current_yield_label
          ? `${a.asset_id} • <span style="color:#059669;font-weight:600">Current: ${a.current_yield_label}</span> • Tax ${taxPct}%`
          : `${a.asset_id} • Tax ${taxPct}%`;
        const priceCell =
          a.latest_price !== null && a.latest_price !== undefined
            ? `<strong>${fmtPriceUSD(a.latest_price)}</strong>${a.latest_price_date ? `<br><small style="color:#64748b">${fmtDateUS(a.latest_price_date)}</small>` : ""}`
            : a.current_yield_label
              ? `<span style="color:#059669;font-weight:600">${a.current_yield_label}</span>`
              : `<span style="color:#94a3b8">Manual</span>`;
        return `
          <tr>
            <td><strong>${a.name}</strong><br><small style="color:#64748b">${extraSub}</small></td>
            <td><span class="class-pill">${a.asset_class}</span></td>
            <td class="num">${priceCell}</td>
            <td class="num">${a.months_history}</td>
            <td class="num">${fmtPct(a.nominal_return_aa)}</td>
            <td class="num">${fmtPct(a.net_return_aa)}</td>
            <td class="num ${realCls}">${fmtPct(a.real_return_aa)}</td>
            <td class="num">${fmtPct(a.volatility_aa)}</td>
            <td class="num val-neg">${fmtPct(a.max_drawdown)}</td>
            <td class="num">${a.recovery_months}</td>
            <td class="num">${fmtPct(a.var_95_monthly)}</td>
            <td class="num">${fmtPct(a.cvar_95_monthly)}</td>
            <td class="num">${fmtPct(a.inflation_risk_pct, 1)}</td>
            <td class="num"><span class="omega-pill ${omCls}">${fmtNum(om, 2)}</span></td>
            <td class="num">${fmtNum(a.sharpe_ratio)}</td>
            <td class="num">${fmtNum(a.sortino_ratio)}</td>
            <td class="num">${fmtNum(a.treynor_ratio ?? 0)}</td>
            <td class="num">${fmtPct(a.modigliani_m2 ?? 0)}</td>
            <td class="num">${a.liquidity_days}</td>
            <td class="num"><span class="risk-pill ${riskCls}">${fmtNum(a.risk_score_0_100, 1)}</span></td>
          </tr>`;
      })
      .join("");
  }

  // ---------------------------------------------------------------------------
  // Interactive Custom Portfolio Builder (Tab 3)
  // ---------------------------------------------------------------------------
  function initDefaultCustomWeights() {
    const reg = getActiveRegimeData();
    const elig = reg.eligible_assets;
    const starter = {
      SPY: 35,
      EFA: 15,
      IEF: 20,
      TIP: 15,
      VNQ: 10,
      GLD: 5,
    };
    const weights = {};
    elig.forEach((id) => {
      weights[id] = starter[id] || 0;
    });
    const sum = Object.values(weights).reduce((a, b) => a + b, 0);
    if (sum <= 0 && elig.length > 0) {
      const eq = Math.round(100 / elig.length);
      elig.forEach((id) => (weights[id] = eq));
    }
    STATE.customWeights = weights;
  }

  function ensureCustomWeightsForRegime() {
    const elig = getActiveRegimeData().eligible_assets;
    if (!STATE.customWeights || Object.keys(STATE.customWeights).length === 0) {
      initDefaultCustomWeights();
      return;
    }
    const next = {};
    let sum = 0;
    elig.forEach((id) => {
      const v = Number(STATE.customWeights[id] || 0);
      next[id] = Number.isFinite(v) && v >= 0 ? v : 0;
      sum += next[id];
    });
    STATE.customWeights = next;
    if (sum <= 0) initDefaultCustomWeights();
  }

  function computeCustomPortfolioStats() {
    const reg = getActiveRegimeData();
    const elig = reg.eligible_assets;
    const rfTax = Number(STATE.data.metadata?.risk_free_tax_rate ?? 0.22);
    const benchId = STATE.data.metadata?.benchmark_asset_id || "SPY";

    const rawPct = elig.map((id) => Math.max(0, Number(STATE.customWeights[id] || 0)));
    const rawSum = rawPct.reduce((a, b) => a + b, 0);
    if (rawSum <= 1e-9) {
      return { valid: false, rawSum: 0 };
    }
    const w = rawPct.map((p) => p / rawSum);

    const muMap = reg.mu_monthly_map || {};
    const covMat = reg.cov_monthly || [];
    const muVec = elig.map((id) => Number(muMap[id] || 0));

    let muP = 0;
    for (let i = 0; i < w.length; i++) muP += w[i] * muVec[i];

    let varP = 0;
    if (covMat.length === w.length) {
      for (let i = 0; i < w.length; i++) {
        for (let j = 0; j < w.length; j++) {
          varP += w[i] * covMat[i][j] * w[j];
        }
      }
    }
    varP = Math.max(varP, 0);
    const volPM = Math.sqrt(varP);
    const volAa = volPM * Math.sqrt(12.0);
    const retRealAa = Math.pow(1.0 + muP, 12.0) - 1.0;
    const sharpe = volAa > 1e-12 ? (retRealAa - reg.rf_real_aa) / volAa : 0.0;

    const sm = STATE.data.monthly_series;
    const assetsById = {};
    STATE.data.assets.forEach((a) => (assetsById[a.asset_id] = a));

    let maxDd = 0;
    let var95 = 0;
    let cvar95 = 0;
    let omega = 1.0;
    let lpm1Aa = 0.0;
    let downsideAa = 0.0;
    let beta = 0.0;
    let sortino = 0.0;
    let treynor = 0.0;
    let modiglianiM2 = reg.rf_real_aa;

    if (sm && sm.dates && sm.dates.length) {
      const activeIdx = [];
      for (let i = 0; i < elig.length; i++) {
        if (w[i] > 1e-6) activeIdx.push(i);
      }
      const realSeriesByPos = {};
      activeIdx.forEach((pos) => {
        const aid = elig[pos];
        const raw = sm.assets[aid] || [];
        const tax = Number(assetsById[aid]?.tax_rate ?? 0.15);
        const validVals = [];
        const validIdx = [];
        for (let t = 0; t < sm.dates.length; t++) {
          if (raw[t] !== null && raw[t] !== undefined && Number.isFinite(raw[t])) {
            validVals.push(raw[t]);
            validIdx.push(t);
          }
        }
        const netVals = netMonthlySeries(validVals, tax);
        const fullArr = new Array(sm.dates.length).fill(null);
        for (let k = 0; k < validIdx.length; k++) {
          const t = validIdx[k];
          fullArr[t] = (1.0 + netVals[k]) / (1.0 + sm.cpi[t]) - 1.0;
        }
        realSeriesByPos[pos] = fullArr;
      });

      const rfNetAll = netMonthlySeries(sm.tbill_3m, rfTax);
      const rfRealAll = rfNetAll.map((c, t) => (1.0 + c) / (1.0 + sm.cpi[t]) - 1.0);
      const benchRaw = sm.assets[benchId] || [];
      const benchTax = Number(assetsById[benchId]?.tax_rate ?? 0.15);
      const benchRealAll = new Array(sm.dates.length).fill(null);
      const bVals = [];
      const bIdx = [];
      for (let t = 0; t < sm.dates.length; t++) {
        if (benchRaw[t] !== null && benchRaw[t] !== undefined && Number.isFinite(benchRaw[t])) {
          bVals.push(benchRaw[t]);
          bIdx.push(t);
        }
      }
      const bNet = netMonthlySeries(bVals, benchTax);
      for (let k = 0; k < bIdx.length; k++) {
        const t = bIdx[k];
        benchRealAll[t] = (1.0 + bNet[k]) / (1.0 + sm.cpi[t]) - 1.0;
      }

      const portHist = [];
      const rfHist = [];
      const benchHist = [];
      const portForBeta = [];
      for (let t = 0; t < sm.dates.length; t++) {
        let ok = true;
        let rPort = 0;
        for (let k = 0; k < activeIdx.length; k++) {
          const pos = activeIdx[k];
          const val = realSeriesByPos[pos][t];
          if (val === null || val === undefined || !Number.isFinite(val)) {
            ok = false;
            break;
          }
          rPort += w[pos] * val;
        }
        if (ok) {
          portHist.push(rPort);
          rfHist.push(rfRealAll[t]);
          if (benchRealAll[t] !== null) {
            portForBeta.push(rPort);
            benchHist.push(benchRealAll[t]);
          }
        }
      }

      if (portHist.length >= 2) {
        let wealth = 1.0;
        let peak = 1.0;
        let ddSq = 0;
        let shortSum = 0;
        for (let i = 0; i < portHist.length; i++) {
          wealth *= 1.0 + portHist[i];
          if (wealth > peak) peak = wealth;
          const dd = wealth / peak - 1.0;
          if (dd < maxDd) maxDd = dd;
          const diffRf = Math.min(portHist[i] - rfHist[i], 0);
          ddSq += diffRf * diffRf;
          shortSum += Math.max(rfHist[i] - portHist[i], 0);
        }
        downsideAa = Math.sqrt(ddSq / portHist.length) * Math.sqrt(12.0);
        lpm1Aa = (shortSum / portHist.length) * 12.0;
        sortino = downsideAa > 1e-12 ? (retRealAa - reg.rf_real_aa) / downsideAa : 0.0;
        omega = computeOmegaArr(portHist, rfHist);
        beta = computeBetaArr(portForBeta, benchHist);
        const benchVolAa = benchHist.length >= 2 ? stdSample(benchHist) * Math.sqrt(12.0) : 0.0;
        treynor = Math.abs(beta) >= 0.05 ? (retRealAa - reg.rf_real_aa) / beta : 0.0;
        modiglianiM2 = reg.rf_real_aa + sharpe * benchVolAa;

        const sorted = portHist.slice().sort((a, b) => a - b);
        var95 = percentileSorted(sorted, 5);
        let tSum = 0;
        let tCnt = 0;
        for (let i = 0; i < sorted.length; i++) {
          if (sorted[i] <= var95) {
            tSum += sorted[i];
            tCnt++;
          }
        }
        cvar95 = tCnt > 0 ? tSum / tCnt : var95;
      }
    }

    const frontier = reg.efficient_frontier || [];
    let frontierRetAtVol = null;
    if (frontier.length >= 2) {
      const sortedF = frontier.slice().sort((a, b) => a.volatility_aa - b.volatility_aa);
      if (volAa <= sortedF[0].volatility_aa) {
        frontierRetAtVol = sortedF[0].real_return_aa;
      } else if (volAa >= sortedF[sortedF.length - 1].volatility_aa) {
        frontierRetAtVol = sortedF[sortedF.length - 1].real_return_aa;
      } else {
        for (let i = 0; i < sortedF.length - 1; i++) {
          const a = sortedF[i];
          const b = sortedF[i + 1];
          if (volAa >= a.volatility_aa && volAa <= b.volatility_aa) {
            const span = b.volatility_aa - a.volatility_aa;
            const t = span > 1e-12 ? (volAa - a.volatility_aa) / span : 0;
            frontierRetAtVol = a.real_return_aa + t * (b.real_return_aa - a.real_return_aa);
            break;
          }
        }
      }
    }

    return {
      valid: true,
      rawSum,
      real_return_aa: retRealAa,
      volatility_aa: volAa,
      lpm1_aa: lpm1Aa,
      downside_deviation_aa: downsideAa,
      beta_sp500: beta,
      omega_ratio: omega,
      sharpe_ratio: sharpe,
      sortino_ratio: sortino,
      treynor_ratio: treynor,
      modigliani_m2: modiglianiM2,
      max_drawdown: maxDd,
      var_95_monthly: var95,
      cvar_95_monthly: cvar95,
      mu_monthly_real: muP,
      vol_monthly_real: volPM,
      frontierRetAtVol,
    };
  }

  function renderCustomBuilderControls() {
    ensureCustomWeightsForRegime();
    const reg = getActiveRegimeData();
    const assetsById = {};
    STATE.data.assets.forEach((a) => (assetsById[a.asset_id] = a));

    const grid = document.getElementById("custom-builder-grid");
    grid.innerHTML = reg.eligible_assets
      .map((id) => {
        const meta = assetsById[id] || { name: id, asset_class: "" };
        const pct = Number(STATE.customWeights[id] || 0);
        return `
          <div class="builder-item ${pct > 0 ? "active-weight" : ""}" data-builder-card="${id}">
            <div class="builder-item-top">
              <div style="min-width:0">
                <div class="builder-item-name" title="${meta.name}">${id}</div>
                <div class="builder-item-sub">${meta.asset_class.replace(/_/g, " ")}</div>
              </div>
              <div style="display:flex;align-items:center;gap:4px">
                <input type="number" class="builder-pct-input" data-custom-num="${id}" value="${pct}" min="0" max="100" step="1" />
                <span style="font-size:0.78rem;color:#64748b">%</span>
              </div>
            </div>
            <input type="range" class="range-slider" data-custom-range="${id}" value="${pct}" min="0" max="100" step="1" />
          </div>`;
      })
      .join("");

    grid.querySelectorAll("[data-custom-range]").forEach((rng) => {
      rng.addEventListener("input", () => {
        const id = rng.dataset.customRange;
        const val = Math.max(0, Math.min(100, parseFloat(rng.value) || 0));
        STATE.customWeights[id] = val;
        const numEl = grid.querySelector(`[data-custom-num="${id}"]`);
        if (numEl) numEl.value = String(val);
        const card = grid.querySelector(`[data-builder-card="${id}"]`);
        if (card) card.classList.toggle("active-weight", val > 0);
        updateCustomComparisonAndFrontier();
      });
    });

    grid.querySelectorAll("[data-custom-num]").forEach((numEl) => {
      numEl.addEventListener("input", () => {
        const id = numEl.dataset.customNum;
        const val = Math.max(0, Math.min(100, parseFloat(numEl.value) || 0));
        STATE.customWeights[id] = val;
        const rng = grid.querySelector(`[data-custom-range="${id}"]`);
        if (rng) rng.value = String(val);
        const card = grid.querySelector(`[data-builder-card="${id}"]`);
        if (card) card.classList.toggle("active-weight", val > 0);
        updateCustomComparisonAndFrontier();
      });
    });
  }

  function getFrontierAxisConfig(optIndex) {
    if (optIndex === "omega") {
      return {
        xKey: "lpm1_aa",
        xScale: 100,
        xUnit: "%",
        xLabel: "Mean Shortfall Below T-Bills — LPM₁ (% p.a.)",
        curveName: "Omega (Ω) Efficient Frontier",
        title: "Efficient Frontier — Omega Ratio (Ω)",
        desc: "In Omega's natural risk-return space (Mean Shortfall vs. Real Return), the slope from 3-Month T-Bills is literally Ω − 1.",
        showTheoretical: false,
      };
    }
    if (optIndex === "sortino") {
      return {
        xKey: "downside_deviation_aa",
        xScale: 100,
        xUnit: "%",
        xLabel: "Downside Deviation vs. T-Bills (% p.a.)",
        curveName: "Sortino Efficient Frontier",
        title: "Efficient Frontier — Sortino Ratio",
        desc: "Plots after-tax real return strictly against downside volatility (months lagging 3-Month T-Bills).",
        showTheoretical: false,
      };
    }
    if (optIndex === "treynor") {
      return {
        xKey: "beta_sp500",
        xScale: 1,
        xUnit: "",
        xLabel: "Systematic Equity Beta vs. S&P 500 (β)",
        curveName: "Treynor Frontier (Beta vs. Real Return)",
        title: "Efficient Frontier — Treynor Ratio",
        desc: "Relates real return to systematic S&P 500 equity exposure (Beta). Farther left and higher indicates stronger equity-crash diversification.",
        showTheoretical: false,
      };
    }
    return {
      xKey: "volatility_aa",
      xScale: 100,
      xUnit: "%",
      xLabel: "Annualized Volatility (%)",
      curveName: "Practical Markowitz Frontier (20% Private Credit Cap)",
      title:
        optIndex === "modigliani"
          ? "Efficient Frontier — Modigliani (M²) / Markowitz"
          : "Efficient Frontier — Markowitz / Sharpe Ratio",
      desc: "Solid blue line: optimal return per volatility respecting the 20% Private Credit cap. Dashed line: unconstrained theoretical frontier.",
      showTheoretical: true,
    };
  }

  function renderFrontierChart(customStats, targetDivId = "chart-frontier", showCustomDiamond = false) {
    const el = document.getElementById(targetDivId);
    if (!el) return;

    const reg = getActiveRegimeData();
    const optBundle = getActiveOptBundle();
    const portfolios = optBundle.portfolios;
    const axisCfg = getFrontierAxisConfig(STATE.optIndex);

    if (targetDivId === "chart-frontier") {
      const tEl = document.getElementById("frontier-chart-title");
      const dEl = document.getElementById("frontier-chart-desc");
      if (tEl) tEl.textContent = axisCfg.title;
      if (dEl) dEl.textContent = axisCfg.desc;
    } else if (targetDivId === "chart-frontier-custom") {
      const t3El = document.getElementById("frontier-tab3-title");
      if (t3El) t3El.textContent = `Your Portfolio Position on the ${axisCfg.title}`;
    }

    const assetsById = {};
    STATE.data.assets.forEach((a) => (assetsById[a.asset_id] = a));

    const frontier =
      optBundle.frontier_curve && optBundle.frontier_curve.length >= 2
        ? optBundle.frontier_curve
        : reg.efficient_frontier || [];
    const frontierTheoretical = reg.theoretical_frontier || [];
    const activeAssets = reg.eligible_assets.map((id) => assetsById[id]).filter(Boolean);

    const getX = (obj) => Number(obj[axisCfg.xKey] ?? obj.volatility_aa ?? 0) * axisCfg.xScale;
    const xFmt = axisCfg.xUnit === "%" ? "%{x:.2f}%" : "%{x:.2f}";

    const traces = [
      {
        type: "scatter",
        mode: "markers+text",
        name: "Core Assets",
        x: activeAssets.map(getX),
        y: activeAssets.map((a) => a.real_return_aa * 100),
        text: activeAssets.map((a) => a.asset_id),
        textposition: "bottom center",
        textfont: { size: 9, color: "#64748b" },
        marker: { size: 8, color: "#94a3b8", opacity: 0.78 },
        hovertemplate: `<b>%{text}</b><br>${axisCfg.xLabel}: ${xFmt}<br>Real Ret.: %{y:.2f}%<extra></extra>`,
      },
      {
        type: "scatter",
        mode: "lines",
        name: axisCfg.curveName,
        x: frontier.map(getX),
        y: frontier.map((p) => p.real_return_aa * 100),
        line: { color: "#1d4ed8", width: 3 },
        hovertemplate: `${axisCfg.xLabel}: ${xFmt}<br>Real Ret.: %{y:.2f}%<extra>${axisCfg.curveName}</extra>`,
      },
    ];

    if (axisCfg.showTheoretical && frontierTheoretical.length >= 2) {
      traces.push({
        type: "scatter",
        mode: "lines",
        name: "Theoretical Frontier (Unconstrained)",
        x: frontierTheoretical.map((p) => p.volatility_aa * 100),
        y: frontierTheoretical.map((p) => p.real_return_aa * 100),
        line: { color: "#94a3b8", width: 1.5, dash: "dash" },
        hovertemplate: "Vol: %{x:.2f}%<br>Real Ret.: %{y:.2f}%<extra>Unconstrained</extra>",
      });
    }

    const portColors = { conservative: "#059669", balanced: "#2563eb", aggressive: "#dc2626" };
    ["conservative", "balanced", "aggressive"].forEach((k) => {
      const c = portfolios[k];
      traces.push({
        type: "scatter",
        mode: "markers",
        name: PORT_LABELS[k],
        x: [getX(c)],
        y: [c.real_return_aa * 100],
        marker: {
          symbol: "star",
          size: STATE.area2Port === k ? 18 : 13,
          color: portColors[k],
          line: { width: 1.5, color: "#ffffff" },
        },
        hovertemplate:
          `<b>${PORT_LABELS[k]}</b><br>` +
          `${axisCfg.xLabel}: ${xFmt}<br>` +
          `Real Ret.: %{y:.2f}%<br>` +
          `${formatSelectedIndexBadge(c)}<extra></extra>`,
      });
    });

    if (showCustomDiamond && customStats && customStats.valid) {
      traces.push({
        type: "scatter",
        mode: "markers+text",
        name: "★ Your Portfolio",
        x: [getX(customStats)],
        y: [customStats.real_return_aa * 100],
        text: ["Your Portfolio"],
        textposition: "top center",
        textfont: { size: 10, color: "#6d28d9" },
        marker: {
          symbol: "diamond",
          size: 16,
          color: "#7c3aed",
          line: { width: 2, color: "#ffffff" },
        },
        hovertemplate:
          `<b>★ Your Portfolio</b><br>${axisCfg.xLabel}: ${xFmt}<br>Real Ret.: %{y:.2f}%<br>` +
          `Omega: ${fmtNum(customStats.omega_ratio, 2)} | Sharpe: ${fmtNum(customStats.sharpe_ratio)}<extra></extra>`,
      });
    }

    Plotly.newPlot(
      targetDivId,
      traces,
      getResponsivePlotlyLayout({
        margin: { l: 56, r: 18, t: 16, b: 60 },
        xaxis: { title: axisCfg.xLabel, gridcolor: "#e2e8f0" },
        yaxis: { title: "After-Tax Real Return p.a. (%)", gridcolor: "#e2e8f0" },
        legend: { orientation: "h", y: -0.3 },
        paper_bgcolor: "transparent",
        plot_bgcolor: "transparent",
      }),
      getPlotlyConfig()
    );
  }

  function updateCustomComparisonAndFrontier() {
    const portfolios = getActivePortfolios();
    const cs = computeCustomPortfolioStats();

    const badge = document.getElementById("custom-sum-badge");
    const hint = document.getElementById("custom-frontier-hint");
    if (!cs.valid) {
      badge.textContent = "Total weight: 0.0%";
      badge.className = "sum-badge sum-warn";
      hint.textContent = "Assign weights to at least one asset to simulate your portfolio.";
    } else {
      const diff100 = Math.abs(cs.rawSum - 100);
      badge.textContent =
        diff100 < 0.05
          ? "Total weight: 100.0% ✓"
          : `Current sum: ${fmtNum(cs.rawSum, 1)}% (auto-scaled proportionally — click Normalize to 100%)`;
      badge.className = `sum-badge ${diff100 < 0.05 ? "sum-ok" : "sum-warn"}`;

      if (cs.frontierRetAtVol !== null) {
        const gap = cs.frontierRetAtVol - cs.real_return_aa;
        hint.innerHTML =
          gap > 0.001
            ? `At the same volatility (<strong>${fmtPct(cs.volatility_aa)}</strong>), the Efficient Frontier delivers <strong>${fmtPct(cs.frontierRetAtVol)} real p.a.</strong> (gap of ${fmtPct(gap)} p.a.).`
            : `Excellent efficiency! Your portfolio sits right on the Efficient Frontier for ${fmtPct(cs.volatility_aa)} volatility.`;
      } else {
        hint.textContent = "";
      }
    }

    const rows = [];
    if (cs.valid) {
      rows.push({
        label: "★ Your Custom Portfolio",
        cls: "row-custom-highlight",
        ...cs,
      });
    }
    ["conservative", "balanced", "aggressive"].forEach((k) => {
      rows.push({ label: PORT_LABELS[k], cls: "", ...portfolios[k] });
    });

    document.getElementById("custom-compare-tbody").innerHTML = rows
      .map(
        (r) => `
        <tr class="${r.cls}">
          <td>${r.label}</td>
          <td class="num ${r.real_return_aa >= 0 ? "val-pos" : "val-neg"}">${fmtPct(r.real_return_aa)}</td>
          <td class="num">${fmtPct(r.volatility_aa)}</td>
          <td class="num"><span class="omega-pill ${(r.omega_ratio ?? 1) >= 1.25 ? "omega-good" : "omega-mid"}">${fmtNum(r.omega_ratio ?? 1, 2)}</span></td>
          <td class="num">${fmtNum(r.sharpe_ratio)}</td>
          <td class="num">${fmtNum(r.sortino_ratio ?? 0)}</td>
          <td class="num">${fmtNum(r.treynor_ratio ?? 0)}</td>
          <td class="num">${fmtPct(r.modigliani_m2 ?? 0)}</td>
          <td class="num val-neg">${fmtPct(r.max_drawdown)}</td>
        </tr>`
      )
      .join("");

    if (STATE.activeTab === "tab-2") {
      renderFrontierChart(cs, "chart-frontier", false);
    }
    if (STATE.activeTab === "tab-3") {
      renderFrontierChart(cs, "chart-frontier-custom", true);
    }

    const fireSelect = document.getElementById("fire-portfolio");
    if (fireSelect && fireSelect.value === "custom" && STATE.activeTab === "tab-5") {
      renderArea4();
    }
  }

  // ---------------------------------------------------------------------------
  // TAB 2: Optimal Allocation, Recipe, Efficient Frontier & Correlation Matrix
  // ---------------------------------------------------------------------------
  function renderArea2() {
    const reg = getActiveRegimeData();
    const optBundle = getActiveOptBundle();
    const portfolios = optBundle.portfolios;
    const assetsById = {};
    STATE.data.assets.forEach((a) => {
      assetsById[a.asset_id] = a;
    });

    const whenBox = document.getElementById("opt-index-when");
    if (whenBox) {
      whenBox.innerHTML = `<strong>When to use ${optBundle.title}:</strong> ${optBundle.when_to_use}`;
    }

    const unc = reg.unconstrained_sharpe;
    const uncShort = document.getElementById("unconstrained-short-note");
    if (unc && uncShort) {
      const topPieces = Object.entries(unc.weights || {})
        .filter(([, w]) => w >= 0.05)
        .sort((a, b) => b[1] - a[1])
        .map(([aid, w]) => `${aid} (${fmtPct(w, 1)})`)
        .join(" + ");
      uncShort.innerHTML =
        `Note: an unconstrained theoretical Sharpe optimizer would concentrate heavily in ${topPieces} (vol. ${fmtPct(unc.volatility_aa)}); ` +
        `for real-world prudence we cap Private Credit/CDs at 20% and enforce distinct risk-profile volatility bands. ` +
        `<a href="educational.html#private-credit" class="inline-edu-link">Why? →</a>`;
    }

    const container = document.getElementById("portfolio-summary-cards");
    container.innerHTML = ["conservative", "balanced", "aggressive"]
      .map((key) => {
        const c = portfolios[key];
        const selectedCls = STATE.area2Port === key ? "selected" : "";
        return `
          <div class="port-card ${selectedCls}" data-select-port="${key}">
            <div class="port-card-title">
              <h4>${PORT_LABELS[key]}</h4>
              <span class="omega-pill omega-good">${formatSelectedIndexBadge(c)}</span>
            </div>
            <p class="port-card-desc">${PORT_DESCRIPTIONS[key]}</p>
            <div class="port-metrics-row">
              <div class="port-metric-item"><span>Real Ret. p.a.</span><strong class="${c.real_return_aa >= 0 ? "val-pos" : "val-neg"}">${fmtPct(c.real_return_aa)}</strong></div>
              <div class="port-metric-item"><span>Volatility</span><strong>${fmtPct(c.volatility_aa)}</strong></div>
              <div class="port-metric-item"><span>Omega (Ω)</span><strong>${fmtNum(c.omega_ratio ?? 1, 2)}</strong></div>
              <div class="port-metric-item"><span>Sharpe</span><strong>${fmtNum(c.sharpe_ratio)}</strong></div>
              <div class="port-metric-item"><span>Sortino</span><strong>${fmtNum(c.sortino_ratio)}</strong></div>
              <div class="port-metric-item"><span>Modigliani M²</span><strong>${fmtPct(c.modigliani_m2 ?? 0)}</strong></div>
            </div>
          </div>`;
      })
      .join("");

    container.querySelectorAll("[data-select-port]").forEach((el) => {
      el.addEventListener("click", () => {
        STATE.area2Port = el.dataset.selectPort;
        syncMiniTabs("area2-portfolio-tabs", STATE.area2Port);
        renderArea2();
      });
    });

    const selCart = portfolios[STATE.area2Port];
    document.getElementById("recipe-title").textContent =
      `Practical Implementation — ${PORT_LABELS[STATE.area2Port]} (via ${optBundle.title})`;
    document.getElementById("recipe-usd-col").textContent = `Amount (for ${fmtUSD(STATE.recipeAmount)})`;

    const recipeRows = reg.eligible_assets
      .map((id) => ({
        id,
        meta: assetsById[id] || { name: id, asset_class: "-", real_return_aa: 0 },
        w: selCart.weights[id] || 0,
        pcr: selCart.percentage_risk_contribution[id] || 0,
      }))
      .filter((r) => r.w >= 0.001)
      .sort((a, b) => b.w - a.w);

    const reNote = document.getElementById("re-weight-note");
    const reId = STATE.data.real_estate_defaults?.asset_id || "RESIDENTIAL_REAL_ESTATE";
    const reWeight = selCart.weights[reId] || 0;
    if (STATE.regime === "with_real_estate" && reWeight < 0.001 && assetsById[reId]) {
      const re = assetsById[reId];
      reNote.innerHTML =
        `<strong>Note on Rental Real Estate in this profile:</strong> Under your current assumptions (after-tax real return ${fmtPct(re.real_return_aa)} p.a. and volatility ${fmtPct(re.volatility_aa)}), the optimizer assigned <strong>0%</strong> to <em>${re.name}</em>. Try adjusting rental yield or appreciation in the <strong>🏠 Customize Your Rental Property Assumptions</strong> panel above to see how allocation responds!`;
      reNote.classList.remove("hidden");
    } else {
      reNote.classList.add("hidden");
    }

    document.getElementById("recipe-tbody").innerHTML = recipeRows
      .map(
        (r) => `
        <tr>
          <td><strong>${r.meta.name}</strong> <small style="color:#64748b">(${r.id})</small></td>
          <td><span class="class-pill">${r.meta.asset_class}</span></td>
          <td>${CLASS_ROLE[r.meta.asset_class] || "Diversification"}</td>
          <td class="num"><strong>${fmtPct(r.w, 1)}</strong></td>
          <td class="num"><strong>${fmtUSD(r.w * STATE.recipeAmount)}</strong></td>
          <td class="num">${fmtPct(r.pcr, 1)}</td>
          <td class="num ${r.meta.real_return_aa >= 0 ? "val-pos" : "val-neg"}">${fmtPct(r.meta.real_return_aa)}</td>
        </tr>`
      )
      .join("");

    renderFrontierChart(null, "chart-frontier", false);

    document.getElementById("weights-chart-title").textContent =
      `Capital Weights × Risk Contribution — ${PORT_LABELS[STATE.area2Port]}`;

    const eligible = reg.eligible_assets
      .map((id) => ({
        id,
        w: (selCart.weights[id] || 0) * 100,
        pcr: (selCart.percentage_risk_contribution[id] || 0) * 100,
        mcr: (selCart.marginal_risk_contribution[id] || 0) * 100,
      }))
      .filter((x) => x.w > 0.1 || Math.abs(x.pcr) > 0.5)
      .sort((a, b) => b.w - a.w);

    Plotly.newPlot(
      "chart-weights",
      [
        {
          type: "bar",
          name: "Capital Weight (%)",
          x: eligible.map((e) => e.id),
          y: eligible.map((e) => e.w),
          marker: { color: "#2563eb" },
          customdata: eligible.map((e) => e.mcr),
          hovertemplate: "<b>%{x}</b><br>Weight: %{y:.2f}%<br>MCR: %{customdata:.2f}% p.a.<extra></extra>",
        },
        {
          type: "bar",
          name: "Risk Contribution % (PCR)",
          x: eligible.map((e) => e.id),
          y: eligible.map((e) => e.pcr),
          marker: { color: "#f59e0b" },
          customdata: eligible.map((e) => e.mcr),
          hovertemplate: "<b>%{x}</b><br>PCR: %{y:.2f}%<br>MCR: %{customdata:.2f}% p.a.<extra></extra>",
        },
      ],
      getResponsivePlotlyLayout({
        barmode: "group",
        margin: { l: 50, r: 16, t: 16, b: 68 },
        yaxis: { title: "Share (%)", gridcolor: "#e2e8f0" },
        xaxis: { tickangle: -20 },
        legend: { orientation: "h", y: -0.28 },
        paper_bgcolor: "transparent",
        plot_bgcolor: "transparent",
      }),
      getPlotlyConfig()
    );

    const corr = reg.correlation_matrix;
    const textVals = corr.values.map((row) => row.map((v) => v.toFixed(2)));
    Plotly.newPlot(
      "chart-corr",
      [
        {
          type: "heatmap",
          z: corr.values,
          x: corr.assets,
          y: corr.assets,
          zmin: -1,
          zmax: 1,
          colorscale: "RdBu",
          reversescale: true,
          text: textVals,
          texttemplate: "%{text}",
          textfont: { size: 9 },
          hovertemplate: "%{x} × %{y}<br>Correlation: %{z:.3f}<extra></extra>",
        },
      ],
      getResponsivePlotlyLayout({
        margin: { l: 145, r: 24, t: 16, b: 115 },
        xaxis: { tickangle: -35 },
        yaxis: { autorange: "reversed" },
        paper_bgcolor: "transparent",
        plot_bgcolor: "transparent",
      }),
      getPlotlyConfig()
    );
  }

  // ---------------------------------------------------------------------------
  // TAB 4: Monte Carlo Cone & Probability of Negative Real Return
  // ---------------------------------------------------------------------------
  function renderArea3() {
    const reg = getActiveRegimeData();
    const optBundle = getActiveOptBundle();
    const mcAll = (reg.monte_carlo_by_index && reg.monte_carlo_by_index[STATE.optIndex]) || reg.monte_carlo;
    const mc = mcAll[STATE.area3Port];
    const selPort = optBundle.portfolios[STATE.area3Port];
    const scale = STATE.mcInitialCapital / (mc.base_wealth || 100);
    const years = mc.years;
    const p = mc.percentiles;

    const coneTitle = document.getElementById("mc-cone-title");
    if (coneTitle) {
      coneTitle.textContent = `Monte Carlo Wealth Cone — ${PORT_LABELS[STATE.area3Port]} (${optBundle.title})`;
    }
    const tableTitle = document.getElementById("mc-table-title");
    if (tableTitle) {
      tableTitle.textContent = `Real Wealth Convergence Table — Optimized via ${optBundle.title}`;
    }
    const summaryBox = document.getElementById("mc-active-portfolio-summary");
    if (summaryBox && selPort) {
      const topWeights = Object.entries(selPort.weights || {})
        .filter(([, w]) => w >= 0.01)
        .sort((a, b) => b[1] - a[1])
        .map(([aid, w]) => `${aid} (${fmtPct(w, 1)})`)
        .join(" + ");
      summaryBox.innerHTML =
        `<strong>Simulating ${PORT_LABELS[STATE.area3Port]} via ${optBundle.title}:</strong> ` +
        `Expected Real Return <strong>${fmtPct(selPort.real_return_aa)} p.a.</strong> • Vol <strong>${fmtPct(selPort.volatility_aa)}</strong><br>` +
        `<span style="font-size:0.79rem;color:#4c1d95">Weights: ${topWeights}</span>`;
    }

    const p10 = p.p10.map((v) => v * scale);
    const p25 = p.p25.map((v) => v * scale);
    const p50 = p.p50.map((v) => v * scale);
    const p75 = p.p75.map((v) => v * scale);
    const p90 = p.p90.map((v) => v * scale);

    Plotly.newPlot(
      "chart-mc-cone",
      [
        {
          type: "scatter",
          mode: "lines",
          name: "P90 (Optimistic)",
          x: years,
          y: p90,
          line: { color: "rgba(37,99,235,0.25)", width: 1 },
          hovertemplate: "Year %{x}<br>P90: $%{y:,.0f}<extra></extra>",
        },
        {
          type: "scatter",
          mode: "lines",
          name: "P10–P90 Band",
          x: years,
          y: p10,
          fill: "tonexty",
          fillcolor: "rgba(37,99,235,0.12)",
          line: { color: "rgba(37,99,235,0.25)", width: 1 },
          hovertemplate: "Year %{x}<br>P10: $%{y:,.0f}<extra></extra>",
        },
        {
          type: "scatter",
          mode: "lines",
          name: "P75",
          x: years,
          y: p75,
          line: { color: "rgba(37,99,235,0.45)", width: 1 },
          hovertemplate: "Year %{x}<br>P75: $%{y:,.0f}<extra></extra>",
        },
        {
          type: "scatter",
          mode: "lines",
          name: "P25–P75 Band",
          x: years,
          y: p25,
          fill: "tonexty",
          fillcolor: "rgba(37,99,235,0.22)",
          line: { color: "rgba(37,99,235,0.45)", width: 1 },
          hovertemplate: "Year %{x}<br>P25: $%{y:,.0f}<extra></extra>",
        },
        {
          type: "scatter",
          mode: "lines+markers",
          name: "Median (P50)",
          x: years,
          y: p50,
          line: { color: "#1d4ed8", width: 3 },
          marker: { size: 5 },
          hovertemplate: "Year %{x}<br>Real Median: $%{y:,.0f}<extra></extra>",
        },
        {
          type: "scatter",
          mode: "lines",
          name: "Starting Real Capital",
          x: [0, years[years.length - 1]],
          y: [STATE.mcInitialCapital, STATE.mcInitialCapital],
          line: { color: "#dc2626", width: 1.5, dash: "dash" },
          hoverinfo: "skip",
        },
      ],
      getResponsivePlotlyLayout({
        margin: { l: 74, r: 18, t: 16, b: 48 },
        xaxis: { title: "Years of Compounding", gridcolor: "#e2e8f0" },
        yaxis: { title: "Real Wealth ($)", tickprefix: "$", gridcolor: "#e2e8f0" },
        legend: { orientation: "h", y: -0.24 },
        paper_bgcolor: "transparent",
        plot_bgcolor: "transparent",
      }),
      getPlotlyConfig()
    );

    const yearsNeg = mcAll.balanced.prob_negative_by_year.map((r) => r.year);
    const negTraces = [
      { key: "conservative", color: "#059669" },
      { key: "balanced", color: "#2563eb" },
      { key: "aggressive", color: "#dc2626" },
    ].map(({ key, color }) => ({
      type: "scatter",
      mode: "lines+markers",
      name: PORT_LABELS[key],
      x: yearsNeg,
      y: mcAll[key].prob_negative_by_year.map((r) => r.prob_negative_real_return * 100),
      line: { color, width: STATE.area3Port === key ? 3.5 : 2 },
      marker: { size: STATE.area3Port === key ? 7 : 5 },
      hovertemplate: `<b>${PORT_LABELS[key]}</b><br>Year %{x}: %{y:.1f}% chance of real loss<extra></extra>`,
    }));

    Plotly.newPlot(
      "chart-mc-neg",
      negTraces,
      getResponsivePlotlyLayout({
        margin: { l: 56, r: 18, t: 16, b: 48 },
        xaxis: { title: "Time Horizon (Years)", gridcolor: "#e2e8f0" },
        yaxis: { title: "Prob. Real Return < 0 (%)", rangemode: "tozero", gridcolor: "#e2e8f0" },
        legend: { orientation: "h", y: -0.24 },
        paper_bgcolor: "transparent",
        plot_bgcolor: "transparent",
      }),
      getPlotlyConfig()
    );

    const checkpoints = [1, 2, 3, 5, 10, 15, 20].filter((y) => y <= yearsNeg.length);
    document.getElementById("mc-prob-tbody").innerHTML = checkpoints
      .map((yr) => {
        const idx = yr - 1;
        const pCons = mcAll.conservative.prob_negative_by_year[idx].prob_negative_real_return;
        const pBal = mcAll.balanced.prob_negative_by_year[idx].prob_negative_real_return;
        const pAgg = mcAll.aggressive.prob_negative_by_year[idx].prob_negative_real_return;
        const selRow = mc.prob_negative_by_year[idx];
        return `
          <tr>
            <td><strong>Year ${yr}</strong></td>
            <td class="num">${fmtPct(pCons, 1)}</td>
            <td class="num">${fmtPct(pBal, 1)}</td>
            <td class="num ${pAgg > 0.1 ? "val-neg" : ""}">${fmtPct(pAgg, 1)}</td>
            <td class="num"><strong>${fmtUSD(selRow.median_real * scale)}</strong></td>
            <td class="num">${fmtUSD(selRow.p10_real * scale)}</td>
            <td class="num">${fmtUSD(selRow.p90_real * scale)}</td>
          </tr>`;
      })
      .join("");
  }

  // ---------------------------------------------------------------------------
  // TAB 5: FIRE Simulator & Life-Cycle Spending (100% Client-Side)
  // ---------------------------------------------------------------------------
  function runClientFireSim(params) {
    const {
      currentAge,
      fireAge,
      lifeExp,
      initialWealth,
      monthlyContribution,
      baseSpend,
      numChildren,
      youngestAge,
      spendingRegime,
      muMonthlyReal,
      volMonthlyReal,
      nSim = 800,
    } = params;

    const totalYears = Math.max(1, lifeExp - currentAge);
    const totalMonths = totalYears * 12;
    const z = generateGaussianMatrix(nSim, totalMonths, 42);

    const ages = [];
    const selectedSpending = [];
    const fixedSpending = [];
    for (let y = 0; y <= totalYears; y++) {
      const age = currentAge + y;
      ages.push(age);
      selectedSpending.push(
        monthlyRealSpending(baseSpend, age, currentAge, numChildren, youngestAge, spendingRegime)
      );
      fixedSpending.push(baseSpend);
    }

    function simulatePaths(w0, startAge, fAge, endAge, monthlyExpenses, contrib, zArr, zOffsetMonths) {
      const years = endAge - startAge;
      const wealth = new Float64Array(nSim);
      const ruined = new Uint8Array(nSim);
      wealth.fill(w0);

      const snapshots = new Array(years + 1);
      snapshots[0] = Float64Array.from(wealth);

      let mPtr = zOffsetMonths;
      for (let y = 0; y < years; y++) {
        const inDrawdown = startAge + y >= fAge;
        const spendM = monthlyExpenses[y];
        for (let m = 0; m < 12; m++) {
          for (let s = 0; s < nSim; s++) {
            const zVal = zArr[s * totalMonths + mPtr];
            let rM = muMonthlyReal + volMonthlyReal * zVal;
            if (rM < -0.95) rM = -0.95;
            if (inDrawdown) {
              if (!ruined[s]) {
                const nextW = wealth[s] * (1 + rM) - spendM;
                if (nextW <= 0) {
                  wealth[s] = 0;
                  ruined[s] = 1;
                } else {
                  wealth[s] = nextW;
                }
              }
            } else {
              const nextW = wealth[s] * (1 + rM) + contrib;
              wealth[s] = nextW > 0 ? nextW : 0;
            }
          }
          mPtr++;
        }
        snapshots[y + 1] = Float64Array.from(wealth);
      }

      let ruinCount = 0;
      for (let s = 0; s < nSim; s++) ruinCount += ruined[s];
      return { ruinPct: ruinCount / nSim, snapshots };
    }

    const mainRun = simulatePaths(
      initialWealth,
      currentAge,
      fireAge,
      lifeExp,
      selectedSpending,
      monthlyContribution,
      z,
      0
    );

    const p10 = [];
    const p50 = [];
    const p90 = [];
    for (let y = 0; y <= totalYears; y++) {
      const sorted = Array.from(mainRun.snapshots[y]).sort((a, b) => a - b);
      p10.push(percentileSorted(sorted, 10));
      p50.push(percentileSorted(sorted, 50));
      p90.push(percentileSorted(sorted, 90));
    }

    const idxFire = Math.min(Math.max(0, fireAge - currentAge), totalYears);
    const wealthAtFire = p50[idxFire];

    const drawdownYears = Math.max(1, lifeExp - fireAge);
    const shapeFactors = [];
    for (let y = idxFire; y < totalYears; y++) {
      shapeFactors.push(selectedSpending[y] / baseSpend);
    }

    let lo = 0.005;
    let hi = 0.15;
    for (let iter = 0; iter < 18; iter++) {
      const mid = 0.5 * (lo + hi);
      const testExpenses = shapeFactors.map((f) => (mid / 12) * f);
      const res = simulatePaths(1.0, fireAge, fireAge, lifeExp, testExpenses, 0, z, idxFire * 12);
      if (res.ruinPct <= 0.05) lo = mid;
      else hi = mid;
    }
    const swrAnnual = lo;

    const rRealM = Math.max(muMonthlyReal, 0);
    const drawdownMonths = drawdownYears * 12;
    const perpetualIncome = wealthAtFire * rRealM;
    const principalDrawdownIncome =
      rRealM > 1e-9
        ? wealthAtFire * (rRealM / (1 - Math.pow(1 + rRealM, -drawdownMonths)))
        : wealthAtFire / drawdownMonths;

    return {
      ages,
      p10,
      p50,
      p90,
      selectedSpending,
      fixedSpending,
      ruinRisk: mainRun.ruinPct,
      swrAnnual,
      wealthAtFire,
      firstFireSpend: selectedSpending[idxFire],
      perpetualIncome,
      principalDrawdownIncome,
    };
  }

  function renderArea4() {
    const portKey = document.getElementById("fire-portfolio").value;
    let cart;
    if (portKey === "custom") {
      const cs = computeCustomPortfolioStats();
      cart = cs.valid ? cs : getActivePortfolios().balanced;
    } else {
      cart = getActivePortfolios()[portKey];
    }

    let currentAge = parseInt(document.getElementById("fire-current-age").value, 10) || 35;
    let fireAge = parseInt(document.getElementById("fire-target-age").value, 10) || 55;
    let lifeExp = parseInt(document.getElementById("fire-life-exp").value, 10) || 95;
    const initialWealth = Math.max(0, parseFloat(document.getElementById("fire-net-worth").value) || 0);
    const monthlyContribution = Math.max(0, parseFloat(document.getElementById("fire-contribution").value) || 0);
    const baseSpend = Math.max(100, parseFloat(document.getElementById("fire-base-spend").value) || 6000);
    const numChildren = parseInt(document.getElementById("fire-num-children").value, 10) || 0;
    const youngestInput = document.getElementById("fire-youngest-age");
    youngestInput.disabled = numChildren === 0;
    const youngestAge = Math.max(0, parseInt(youngestInput.value, 10) || 0);

    if (lifeExp <= currentAge + 1) lifeExp = currentAge + 2;
    if (fireAge < currentAge) fireAge = currentAge;
    if (fireAge >= lifeExp) fireAge = lifeExp - 1;

    const noteEl = document.getElementById("fire-empty-nest-note");
    if (numChildren === 0) {
      noteEl.textContent = "No dependents entered: children spending add-on = 0% across all ages.";
    } else {
      const emptyNestAge = currentAge + Math.max(0, 23 - youngestAge);
      const addLabel = numChildren === 1 ? "+25%" : numChildren === 2 ? "+45%" : "+60%";
      if (youngestAge >= 23) {
        noteEl.textContent = `Youngest child is already ${youngestAge} (≥ 23): Empty Nest trigger already active (+0% add-on).`;
      } else {
        noteEl.textContent = `Children add-on of ${addLabel} active until your age ${emptyNestAge} (when youngest turns 23 — automatic Empty Nest trigger).`;
      }
    }

    const sim = runClientFireSim({
      currentAge,
      fireAge,
      lifeExp,
      initialWealth,
      monthlyContribution,
      baseSpend,
      numChildren,
      youngestAge,
      spendingRegime: STATE.fireRegime,
      muMonthlyReal: cart.mu_monthly_real,
      volMonthlyReal: cart.vol_monthly_real,
      nSim: 800,
    });

    const ruinCls =
      sim.ruinRisk <= 0.05 ? "kpi-ok" : sim.ruinRisk <= 0.15 ? "kpi-warn" : "kpi-danger";

    document.getElementById("fire-kpi-cards").innerHTML = `
      <div class="kpi-card ${ruinCls}">
        <div class="kpi-label">Probability of Ruin</div>
        <div class="kpi-value">${fmtPct(sim.ruinRisk, 1)}</div>
        <div class="kpi-sub">Prudent target: ≤ 5.0% through age ${lifeExp}</div>
      </div>
      <div class="kpi-card kpi-accent">
        <div class="kpi-label">Safe Withdrawal Rate (SWR)</div>
        <div class="kpi-value">${fmtPct(sim.swrAnnual, 2)} p.a.</div>
        <div class="kpi-sub">Max initial withdrawal (≤ 5% ruin risk)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Perpetual vs. Drawdown Income</div>
        <div class="kpi-value">${fmtUSD(sim.perpetualIncome)}/mo</div>
        <div class="kpi-sub">Drawing down principal: <strong>${fmtUSD(sim.principalDrawdownIncome)}/mo</strong></div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Median Wealth at Age ${fireAge}</div>
        <div class="kpi-value">${fmtUSD(sim.wealthAtFire)}</div>
        <div class="kpi-sub">Year-1 FIRE monthly spend: ${fmtUSD(sim.firstFireSpend)}/mo</div>
      </div>
    `;

    const shapes = [
      {
        type: "line",
        x0: fireAge,
        x1: fireAge,
        y0: 0,
        y1: 1,
        yref: "paper",
        line: { color: "#059669", width: 2, dash: "dot" },
      },
    ];
    const annotations = [
      {
        x: fireAge,
        y: 1.02,
        yref: "paper",
        text: `FIRE (${fireAge})`,
        showarrow: false,
        font: { size: 11, color: "#059669", weight: "bold" },
      },
    ];

    if (numChildren > 0 && youngestAge < 23) {
      const emptyNestAge = currentAge + (23 - youngestAge);
      if (emptyNestAge > currentAge && emptyNestAge < lifeExp) {
        shapes.push({
          type: "line",
          x0: emptyNestAge,
          x1: emptyNestAge,
          y0: 0,
          y1: 1,
          yref: "paper",
          line: { color: "#d97706", width: 1.5, dash: "dash" },
        });
        annotations.push({
          x: emptyNestAge,
          y: 0.34,
          yref: "paper",
          text: `Empty Nest (${emptyNestAge})`,
          showarrow: false,
          font: { size: 10, color: "#d97706" },
        });
      }
    }

    Plotly.newPlot(
      "chart-fire-sync",
      [
        {
          type: "scatter",
          mode: "lines",
          name: "Net Worth P90",
          x: sim.ages,
          y: sim.p90,
          yaxis: "y",
          line: { color: "rgba(37,99,235,0.28)", width: 1 },
          hovertemplate: "Age %{x}<br>P90: $%{y:,.0f}<extra></extra>",
        },
        {
          type: "scatter",
          mode: "lines",
          name: "P10–P90 Band",
          x: sim.ages,
          y: sim.p10,
          yaxis: "y",
          fill: "tonexty",
          fillcolor: "rgba(37,99,235,0.14)",
          line: { color: "#dc2626", width: 1.5, dash: "dot" },
          hovertemplate: "Age %{x}<br>P10 (Stress): $%{y:,.0f}<extra></extra>",
        },
        {
          type: "scatter",
          mode: "lines",
          name: "Median Net Worth (P50)",
          x: sim.ages,
          y: sim.p50,
          yaxis: "y",
          line: { color: "#1d4ed8", width: 3 },
          hovertemplate: "Age %{x}<br>Median: $%{y:,.0f}<extra></extra>",
        },
        {
          type: "scatter",
          mode: "lines",
          name: STATE.fireRegime === "lifecycle" ? "Real Spending (Life-Cycle)" : "Real Spending (Fixed)",
          x: sim.ages,
          y: sim.selectedSpending,
          yaxis: "y2",
          line: { color: "#d97706", width: 3, shape: "hv" },
          fill: "tozeroy",
          fillcolor: "rgba(217,119,6,0.12)",
          hovertemplate: "Age %{x}<br>Monthly Spend: $%{y:,.0f}<extra></extra>",
        },
        {
          type: "scatter",
          mode: "lines",
          name: "Fixed Spending Reference",
          x: sim.ages,
          y: sim.fixedSpending,
          yaxis: "y2",
          line: { color: "#64748b", width: 1.5, dash: "dash" },
          hovertemplate: "Age %{x}<br>Fixed: $%{y:,.0f}<extra></extra>",
        },
      ],
      getResponsivePlotlyLayout({
        margin: { l: 78, r: 22, t: 28, b: 48 },
        xaxis: { title: "Age (Years)", gridcolor: "#e2e8f0" },
        yaxis: {
          domain: [0.38, 1.0],
          title: "Real Net Worth ($)",
          tickprefix: "$",
          gridcolor: "#e2e8f0",
        },
        yaxis2: {
          domain: [0.0, 0.3],
          title: "Spend/Mo ($)",
          tickprefix: "$",
          gridcolor: "#e2e8f0",
          rangemode: "tozero",
        },
        shapes,
        annotations,
        legend: { orientation: "h", y: -0.15 },
        paper_bgcolor: "transparent",
        plot_bgcolor: "transparent",
      }),
      getPlotlyConfig()
    );
  }

  // ---------------------------------------------------------------------------
  // Event Wiring
  // ---------------------------------------------------------------------------
  function syncMiniTabs(containerId, activeVal, attrName = "port") {
    document.querySelectorAll(`#${containerId} .mini-tab`).forEach((btn) => {
      btn.classList.toggle("active", String(btn.dataset[attrName]) === String(activeVal));
    });
  }

  function renderTab3CustomBuilder() {
    renderCustomBuilderControls();
    updateCustomComparisonAndFrontier();
  }

  function setActiveTab(tabId) {
    STATE.activeTab = tabId;
    document.querySelectorAll(".tab-nav-btn").forEach((btn) => {
      const isAct = btn.dataset.tab === tabId;
      btn.classList.toggle("active", isAct);
      btn.setAttribute("aria-selected", isAct ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === tabId);
    });
    renderActiveTab();
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function renderActiveTab() {
    updateRegimeBadges();
    updateRealEstateSummaryBanner();
    if (STATE.activeTab === "tab-1") renderArea1();
    else if (STATE.activeTab === "tab-2") renderArea2();
    else if (STATE.activeTab === "tab-3") renderTab3CustomBuilder();
    else if (STATE.activeTab === "tab-4") renderArea3();
    else if (STATE.activeTab === "tab-5") renderArea4();
  }

  function renderAllAreas() {
    renderActiveTab();
  }

  function bindEvents() {
    document.querySelectorAll(".tab-nav-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        setActiveTab(btn.dataset.tab);
      });
    });

    document.querySelectorAll("[data-regime]").forEach((btn) => {
      btn.addEventListener("click", () => {
        STATE.regime = btn.dataset.regime;
        document.querySelectorAll("[data-regime]").forEach((b) =>
          b.classList.toggle("active", b.dataset.regime === STATE.regime)
        );
        renderAllAreas();
      });
    });

    const slider = document.getElementById("months-slider");
    const maxMonths = STATE.data.monthly_series?.dates?.length || 240;
    slider.max = String(maxMonths);
    slider.value = String(maxMonths);
    STATE.monthsWindow = maxMonths;

    slider.addEventListener("input", () => {
      STATE.monthsWindow = parseInt(slider.value, 10) || maxMonths;
      syncMiniTabs("months-presets", STATE.monthsWindow, "months");
      renderArea1();
    });

    document.querySelectorAll("#months-presets .mini-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        const m = Math.min(maxMonths, parseInt(btn.dataset.months, 10) || maxMonths);
        STATE.monthsWindow = m;
        slider.value = String(m);
        syncMiniTabs("months-presets", m, "months");
        renderArea1();
      });
    });

    ["re-yield", "re-appreciation", "re-vacancy", "re-tax", "re-vol"].forEach((id) => {
      const el = document.getElementById(id);
      if (el) el.addEventListener("input", () => applyRealEstateInputsClientSide(false));
    });
    const resetReBtn = document.getElementById("btn-reset-re");
    if (resetReBtn) {
      resetReBtn.addEventListener("click", () => applyRealEstateInputsClientSide(true));
    }

    document.getElementById("asset-search-input").addEventListener("input", (e) => {
      STATE.searchQuery = e.target.value || "";
      renderAssetsTable();
    });

    document.querySelectorAll("#asset-scope-tabs .mini-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        STATE.assetScope = btn.dataset.scope;
        syncMiniTabs("asset-scope-tabs", STATE.assetScope, "scope");
        renderArea1();
      });
    });

    document.querySelectorAll("[data-opt-index]").forEach((btn) => {
      btn.addEventListener("click", () => {
        STATE.optIndex = btn.dataset.optIndex;
        syncMiniTabs("opt-index-tabs", STATE.optIndex, "optIndex");
        syncMiniTabs("opt-index-tabs-tab3", STATE.optIndex, "optIndex");
        syncMiniTabs("opt-index-tabs-tab4", STATE.optIndex, "optIndex");
        renderActiveTab();
      });
    });

    document.querySelectorAll("[data-copy-port]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const key = btn.dataset.copyPort;
        const reg = getActiveRegimeData();
        const weights = getActivePortfolios()[key].weights;
        const next = {};
        reg.eligible_assets.forEach((id) => {
          next[id] = Math.round((weights[id] || 0) * 1000) / 10;
        });
        STATE.customWeights = next;
        renderCustomBuilderControls();
        updateCustomComparisonAndFrontier();
      });
    });

    document.getElementById("btn-normalize-custom").addEventListener("click", () => {
      const elig = getActiveRegimeData().eligible_assets;
      const sum = elig.reduce((acc, id) => acc + Math.max(0, Number(STATE.customWeights[id] || 0)), 0);
      if (sum > 0) {
        let running = 0;
        elig.forEach((id, idx) => {
          if (idx === elig.length - 1) {
            STATE.customWeights[id] = Math.max(0, Math.round((100 - running) * 10) / 10);
          } else {
            const norm = Math.round((Math.max(0, Number(STATE.customWeights[id] || 0)) / sum) * 1000) / 10;
            STATE.customWeights[id] = norm;
            running += norm;
          }
        });
        renderCustomBuilderControls();
        updateCustomComparisonAndFrontier();
      }
    });

    document.getElementById("btn-zero-custom").addEventListener("click", () => {
      const elig = getActiveRegimeData().eligible_assets;
      elig.forEach((id) => (STATE.customWeights[id] = 0));
      renderCustomBuilderControls();
      updateCustomComparisonAndFrontier();
    });

    document.querySelectorAll("#assets-table thead th[data-sort]").forEach((th) => {
      th.addEventListener("click", () => {
        const col = th.dataset.sort;
        if (STATE.sortCol === col) {
          STATE.sortAsc = !STATE.sortAsc;
        } else {
          STATE.sortCol = col;
          STATE.sortAsc = col === "name" || col === "asset_class";
        }
        renderAssetsTable();
      });
    });

    document.querySelectorAll("#area2-portfolio-tabs .mini-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        STATE.area2Port = btn.dataset.port;
        syncMiniTabs("area2-portfolio-tabs", STATE.area2Port);
        renderArea2();
      });
    });

    document.getElementById("recipe-amount").addEventListener("input", (e) => {
      const val = parseFloat(e.target.value);
      if (Number.isFinite(val) && val > 0) {
        STATE.recipeAmount = val;
        renderArea2();
      }
    });

    document.querySelectorAll("#area3-portfolio-tabs .mini-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        STATE.area3Port = btn.dataset.port;
        syncMiniTabs("area3-portfolio-tabs", STATE.area3Port);
        renderArea3();
      });
    });

    document.getElementById("mc-initial-capital").addEventListener("input", (e) => {
      const val = parseFloat(e.target.value);
      if (Number.isFinite(val) && val > 0) {
        STATE.mcInitialCapital = val;
        renderArea3();
      }
    });

    document.querySelectorAll("[data-fire-regime]").forEach((btn) => {
      btn.addEventListener("click", () => {
        STATE.fireRegime = btn.dataset.fireRegime;
        document.querySelectorAll("[data-fire-regime]").forEach((b) =>
          b.classList.toggle("active", b.dataset.fireRegime === STATE.fireRegime)
        );
        renderArea4();
      });
    });

    [
      "fire-portfolio",
      "fire-current-age",
      "fire-target-age",
      "fire-life-exp",
      "fire-net-worth",
      "fire-contribution",
      "fire-base-spend",
      "fire-num-children",
      "fire-youngest-age",
    ].forEach((id) => {
      const el = document.getElementById(id);
      el.addEventListener("input", renderArea4);
      el.addEventListener("change", renderArea4);
    });

    let resizeTimer = null;
    let lastViewportWidth = window.innerWidth;
    window.addEventListener("resize", () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(() => {
        const currentWidth = window.innerWidth;
        if (Math.abs(currentWidth - lastViewportWidth) >= 20) {
          lastViewportWidth = currentWidth;
          if (STATE.data) {
            renderActiveTab();
          }
        } else if (typeof Plotly !== "undefined" && Plotly.Plots) {
          document.querySelectorAll(".chart-box").forEach((el) => {
            if (el.data && el.offsetParent !== null) {
              Plotly.Plots.resize(el);
            }
          });
        }
      }, 220);
    });
  }

  async function init() {
    try {
      const rawData = await loadDashboardData();
      STATE.originalDataSnapshot = JSON.parse(JSON.stringify(rawData));
      STATE.data = rawData;

      const def = rawData.real_estate_defaults;
      if (def) {
        document.getElementById("re-yield").value = (def.gross_rental_yield * 100).toFixed(1);
        document.getElementById("re-appreciation").value = (def.estimated_appreciation * 100).toFixed(1);
        document.getElementById("re-vacancy").value = (def.vacancy_and_costs * 100).toFixed(1);
        document.getElementById("re-tax").value = (def.tax_rate * 100).toFixed(1);
        document.getElementById("re-vol").value = (def.estimated_volatility * 100).toFixed(1);
      }

      ensureCustomWeightsForRegime();
      bindEvents();
      renderMacroCards();
      renderAllAreas();
    } catch (err) {
      const box = document.getElementById("load-error");
      box.textContent = err.message || String(err);
      box.classList.remove("hidden");
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
