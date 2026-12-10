<div align="center">

# MRVAR - Market Risk VaR/ES & Basel FRTB Backtesting
### Five One-Day VaR99 / ES97.5 Engines, Kupiec & Christoffersen Coverage, Basel Traffic Light, Acerbi-Szekely Z2 & Capital Proxies

<br/>

![Data](https://img.shields.io/badge/Data-Yahoo%20Finance%202003--2025-0F2942?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![Backtest](https://img.shields.io/badge/OOS%20Backtest-4%2C683%20days%20(2008--2025)-0F766E?style=flat-square)
![Red Zone](https://img.shields.io/badge/BRW%20Red--Zone%20Days-0.00%25-0F766E?style=flat-square)
![Capital](https://img.shields.io/badge/Basel%202.5%20Capital-%E2%88%9210.1%25%20vs%20HS-B45309?style=flat-square)
![Charter](https://img.shields.io/badge/Charter-ELMAS.md%20Compliant-0F766E?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-64748B?style=flat-square)

**A trading-floor market-risk engine on a $100M multi-asset book: 22 years of real prices, five VaR / Expected Shortfall models forecast strictly out-of-sample, and the full Basel / FRTB backtesting toolkit a model-validation team applies before a model is allowed to set capital.**

</div>

<br/>

<table align="center">
<tr>
<td align="center"><h2>5,748</h2><sub>daily book P&L observations (2003–2025)</sub></td>
<td align="center"><h2>4,683</h2><sub>out-of-sample backtest days (2008–2025)</sub></td>
<td align="center"><h2>1.303%</h2><sub>BRW exception rate (target 1.00%)</sub></td>
<td align="center"><h2>0.00%</h2><sub>BRW days in Basel red zone</sub></td>
<td align="center"><h2>-0.349</h2><sub>BRW ES Z2 (green zone)</sub></td>
<td align="center"><h2>-10.1%</h2><sub>Basel 2.5 capital vs plain HS</sub></td>
</tr>
</table>

---

## Table of Contents

1. [Problem & Zero-Look-Ahead Protocol](#problem--zero-look-ahead-protocol)
2. [Key Contributions](#key-contributions)
3. [Tech Stack](#tech-stack)
4. [System Architecture](#system-architecture)
5. [Trading Book, Variables & Hyperparameters](#trading-book-variables--hyperparameters)
6. [Mathematical Formulation](#mathematical-formulation)
7. [99% VaR Coverage Backtest (2008–2025)](#99-var-coverage-backtest-20082025)
8. [Expected Shortfall Z2 Test & Capital](#expected-shortfall-z2-test--capital)
9. [Stress Windows](#stress-windows)
10. [Visual Evidence & Interactive Dashboard](#visual-evidence--interactive-dashboard)
11. [Quickstart & Reproduction](#quickstart--reproduction)
12. [Project Structure](#project-structure)
13. [Scientific Conclusion](#scientific-conclusion)
14. [Roadmap](#roadmap)
15. [FAQ](#faq)
16. [Author](#author)

---

## Problem & Zero-Look-Ahead Protocol

A bank's internal market-risk model sets regulatory capital only if it survives backtesting: under Basel 2.5 the supervisor counts how many days in the last 250 the realized loss exceeded the 99% VaR (the *traffic light*) and raises the capital multiplier accordingly; under FRTB the metric becomes the 97.5% Expected Shortfall. A model that is too cheap is punished by the multiplier, a model that is too conservative wastes capital. `MRVAR` measures that trade-off on **real market data**:

1. **Strict out-of-sample forecasting**: the forecast for day `t` uses returns up to `t-1` only. GARCH parameters are re-estimated every 21 days on the trailing 750 days and then frozen for the next block (verified by a dedicated look-ahead test).
2. **Common backtest window**: all five models are aligned on the same `4,683` days (`2008-01-02` to `2025-12-30`), which includes the 2008 crash, the 2011 euro-debt crisis, COVID-19 and the 2022 rates shock.
3. **Full validation toolkit**: Kupiec proportion-of-failures, Christoffersen independence and conditional coverage, rolling Basel traffic light, Acerbi-Szekely Z2 for ES, and Basel 2.5 / FRTB-style capital proxies.

---

## Key Contributions

| Component | Implementation | Impact |
|---|---|---|
| **Market Data Loader** | `yfinance` adjusted closes for 8 instruments from 2003-12-01, calendar alignment across equity, rates, credit, gold and FX | Real multi-asset history covering 4 crises |
| **Constant-Mix Trading Book** | $100M book rebalanced daily to fixed weights, daily P&L in USD | One P&L series every model is judged on |
| **Five VaR / ES Engines** | Plain HS, age-weighted HS (BRW), RiskMetrics EWMA Normal, GARCH(1,1)-t, Filtered HS | From no dynamics to full volatility filtering |
| **Look-Ahead-Free GARCH** | Refit every 21 days on the trailing 750 days with `arch`, parameters frozen until the next refit | Day-`t` forecast never sees day `t` |
| **Basel Backtesting Toolkit** | Kupiec POF, Christoffersen independence and conditional coverage, rolling 250-day traffic light, Acerbi-Szekely Z2 | Supervisory view of each model |
| **Capital Engine** | Basel 2.5 VaR charge with plus factor, FRTB-style ES proxy, 10-day scaling | Turns coverage into dollars of capital |
| **Stress-Window Audit** | Exception counts in GFC 2008-09, euro debt 2011, COVID 2020, rates shock 2022 | Shows where each model breaks |

---

## Tech Stack

| Layer | Tools |
|---|---|
| **Language & Shell** | Python 3.10+, PowerShell (`run.ps1`) |
| **Data** | `yfinance`, `pandas`, `numpy` |
| **Volatility Models** | `arch` (GARCH(1,1) Student-t), NumPy EWMA and weighted historical simulation |
| **Statistics** | `scipy.stats` (chi-square tests, Student-t and Normal quantiles) |
| **Visualization** | `matplotlib` (300 DPI PNG), `plotly` (HTML dashboard) |
| **Notebook** | `jupyter`, `nbconvert` |
| **Testing** | `pytest` (13 tests: look-ahead guard, coverage tests, traffic light, capital, `ELMAS.md` AST audit) |

---

## System Architecture

```mermaid
flowchart LR
    A["Yahoo Finance adjusted closes (8 instruments, 2003-2025)"] --> B["Calendar alignment & $100M constant-mix P&L"]
    B --> C["HS 250d & Age-Weighted HS (BRW)"]
    B --> D["RiskMetrics EWMA Normal"]
    B --> E["GARCH(1,1)-t (21-day refit) & Filtered HS"]
    C --> F["Kupiec / Christoffersen / Traffic Light"]
    D --> F
    E --> F
    F --> G["ES Z2 test, Basel 2.5 & FRTB capital, stress windows"]
    G --> H["300 DPI PNGs & Plotly dashboard"]

    style A fill:#F1F5F9,stroke:#0F2942,color:#0F172A
    style B fill:#CCFBF1,stroke:#0F766E,color:#0F172A
    style F fill:#FEF3C7,stroke:#B45309,color:#0F172A
    style G fill:#FEE2E2,stroke:#B91C1C,color:#0F172A
    style H fill:#E0F2FE,stroke:#0F2942,color:#0F172A
```

---

## Trading Book, Variables & Hyperparameters

| Instrument | Weight | Risk Factor |
|---|---:|---|
| `SPY` | 25% | US large-cap equity |
| `EFA` / `EEM` | 10% / 10% | Developed ex-US / emerging-market equity |
| `IEF` / `TLT` | 15% / 10% | 7–10y / 20y+ US Treasury duration |
| `LQD` | 15% | Investment-grade credit spread + duration |
| `GC=F` | 10% | COMEX gold front-month futures |
| `EURUSD=X` | 5% | EUR/USD spot FX |

| Model | Volatility Dynamics | Tail Shape |
|---|---|---|
| **Historical Simulation 250d** | None (equal weights, one year) | Empirical |
| **Age-Weighted HS (BRW 0.98)** | Exponential age weights (half-life ≈ 34 days) | Empirical |
| **RiskMetrics EWMA Normal** | EWMA `λ = 0.94` | Gaussian |
| **GARCH(1,1) Student-t** | GARCH, refit every 21 days on 750 days | Student-t (fitted `ν`) |
| **Filtered HS (GARCH)** | GARCH-filtered residuals rescaled by today's σ | Empirical residuals |

| Hyperparameter | Value | Purpose |
|---|---|---|
| `var_level` / `es_level` | `0.99` / `0.975` | Basel 2.5 VaR and FRTB ES confidence |
| `traffic_light_window` | `250` | Supervisory exception count window |
| `capital_avg_window` / `holding_period_days` | `60` / `10` | Basel averaging and √10 horizon scaling |
| `garch_window` / `garch_refit_every` | `750` / `21` | Three-year estimation, monthly recalibration |

---

## Mathematical Formulation

### 1. VaR and ES

For the loss $L_t = -\text{P\&L}_t$ and information up to $t-1$:

$$\text{VaR}^{\alpha}_t = \inf\{\ell : P(L_t \le \ell \mid \mathcal{F}_{t-1}) \ge \alpha\}, \qquad \text{ES}^{\alpha}_t = E[L_t \mid L_t \ge \text{VaR}^{\alpha}_t, \mathcal{F}_{t-1}]$$

with $\alpha = 0.99$ for VaR and $0.975$ for ES.

### 2. Volatility Models

$$\text{EWMA:}\quad \sigma_t^2 = \lambda \sigma_{t-1}^2 + (1 - \lambda) r_{t-1}^2, \quad \lambda = 0.94$$

$$\text{GARCH(1,1)-t:}\quad \sigma_t^2 = \omega + a\, r_{t-1}^2 + b\, \sigma_{t-1}^2, \quad r_t = \sigma_t \sqrt{\tfrac{\nu - 2}{\nu}}\, \varepsilon_t,\ \varepsilon_t \sim t_\nu$$

**Age-weighted HS (BRW)**: observation $k$ days old gets weight $w_k \propto 0.98^{k}$ over the last 250 days. **Filtered HS**: standardized residuals $r_s / \sigma_s$ are rescaled by today's $\sigma_t$ before taking empirical quantiles.

### 3. Kupiec Proportion of Failures

With $x$ exceptions in $T$ days and $p = 0.01$, $\hat{p} = x/T$:

$$LR_{\text{POF}} = -2 \ln\frac{(1-p)^{T-x} p^{x}}{(1-\hat{p})^{T-x} \hat{p}^{x}} \sim \chi^2_1$$

Christoffersen adds a first-order Markov test of exception clustering ($LR_{\text{IND}} \sim \chi^2_1$) and $LR_{\text{CC}} = LR_{\text{POF}} + LR_{\text{IND}} \sim \chi^2_2$.

### 4. Acerbi-Szekely Z2

$$Z_2 = 1 - \frac{1}{T \cdot 0.025}\sum_{t=1}^{T} \frac{L_t\, \mathbb{1}[L_t > \text{VaR}^{0.975}_t]}{\text{ES}^{0.975}_t}$$

Negative values mean the ES forecast is too low.

### 5. Capital

$$K^{\text{B2.5}}_t = \sqrt{10}\,\max\left(\text{VaR}_{t},\ (3 + k_t)\,\overline{\text{VaR}}_{60}\right), \qquad K^{\text{FRTB}}_t = \sqrt{10}\,\max\left(\text{ES}_{t},\ (1.5 + k_t)\,\overline{\text{ES}}_{60}\right)$$

where $k_t$ is the Basel plus factor from the trailing 250-day exception count (0 in green, table value in yellow, 1 in red).

---

## 99% VaR Coverage Backtest (2008–2025)

| Model | Exceptions | Rate | Kupiec p | Christoffersen p | CC p | Red-Zone Days | Worst 250d |
|---|---:|---:|---:|---:|---:|---:|---:|
| Historical Simulation 250d | 68 | 1.452% | 0.0036 | 0.0000 | 0.0000 | 0.59% | 10 |
| **Age-Weighted HS (BRW 0.98)** | **61** | **1.303%** | **0.0468** | 0.0001 | 0.0001 | **0.00%** | **8** |
| RiskMetrics EWMA Normal | 85 | 1.815% | 0.0000 | 0.0050 | 0.0000 | 3.68% | 11 |
| GARCH(1,1) Student-t | 64 | 1.367% | 0.0169 | 0.0000 | 0.0000 | 1.38% | 10 |
| Filtered HS (GARCH) | 65 | 1.388% | 0.0117 | 0.0021 | 0.0004 | 0.00% | 8 |

---

## Expected Shortfall Z2 Test & Capital

| Model | ES Z2 | ES Zone | Mean Basel 2.5 Capital | Mean FRTB-ES Capital |
|---|---:|---|---:|---:|
| Historical Simulation 250d | -0.352 | green | $15.93M | $8.70M |
| **Age-Weighted HS (BRW 0.98)** | -0.349 | green | **$14.31M** | $7.16M |
| RiskMetrics EWMA Normal | -0.569 | green | $12.79M | $7.05M |
| GARCH(1,1) Student-t | **-0.102** | green | $13.51M | $7.38M |
| Filtered HS (GARCH) | -0.179 | green | $14.35M | $7.89M |

Capital figures are 10-day charges per $100M book. The FRTB column is a single-desk ES proxy (multiplier `1.5 + plus factor`), not the full liquidity-horizon cascade.

---

## Stress Windows

| Model | GFC 2008-09 | Euro Debt 2011 | COVID 2020 | Rates Shock 2022 |
|---|---:|---:|---:|---:|
| Historical Simulation 250d | 8 | 7 | 8 | 8 |
| Age-Weighted HS (BRW 0.98) | 3 | 3 | 5 | 6 |
| RiskMetrics EWMA Normal | 4 | 2 | 6 | 6 |
| GARCH(1,1) Student-t | 5 | 3 | 6 | 5 |
| Filtered HS (GARCH) | 4 | 5 | 4 | 3 |
| *Worst daily loss in window* | *$5.12M* | *$2.34M* | *$5.48M* | *$2.85M* |

---

## Visual Evidence & Interactive Dashboard

- **Interactive Plotly Dashboard**: [`artifacts/dashboard.html`](artifacts/dashboard.html)
- **Executed Notebook**: [`notebooks/mrvar_market_risk_backtesting_study.ipynb`](notebooks/mrvar_market_risk_backtesting_study.ipynb)

<div align="center">
  <img src="images/mrvar_pnl_var_exceptions.png" alt="Daily P&L vs 99% VaR" width="95%"/>
  <br/>
  <sub>Figure 1: Daily P&L against plain HS and BRW 99% VaR, with BRW exceptions; the COVID zoom shows plain HS reacting days late.</sub>
</div>
<br/>
<div align="center">
  <img src="images/mrvar_basel_traffic_light.png" alt="Basel traffic light" width="95%"/>
  <br/>
  <sub>Figure 2: Trailing 250-day exception counts on the Basel green / yellow / red bands; EWMA Normal is the only model stuck in red through 2020.</sub>
</div>
<br/>
<div align="center">
  <img src="images/mrvar_capital_es_backtest.png" alt="Capital and ES Z2" width="95%"/>
  <br/>
  <sub>Figure 3: Average Basel 2.5 / FRTB ES capital and Acerbi-Szekely Z2 statistic per model.</sub>
</div>

---

## Quickstart & Reproduction

```powershell
.\run.ps1
C:\Users\elmas\AppData\Local\Programs\Python\Python310\python.exe -m pytest -v
```

The first run downloads prices from Yahoo Finance into `data/raw/` (git-ignored) and reuses the cache afterwards.

---

## Project Structure

```text
MRVAR/
├── artifacts/
│   ├── dashboard.html                   # Plotly HTML dashboard
│   └── results.json                     # Full metrics export
├── data/
│   └── raw/                             # Cached Yahoo Finance prices (git-ignored)
├── images/
│   ├── mrvar_basel_traffic_light.png
│   ├── mrvar_capital_es_backtest.png
│   └── mrvar_pnl_var_exceptions.png
├── notebooks/
│   └── mrvar_market_risk_backtesting_study.ipynb
├── src/
│   ├── core/
│   │   ├── mrvar_config.py              # Book weights, levels, windows
│   │   └── mrvar_contracts.py           # Typed domain contracts
│   ├── ingestion/
│   │   └── yahoo_market_loader.py       # yfinance download + calendar alignment
│   ├── features/
│   │   └── trading_book_pnl.py          # Constant-mix $100M P&L
│   ├── modeling/
│   │   └── var_es_forecasters.py        # HS, BRW, EWMA, GARCH-t, FHS
│   ├── evaluation/
│   │   └── basel_backtesting.py         # Kupiec, Christoffersen, Z2, capital
│   └── visualization/
│       ├── mrvar_plotly_dashboard.py
│       └── mrvar_static_figures.py
├── tests/
│   ├── test_elmas_compliance.py
│   └── test_mrvar_var_es_backtesting.py
├── ELMAS.md                             # ElmasCore development charter
├── main.py                              # Orchestrator
├── pytest.ini
├── requirements.txt
└── run.ps1                              # One-click runner
```

---

## Scientific Conclusion

1. **No model achieves exact coverage over 18 years.** Every engine breaks its 99% VaR on 1.30% to 1.82% of days, and the Christoffersen test rejects independence for all five: exceptions arrive in clusters at regime changes, which is exactly what the Basel traffic light penalises.
2. **Age-weighting is the best trade-off.** BRW HS is the only model whose Kupiec test is borderline acceptable (`p = 0.047`), it never enters the red zone, its ES passes the Z2 test, and it needs **10.1% less Basel 2.5 capital** than plain HS, which is slow to react and spends 0.59% of days in red.
3. **Normal tails are a false economy.** RiskMetrics EWMA posts the lowest average capital on paper but the highest exception rate (1.82%) and **3.68% of days in the red zone**, where the multiplier jumps to 4 and erases the saving.
4. **GARCH-t gives the most accurate ES** (`Z2 = -0.10`), so for an FRTB desk the volatility model matters more for the tail mean than for the quantile.

Limitations: one fixed-weight book, no intraday or liquidity-horizon cascade, and `GC=F` is a rolled futures series, so roll days add a small amount of artificial P&L noise.

---

## Roadmap

- [x] Real 8-instrument book from 2003 with daily P&L
- [x] Five VaR / ES engines with look-ahead-free GARCH refits
- [x] Kupiec, Christoffersen, traffic light, Z2 and capital proxies
- [x] Stress-window exception audit
- [ ] FRTB liquidity-horizon cascade and stressed-period calibration
- [ ] Full revaluation of the bond ETFs from yield-curve factors (see YCFMD)
- [ ] Filtered HS with a multivariate DCC-GARCH instead of a single P&L series
- [ ] Rolling-weight books and options exposures

---

## FAQ

**Why does every model fail the Christoffersen test?**  
Over 18 years, exceptions bunch up when the market switches regime (2008, March 2020). Even models that react quickly need a few days to catch up, so exceptions are not independent.

**Why is the cheapest model (EWMA Normal) not the best?**  
Its Gaussian tails understate extreme losses, so it breaks often. On paper its average VaR is the lowest, but the red-zone multiplier of 4 that it triggers in 2020 wipes out that saving.

**What does age-weighting change?**  
Plain HS gives the same weight to a quiet day 11 months ago and yesterday's crash. BRW gives recent days more weight (half-life of about 34 days), so the VaR moves up quickly after a shock and comes back down when calm returns.

---
[![Architecture diagram](https://gitdiagram.com/diagram-badge.svg)](https://gitdiagram.com/elm-as/mrvar?utm_source=readme&utm_medium=badge)
## Author

<div align="center">

**ElmasCore** &bull; *From Data to Systems*

[![GitHub](https://img.shields.io/badge/GitHub-elm--as-181717?style=for-the-badge&logo=github)](https://github.com/elm-as)

</div>
