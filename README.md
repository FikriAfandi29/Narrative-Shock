# Narrative-Shock: Orthogonalized Bank Indonesia Monetary Narrative Shocks (2016–2026)

This repository provides a reproducible, code-first pipeline and ready-to-use monthly dataset of **three orthogonalized Bank Indonesia (BI) narrative shocks** extracted from BI Board of Governors Meeting (RDG) press releases via a two-stage LLM text-extraction and classification workflow, purged of macro/financial predictability and global controls.

The primary series (`bi_narrative_shocks_monthly_final.csv`, specification `extended_l3`, `K = 24`) covers **2016-08 to 2026-04 (`N = 117`)**. A leaner baseline robustness version (`bi_narrative_shocks_monthly_baseline.csv`, `K = 19`, `N = 118`) is also included.

---

## Shock Definitions

All three shocks are standardized (`mean = 0`, `sd = 1`), serially uncorrelated, and mutually orthogonal (`corr = 0.0000`) under the baseline contemporaneous ordering **Growth Info → FX Pressure → Policy**.

| Column Name | Interpretation (+1 SD) | Recommended Use | Key Caveat |
| :--- | :--- | :--- | :--- |
| `shock_policy_std` | Hawkish pure monetary policy / forward-guidance surprise | **Direct narrative shock** in Local Projections (LP) for rate transmission and real activity | Do **not** use as an external instrument in LP-IV / Proxy-SVAR (monthly `t² = 5.2` is below the weak-instrument `F > 10` threshold) |
| `shock_growth_info_std` | More optimistic BI narrative assessment of growth outlook (central bank information effect) | **Direct narrative shock** in LP for equity and real-output responses | Inflation (headline CPI) response is flat across horizons |
| `shock_fx_pressure_std` | Elevated external / Rupiah depreciation narrative stress | Contemporaneous FX-stress indicator tracking subsequent defensive BI tightening | Do **not** claim it *causes* future USD/IDR depreciation or JCI declines (`strict_post` effects are insignificant) |

---

## Read Before Using This Dataset

If you plan to use these shocks in your own empirical work, follow these boundaries to avoid misspecification or over-claiming:

1. **Use them as direct shocks in Local Projections, not as weak IVs.**  
   At meeting level the raw narrative indices explain substantial variation in policy moves, but purging and monthly aggregation reduce first-stage strength against monthly `d_bi_rate_bps` to `R² = 0.100` (`t² = 5.2` for `shock_policy_std`, `t² = 5.0` for `shock_fx_pressure_std`).
2. **Distinguish `cumulative` vs. `strict_post` responses.**  
   Always report `cumulative` responses (`y[t+h] - y[t-1]`) consistently for all `h >= 0` (do **not** mix `y[t] - y[t-1]` at `h = 0` with `y[t+h] - y[t]` at `h >= 1`, which creates an artificial jump at `h = 1`). For `shock_fx_pressure_std`, report `strict_post` (`y[t+h] - y[t]`, `h >= 1`) alongside it to show transparently that USD/IDR and JCI move mainly inside month `t`, whereas BI Rate continues rising after month `t`.
3. **Preserve Newey-West HAC spacing in subsample checks.**  
   When excluding COVID-19 (`2020-03` to `2020-06`) or `2022-01`, add **per-month dummy indicators** instead of dropping rows, so HAC lag structure does not treat non-adjacent dates as consecutive months.
4. **Do NOT use TradingView `IDCCP` or `IDCPIHU` for Indonesian CPI decomposition.**  
   If using `indo_tv_raw_check.csv`, limit usage strictly to `dxy_ws` (`TVC:DXY`) and, optionally, `cpi_food_idx` (`ECONOMICS:IDFI`, which is a **% YoY rate**, not a log index). Both `ECONOMICS:IDCCP` (core CPI) and `ECONOMICS:IDCPIHU` (administered CPI) exhibit severe splicing/rebasing breaks in TradingView (`std = 1.884` with `±9.1–9.6` log-point swings in 2023 for `IDCCP`; `std = 2.740` with a `-26.23` drop in `2019-12` for `IDCPIHU`) and distort HAC inference.

---

## Repository Structure

### Scripts
* `01_scrape_bi_rdg.py` — Scrapes BI RDG press release links and full texts (2016–2026).
* `02_extract_llm_indices.py` — Runs the two-stage LLM extraction and classification pipeline (reads credentials from `os.environ`; no hardcoded personal project IDs).
* `03_build_final_shocks.py` — Aggregates meeting indices to monthly frequency, merges macro/global controls, cleans 2026 flat tails, runs purging + orthogonalization, and exports final (`extended_l3`) and baseline (`K = 19`) shock CSVs.
* `04_local_projections.py` — Estimates Jordà Local Projections (`cumulative` and `strict_post` modes) with Newey-West HAC standard errors.
* `05_robustness_checks.py` — Reconstructs shocks for verification (`CHECK 0`) and executes outlier/winsor, ordering/spec, double-RDG, DXY/global-path diagnostic, seasonality/MA3, `strict_post`, pre-trend, `IDFI` food YoY, and 8-variable `VAR(2)` checks.

### Active Data Files
| File | Description |
| :--- | :--- |
| `bi_rate_links.json` | Scraped URLs for BI RDG press releases |
| `bi_rate_pressrelease.json` | Full scraped text of BI RDG press releases |
| `bi_hfi_stage1_extracted.json` | Stage 1 LLM extraction output |
| `bi_hfi_stage2_classified.json` | Stage 2 LLM classification output |
| `bi_rdg_hfi_llm_indices_2016_2026.csv` | Raw LLM narrative indices across meetings |
| `bi_hfi_monthly_lp_panel_2016_2026.csv` | Monthly Indonesian macro, financial, and global LP panel |
| `brent_monthly_yf.csv` | Cached monthly Brent crude oil series (`131 months, 2016-02..2026-12`) |
| `bi_rdg_meeting_panel_final.csv` | Cleaned meeting-level panel used as input to Step 3 and robustness checks |
| `bi_narrative_shocks_monthly_final.csv` | **Main shock dataset** (`extended_l3`, `K = 24`, `N = 117`, `2016-08..2026-04`) |
| `bi_narrative_shocks_monthly_baseline.csv` | **Robustness shock dataset** (`baseline`, `K = 19`, `N = 118`) |

*(Optional generated outputs from Steps 4–5: `lp_narrative_shocks_results_final.csv`, `robustness_checks_summary.csv`, `robustness_pretrends.csv`, `robustness_var_irf.csv`.)*

*(Deprecated intermediate CSVs such as `bi_rdg_shocks_meeting_clean_2016_2026.csv`, `bi_rdg_shocks_monthly_clean_2016_2026.csv`, and `bi_rdg_narrative_innovations_v2_monthly.csv` are intentionally excluded.)*

---

## Quickstart

### 1. Requirements
```bash
pip install numpy pandas statsmodels scipy
```

### 2. Run Estimation & Full Robustness Suite
Because all processed data files are committed, you can reproduce the LP tables and robustness checks directly without re-running the scraper or LLM API:

```bash
python 04_local_projections.py
python 05_robustness_checks.py
```

To rebuild shocks directly from `bi_rdg_meeting_panel_final.csv`:

```bash
python 03_build_final_shocks.py
```

### 3. Loading the Shocks in Python
```python
import pandas as pd

shocks = pd.read_csv("bi_narrative_shocks_monthly_final.csv")
panel = pd.read_csv("bi_hfi_monthly_lp_panel_2016_2026.csv")

shocks["ym"] = shocks["ym"].astype(str).str.strip()
panel["ym"] = panel["ym"].astype(str).str.strip()

shock_cols = ["shock_policy_std", "shock_growth_info_std", "shock_fx_pressure_std"]
df = panel.merge(shocks[["ym"] + shock_cols], on="ym", how="left")
```

---

## Identification & Diagnostic Summary (`extended_l3`)

The final specification purges monthly mean raw narrative indices on 2 lags of all three raw indices and extended macro/global lags (`K = 24`, `N = 117`), then applies Cholesky orthogonalization in the order `Info → FX → Policy`. Double-RDG months are `2018-05` and `2026-06` (`2018-05` falls inside the active purged sample).

| Diagnostic | `shock_policy_std` | `shock_growth_info_std` | `shock_fx_pressure_std` |
| :--- | :--- | :--- | :--- |
| AR(1) coefficient (`p`-value) | `+0.019 (0.825)` | `+0.004 (0.977)` | `-0.031 (0.746)` |
| Ljung-Box `p(1)`, `p(6)`, `p(12)` | All within `0.674–0.983` | All within `0.674–0.983` | All within `0.674–0.983` |
| `L4–L5` predictability (`UJI 2C` `p`-value) | `0.7902` | `0.3612` | `0.9981` |
| Relevance to `d_bi_rate_bps` (`R² = 0.100`) | `+3.28 bps (p = 0.0224, t² = 5.2)` | `+1.72 bps (p = 0.1642, t² = 1.9)` | `+3.47 bps (p = 0.0251, t² = 5.0)` |

Additional verification checks:
* **Exact reconstruction (`CHECK 0`):** Rebuilding `extended_l3` from `bi_rdg_meeting_panel_final.csv` matches the published CSV up to machine precision (max abs diff: `4.44e-16` policy, `2.22e-16` growth info, `2.22e-16` FX pressure).
* **Mutual orthogonality & lead-lag:** Contemporaneous pairwise correlations are `0.0000`. Correlations of `shock_policy_std` with `FX` and `Growth Info` at `t+1`, `t-1`, and `t-2` range from `-0.041` to `+0.037` (`p = 0.665–0.885`).
* **Contemporaneous global controls (`L0`) vs. `shock_policy_std`:** `d_fed_funds_rate`: `+0.017 (p = 0.859)`; `d_log_vix`: `+0.097 (p = 0.299)`; `d_log_brent`: `+0.088 (p = 0.346)`.
* **Re-orthogonalization check:** Regressing `shock_policy_std` on `FX`/`Growth` (`t, L1, L2`) and `CPI` (`L1–L4`) yields `N = 115`, `R² = 0.004`, `Adj R² = -0.092`, `Joint F = 0.05 (p = 1.0000)`—confirming no residual leakage.
* **Non-circular pre-trends (`t-5 → t-4` and `t-6 → t-5`):** 29 of 30 single-month placebo cells are insignificant at 5%; the single exception is `IPI (t-6 → t-5)` on `shock_policy_std` (`+1.16**, SE = 0.51, p = 0.023`). Note that cumulative pre-trend coordinates `h = -2` to `-4` are mechanically near zero because `L1–L3` are included in the purge; the independent cumulative horizon is `h = -5` (0/15 cells significant).

---

## Baseline Local Projections Results (Selected Horizons)

Cumulative response `y[t+h] - y[t-1]` to a `+1 SD` shock with Newey-West HAC standard errors in parentheses (`maxlags = max(h, 1)`), controlling for lagged shocks, lagged macro controls (`d_log_ipi`, `d_log_cpi`, `d_log_usdidr`, `d_log_ihsg`, `interbank_rate`), and contemporaneous global controls (`fed_funds_rate`, `log_vix`, `log_brent` from local cache). Sample size `N`: `IPI = 103–115` (`ipi_idx` ends `2026-03`), `CPI = 107–116`, `USD/IDR = 111–116`, `JCI = 111–116`, `BI Rate = 111–116`, `Interbank = 110–116`.

| Shock (`+1 SD`) | Target | `h = 0` | `h = 1` | `h = 4` | `h = 6` | `h = 12` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`shock_policy_std`** | BI Rate (pp) | `+0.03** (0.01)` | `+0.03 (0.02)` | `+0.08* (0.04)` | `+0.06 (0.05)` | `+0.11*** (0.03)` |
| | Interbank (pp) | `+0.00 (0.01)` | `+0.04 (0.03)` | `+0.09 (0.06)` | `+0.08 (0.07)` | `+0.10*** (0.04)` |
| | IPI (%) | `-0.55 (0.42)` | `-1.30** (0.59)` | `-1.26** (0.60)` | `-1.19* (0.66)` | `+0.83* (0.49)` |
| | CPI (%) | `+0.01 (0.02)` | `+0.01 (0.03)` | `+0.10** (0.05)` | `+0.06 (0.06)` | `+0.05 (0.07)` |
| | USD/IDR (%) | `+0.18 (0.13)` | `+0.03 (0.20)` | `+0.54** (0.21)` | `+0.41** (0.19)` | `+0.05 (0.33)` |
| | JCI (%) | `-0.50* (0.28)` | `-0.54 (0.52)` | `-1.63* (0.92)` | `-1.26 (0.97)` | `+1.09 (1.14)` |
| **`shock_growth_info_std`** | BI Rate (pp) | `+0.02* (0.01)` | `+0.03* (0.01)` | `+0.04 (0.03)` | `-0.00 (0.04)` | `+0.01 (0.04)` |
| | IPI (%) | `+0.37 (0.41)` | `+0.22 (0.52)` | `-0.28 (0.81)` | `+1.33** (0.61)` | `+1.38** (0.68)` |
| | JCI (%) | `+0.02 (0.32)` | `+0.57 (0.88)` | `+1.16 (0.86)` | `+2.15** (0.92)` | `+2.32*** (0.80)` |
| | USD/IDR (%) | `-0.11 (0.11)` | `-0.40 (0.33)` | `-0.42 (0.26)` | `-0.37 (0.25)` | `-0.30* (0.16)` |
| **`shock_fx_pressure_std`** | BI Rate (pp) | `+0.03** (0.01)` | `+0.06** (0.02)` | `+0.11*** (0.04)` | `+0.13** (0.05)` | `+0.12** (0.06)` |
| | Interbank (pp) | `+0.01 (0.02)` | `+0.04 (0.03)` | `+0.13** (0.06)` | `+0.16** (0.07)` | `+0.10 (0.09)` |
| | USD/IDR (%) | `+0.86*** (0.15)` | `+1.12*** (0.28)` | `+0.94*** (0.33)` | `+0.54* (0.32)` | `+0.56 (0.35)` |
| | JCI (%) | `-1.30*** (0.35)` | `-1.62*** (0.52)` | `-1.83** (0.85)` | `-1.28 (0.85)` | `-0.72 (0.97)` |

*Significance levels: `* p < 0.10`, `** p < 0.05`, `*** p < 0.01`. In `strict_post` (`y[t+h] - y[t]`), `shock_fx_pressure_std` remains significant for BI Rate (`+0.02**` at `h = 1` to `+0.10**` at `h = 6`), while post-`t` effects on USD/IDR (`+0.27` at `h = 1`) and JCI (`-0.32` at `h = 1`) are insignificant.*

---

## Robustness Checks Summary (`05_robustness_checks.py`)

* **Cholesky ordering invariance:** Alternative orderings (`FX → Info → Pol`, `Pol → FX → Info`, `Pol → Info → FX`) correlate **`0.986–1.000`** with `Info → FX → Pol`.
* **Purge specification (`K = 19` vs. `K = 24`):** `baseline` (`K = 19`) correlates **`0.952–0.974`** with `extended_l3` (`K = 24`), and `extended_l3` is slightly more conservative on magnitudes.
* **Double-RDG aggregation (`mean` vs. `sum`):** Correlations are **`0.9858–0.9905`** with identical statistical significance across all 22 benchmark cells.
* **Outliers & winsorization (2.5% / 97.5%):**
  * `shock_growth_info_std` (`JCI`, `IPI`) and `shock_fx_pressure_std` (`USD/IDR`, `JCI`, `BI Rate`) hold across `Ex 22-01`, `Ex COVID` (`2020-03..06`), `Ex Both`, and `Winsor 2.5%` (COVID accounts for roughly 20–25% of the `FX → JCI` impact magnitude: `-1.30***` → `-0.99***` at `h = 0`).
  * `shock_policy_std` → `IPI` remains negative across all specifications (`Winsor`: `-1.20**` at `h = 1`, `-1.03*` at `h = 4`, `-1.26*` at `h = 6`; `Ex COVID`: `-1.42**` at `h = 4`, `-1.58**` at `h = 6`), but excluding `2022-01` (`+4.23 SD`, a hawkish forward-guidance hold on liquidity normalization at `3.50%`) widens standard errors so `h = 1` (`-1.00, SE = 0.65`) and `h = 4` (`-0.84, SE = 0.67`) lose significance while `Pol → BI Rate` at `h = 6` strengthens (`+0.11***`).
* **DXY & global path diagnostic:** Adding `TVC:DXY` in LP or purge leaves `Pol → USD/IDR` intact (`h = 4: +0.54**`, `h = 6: +0.43**–+0.44**`). Note that `corr(d_log_dxy, d_log_usdidr) = +0.191`, so verify calendar alignment before treating `TVC:DXY` as a primary benchmark. In a **diagnostic-only** specification adding future global changes `t → t+h` (potential bad control), `Pol → BI Rate` at `h = 12` drops from `+0.11***` to `+0.00 (0.03)`, whereas `Pol → IPI` sharpens (`h = 4: -1.63***`, `h = 6: -1.69**`) and `Pol → USD/IDR` stays positive (`h = 4: +0.42***`, `h = 6: +0.41**`).
* **Seasonality & IPI noise:** Trailing 3-month MA with month dummies (`log_ipi_ma3`) removes the erratic dip in `Info → IPI` at `h = 4` (`-0.28` → `+1.02`; `h = 12: +1.20***`). `Policy → Food YoY (IDFI, pp)` is flat, indicating the minor `CPI h = 4` uptick is not driven by food inflation, while `Info → Food YoY` is negative at early horizons (`h = 0: -0.22**`, `h = 1: -0.32**`).
* **8-variable levels `VAR(2)` (`2016-08..2026-03`, `N_eff = 114`, stable):** Matches LP impacts at `h = 0–1` (`Pol → IPI h = 1: -1.19`; `FX → USD/IDR h = 0: +0.86`; `FX → JCI h = 0: -1.34`; `Info → JCI h = 1: +0.53`), but reverts rapidly toward zero for `h >= 3` (`Pol → USD/IDR h = 4: -0.06`, `Pol → CPI h = 4: +0.03`).

---

## Known Limitations

* **`Pol → USD/IDR` (`h = 4–6`) and `Pol → CPI` (`h = 4`):** Both remain positive in LP across outlier, `DXY`, and future-global-path checks, yet disappear in the 8-variable levels `VAR(2)`. Audit of top press releases (`2022-01`, `2022-11`, `2024-08`, `2024-10`, `2026-03`) confirms heavy external/FX wording (`kw_fx_global`), suggesting BI's hawkish communication often anticipates external pressure not fully spanned by monthly lagged controls.
* **Global-cycle entanglement at long horizons:** The drop in `Pol → BI Rate` (`h = 12`) under the `+Global t → t+h` diagnostic highlights that late-horizon tightening in the 2022 episode overlaps with global tightening cycles.
* **2026 panel tail trimming:** Stale flat tails are removed for `ipi_idx` (last valid observation: `2026-03`) and `cpi_idx` (only where `cpi_fred` is missing and values repeat from `2026-01` onward). Keep this logic intact when updating the panel.
* **Sample size & regime coverage:** Results reflect a single post-2016 monetary regime (`N = 117`), and different samples, transformations, or VAR lag/order specs can legitimately yield different medium-horizon point estimates—especially for noisy monthly IPI and headline CPI.

---
