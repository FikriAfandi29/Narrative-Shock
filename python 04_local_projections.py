import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

SHOCK_FILE = "bi_narrative_shocks_monthly_final.csv"
PANEL_FILE = "bi_hfi_monthly_lp_panel_2016_2026.csv"
BRENT_CACHE_FILE = "brent_monthly_yf.csv"

# Match main LP script: "cumulative" (y(t+h)-y(t-1)) or "strict_post"
RESPONSE_MODE = "cumulative"
SHOCK_COLS = ["shock_policy_std", "shock_growth_info_std", "shock_fx_pressure_std"]


def run_wald_joint(res) -> tuple[float, float]:
    r_mat = np.eye(len(res.params))[1:, :]
    try:
        wt = res.wald_test(r_mat, use_f=True, scalar=True)
        return float(wt.fvalue), float(wt.pvalue)
    except TypeError:
        wt = res.wald_test(r_mat, use_f=True)
        return float(np.squeeze(wt.fvalue)), float(np.squeeze(wt.pvalue))


def load_brent(df: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    brent = None
    source = None
    if os.path.exists(BRENT_CACHE_FILE):
        try:
            cached = pd.read_csv(BRENT_CACHE_FILE)
            cached["ym"] = cached["ym"].astype(str).str.strip()
            cached["brent_usd"] = pd.to_numeric(cached["brent_usd"], errors="coerce")
            cached = cached.dropna(subset=["ym", "brent_usd"])
            cached = cached[cached["brent_usd"] > 0]
            if len(cached) > 100:
                brent = cached[["ym", "brent_usd"]].drop_duplicates(subset=["ym"], keep="last").copy()
                source = f"cache '{BRENT_CACHE_FILE}'"
        except Exception as exc:
            print(f"[Warn] Failed to read '{BRENT_CACHE_FILE}': {exc}")

    if brent is None:
        try:
            fred = pd.read_csv("https://fred.stlouisfed.org/graph/fredgraph.csv?id=MCOILBRENTEU")
            fred.columns = ["date_str", "brent_usd"]
            fred["ym"] = fred["date_str"].astype(str).str.slice(0, 7)
            fred["brent_usd"] = pd.to_numeric(fred["brent_usd"], errors="coerce")
            fred = fred.dropna(subset=["ym", "brent_usd"])
            fred = fred[fred["brent_usd"] > 0]
            if len(fred) > 100:
                brent = fred[["ym", "brent_usd"]].drop_duplicates(subset=["ym"], keep="last").copy()
                source = "FRED (MCOILBRENTEU)"
        except Exception as exc:
            print(f"[Warn] Failed to fetch Brent ({exc}); continuing without Brent.")
            return df, False

    if brent is None:
        return df, False

    brent["log_brent"] = 100.0 * np.log(brent["brent_usd"])
    df = df.drop(columns=["log_brent"], errors="ignore")
    df = pd.merge(df, brent[["ym", "log_brent"]], on="ym", how="left")
    df["log_brent"] = df["log_brent"].ffill()
    has_brent = df["log_brent"].notna().sum() > 100
    if has_brent:
        print(f"[Info] Brent loaded from {source} ({len(brent)} months).")
    return df, has_brent


# 1. LOAD & MERGE DATA
df_s = pd.read_csv(SHOCK_FILE)
df_p = pd.read_csv(PANEL_FILE)
df_s["ym"] = df_s["ym"].astype(str).str.strip()
df_p["ym"] = df_p["ym"].astype(str).str.strip()

df = pd.merge(df_p, df_s[["ym", *SHOCK_COLS]], on="ym", how="left")
df["date"] = pd.to_datetime(df["ym"] + "-01")
df = df.sort_values("date").reset_index(drop=True)

month_idx = df["date"].dt.year * 12 + df["date"].dt.month
if (month_idx.diff().dropna() != 1).any():
    raise ValueError("Month gaps detected in panel; fix before calling .shift().")

# Clean flat tails in IPI & CPI (consistent with Step 3 & LP script)
is_flat_ipi = (df["ipi_idx"] == df["ipi_idx"].shift(1)) & (df["date"] >= "2026-01-01")
if "cpi_fred" in df.columns:
    is_flat_cpi = (
        (df["cpi_idx"] == df["cpi_idx"].shift(1))
        & df["cpi_fred"].isna()
        & (df["date"] >= "2026-01-01")
    )
else:
    is_flat_cpi = (df["cpi_idx"] == df["cpi_idx"].shift(1)) & (df["date"] >= "2026-01-01")

df.loc[is_flat_ipi, [c for c in ("ipi_idx", "log_ipi") if c in df.columns]] = np.nan
df.loc[is_flat_cpi, [c for c in ("cpi_idx", "log_cpi") if c in df.columns]] = np.nan
df["log_vix"] = 100.0 * np.log(df["vix_monthly"].where(df["vix_monthly"] > 0))
df, HAS_BRENT = load_brent(df)

diff_vars = [
    "log_ipi", "log_cpi", "log_usdidr", "log_ihsg", "log_vix",
    "fed_funds_rate", "bi_rate", "interbank_rate",
] + (["log_brent"] if HAS_BRENT else [])
for v in diff_vars:
    if v in df.columns:
        df[f"d_{v}"] = df[v].diff()


def corr_str(a: pd.Series, b: pd.Series) -> str:
    pair = pd.concat([a, b], axis=1).dropna()
    r, p = stats.pearsonr(pair.iloc[:, 0], pair.iloc[:, 1])
    return f"{r:+.3f} (p={p:.3f}, N={len(pair)})"


# 2. CHECK CONTEMPORANEOUS, LEAD-LAG, & GLOBAL L0 CORRELATIONS
print("\n=== 1. CONTEMPORANEOUS CORRELATIONS ACROSS SHOCKS (FINAL CSV) ===")
print(df[SHOCK_COLS].corr().round(4).to_string())

print("\n=== 2. CORRELATION OF shock_policy_std WITH LAG/LEAD FX & GROWTH INFO ===")
for k in [-1, 0, 1, 2]:
    lbl = f"t-{k}" if k > 0 else (f"t+{abs(k)}" if k < 0 else "t")
    print(
        f"  vs ({lbl:<3}) -> FX: {corr_str(df['shock_policy_std'], df['shock_fx_pressure_std'].shift(k))} | "
        f"Growth: {corr_str(df['shock_policy_std'], df['shock_growth_info_std'].shift(k))}"
    )

print("\n=== 2B. CONTEMPORANEOUS GLOBAL CONTROLS (L0) VS shock_policy_std ===")
for gv in ["d_fed_funds_rate", "d_log_vix"] + (["d_log_brent"] if HAS_BRENT else []):
    if gv in df.columns:
        print(f"  vs {gv:<18} (t): {corr_str(df['shock_policy_std'], df[gv])}")

# 3. RE-ORTHOGONALIZE shock_policy AGAINST FX, GROWTH (t, L1, L2) & CPI (L1..L4)
purge_d = {
    "y": df["shock_policy_std"],
    "fx_0": df["shock_fx_pressure_std"],
    "fx_L1": df["shock_fx_pressure_std"].shift(1),
    "fx_L2": df["shock_fx_pressure_std"].shift(2),
    "gr_0": df["shock_growth_info_std"],
    "gr_L1": df["shock_growth_info_std"].shift(1),
    "gr_L2": df["shock_growth_info_std"].shift(2),
    "cpi_L1": df["d_log_cpi"].shift(1),
    "cpi_L2": df["d_log_cpi"].shift(2),
    "cpi_L3": df["d_log_cpi"].shift(3),
    "cpi_L4": df["d_log_cpi"].shift(4),
}
pdf = pd.DataFrame(purge_d).dropna()
res_p = sm.OLS(pdf["y"], sm.add_constant(pdf.drop(columns=["y"]))).fit(cov_type="HC3")
fv, fp = run_wald_joint(res_p)
print(
    f"\n=== 3. RE-ORTHOGONALIZATION OF shock_policy "
    f"(N={int(res_p.nobs)}, R2={res_p.rsquared:.3f}, AdjR2={res_p.rsquared_adj:.3f}, "
    f"Joint F={fv:.2f}, p={fp:.4f}) ==="
)
sig_terms = [
    f"{k}: {res_p.params[k]:+.3f} (p={res_p.pvalues[k]:.3f})"
    for k in res_p.params.index
    if k != "const" and res_p.pvalues[k] < 0.10
]
print("  Coefficients with p < 0.10:", " | ".join(sig_terms) if sig_terms else "(none)")

df["shock_policy_clean2"] = np.nan
df.loc[pdf.index, "shock_policy_clean2"] = (res_p.resid - res_p.resid.mean()) / res_p.resid.std()

# Lock identical sample for an apples-to-apples LP comparison
df["shock_policy_orig_same_n"] = np.where(
    df["shock_policy_clean2"].notna(), df["shock_policy_std"], np.nan
)


# 4. COMPARE LP (IDENTICAL SAMPLE & RESPONSE BASIS)
def compare_lp(shock_name: str, tv: str, h: int, mode: str = RESPONSE_MODE) -> tuple[str, int]:
    y_resp = (df[tv].shift(-h) - df[tv].shift(1)) if mode == "cumulative" else (df[tv].shift(-h) - df[tv])
    rd = {"y": y_resp, shock_name: df[shock_name], f"{shock_name}_L1": df[shock_name].shift(1)}
    for sc in ["shock_growth_info_std", "shock_fx_pressure_std"]:
        rd[sc] = df[sc]
        rd[f"{sc}_L1"] = df[sc].shift(1)
    for col in ["d_log_ipi", "d_log_cpi", "d_log_usdidr", "d_log_ihsg", "interbank_rate"]:
        rd[f"{col}_L1"] = df[col].shift(1)
    for gv in ["fed_funds_rate", "log_vix"] + (["log_brent"] if HAS_BRENT else []):
        rd[f"{gv}_L0"] = df[gv]
    rdf = pd.DataFrame(rd).dropna()
    mod = sm.OLS(rdf["y"], sm.add_constant(rdf.drop(columns=["y"]))).fit(
        cov_type="HAC", cov_kwds={"maxlags": max(h, 1)}
    )
    b, se, p = mod.params[shock_name], mod.bse[shock_name], mod.pvalues[shock_name]
    st = "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.10 else ""))
    return f"{b:+.2f}{st} ({se:.2f})", int(mod.nobs)


horizons = (
    [1, 2, 3, 4, 6, 9, 12] if RESPONSE_MODE == "strict_post" else [0, 1, 2, 3, 4, 6, 9, 12]
)

print(f"\n=== 4. PRICE & FX PUZZLE TEST ({RESPONSE_MODE.upper()}, SAME SAMPLE) ===")
rows = []
for h in horizons:
    cpi_o, n_cpi = compare_lp("shock_policy_orig_same_n", "log_cpi", h)
    cpi_c, _ = compare_lp("shock_policy_clean2", "log_cpi", h)
    fx_o, n_fx = compare_lp("shock_policy_orig_same_n", "log_usdidr", h)
    fx_c, _ = compare_lp("shock_policy_clean2", "log_usdidr", h)
    ipi_o, _ = compare_lp("shock_policy_orig_same_n", "log_ipi", h)
    ipi_c, _ = compare_lp("shock_policy_clean2", "log_ipi", h)
    bi_o, _ = compare_lp("shock_policy_orig_same_n", "bi_rate", h)
    bi_c, _ = compare_lp("shock_policy_clean2", "bi_rate", h)
    rows.append({
        "h": h,
        "N_fx": n_fx,
        "CPI_orig": cpi_o, "CPI_cln2": cpi_c,
        "FX_orig": fx_o, "FX_cln2": fx_c,
        "IPI_orig": ipi_o, "IPI_cln2": ipi_c,
        "BI_orig": bi_o, "BI_cln2": bi_c,
    })
print(pd.DataFrame(rows).to_string(index=False))
