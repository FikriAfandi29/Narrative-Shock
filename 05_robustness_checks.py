import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.api import VAR

# --- 1. CONFIGURATION ---
FINAL_SHOCK_FILE = "bi_narrative_shocks_monthly_final.csv"
BASELINE_SHOCK_FILE = "bi_narrative_shocks_monthly_baseline.csv"
MEETING_PANEL_FILE = "bi_rdg_meeting_panel_final.csv"
MACRO_PANEL_FILE = "bi_hfi_monthly_lp_panel_2016_2026.csv"
BRENT_CACHE_FILE = "brent_monthly_yf.csv"
TV_RAW_FILE = "indo_tv_raw_check.csv"  # only dxy_ws (and optional cpi_food_idx) are used

RUN_OPTIONAL_TESTS = True  # Test 7A (IDFI food YoY LP) & Test 7B (8-var VAR(2))

OUT_SUMMARY_CSV = "robustness_checks_summary.csv"
OUT_PRETREND_CSV = "robustness_pretrends.csv"
OUT_VAR_CSV = "robustness_var_irf.csv"

SHOCK_COLS = [
    "shock_policy_std",
    "shock_growth_info_std",
    "shock_fx_pressure_std",
]
KEY_TO_COL = {
    "pol": "shock_policy_std",
    "info": "shock_growth_info_std",
    "fx": "shock_fx_pressure_std",
}

COVID_MONTHS = ["2020-03", "2020-04", "2020-05", "2020-06"]
SPIKE_2022_MONTHS = ["2022-01"]


# --- 2. DATA LOADING & SHOCK RECONSTRUCTION ---
def load_brent(df: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    brent = None
    source = None

    if os.path.exists(BRENT_CACHE_FILE):
        try:
            c = pd.read_csv(BRENT_CACHE_FILE)
            c["ym"] = c["ym"].astype(str).str.strip()
            c["brent_usd"] = pd.to_numeric(c["brent_usd"], errors="coerce")
            c = c.dropna(subset=["ym", "brent_usd"])
            c = c[c["brent_usd"] > 0]
            if len(c) > 100:
                brent = c[["ym", "brent_usd"]].drop_duplicates("ym", keep="last").copy()
                source = f"cache '{BRENT_CACHE_FILE}'"
        except Exception as exc:
            print(f"[Warn] Failed reading '{BRENT_CACHE_FILE}': {exc}")

    if brent is None:
        try:
            f = pd.read_csv("https://fred.stlouisfed.org/graph/fredgraph.csv?id=MCOILBRENTEU")
            f.columns = ["date_str", "brent_usd"]
            f["ym"] = f["date_str"].astype(str).str.slice(0, 7)
            f["brent_usd"] = pd.to_numeric(f["brent_usd"], errors="coerce")
            f = f.dropna(subset=["ym", "brent_usd"])
            f = f[f["brent_usd"] > 0]
            if len(f) > 100:
                brent = f[["ym", "brent_usd"]].drop_duplicates("ym", keep="last").copy()
                source = "FRED (MCOILBRENTEU)"
        except Exception as exc:
            print(f"[Warn] Failed fetching Brent ({exc}); continuing without Brent.")
            return df, False

    if brent is None:
        return df, False

    brent["log_brent"] = 100.0 * np.log(brent["brent_usd"])
    df = df.drop(columns=["log_brent"], errors="ignore").merge(
        brent[["ym", "log_brent"]], on="ym", how="left"
    )
    df["log_brent"] = df["log_brent"].ffill()
    has_brent = df["log_brent"].notna().sum() > 100
    if has_brent:
        print(f"[Info] Brent loaded from {source} ({len(brent)} months).")
    return df, has_brent


def load_base_data() -> tuple[pd.DataFrame, pd.DataFrame, bool, bool, bool]:
    df_m = pd.read_csv(MEETING_PANEL_FILE)
    df_m["date"] = pd.to_datetime(df_m["date"])
    df_m["ym"] = df_m["ym"].astype(str).str.strip()

    df_p = pd.read_csv(MACRO_PANEL_FILE)
    df_p["ym"] = df_p["ym"].astype(str).str.strip()

    m_bi = df_m.groupby("ym", as_index=False).agg(bi_rate_rdg=("bi_rate", "last"))
    df = pd.merge(df_p, m_bi, on="ym", how="outer")
    df["date"] = pd.to_datetime(df["ym"] + "-01")
    df = df.sort_values("date").reset_index(drop=True)

    month_idx = df["date"].dt.year * 12 + df["date"].dt.month
    if (month_idx.diff().dropna() != 1).any():
        raise ValueError("Non-contiguous monthly dates detected in panel.")

    if "bi_rate" in df.columns:
        df["bi_rate"] = df["bi_rate"].fillna(df["bi_rate_rdg"])
    else:
        df["bi_rate"] = df["bi_rate_rdg"]

    # Clean stale flat tails in 2026 IPI and CPI (matching Step 3 & main LP)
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
    df["log_ipi_ma3"] = df["log_ipi"].rolling(window=3, min_periods=3).mean()

    df, has_brent = load_brent(df)

    has_dxy = False
    has_food = False
    if os.path.exists(TV_RAW_FILE):
        tv = pd.read_csv(TV_RAW_FILE)
        tv["ym"] = tv["ym"].astype(str).str.strip()

        if "dxy_ws" in tv.columns:
            dxy = tv[["ym", "dxy_ws"]].drop_duplicates("ym", keep="last").copy()
            dxy["dxy_ws"] = pd.to_numeric(dxy["dxy_ws"], errors="coerce")
            dxy = dxy[dxy["dxy_ws"] > 0]
            df = df.merge(dxy, on="ym", how="left")
            if df["dxy_ws"].notna().sum() > 100:
                df["log_dxy"] = 100.0 * np.log(df["dxy_ws"])
                has_dxy = True
                print(
                    f"[Info] DXY loaded from '{TV_RAW_FILE}' "
                    f"({int(df['log_dxy'].notna().sum())} valid months)."
                )

        if "cpi_food_idx" in tv.columns:
            food = tv[["ym", "cpi_food_idx"]].drop_duplicates("ym", keep="last").copy()
            food["cpi_food_yoy"] = pd.to_numeric(food["cpi_food_idx"], errors="coerce")
            df = df.merge(food[["ym", "cpi_food_yoy"]], on="ym", how="left")
            if df["cpi_food_yoy"].notna().sum() > 100:
                has_food = True
                print(
                    f"[Info] Food inflation YoY (IDFI) loaded from '{TV_RAW_FILE}' "
                    f"({int(df['cpi_food_yoy'].notna().sum())} valid months; unit = % YoY rate)."
                )
    else:
        print(f"[Warn] '{TV_RAW_FILE}' not found; skipping DXY and IDFI tests.")

    diff_vars = [
        "log_ipi", "log_cpi", "log_usdidr", "log_ihsg", "log_vix",
        "bi_rate", "interbank_rate", "fed_funds_rate",
    ]
    if has_brent:
        diff_vars.append("log_brent")
    if has_dxy:
        diff_vars.append("log_dxy")
    if has_food:
        diff_vars.append("cpi_food_yoy")

    for v in diff_vars:
        if v in df.columns:
            df[f"d_{v}"] = df[v].diff()

    return df, df_m, has_brent, has_dxy, has_food


def build_shocks(
    df_base: pd.DataFrame,
    df_m: pd.DataFrame,
    has_brent: bool,
    spec: str = "extended_l3",
    agg: str = "mean",
    order: tuple[str, str, str] = ("info", "fx", "pol"),
    add_dxy_purge: bool = False,
) -> pd.DataFrame:
    """Replicate Step 3 purging and apply any Cholesky ordering or double-RDG aggregation."""
    if agg not in {"mean", "sum"}:
        raise ValueError(f"Unsupported agg: {agg}")
    if set(order) != {"info", "fx", "pol"}:
        raise ValueError(f"Invalid Cholesky ordering: {order}")

    m_agg = df_m.groupby("ym", as_index=False).agg(
        raw_pol=("raw_llm_policy_idx", agg),
        raw_info=("raw_llm_info_idx", agg),
        raw_fx=("raw_llm_fx_idx", agg),
    )
    df = df_base.merge(m_agg, on="ym", how="left")

    macro_ctrl = [
        "d_log_ipi", "d_log_cpi", "d_log_usdidr", "d_log_ihsg",
        "d_interbank_rate", "d_bi_rate", "d_fed_funds_rate", "d_log_vix",
    ]
    if has_brent:
        macro_ctrl.append("d_log_brent")
    if add_dxy_purge and "d_log_dxy" in df.columns:
        macro_ctrl.append("d_log_dxy")

    x_dict = {}
    for rc in ["raw_pol", "raw_info", "raw_fx"]:
        x_dict[f"{rc}_L1"] = df[rc].shift(1)
        x_dict[f"{rc}_L2"] = df[rc].shift(2)

    if spec == "baseline":
        l2_vars = {"d_log_ipi", "d_log_cpi", "d_log_usdidr", "d_bi_rate"}
        l3_vars = set()
    elif spec == "extended_l3":
        l2_vars = {"d_log_ipi", "d_log_cpi", "d_log_usdidr", "d_log_ihsg", "d_bi_rate"}
        l3_vars = {"d_log_ipi", "d_log_cpi", "d_log_usdidr", "d_log_ihsg"}
    else:
        raise ValueError(f"Unsupported spec: {spec}")

    for v in macro_ctrl:
        x_dict[f"{v}_L1"] = df[v].shift(1)
        if v in l2_vars:
            x_dict[f"{v}_L2"] = df[v].shift(2)
        if v in l3_vars:
            x_dict[f"{v}_L3"] = df[v].shift(3)

    pdf = pd.concat(
        [df[["ym", "raw_pol", "raw_info", "raw_fx"]], pd.DataFrame(x_dict)], axis=1
    ).dropna().copy()
    x_purge = sm.add_constant(pdf.drop(columns=["ym", "raw_pol", "raw_info", "raw_fx"]))

    resids = {
        "info": sm.OLS(pdf["raw_info"], x_purge).fit().resid,
        "fx": sm.OLS(pdf["raw_fx"], x_purge).fit().resid,
        "pol": sm.OLS(pdf["raw_pol"], x_purge).fit().resid,
    }

    orth = {}
    prev = []
    for k in order:
        if not prev:
            e = resids[k]
        else:
            x_orth = sm.add_constant(pd.concat([orth[p] for p in prev], axis=1))
            e = sm.OLS(resids[k], x_orth).fit().resid
        orth[k] = e
        prev.append(k)

    out = pdf[["ym"]].copy()
    for k, col_name in KEY_TO_COL.items():
        s = orth[k]
        out[col_name] = (s - s.mean()) / s.std()
    return out.reset_index(drop=True)


def attach_shocks(df_base: pd.DataFrame, df_shocks: pd.DataFrame) -> pd.DataFrame:
    return (
        df_base.drop(columns=SHOCK_COLS, errors="ignore")
        .merge(df_shocks[["ym", *SHOCK_COLS]], on="ym", how="left")
    )


def winsorize_shocks(df_shocks: pd.DataFrame, low_q: float = 0.025, high_q: float = 0.975) -> pd.DataFrame:
    out = df_shocks.copy()
    print(f"  Winsorizing shocks at [{low_q*100:.1f}%, {high_q*100:.1f}%] and re-standardizing:")
    for sc in SHOCK_COLS:
        s = out[sc]
        lo, hi = s.quantile(low_q), s.quantile(high_q)
        clipped = out.loc[(s < lo) | (s > hi), ["ym", sc]]
        tags = [f"{r.ym}({r[sc]:+.2f})" for _, r in clipped.iterrows()]
        print(f"    {sc:<22}: lo={lo:+.2f}, hi={hi:+.2f} | clipped: {', '.join(tags)}")
        w = s.clip(lo, hi)
        out[sc] = (w - w.mean()) / w.std()
    return out


# --- 3. LOCAL PROJECTIONS ENGINE ---
def fmt_cell(b: float, se: float, p: float) -> str:
    st = "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.10 else ""))
    return f"{b:+.2f}{st} ({se:.2f})"


def run_lp_point(
    df: pd.DataFrame,
    target_shock: str,
    target_var: str,
    h: int,
    has_brent: bool,
    mode: str = "cumulative",
    extra_l0_vars: list[str] | None = None,
    extra_l1_vars: list[str] | None = None,
    global_future_vars: list[str] | None = None,
    month_dummies: bool = False,
    dummy_months: list[str] | None = None,
) -> dict:
    if mode == "cumulative":
        y = df[target_var].shift(-h) - df[target_var].shift(1)
    elif mode == "strict_post":
        if h == 0:
            raise ValueError("strict_post requires h >= 1")
        y = df[target_var].shift(-h) - df[target_var]
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    rd = {"y": y}
    for sc in SHOCK_COLS:
        rd[sc] = df[sc]
        rd[f"{sc}_L1"] = df[sc].shift(1)

    for col in ["d_log_ipi", "d_log_cpi", "d_log_usdidr", "d_log_ihsg", "interbank_rate"]:
        rd[f"{col}_L1"] = df[col].shift(1)

    for gv in ["fed_funds_rate", "log_vix"] + (["log_brent"] if has_brent else []):
        rd[f"{gv}_L0"] = df[gv]

    if extra_l0_vars:
        for ev in extra_l0_vars:
            if ev in df.columns:
                rd[f"{ev}_L0"] = df[ev]

    if extra_l1_vars:
        for ev in extra_l1_vars:
            if ev in df.columns:
                rd[f"{ev}_L1"] = df[ev].shift(1)

    if global_future_vars and h >= 1:
        for gv in global_future_vars:
            if gv in df.columns:
                rd[f"dfut_{gv}_h{h}"] = df[gv].shift(-h) - df[gv]

    if month_dummies:
        months = df["date"].dt.month
        for m in range(2, 13):
            rd[f"M_{m:02d}"] = (months == m).astype(float)

    dum_cols = []
    if dummy_months:
        for ym in dummy_months:
            cname = f"D_{ym.replace('-', '_')}"
            rd[cname] = (df["ym"] == ym).astype(float)
            dum_cols.append(cname)

    rdf = pd.DataFrame(rd).dropna()
    # Drop inactive dummy columns so degrees of freedom stay exact
    for c in list(dum_cols):
        if c in rdf.columns and rdf[c].nunique() <= 1:
            rdf = rdf.drop(columns=[c])
    if month_dummies:
        for m in range(2, 13):
            cname = f"M_{m:02d}"
            if cname in rdf.columns and rdf[cname].nunique() <= 1:
                rdf = rdf.drop(columns=[cname])

    x_mat = sm.add_constant(rdf.drop(columns=["y"]))
    if len(rdf) <= x_mat.shape[1] + 5:
        return {"b": np.nan, "se": np.nan, "p": np.nan, "n": len(rdf), "txt": "n/a"}

    mod = sm.OLS(rdf["y"], x_mat).fit(cov_type="HAC", cov_kwds={"maxlags": max(h, 1)})
    b = float(mod.params[target_shock])
    se = float(mod.bse[target_shock])
    p = float(mod.pvalues[target_shock])
    return {"b": b, "se": se, "p": p, "n": int(mod.nobs), "txt": fmt_cell(b, se, p)}


def print_variant_table(
    title: str,
    variants: list[tuple[str, pd.DataFrame, dict]],
    specs: list[tuple[str, str, str, int]],
    has_brent: bool,
    records: list[dict],
    test_group: str,
) -> None:
    print(f"\n=== {title} ===")
    rows = []
    for label, target_shock, target_var, h in specs:
        row = {"Effect": f"{label} (h={h})"}
        for vname, df_v, kw in variants:
            res = run_lp_point(df_v, target_shock, target_var, h, has_brent, **kw)
            row[vname] = res["txt"]
            records.append(
                {
                    "test_group": test_group,
                    "variant": vname,
                    "shock": target_shock,
                    "target": label,
                    "target_var": target_var,
                    "h": h,
                    "beta": res["b"],
                    "se": res["se"],
                    "pval": res["p"],
                    "nobs": res["n"],
                }
            )
        rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))


def main() -> None:
    df_base, df_m, has_brent, has_dxy, has_food = load_base_data()
    df_final_s = pd.read_csv(FINAL_SHOCK_FILE)
    df_final_s["ym"] = df_final_s["ym"].astype(str).str.strip()
    df_base_s = pd.read_csv(BASELINE_SHOCK_FILE)
    df_base_s["ym"] = df_base_s["ym"].astype(str).str.strip()

    # CHECK 0: Verify reconstruction matches saved final CSV
    df_rebuilt = build_shocks(df_base, df_m, has_brent, spec="extended_l3", agg="mean", order=("info", "fx", "pol"))
    chk = df_final_s.merge(df_rebuilt, on="ym", suffixes=("_csv", "_reb"))
    max_diffs = {c: (chk[f"{c}_csv"] - chk[f"{c}_reb"]).abs().max() for c in SHOCK_COLS}
    print("\n=== CHECK 0: RECONSTRUCTION VERIFICATION (CSV vs REBUILT) ===")
    print(f"  Sample: {df_final_s['ym'].min()}..{df_final_s['ym'].max()} (N={len(df_final_s)})")
    print("  Max abs diff:", " | ".join(f"{k}={v:.2e}" for k, v in max_diffs.items()))

    df_main = attach_shocks(df_base, df_final_s)
    df_bsln = attach_shocks(df_base, df_base_s)

    records = []

    key_specs = [
        ("Pol -> IPI (%)", "shock_policy_std", "log_ipi", 1),
        ("Pol -> IPI (%)", "shock_policy_std", "log_ipi", 3),
        ("Pol -> IPI (%)", "shock_policy_std", "log_ipi", 4),
        ("Pol -> IPI (%)", "shock_policy_std", "log_ipi", 6),
        ("Pol -> CPI (%)", "shock_policy_std", "log_cpi", 4),
        ("Pol -> CPI (%)", "shock_policy_std", "log_cpi", 6),
        ("Pol -> CPI (%)", "shock_policy_std", "log_cpi", 12),
        ("Pol -> USD/IDR (%)", "shock_policy_std", "log_usdidr", 4),
        ("Pol -> USD/IDR (%)", "shock_policy_std", "log_usdidr", 6),
        ("Pol -> BI Rate (pp)", "shock_policy_std", "bi_rate", 0),
        ("Pol -> BI Rate (pp)", "shock_policy_std", "bi_rate", 6),
        ("Pol -> BI Rate (pp)", "shock_policy_std", "bi_rate", 12),
        ("Info -> IPI (%)", "shock_growth_info_std", "log_ipi", 6),
        ("Info -> IPI (%)", "shock_growth_info_std", "log_ipi", 12),
        ("Info -> JCI (%)", "shock_growth_info_std", "log_ihsg", 6),
        ("Info -> JCI (%)", "shock_growth_info_std", "log_ihsg", 12),
        ("FX -> USD/IDR (%)", "shock_fx_pressure_std", "log_usdidr", 0),
        ("FX -> USD/IDR (%)", "shock_fx_pressure_std", "log_usdidr", 1),
        ("FX -> USD/IDR (%)", "shock_fx_pressure_std", "log_usdidr", 3),
        ("FX -> JCI (%)", "shock_fx_pressure_std", "log_ihsg", 0),
        ("FX -> JCI (%)", "shock_fx_pressure_std", "log_ihsg", 1),
        ("FX -> JCI (%)", "shock_fx_pressure_std", "log_ihsg", 2),
    ]

    # --- TEST 1: OUTLIER & SAMPLE SENSITIVITY (HAC-PRESERVING DUMMIES + WINSOR) ---
    print("\n=== TEST 1 SETUP: WINSORIZATION DETAILS ===")
    df_win_s = winsorize_shocks(df_final_s, low_q=0.025, high_q=0.975)
    df_win = attach_shocks(df_base, df_win_s)

    print_variant_table(
        "TEST 1: OUTLIERS & SAMPLE SENSITIVITY (CUMULATIVE; DUMMIES PRESERVE HAC SPACING)",
        [
            ("Main", df_main, {}),
            ("Ex 22-01", df_main, {"dummy_months": SPIKE_2022_MONTHS}),
            ("Ex COVID", df_main, {"dummy_months": COVID_MONTHS}),
            ("Ex Both", df_main, {"dummy_months": COVID_MONTHS + SPIKE_2022_MONTHS}),
            ("Winsor 2.5%", df_win, {}),
        ],
        key_specs,
        has_brent,
        records,
        "Test1_Outliers",
    )

    # --- TEST 2: PURGE SPECIFICATION & CHOLESKY ORDERING ---
    s_fx_first = build_shocks(df_base, df_m, has_brent, "extended_l3", "mean", ("fx", "info", "pol"))
    s_pol_fx_info = build_shocks(df_base, df_m, has_brent, "extended_l3", "mean", ("pol", "fx", "info"))
    s_pol_info_fx = build_shocks(df_base, df_m, has_brent, "extended_l3", "mean", ("pol", "info", "fx"))

    print("\n=== TEST 2A: CORRELATION VS DEFAULT ORDERING (INFO -> FX -> POL) ===")
    for lbl, alt_s in [
        ("FX->Info->Pol", s_fx_first),
        ("Pol->FX->Info", s_pol_fx_info),
        ("Pol->Info->FX", s_pol_info_fx),
        ("Baseline K=19", df_base_s),
    ]:
        m = df_final_s.merge(alt_s, on="ym", suffixes=("_d", "_a"))
        corrs = [f"{k}={m[f'{c}_d'].corr(m[f'{c}_a']):.3f}" for k, c in KEY_TO_COL.items()]
        print(f"  {lbl:<15} (N={len(m)}): " + " | ".join(corrs))

    print_variant_table(
        "TEST 2B: PURGE SPEC (K=24 vs K=19) & CHOLESKY ORDERING",
        [
            ("Ext Info->FX->Pol", df_main, {}),
            ("Base K=19", df_bsln, {}),
            ("FX->Info->Pol", attach_shocks(df_base, s_fx_first), {}),
            ("Pol->FX->Info", attach_shocks(df_base, s_pol_fx_info), {}),
            ("Pol->Info->FX", attach_shocks(df_base, s_pol_info_fx), {}),
        ],
        key_specs,
        has_brent,
        records,
        "Test2_SpecOrdering",
    )

    # --- TEST 3: DOUBLE-RDG AGGREGATION (MEAN vs SUM) ---
    dbl = df_m.groupby("ym", as_index=False)["meeting_id"].count()
    dbl_yms = dbl.loc[dbl["meeting_id"] > 1, "ym"].tolist()
    in_sample_dbl = [ym for ym in dbl_yms if ym in set(df_final_s["ym"])]
    s_sum = build_shocks(df_base, df_m, has_brent, "extended_l3", "sum", ("info", "fx", "pol"))
    m_agg_chk = df_final_s.merge(s_sum, on="ym", suffixes=("_m", "_s"))
    print("\n=== TEST 3A: DOUBLE-RDG MONTHS & CORRELATION (MEAN vs SUM) ===")
    print(f"  All double-RDG: {dbl_yms} | Inside active purged sample: {in_sample_dbl}")
    print(
        "  Corr (mean vs sum): "
        + " | ".join(f"{k}={m_agg_chk[f'{c}_m'].corr(m_agg_chk[f'{c}_s']):.4f}" for k, c in KEY_TO_COL.items())
    )

    print_variant_table(
        "TEST 3B: DOUBLE-RDG AGGREGATION (MEAN vs SUM)",
        [
            ("Mean (Main)", df_main, {}),
            ("Sum", attach_shocks(df_base, s_sum), {}),
        ],
        key_specs,
        has_brent,
        records,
        "Test3_DoubleRDG",
    )

    # --- TEST 4: DXY CONTROL & GLOBAL PATH DIAGNOSTIC ---
    if has_dxy:
        corr_dxy_fx = df_base[["d_log_dxy", "d_log_usdidr"]].dropna().corr().iloc[0, 1]
        print(f"\n[Info] Test 4 sanity check: corr(d_log_dxy, d_log_usdidr) = {corr_dxy_fx:+.3f}")
        s_dxy_purge = build_shocks(
            df_base, df_m, has_brent, "extended_l3", "mean", ("info", "fx", "pol"), add_dxy_purge=True
        )
        df_dxy_purge = attach_shocks(df_base, s_dxy_purge)
        dxy_variants = [
            ("Main", df_main, {}),
            ("+DXY L0 (LP)", df_main, {"extra_l0_vars": ["log_dxy"]}),
            ("+DXY Purge+LP", df_dxy_purge, {"extra_l0_vars": ["log_dxy"]}),
        ]
        t4a_specs = [
            ("Pol -> USD/IDR (%)", "shock_policy_std", "log_usdidr", h) for h in [0, 1, 2, 3, 4, 6, 9, 12]
        ] + [
            ("Pol -> CPI (%)", "shock_policy_std", "log_cpi", h) for h in [0, 1, 3, 4, 6, 9, 12]
        ] + [
            ("Pol -> IPI (%)", "shock_policy_std", "log_ipi", h) for h in [1, 3, 4, 6]
        ] + [
            ("FX -> USD/IDR (%)", "shock_fx_pressure_std", "log_usdidr", h) for h in [0, 1, 3]
        ] + [
            ("FX -> JCI (%)", "shock_fx_pressure_std", "log_ihsg", h) for h in [0, 1, 2]
        ]
        print_variant_table(
            "TEST 4A: ADDING DXY (TVC:DXY) TO LP / PURGE",
            dxy_variants,
            t4a_specs,
            has_brent,
            records,
            "Test4A_DXY",
        )

    fut_globals = ["fed_funds_rate", "log_vix"] + (["log_brent"] if has_brent else []) + (["log_dxy"] if has_dxy else [])
    t4b_specs = [
        ("Pol -> USD/IDR (%)", "shock_policy_std", "log_usdidr", h) for h in [1, 2, 3, 4, 6, 9, 12]
    ] + [
        ("Pol -> CPI (%)", "shock_policy_std", "log_cpi", h) for h in [1, 3, 4, 6, 9, 12]
    ] + [
        ("Pol -> IPI (%)", "shock_policy_std", "log_ipi", h) for h in [1, 3, 4, 6]
    ] + [
        ("Pol -> BI Rate (pp)", "shock_policy_std", "bi_rate", h) for h in [1, 3, 6, 12]
    ]
    print_variant_table(
        f"TEST 4B: DIAGNOSTIC ONLY — GLOBAL PATH t->t+h ({', '.join(fut_globals)}) [POTENTIAL BAD CONTROL]",
        [
            ("Main", df_main, {}),
            ("+Global t->t+h", df_main, {"global_future_vars": fut_globals}),
        ],
        t4b_specs,
        has_brent,
        records,
        "Test4B_GlobalPathDiag",
    )

    # --- TEST 5: SEASONALITY (MONTH DUMMIES) & IPI 3M TRAILING MA ---
    print("\n=== TEST 5: SEASONALITY (MONTH DUMMIES) & IPI TRAILING 3M MA ===")
    print("  Note: log_ipi_ma3 overlaps pre-shock months at h=0,1; zero overlap starting h=3.")
    t5_rows = []
    for h in [0, 1, 2, 3, 4, 6, 9, 12]:
        r_base = run_lp_point(df_main, "shock_policy_std", "log_ipi", h, has_brent)
        r_md = run_lp_point(df_main, "shock_policy_std", "log_ipi", h, has_brent, month_dummies=True)
        r_ma = run_lp_point(df_main, "shock_policy_std", "log_ipi_ma3", h, has_brent)
        r_ma_md = run_lp_point(df_main, "shock_policy_std", "log_ipi_ma3", h, has_brent, month_dummies=True)
        r_gi_base = run_lp_point(df_main, "shock_growth_info_std", "log_ipi", h, has_brent)
        r_gi_ma = run_lp_point(df_main, "shock_growth_info_std", "log_ipi_ma3", h, has_brent, month_dummies=True)
        r_cpi_md = run_lp_point(df_main, "shock_policy_std", "log_cpi", h, has_brent, month_dummies=True)
        t5_rows.append(
            {
                "h": h,
                "Pol_IPI": r_base["txt"],
                "Pol_IPI+MoD": r_md["txt"],
                "Pol_MA3": r_ma["txt"],
                "Pol_MA3+MoD": r_ma_md["txt"],
                "Info_IPI": r_gi_base["txt"],
                "Info_MA3+MoD": r_gi_ma["txt"],
                "Pol_CPI+MoD": r_cpi_md["txt"],
            }
        )
        for vname, sc, tv, res in [
            ("Main", "shock_policy_std", "log_ipi", r_base),
            ("+MonthDummies", "shock_policy_std", "log_ipi", r_md),
            ("MA3", "shock_policy_std", "log_ipi_ma3", r_ma),
            ("MA3+MonthDummies", "shock_policy_std", "log_ipi_ma3", r_ma_md),
            ("Main", "shock_growth_info_std", "log_ipi", r_gi_base),
            ("MA3+MonthDummies", "shock_growth_info_std", "log_ipi_ma3", r_gi_ma),
            ("+MonthDummies", "shock_policy_std", "log_cpi", r_cpi_md),
        ]:
            records.append(
                {
                    "test_group": "Test5_SeasonalityMA3",
                    "variant": vname,
                    "shock": sc,
                    "target": tv,
                    "target_var": tv,
                    "h": h,
                    "beta": res["b"],
                    "se": res["se"],
                    "pval": res["p"],
                    "nobs": res["n"],
                }
            )
    print(pd.DataFrame(t5_rows).to_string(index=False))

    # --- TEST 6A: CUMULATIVE vs STRICT POST SIDE-BY-SIDE ---
    print("\n=== TEST 6A: CUMULATIVE (y[t+h]-y[t-1]) vs STRICT POST (y[t+h]-y[t]) ===")
    t6_pairs = [
        ("Pol -> IPI (%)", "shock_policy_std", "log_ipi"),
        ("Pol -> USD/IDR (%)", "shock_policy_std", "log_usdidr"),
        ("Pol -> BI Rate (pp)", "shock_policy_std", "bi_rate"),
        ("Info -> IPI (%)", "shock_growth_info_std", "log_ipi"),
        ("Info -> JCI (%)", "shock_growth_info_std", "log_ihsg"),
        ("FX -> USD/IDR (%)", "shock_fx_pressure_std", "log_usdidr"),
        ("FX -> JCI (%)", "shock_fx_pressure_std", "log_ihsg"),
        ("FX -> BI Rate (pp)", "shock_fx_pressure_std", "bi_rate"),
    ]
    t6_rows = []
    for lbl, sc, tv in t6_pairs:
        row = {"Pair": lbl}
        for h in [0, 1, 2, 3, 4, 6]:
            rc = run_lp_point(df_main, sc, tv, h, has_brent, mode="cumulative")
            row[f"Cum_h{h}"] = rc["txt"]
            if h >= 1:
                rp = run_lp_point(df_main, sc, tv, h, has_brent, mode="strict_post")
                row[f"Post_h{h}"] = rp["txt"]
                records.append(
                    {
                        "test_group": "Test6A_StrictPost",
                        "variant": "strict_post",
                        "shock": sc,
                        "target": lbl,
                        "target_var": tv,
                        "h": h,
                        "beta": rp["b"],
                        "se": rp["se"],
                        "pval": rp["p"],
                        "nobs": rp["n"],
                    }
                )
        t6_rows.append(row)
    cols_ord = ["Pair", "Cum_h0", "Cum_h1", "Post_h1", "Cum_h2", "Post_h2", "Cum_h3", "Post_h3", "Cum_h4", "Post_h4", "Cum_h6", "Post_h6"]
    print(pd.DataFrame(t6_rows)[cols_ord].to_string(index=False))

    # --- TEST 6B: PRE-TREND LP (NON-CIRCULAR 1M & CUMULATIVE TO t-1) ---
    print("\n=== TEST 6B: PRE-TREND CHECKS (NON-CIRCULAR t-5->t-4, t-6->t-5 & CUMULATIVE vs t-1) ===")
    pre_rows = []
    for lbl, tv in [
        ("IPI (%)", "log_ipi"),
        ("CPI (%)", "log_cpi"),
        ("USD/IDR (%)", "log_usdidr"),
        ("JCI (%)", "log_ihsg"),
        ("Interbank (pp)", "interbank_rate"),
    ]:
        # 1-month non-circular pre-changes
        for hb in [5, 4]:
            y_pre = df_main[tv].shift(hb) - df_main[tv].shift(hb + 1)
            sub = pd.concat([y_pre.rename("y"), df_main[SHOCK_COLS]], axis=1).dropna()
            fit = sm.OLS(sub["y"], sm.add_constant(sub[SHOCK_COLS])).fit(cov_type="HAC", cov_kwds={"maxlags": 2})
            for sc in SHOCK_COLS:
                pre_rows.append(
                    {
                        "target": lbl,
                        "window": f"t-{hb+1}->t-{hb}",
                        "type": "non_circular_1m",
                        "shock": sc,
                        "beta": float(fit.params[sc]),
                        "se": float(fit.bse[sc]),
                        "pval": float(fit.pvalues[sc]),
                        "nobs": int(fit.nobs),
                    }
                )
        # Cumulative pre-trends relative to t-1 (note: k<=4 overlaps L1-L3 purge for IPI/CPI/FX/JCI)
        for k in [5, 4, 3, 2]:
            y_pre = df_main[tv].shift(k) - df_main[tv].shift(1)
            sub = pd.concat([y_pre.rename("y"), df_main[SHOCK_COLS]], axis=1).dropna()
            fit = sm.OLS(sub["y"], sm.add_constant(sub[SHOCK_COLS])).fit(cov_type="HAC", cov_kwds={"maxlags": 2})
            ctype = "cum_includes_noncirc_L4" if k == 5 else (
                "cum_in_purge_L1L3" if tv != "interbank_rate" else "cum_partially_purged"
            )
            for sc in SHOCK_COLS:
                pre_rows.append(
                    {
                        "target": lbl,
                        "window": f"h=-{k} (vs t-1)",
                        "type": ctype,
                        "shock": sc,
                        "beta": float(fit.params[sc]),
                        "se": float(fit.bse[sc]),
                        "pval": float(fit.pvalues[sc]),
                        "nobs": int(fit.nobs),
                    }
                )
    df_pre = pd.DataFrame(pre_rows)
    df_pre["txt"] = [fmt_cell(r.beta, r.se, r.pval) for _, r in df_pre.iterrows()]
    piv_pre = df_pre.pivot(index=["target", "window", "type"], columns="shock", values="txt").reset_index()
    print(piv_pre[piv_pre["type"] == "non_circular_1m"][["target", "window", *SHOCK_COLS]].to_string(index=False))
    print("\n  Cumulative pre-trend coordinates (h=-5..-2 vs t-1; h=-1 normalized to 0.00):")
    print(piv_pre[piv_pre["type"] != "non_circular_1m"][["target", "window", "type", *SHOCK_COLS]].to_string(index=False))
    df_pre.drop(columns=["txt"]).to_csv(OUT_PRETREND_CSV, index=False)

    # --- TEST 7 (OPTIONAL): IDFI FOOD INFLATION YOY & 8-VAR VAR(2) ---
    if RUN_OPTIONAL_TESTS:
        if has_food:
            print("\n=== TEST 7A (OPTIONAL): FOOD INFLATION (ECONOMICS:IDFI, UNIT = pp YoY RATE) ===")
            s_food = df_main["d_cpi_food_yoy"].dropna()
            print(f"  IDFI monthly diff check: std={s_food.std():.3f}, min={s_food.min():+.2f}, max={s_food.max():+.2f}")
            f_rows = []
            for h in [0, 1, 2, 3, 4, 6, 9, 12]:
                r_pol = run_lp_point(df_main, "shock_policy_std", "cpi_food_yoy", h, has_brent, extra_l1_vars=["d_cpi_food_yoy"])
                r_fx = run_lp_point(df_main, "shock_fx_pressure_std", "cpi_food_yoy", h, has_brent, extra_l1_vars=["d_cpi_food_yoy"])
                r_gr = run_lp_point(df_main, "shock_growth_info_std", "cpi_food_yoy", h, has_brent, extra_l1_vars=["d_cpi_food_yoy"])
                f_rows.append({"h": h, "Pol->Food(pp)": r_pol["txt"], "Info->Food(pp)": r_gr["txt"], "FX->Food(pp)": r_fx["txt"], "N": r_pol["n"]})
                for sc, res in [("shock_policy_std", r_pol), ("shock_growth_info_std", r_gr), ("shock_fx_pressure_std", r_fx)]:
                    records.append(
                        {
                            "test_group": "Test7A_FoodYoY_pp",
                            "variant": "Main_ppYoY",
                            "shock": sc,
                            "target": "Food YoY (pp)",
                            "target_var": "cpi_food_yoy",
                            "h": h,
                            "beta": res["b"],
                            "se": res["se"],
                            "pval": res["p"],
                            "nobs": res["n"],
                        }
                    )
            print(pd.DataFrame(f_rows).to_string(index=False))

        print("\n=== TEST 7B (OPTIONAL): 8-VARIABLE LEVELS VAR(2) CHOLESKY IRF COMPARISON ===")
        var_cols = [
            "shock_growth_info_std",
            "shock_fx_pressure_std",
            "shock_policy_std",
            "log_ipi",
            "log_cpi",
            "log_usdidr",
            "log_ihsg",
            "bi_rate",
        ]
        vdf = df_main[["date", "ym", *var_cols]].dropna().sort_values("date").reset_index(drop=True)
        v_midx = vdf["date"].dt.year * 12 + vdf["date"].dt.month
        if (v_midx.diff().dropna() != 1).any():
            print("  [Skip] Non-contiguous dates in VAR sample.")
        else:
            v_fit = VAR(vdf[var_cols]).fit(maxlags=2)
            max_root = float(np.max(np.abs(v_fit.roots)))
            irf_obj = v_fit.irf(12)
            orth = irf_obj.orth_irfs  # [h, response_idx, impulse_idx]
            try:
                orth_se = irf_obj.stderr(orth=True)
            except Exception:
                orth_se = None

            print(
                f"  VAR(2) sample: {vdf['ym'].min()}..{vdf['ym'].max()} (N_eff={v_fit.nobs}) | "
                f"is_stable={v_fit.is_stable()} | max(|root|)={max_root:.3f}"
            )
            diag_h0 = [f"{orth[0, i, i]:.2f}" for i in range(3)]
            print(f"  Impact diag h=0 check (Info, FX, Pol): {', '.join(diag_h0)}")

            var_records = []
            idx_map = {c: i for i, c in enumerate(var_cols)}
            show_pairs = [
                ("Pol->IPI(%)", "shock_policy_std", "log_ipi"),
                ("Pol->CPI(%)", "shock_policy_std", "log_cpi"),
                ("Pol->FX(%)", "shock_policy_std", "log_usdidr"),
                ("Pol->BI(pp)", "shock_policy_std", "bi_rate"),
                ("Info->IPI(%)", "shock_growth_info_std", "log_ipi"),
                ("Info->JCI(%)", "shock_growth_info_std", "log_ihsg"),
                ("FX->FX(%)", "shock_fx_pressure_std", "log_usdidr"),
                ("FX->JCI(%)", "shock_fx_pressure_std", "log_ihsg"),
            ]
            v_rows = []
            for h in [0, 1, 2, 3, 4, 6, 9, 12]:
                row = {"h": h}
                for lbl, sc, tv in show_pairs:
                    ri, ci = idx_map[tv], idx_map[sc]
                    b = float(orth[h, ri, ci])
                    if orth_se is not None:
                        se = float(orth_se[h, ri, ci])
                        row[lbl] = f"{b:+.2f} ({se:.2f})"
                    else:
                        se = np.nan
                        row[lbl] = f"{b:+.2f}"
                    var_records.append(
                        {"h": h, "pair": lbl, "shock": sc, "response": tv, "irf": b, "se": se}
                    )
                v_rows.append(row)
            print(pd.DataFrame(v_rows).to_string(index=False))
            pd.DataFrame(var_records).to_csv(OUT_VAR_CSV, index=False)
            print(f"  Saved: '{OUT_VAR_CSV}'")

    pd.DataFrame(records).to_csv(OUT_SUMMARY_CSV, index=False)
    print(f"\nSaved: '{OUT_SUMMARY_CSV}' & '{OUT_PRETREND_CSV}'")


if __name__ == "__main__":
    main()
