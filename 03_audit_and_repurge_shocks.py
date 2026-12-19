import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox

# --- 1. KONFIGURASI FILE ---
MEET_FILE = "bi_rdg_shocks_meeting_clean_2016_2026.csv"
MONTH_SHOCK_FILE = "bi_rdg_shocks_monthly_clean_2016_2026.csv"
PANEL_FILE = "bi_hfi_monthly_lp_panel_2016_2026.csv"
OUT_FILE = "bi_rdg_narrative_innovations_v2_monthly.csv"
BRENT_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=MCOILBRENTEU"

RAW_COLS = ["raw_llm_policy_idx", "raw_llm_info_idx", "raw_llm_fx_idx"]
OLD_Z_COLS = ["eps_policy_pure_z", "eps_info_llm_z", "eps_fx_llm_z"]
Z2_COLS = ["z2_policy", "z2_info", "z2_fx"]


def run_wald_joint(res) -> tuple[float, float]:
    """Joint F-test semua koefisien selain konstanta."""
    r_mat = np.eye(len(res.params))[1:, :]
    try:
        wt = res.wald_test(r_mat, use_f=True, scalar=True)
        return float(wt.fvalue), float(wt.pvalue)
    except TypeError:
        wt = res.wald_test(r_mat, use_f=True)
        return float(np.squeeze(wt.fvalue)), float(np.squeeze(wt.pvalue))


def fetch_brent(df: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """Ambil seri bulanan Brent dari FRED; lanjut tanpa Brent kalau koneksi gagal."""
    try:
        brent = pd.read_csv(BRENT_URL)
        brent.columns = ["date_str", "brent_usd"]
        brent["ym"] = brent["date_str"].astype(str).str.slice(0, 7)
        brent["brent_usd"] = pd.to_numeric(brent["brent_usd"], errors="coerce")
        brent.loc[brent["brent_usd"] <= 0, "brent_usd"] = np.nan
        brent["log_brent"] = 100.0 * np.log(brent["brent_usd"])
        df = pd.merge(df, brent[["ym", "log_brent"]], on="ym", how="left")
        df["log_brent"] = df["log_brent"].ffill()
        has_brent = df["log_brent"].notna().sum() > 100
        if not has_brent:
            print("[Info] Data Brent kurang dari 100 observasi non-null, dilewati.")
        return df, has_brent
    except Exception as e:
        print(f"[Warn] Gagal mengambil Brent dari FRED ({e}); lanjut tanpa Brent.")
        return df, False


# --- 2. BLOK AUDIT DATA ---
def run_data_audits(df_m: pd.DataFrame, df_p: pd.DataFrame) -> None:
    print("=== AUDIT 1: NILAI DUPLIKAT DI cpi_idx & ipi_idx ===")
    dup_cpi = df_p[df_p["cpi_idx"].duplicated(keep=False) & df_p["cpi_idx"].notna()][
        ["ym", "cpi_idx", "cpi_fred"]
    ]
    dup_ipi = df_p[df_p["ipi_idx"].duplicated(keep=False) & df_p["ipi_idx"].notna()][
        ["ym", "ipi_idx"]
    ]
    print("Duplikat cpi_idx:\n" + (dup_cpi.to_string(index=False) if len(dup_cpi) else "(tidak ada)"))
    print("\nDuplikat ipi_idx:\n" + (dup_ipi.to_string(index=False) if len(dup_ipi) else "(tidak ada)"))

    print("\n=== AUDIT 2: CEK rate_surprise_bps vs d_bi_rate_bps & DOUBLE-RDG ===")
    chk_surp = pd.merge(
        df_p[
            [
                "ym",
                "rate_surprise_bps",
                "hfi_pure_policy_idx",
                "hfi_cb_info_news_idx",
                "hfi_fx_pressure_idx",
            ]
        ],
        df_m.groupby("ym", as_index=False).agg(
            d_bi_sum=("d_bi_rate_bps", "sum"),
            raw_pol_sum=("raw_llm_policy_idx", "sum"),
            raw_pol_mean=("raw_llm_policy_idx", "mean"),
            raw_fx_sum=("raw_llm_fx_idx", "sum"),
            raw_fx_mean=("raw_llm_fx_idx", "mean"),
            n_mtg=("meeting_id", "count"),
        ),
        on="ym",
        how="left",
    )
    max_diff_bps = (chk_surp["rate_surprise_bps"] - chk_surp["d_bi_sum"]).abs().max()
    print(f"Max |rate_surprise_bps - sum(d_bi_rate_bps)| = {max_diff_bps:.6f}")
    print(f"mmr_fred == interbank_rate? {df_p['mmr_fred'].equals(df_p['interbank_rate'])}")
    print("\nBaris double-RDG (n_mtg > 1):")
    dbl_cols = [
        "ym",
        "n_mtg",
        "hfi_fx_pressure_idx",
        "raw_fx_sum",
        "raw_fx_mean",
        "hfi_pure_policy_idx",
        "raw_pol_sum",
        "raw_pol_mean",
    ]
    print(chk_surp[chk_surp["n_mtg"] > 1][dbl_cols].to_string(index=False))

    print(f"\n=== AUDIT 3: KORELASI TINGKAT RAPAT (N={len(df_m)}) ===")
    cols_audit = [
        "d_bi_rate_bps",
        *RAW_COLS,
        "eps_policy_pure",
        "eps_info_llm",
        "eps_fx_llm",
        "ret_ihsg_pct",
        "ret_usdidr_pct",
    ]
    print(df_m[cols_audit].corr().round(3).to_string())


# --- 3. REAKSI PASAR & PREDICTABILITY TINGKAT RAPAT ---
def run_meeting_checks(df_m: pd.DataFrame) -> None:
    print(f"\n=== CEK 1: REAKSI PASAR HARIAN TERHADAP INDEKS MENTAH (N={len(df_m)}) ===")
    for target in ["d_bi_rate_bps", "ret_ihsg_pct", "ret_usdidr_pct"]:
        sub = df_m[[target, *RAW_COLS]].dropna()
        res = sm.OLS(sub[target], sm.add_constant(sub[RAW_COLS])).fit(cov_type="HC3")
        parts = [
            f"{c.replace('raw_llm_', '').replace('_idx', '')}={res.params[c]:+.2f} (p={res.pvalues[c]:.3f})"
            for c in RAW_COLS
        ]
        print(f"  {target:<14} | N={int(res.nobs)} | R2={res.rsquared:.3f} | " + " | ".join(parts))

    print("\n=== CEK 2 (UJI 2B): PREDICTABILITY RAW vs SHOCK LAMA (MEETING, LAG 1-3) ===")
    m_pred = ["d_bi_rate_bps", "ret_ihsg_pct", "ret_usdidr_pct"]
    for raw_c, old_c in zip(RAW_COLS, OLD_Z_COLS):
        for col in [raw_c, old_c]:
            reg = {"y": df_m[col]}
            for v in m_pred:
                for lag in [1, 2, 3]:
                    reg[f"{v}_L{lag}"] = df_m[v].shift(lag)
            reg_df = pd.DataFrame(reg).dropna()
            res = sm.OLS(reg_df["y"], sm.add_constant(reg_df.drop(columns=["y"]))).fit(cov_type="HC3")
            fv, fp = run_wald_joint(res)
            print(f"  {col:<20} | R2={res.rsquared:.3f} | Joint F={fv:.2f}, p={fp:.4f}")


# --- 4. AGREGASI BULANAN, RE-PURGING, & ORTOGONALISASI (INFO -> FX -> POLICY) ---
def build_repurged_shocks(
    df_m: pd.DataFrame, df_sm: pd.DataFrame, df_p: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, bool]:
    m_agg = df_m.groupby("ym", as_index=False).agg(
        raw_pol=("raw_llm_policy_idx", "mean"),
        raw_info=("raw_llm_info_idx", "mean"),
        raw_fx=("raw_llm_fx_idx", "mean"),
        d_bi_rate_bps=("d_bi_rate_bps", "sum"),
    )

    df = pd.merge(df_p, m_agg, on="ym", how="left")
    df = pd.merge(
        df,
        df_sm[["ym", *OLD_Z_COLS]].rename(
            columns={
                "eps_policy_pure_z": "old_z_policy",
                "eps_info_llm_z": "old_z_info",
                "eps_fx_llm_z": "old_z_fx",
            }
        ),
        on="ym",
        how="left",
    )
    df["date"] = pd.to_datetime(df["ym"] + "-01")
    df = df.sort_values("date").reset_index(drop=True)

    # Bersihkan flat tail IPI di 2026
    is_flat_ipi = (df["ipi_idx"] == df["ipi_idx"].shift(1)) & (df["date"] >= "2026-01-01")
    df.loc[is_flat_ipi, ["ipi_idx", "log_ipi"]] = np.nan

    df["log_vix"] = 100.0 * np.log(df["vix_monthly"])
    df, has_brent = fetch_brent(df)

    log_vars = ["log_ipi", "log_cpi", "log_usdidr", "log_ihsg", "log_vix"] + (
        ["log_brent"] if has_brent else []
    )
    for v in log_vars + ["bi_rate", "interbank_rate", "fed_funds_rate"]:
        df[f"d_{v}"] = df[v].diff()

    macro_ctrl = [
        v
        for v in [
            "d_log_ipi",
            "d_log_cpi",
            "d_log_usdidr",
            "d_log_ihsg",
            "d_interbank_rate",
            "d_bi_rate",
            "d_fed_funds_rate",
            "d_log_vix",
            "d_log_brent" if has_brent else None,
        ]
        if v and v in df.columns
    ]

    x_dict = {}
    for rc in ["raw_pol", "raw_info", "raw_fx"]:
        x_dict[f"{rc}_L1"] = df[rc].shift(1)
        x_dict[f"{rc}_L2"] = df[rc].shift(2)
    for v in macro_ctrl:
        x_dict[f"{v}_L1"] = df[v].shift(1)
        if v in ["d_log_ipi", "d_log_cpi", "d_log_usdidr", "d_bi_rate"]:
            x_dict[f"{v}_L2"] = df[v].shift(2)

    purge_df = pd.concat(
        [df[["ym", "raw_pol", "raw_info", "raw_fx"]], pd.DataFrame(x_dict)], axis=1
    ).dropna().copy()
    x_purge = sm.add_constant(purge_df.drop(columns=["ym", "raw_pol", "raw_info", "raw_fx"]))
    print(
        f"\n=== RE-PURGING INOVASI NARATIF (N = {len(purge_df)} bulan, "
        f"K = {x_purge.shape[1] - 1} kontrol, Brent={has_brent}) ==="
    )

    fit_info = sm.OLS(purge_df["raw_info"], x_purge).fit()
    fit_fx = sm.OLS(purge_df["raw_fx"], x_purge).fit()
    fit_pol = sm.OLS(purge_df["raw_pol"], x_purge).fit()
    print(
        f"R2 Tahap Purge -> raw_info: {fit_info.rsquared:.3f} | "
        f"raw_fx: {fit_fx.rsquared:.3f} | raw_pol: {fit_pol.rsquared:.3f}"
    )

    # Ortogonalisasi berurutan: Info -> FX -> Policy
    eps_info = fit_info.resid
    eps_fx = sm.OLS(fit_fx.resid, sm.add_constant(eps_info)).fit().resid
    eps_pol = sm.OLS(
        fit_pol.resid, sm.add_constant(pd.concat([eps_info, eps_fx], axis=1))
    ).fit().resid

    purge_df["z2_info"] = (eps_info - eps_info.mean()) / eps_info.std()
    purge_df["z2_fx"] = (eps_fx - eps_fx.mean()) / eps_fx.std()
    purge_df["z2_policy"] = (eps_pol - eps_pol.mean()) / eps_pol.std()

    df = pd.merge(df, purge_df[["ym", *Z2_COLS]], on="ym", how="left")
    return df, purge_df, has_brent


# --- 5. DIAGNOSTIK & PERBANDINGAN LOCAL PROJECTIONS ---
def run_diagnostics_and_lp(df: pd.DataFrame, has_brent: bool) -> None:
    print("\n=== UJI ULANG 1B: AUTOKORELASI SERIAL (z2_*) ===")
    for zc in Z2_COLS:
        s = df[zc].dropna().reset_index(drop=True)
        lb = acorr_ljungbox(s, lags=[1, 3, 6, 12], return_df=True)
        ar_df = pd.DataFrame({"y": s, "y_L1": s.shift(1)}).dropna()
        ar_res = sm.OLS(ar_df["y"], sm.add_constant(ar_df["y_L1"])).fit(cov_type="HC3")
        print(
            f"  {zc:<10} | AR(1)={ar_res.params['y_L1']:+.3f} (p={ar_res.pvalues['y_L1']:.3f}) | "
            f"LB p(1)={lb.loc[1, 'lb_pvalue']:.3f}, p(6)={lb.loc[6, 'lb_pvalue']:.3f}, "
            f"p(12)={lb.loc[12, 'lb_pvalue']:.3f}"
        )

    print("\n=== UJI ULANG 2C: PREDICTABILITY DARI LAG EKSTRA L3-L4 ===")
    ext_vars = [
        "d_log_ipi",
        "d_log_cpi",
        "d_log_usdidr",
        "d_log_ihsg",
        "d_interbank_rate",
        "d_fed_funds_rate",
        "d_log_vix",
    ]
    for zc in Z2_COLS:
        reg = {"y": df[zc]}
        for v in ext_vars:
            reg[f"{v}_L3"] = df[v].shift(3)
            reg[f"{v}_L4"] = df[v].shift(4)
        reg_df = pd.DataFrame(reg).dropna()
        res = sm.OLS(reg_df["y"], sm.add_constant(reg_df.drop(columns=["y"]))).fit(cov_type="HC3")
        fv, fp = run_wald_joint(res)
        print(f"  {zc:<10} (L3-L4, N={int(res.nobs)}) | R2={res.rsquared:.3f} | Joint F={fv:.2f}, p={fp:.4f}")

    print("\n=== UJI ULANG 4: PLACEBO NON-CIRCULAR (t-4->t-3 & t-5->t-4) ===")
    for pv in ["log_ipi", "log_cpi", "log_usdidr", "log_ihsg", "interbank_rate"]:
        for hb in [3, 4]:
            y_pre = df[pv].shift(hb) - df[pv].shift(hb + 1)
            reg = pd.concat([y_pre.rename("y"), df[Z2_COLS]], axis=1).dropna()
            res_pl = sm.OLS(reg["y"], sm.add_constant(reg[Z2_COLS])).fit(
                cov_type="HAC", cov_kwds={"maxlags": 2}
            )
            cells = [f"{zc}={res_pl.params[zc]:+.3f} (p={res_pl.pvalues[zc]:.3f})" for zc in Z2_COLS]
            print(f"  {pv:<14} t-{hb+1}->t-{hb} | " + " | ".join(cells))

    print("\n=== UJI RELEVANSI: d_bi_rate_bps (MONTHLY AGG) ===")
    sub_b = df[["d_bi_rate_bps", *Z2_COLS]].dropna()
    res_b = sm.OLS(sub_b["d_bi_rate_bps"], sm.add_constant(sub_b[Z2_COLS])).fit(cov_type="HC3")
    print(f"  d_bi_rate_bps (N={int(res_b.nobs)}) | R2={res_b.rsquared:.3f}")
    for zc in Z2_COLS:
        t_sq = (res_b.params[zc] / res_b.bse[zc]) ** 2
        print(
            f"    - {zc:<10}: coef={res_b.params[zc]:+.2f} bps (SE={res_b.bse[zc]:.2f}), "
            f"p={res_b.pvalues[zc]:.4f}, t^2={t_sq:.1f}"
        )

    def run_lp(shock_set, target_var, target_shock, h, mode="overlap"):
        y_resp = (
            (df[target_var].shift(-h) - df[target_var].shift(1))
            if mode == "overlap"
            else (df[target_var].shift(-h) - df[target_var])
        )
        reg_dict = {"y": y_resp}
        for sc in shock_set:
            reg_dict[sc] = df[sc]
            reg_dict[f"{sc}_L1"] = df[sc].shift(1)
        for col in ["d_log_ipi", "d_log_cpi", "d_log_usdidr", "d_log_ihsg", "interbank_rate"]:
            reg_dict[f"{col}_L1"] = df[col].shift(1)
        for gv in ["fed_funds_rate", "log_vix"] + (["log_brent"] if has_brent else []):
            reg_dict[f"{gv}_L0"] = df[gv]
        reg_df = pd.DataFrame(reg_dict).dropna()
        mod = sm.OLS(reg_df["y"], sm.add_constant(reg_df.drop(columns=["y"]))).fit(
            cov_type="HAC", cov_kwds={"maxlags": max(h, 1)}
        )
        b, se, p = mod.params[target_shock], mod.bse[target_shock], mod.pvalues[target_shock]
        st = "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.10 else ""))
        return f"{b:+.3f}{st} ({se:.3f}) [N={int(mod.nobs)}]"

    print("\n=== UJI 6: LP — SHOCK BARU (z2_*) vs SHOCK LAMA (old_z_*) ===")
    old_cols = ["old_z_policy", "old_z_info", "old_z_fx"]
    checks = [
        ("Policy -> IPI (h=1)", "log_ipi", "policy", 1),
        ("Policy -> IPI (h=3)", "log_ipi", "policy", 3),
        ("Growth Info -> IPI (h=6)", "log_ipi", "info", 6),
        ("Growth Info -> IHSG (h=6)", "log_ihsg", "info", 6),
        ("FX Shock -> USD/IDR (h=1)", "log_usdidr", "fx", 1),
        ("FX Shock -> USD/IDR (h=3)", "log_usdidr", "fx", 3),
        ("FX Shock -> IHSG (h=1)", "log_ihsg", "fx", 1),
    ]
    print("-- A. Shock BARU z2_* --")
    for lbl, tv, key, h in checks:
        print(
            f"  {lbl:<27} | overlap: {run_lp(Z2_COLS, tv, f'z2_{key}', h, 'overlap'):<26} | "
            f"strict post: {run_lp(Z2_COLS, tv, f'z2_{key}', h, 'post')}"
        )
    print("-- B. Shock LAMA old_z_* (pembanding) --")
    for lbl, tv, key, h in checks:
        print(
            f"  {lbl:<27} | overlap: {run_lp(old_cols, tv, f'old_z_{key}', h, 'overlap'):<26} | "
            f"strict post: {run_lp(old_cols, tv, f'old_z_{key}', h, 'post')}"
        )


def main() -> None:
    df_m = pd.read_csv(MEET_FILE)
    df_sm = pd.read_csv(MONTH_SHOCK_FILE)
    df_p = pd.read_csv(PANEL_FILE)

    df_m["date"] = pd.to_datetime(df_m["date"])
    df_m = df_m.sort_values("date").reset_index(drop=True)
    df_p["ym"] = df_p["ym"].astype(str).str.strip()
    df_sm["ym"] = df_sm["ym"].astype(str).str.strip()

    run_data_audits(df_m, df_p)
    run_meeting_checks(df_m)
    df, purge_df, has_brent = build_repurged_shocks(df_m, df_sm, df_p)
    run_diagnostics_and_lp(df, has_brent)

    purge_df[["ym", *Z2_COLS]].to_csv(OUT_FILE, index=False)
    print(f"\nTersimpan: '{OUT_FILE}' ({len(purge_df)} bulan)")


if __name__ == "__main__":
    main()
