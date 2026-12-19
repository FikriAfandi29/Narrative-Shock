import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox

# --- 1. KONFIGURASI FILE & SPESIFIKASI ---
INDICES_FILE = "bi_rdg_hfi_llm_indices_2016_2026.csv"
PANEL_FILE = "bi_hfi_monthly_lp_panel_2016_2026.csv"

# Pilihan export final: "extended_l3" (K=24, tambah L2-L3 domestik) atau "baseline" (K=19)
PURGE_SPEC = "extended_l3"

# File lama (opsional — cuma dipakai buat verifikasi & pembanding kalau masih ada)
OLD_MEET_FILE = "bi_rdg_shocks_meeting_clean_2016_2026.csv"
OLD_MONTH_SHOCK_FILE = "bi_rdg_shocks_monthly_clean_2016_2026.csv"

# Cache & output final
BRENT_TICKER = "BZ=F"
BRENT_CACHE_FILE = "brent_monthly_yf.csv"
OUT_MEETING_FILE = "bi_rdg_meeting_panel_final.csv"
OUT_SHOCK_FILE = "bi_narrative_shocks_monthly_final.csv"
OUT_BASELINE_FILE = "bi_narrative_shocks_monthly_baseline.csv"

RAW_COLS = ["raw_llm_policy_idx", "raw_llm_info_idx", "raw_llm_fx_idx"]
FINAL_SHOCK_COLS = [
    "shock_policy_std",
    "shock_growth_info_std",
    "shock_fx_pressure_std",
]
ROB_RENAME_COLS = ["rob_policy", "rob_info", "rob_fx"]
OLD_SHOCK_COLS = ["eps_policy_pure_z", "eps_info_llm_z", "eps_fx_llm_z"]
OLD_RENAME_COLS = ["old_policy", "old_info", "old_fx"]


def run_wald_joint(res) -> tuple[float, float]:
    """Joint F-test semua koefisien selain konstanta."""
    r_mat = np.eye(len(res.params))[1:, :]
    try:
        wt = res.wald_test(r_mat, use_f=True, scalar=True)
        return float(wt.fvalue), float(wt.pvalue)
    except TypeError:
        wt = res.wald_test(r_mat, use_f=True)
        return float(np.squeeze(wt.fvalue)), float(np.squeeze(wt.pvalue))


def download_yf_close(ticker: str, start_dt: str) -> pd.Series:
    """Ambil seri Close harian Yahoo Finance (aman MultiIndex, timezone, & bar akhir pekan FX)."""
    import yfinance as yf

    raw = yf.download(ticker, start=start_dt, auto_adjust=False, progress=False)
    if raw is None or raw.empty:
        raise ValueError(f"Data Yahoo Finance kosong untuk {ticker}.")

    close = raw["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]

    idx = pd.to_datetime(close.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    idx = idx.normalize()

    s = pd.Series(
        pd.to_numeric(close.to_numpy().ravel(), errors="coerce"),
        index=idx,
        name=ticker,
    ).dropna()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    if ticker == "IDR=X":
        s = s[s.index.dayofweek < 5]
    return s[s > 0]


def match_daily_return(ret_series: pd.Series, dates: pd.Series, label: str) -> pd.Series:
    """Ambil return harian pada tanggal rapat (fallback hari bursa terdekat sebelumnya)."""
    vals, shifted = [], 0
    for d in dates:
        dn = d.normalize()
        if dn in ret_series.index:
            vals.append(float(ret_series.loc[dn]))
        else:
            pos = ret_series.index.searchsorted(dn, side="right") - 1
            if pos >= 0:
                vals.append(float(ret_series.iloc[pos]))
                shifted += 1
            else:
                vals.append(np.nan)
    if shifted:
        print(f"[Info] {label}: {shifted} tanggal rapat pakai hari bursa terdekat sebelumnya.")
    return pd.Series(vals, index=dates.index)


# --- 2. BANGUN PANEL TINGKAT RAPAT LANGSUNG DARI OUTPUT GEMINI ---
def build_meeting_panel() -> pd.DataFrame:
    df_idx = pd.read_csv(INDICES_FILE)
    df_idx["date"] = pd.to_datetime(df_idx["tanggal"])
    df_idx = df_idx.sort_values("date")

    n_dup = int(df_idx["date"].duplicated().sum())
    if n_dup > 0:
        print(f"[Warn] Ditemukan {n_dup} tanggal duplikat di {INDICES_FILE}; simpan entri terakhir.")
        df_idx = df_idx.drop_duplicates(subset=["date"], keep="last")

    df_idx = df_idx.reset_index(drop=True)
    df_idx["ym"] = df_idx["date"].dt.strftime("%Y-%m")
    df_idx["meeting_id"] = np.arange(1, len(df_idx) + 1)

    old_m = None
    info_col = "hfi_cb_info_news_idx"

    if os.path.exists(OLD_MEET_FILE):
        old_m = pd.read_csv(OLD_MEET_FILE)
        old_m["date"] = pd.to_datetime(old_m["date"])
        old_m["ym"] = old_m["ym"].astype(str).str.strip()

        chk = pd.merge(
            df_idx[["date", "hfi_cb_info_news_idx", "hfi_cb_info_idx"]],
            old_m[["date", "raw_llm_info_idx"]],
            on="date",
            how="inner",
        )
        if not chk.empty:
            d_news = (chk["hfi_cb_info_news_idx"] - chk["raw_llm_info_idx"]).abs().max()
            d_all = (chk["hfi_cb_info_idx"] - chk["raw_llm_info_idx"]).abs().max()
            info_col = "hfi_cb_info_news_idx" if d_news <= d_all else "hfi_cb_info_idx"
            print(
                f"[Info] Mapping raw_llm_info_idx -> '{info_col}' "
                f"(max diff news={d_news:.6f}, all={d_all:.6f})"
            )
    else:
        print(f"[Info] Mapping raw_llm_info_idx -> '{info_col}' (default).")

    df_m = pd.DataFrame(
        {
            "meeting_id": df_idx["meeting_id"],
            "date": df_idx["date"],
            "ym": df_idx["ym"],
            "bi_rate": pd.to_numeric(df_idx["bi_rate"], errors="coerce"),
            "d_bi_rate_bps": (
                pd.to_numeric(df_idx["bi_rate"], errors="coerce").diff().fillna(0.0) * 100.0
            ).round(2),
            "raw_llm_policy_idx": pd.to_numeric(df_idx["hfi_pure_policy_idx"], errors="coerce"),
            "raw_llm_info_idx": pd.to_numeric(df_idx[info_col], errors="coerce"),
            "raw_llm_fx_idx": pd.to_numeric(df_idx["hfi_fx_pressure_idx"], errors="coerce"),
        }
    )

    # Isi d_bi_rate_bps rapat pertama dari file lama kalau masih tersedia
    if old_m is not None and not old_m.empty and "d_bi_rate_bps" in old_m.columns:
        old_first = old_m.loc[old_m["date"] == df_m.loc[0, "date"], "d_bi_rate_bps"]
        if not old_first.empty:
            df_m.loc[0, "d_bi_rate_bps"] = float(old_first.iloc[0])

    # Tarik return harian IHSG (^JKSE) & USD/IDR (IDR=X) dari Yahoo Finance
    start_dt = (df_m["date"].min() - pd.Timedelta(days=15)).strftime("%Y-%m-%d")
    for ticker, col_name, lbl in [
        ("^JKSE", "ret_ihsg_pct", "IHSG"),
        ("IDR=X", "ret_usdidr_pct", "USD/IDR"),
    ]:
        try:
            close = download_yf_close(ticker, start_dt)
            ret = close.pct_change() * 100.0
            df_m[col_name] = match_daily_return(ret, df_m["date"], lbl)
            if old_m is not None and col_name in old_m.columns:
                c = pd.merge(
                    df_m[["date", col_name]],
                    old_m[["date", col_name]],
                    on="date",
                    suffixes=("_new", "_old"),
                ).dropna()
                if len(c) > 10:
                    corr = c[f"{col_name}_new"].corr(c[f"{col_name}_old"])
                    print(f"[Info] {lbl} ({ticker}) ditarik | corr vs file lama = {corr:.4f}")
        except Exception as e:
            print(f"[Warn] Gagal tarik {ticker} ({e}); fallback ke file lama jika ada.")
            if old_m is not None and col_name in old_m.columns:
                df_m = df_m.drop(columns=[col_name], errors="ignore")
                df_m = pd.merge(df_m, old_m[["date", col_name]], on="date", how="left")
            else:
                df_m[col_name] = np.nan

    df_m.to_csv(OUT_MEETING_FILE, index=False)
    print(
        f"[Info] Tersimpan panel rapat: '{OUT_MEETING_FILE}' "
        f"(N={len(df_m)}, terakhir: {df_m['date'].max().strftime('%Y-%m-%d')})"
    )
    return df_m


def fetch_brent(df: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """Ambil Brent (BZ=F) bulanan dari Yahoo Finance; refresh otomatis jika bulan terakhir belum lengkap."""
    brent = None
    need_fetch = True
    min_ym, max_ym = df["ym"].min(), df["ym"].max()
    today = pd.Timestamp.now().normalize()
    today_ym = today.strftime("%Y-%m")

    if os.path.exists(BRENT_CACHE_FILE):
        try:
            cached = pd.read_csv(BRENT_CACHE_FILE)
            cached["ym"] = cached["ym"].astype(str).str.strip()
            cached["brent_usd"] = pd.to_numeric(cached["brent_usd"], errors="coerce")
            cached = cached.dropna(subset=["ym", "brent_usd"])
            cached = cached[cached["brent_usd"] > 0]
            if len(cached) > 100:
                brent = cached.copy()
                max_cached_ym = brent["ym"].max()
                next_month_start = pd.to_datetime(max_cached_ym + "-01") + pd.DateOffset(months=1)
                month_end = next_month_start - pd.Timedelta(days=1)

                if "last_date" in cached.columns and cached["last_date"].notna().any():
                    last_dt = pd.to_datetime(
                        cached.loc[cached["ym"] == max_cached_ym, "last_date"],
                        errors="coerce",
                    ).max()
                    cache_stale = (
                        pd.isna(last_dt)
                        or (max_cached_ym >= today_ym and last_dt < today - pd.Timedelta(days=1))
                        or (max_cached_ym < today_ym and last_dt < month_end - pd.Timedelta(days=3))
                    )
                else:
                    # Cache format lama tanpa last_date -> refresh sekali
                    cache_stale = True

                if brent["ym"].min() <= min_ym and max_cached_ym >= max_ym and not cache_stale:
                    need_fetch = False
                    print(
                        f"[Info] Brent dari cache '{BRENT_CACHE_FILE}' "
                        f"({len(brent)} bln, {brent['ym'].min()}..{max_cached_ym})."
                    )
        except Exception:
            brent = None

    if need_fetch:
        try:
            start_dt = (pd.to_datetime(min_ym + "-01") - pd.DateOffset(months=2)).strftime("%Y-%m-%d")
            close = download_yf_close(BRENT_TICKER, start_dt)
            tmp = pd.DataFrame(
                {
                    "ym": close.index.strftime("%Y-%m"),
                    "obs_date": close.index.strftime("%Y-%m-%d"),
                    "brent_usd": close.to_numpy(),
                }
            )
            brent = tmp.groupby("ym", as_index=False).agg(
                brent_usd=("brent_usd", "mean"),
                last_date=("obs_date", "max"),
            )
            brent.to_csv(BRENT_CACHE_FILE, index=False)
            print(
                f"[Info] Brent ({BRENT_TICKER}) di-update -> '{BRENT_CACHE_FILE}' "
                f"({len(brent)} bln, {brent['ym'].min()}..{brent['ym'].max()}, "
                f"obs terakhir: {brent['last_date'].max()})."
            )
        except Exception as e:
            if brent is not None:
                print(f"[Warn] Gagal refresh Brent ({e}); pakai cache lama.")
            else:
                print(f"[Warn] Gagal ambil Brent ({e}); lanjut tanpa Brent.")
                return df, False

    brent = brent[["ym", "brent_usd"]].copy()
    brent["log_brent"] = 100.0 * np.log(brent["brent_usd"])
    df = df.drop(columns=["log_brent"], errors="ignore")
    df = pd.merge(df, brent[["ym", "log_brent"]], on="ym", how="left")
    df["log_brent"] = df["log_brent"].ffill()
    has_brent = df["log_brent"].notna().sum() > 100
    return df, has_brent


# --- 3. AUDIT & CEK TINGKAT RAPAT ---
def run_meeting_checks(df_m: pd.DataFrame, df_p: pd.DataFrame) -> None:
    print("\n=== AUDIT 1: DUPLIKAT cpi_idx & ipi_idx DI PANEL MAKRO ===")
    cpi_cols = ["ym", "cpi_idx"] + (["cpi_fred"] if "cpi_fred" in df_p.columns else [])
    dup_cpi = df_p[df_p["cpi_idx"].duplicated(keep=False) & df_p["cpi_idx"].notna()][cpi_cols]
    dup_ipi = df_p[df_p["ipi_idx"].duplicated(keep=False) & df_p["ipi_idx"].notna()][["ym", "ipi_idx"]]
    print("Duplikat cpi_idx:\n" + (dup_cpi.to_string(index=False) if len(dup_cpi) else "(tidak ada)"))
    print("\nDuplikat ipi_idx:\n" + (dup_ipi.to_string(index=False) if len(dup_ipi) else "(tidak ada)"))

    print("\n=== AUDIT 2: DOUBLE-RDG (n_mtg > 1) ===")
    dbl = df_m.groupby("ym", as_index=False).agg(
        n_mtg=("meeting_id", "count"),
        d_bi_sum=("d_bi_rate_bps", "sum"),
        raw_fx_sum=("raw_llm_fx_idx", "sum"),
        raw_fx_mean=("raw_llm_fx_idx", "mean"),
        raw_pol_sum=("raw_llm_policy_idx", "sum"),
        raw_pol_mean=("raw_llm_policy_idx", "mean"),
    )
    print(dbl[dbl["n_mtg"] > 1].to_string(index=False))

    print(f"\n=== CEK 1: REAKSI PASAR HARIAN TERHADAP INDEKS MENTAH (N={len(df_m)}) ===")
    for target in ["d_bi_rate_bps", "ret_ihsg_pct", "ret_usdidr_pct"]:
        sub = df_m[[target, *RAW_COLS]].dropna()
        res = sm.OLS(sub[target], sm.add_constant(sub[RAW_COLS])).fit(cov_type="HC3")
        parts = [
            f"{c.replace('raw_llm_', '').replace('_idx', '')}={res.params[c]:+.2f} (p={res.pvalues[c]:.3f})"
            for c in RAW_COLS
        ]
        print(f"  {target:<14} | N={int(res.nobs)} | R2={res.rsquared:.3f} | " + " | ".join(parts))

    print(f"\n=== CEK 2: PREDICTABILITY INDEKS MENTAH (MEETING, LAG 1-3, N={len(df_m)}) ===")
    m_pred = ["d_bi_rate_bps", "ret_ihsg_pct", "ret_usdidr_pct"]
    for raw_c in RAW_COLS:
        reg = {"y": df_m[raw_c]}
        for v in m_pred:
            for lag in [1, 2, 3]:
                reg[f"{v}_L{lag}"] = df_m[v].shift(lag)
        reg_df = pd.DataFrame(reg).dropna()
        res = sm.OLS(reg_df["y"], sm.add_constant(reg_df.drop(columns=["y"]))).fit(cov_type="HC3")
        fv, fp = run_wald_joint(res)
        print(f"  {raw_c:<20} | R2={res.rsquared:.3f} | Joint F={fv:.2f}, p={fp:.4f}")


# --- 4. AGREGASI BULANAN, PURGING, & ORTOGONALISASI (INFO -> FX -> POLICY) ---
def prepare_monthly_base(df_m: pd.DataFrame, df_p: pd.DataFrame) -> tuple[pd.DataFrame, bool, bool]:
    m_agg = df_m.groupby("ym", as_index=False).agg(
        raw_pol=("raw_llm_policy_idx", "mean"),
        raw_info=("raw_llm_info_idx", "mean"),
        raw_fx=("raw_llm_fx_idx", "mean"),
        d_bi_rate_bps=("d_bi_rate_bps", "sum"),
        bi_rate_rdg=("bi_rate", "last"),
    )

    df = pd.merge(df_p, m_agg, on="ym", how="outer")
    df["date"] = pd.to_datetime(df["ym"] + "-01")
    df = df.sort_values("date").reset_index(drop=True)

    # Isi bi_rate bulan baru (mis. 2026-12) dari tabel RDG
    if "bi_rate" in df.columns:
        df["bi_rate"] = df["bi_rate"].fillna(df["bi_rate_rdg"])
    else:
        df["bi_rate"] = df["bi_rate_rdg"]

    has_old = False
    if os.path.exists(OLD_MONTH_SHOCK_FILE):
        df_sm = pd.read_csv(OLD_MONTH_SHOCK_FILE)
        df_sm["ym"] = df_sm["ym"].astype(str).str.strip()
        if all(c in df_sm.columns for c in OLD_SHOCK_COLS):
            df = pd.merge(
                df,
                df_sm[["ym", *OLD_SHOCK_COLS]].rename(
                    columns=dict(zip(OLD_SHOCK_COLS, OLD_RENAME_COLS))
                ),
                on="ym",
                how="left",
            )
            has_old = True

    # Bersihkan flat tail IPI & CPI di 2026
    is_flat_ipi = (df["ipi_idx"] == df["ipi_idx"].shift(1)) & (df["date"] >= "2026-01-01")
    df.loc[is_flat_ipi, [c for c in ("ipi_idx", "log_ipi") if c in df.columns]] = np.nan

    if "cpi_fred" in df.columns:
        is_flat_cpi = (
            (df["cpi_idx"] == df["cpi_idx"].shift(1))
            & df["cpi_fred"].isna()
            & (df["date"] >= "2026-01-01")
        )
    else:
        is_flat_cpi = (df["cpi_idx"] == df["cpi_idx"].shift(1)) & (df["date"] >= "2026-01-01")
    df.loc[is_flat_cpi, [c for c in ("cpi_idx", "log_cpi") if c in df.columns]] = np.nan
    print(
        f"\n[Info] Flat tail dibersihkan -> IPI: {int(is_flat_ipi.sum())} bln | "
        f"CPI: {int(is_flat_cpi.sum())} bln"
    )

    df["log_vix"] = 100.0 * np.log(df["vix_monthly"].where(df["vix_monthly"] > 0))
    df, has_brent = fetch_brent(df)

    print("\n=== CAKUPAN BULAN TERAKHIR VARIABEL KONTROL ===")
    for col in [
        "raw_pol", "ipi_idx", "cpi_idx", "log_usdidr",
        "log_ihsg", "interbank_rate", "fed_funds_rate", "log_vix", "log_brent",
    ]:
        if col in df.columns and df[col].notna().any():
            last_ym = df.loc[df[col].notna(), "ym"].max()
            print(f"  {col:<16}: {last_ym} (non-null={int(df[col].notna().sum())})")

    log_vars = ["log_ipi", "log_cpi", "log_usdidr", "log_ihsg", "log_vix"] + (
        ["log_brent"] if has_brent else []
    )
    for v in log_vars + ["bi_rate", "interbank_rate", "fed_funds_rate"]:
        if v in df.columns:
            df[f"d_{v}"] = df[v].diff()

    return df, has_brent, has_old


def run_purge(df: pd.DataFrame, has_brent: bool, spec: str = "extended_l3") -> pd.DataFrame:
    """Purge AR(1)-AR(2) indeks + lag makro, lalu ortogonalisasi Info -> FX -> Policy."""
    macro_ctrl = [
        v
        for v in [
            "d_log_ipi", "d_log_cpi", "d_log_usdidr", "d_log_ihsg",
            "d_interbank_rate", "d_bi_rate", "d_fed_funds_rate", "d_log_vix",
            "d_log_brent" if has_brent else None,
        ]
        if v and v in df.columns
    ]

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
        raise ValueError(f"PURGE_SPEC tidak dikenal: {spec}")

    for v in macro_ctrl:
        x_dict[f"{v}_L1"] = df[v].shift(1)
        if v in l2_vars:
            x_dict[f"{v}_L2"] = df[v].shift(2)
        if v in l3_vars:
            x_dict[f"{v}_L3"] = df[v].shift(3)

    purge_df = pd.concat(
        [df[["ym", "raw_pol", "raw_info", "raw_fx"]], pd.DataFrame(x_dict)], axis=1
    ).dropna().copy()
    x_purge = sm.add_constant(purge_df.drop(columns=["ym", "raw_pol", "raw_info", "raw_fx"]))

    fit_info = sm.OLS(purge_df["raw_info"], x_purge).fit()
    fit_fx = sm.OLS(purge_df["raw_fx"], x_purge).fit()
    fit_pol = sm.OLS(purge_df["raw_pol"], x_purge).fit()

    print(
        f"  [{spec:<11}] {purge_df['ym'].min()}..{purge_df['ym'].max()} | "
        f"N={len(purge_df)}, K={x_purge.shape[1] - 1} | "
        f"R2 info={fit_info.rsquared:.3f}, fx={fit_fx.rsquared:.3f}, pol={fit_pol.rsquared:.3f}"
    )

    eps_info = fit_info.resid
    eps_fx = sm.OLS(fit_fx.resid, sm.add_constant(eps_info)).fit().resid
    eps_pol = sm.OLS(
        fit_pol.resid, sm.add_constant(pd.concat([eps_info, eps_fx], axis=1))
    ).fit().resid

    purge_df["shock_growth_info_std"] = (eps_info - eps_info.mean()) / eps_info.std()
    purge_df["shock_fx_pressure_std"] = (eps_fx - eps_fx.mean()) / eps_fx.std()
    purge_df["shock_policy_std"] = (eps_pol - eps_pol.mean()) / eps_pol.std()
    return purge_df


def compare_placebo_specs(df_base: pd.DataFrame, p_base: pd.DataFrame, p_ext: pd.DataFrame) -> None:
    """Bandingkan placebo non-circular (t-5->t-4) & cek alasan upgrade dari baseline."""
    print("\n=== PERBANDINGAN PLACEBO NON-CIRCULAR t-5->t-4: baseline vs extended_l3 ===")
    for pv in ["log_ipi", "log_cpi", "log_usdidr", "log_ihsg"]:
        y_pre = (df_base[pv].shift(4) - df_base[pv].shift(5)).rename("y")
        for label, pdf in [("baseline", p_base), ("extended_l3", p_ext)]:
            reg = pd.concat([df_base[["ym"]], y_pre], axis=1).merge(
                pdf[["ym", *FINAL_SHOCK_COLS]], on="ym", how="inner"
            ).dropna()
            res = sm.OLS(reg["y"], sm.add_constant(reg[FINAL_SHOCK_COLS])).fit(
                cov_type="HAC", cov_kwds={"maxlags": 2}
            )
            cells = [
                f"{sc.replace('shock_', '').replace('_std', '')}={res.params[sc]:+.3f} (p={res.pvalues[sc]:.3f})"
                for sc in FINAL_SHOCK_COLS
            ]
            print(f"  {pv:<11} [{label:<11}, N={int(res.nobs)}] | " + " | ".join(cells))

    # Motivasi upgrade: log_ihsg t-4->t-3 pada baseline (penuh vs tanpa 2022-01)
    y_ihsg_l3 = (df_base["log_ihsg"].shift(3) - df_base["log_ihsg"].shift(4)).rename("y")
    reg_b = pd.concat([df_base[["ym"]], y_ihsg_l3], axis=1).merge(
        p_base[["ym", *FINAL_SHOCK_COLS]], on="ym", how="inner"
    ).dropna()
    print("\n  Cek log_ihsg t-4->t-3 pada baseline (t-4->t-3 tidak diuji pada extended_l3 karena L3 sudah masuk purge):")
    for tag, sub in [("penuh", reg_b), ("tanpa 2022-01", reg_b[reg_b["ym"] != "2022-01"])]:
        res = sm.OLS(sub["y"], sm.add_constant(sub[FINAL_SHOCK_COLS])).fit(
            cov_type="HAC", cov_kwds={"maxlags": 2}
        )
        cells = [
            f"{sc.replace('shock_', '').replace('_std', '')}={res.params[sc]:+.3f} (p={res.pvalues[sc]:.3f})"
            for sc in FINAL_SHOCK_COLS
        ]
        print(f"    {tag:<14} [N={int(res.nobs)}] | " + " | ".join(cells))


# --- 5. DIAGNOSTIK & LOCAL PROJECTIONS ---
def run_diagnostics_and_lp(
    df: pd.DataFrame,
    has_brent: bool,
    has_old: bool,
    spec_name: str,
    has_baseline_rob: bool = False,
) -> None:
    l1, l2 = (3, 4) if spec_name == "baseline" else (4, 5)

    print(f"\n=== DIAGNOSTIK FINAL (PURGE_SPEC = '{spec_name}') ===")
    print("-- UJI 1B: AUTOKORELASI SERIAL --")
    for sc in FINAL_SHOCK_COLS:
        s = df[sc].dropna().reset_index(drop=True)
        lb = acorr_ljungbox(s, lags=[1, 3, 6, 12], return_df=True)
        ar_df = pd.DataFrame({"y": s, "y_L1": s.shift(1)}).dropna()
        ar_res = sm.OLS(ar_df["y"], sm.add_constant(ar_df["y_L1"])).fit(cov_type="HC3")
        print(
            f"  {sc:<22} | AR(1)={ar_res.params['y_L1']:+.3f} (p={ar_res.pvalues['y_L1']:.3f}) | "
            f"LB p(1)={lb.loc[1, 'lb_pvalue']:.3f}, p(6)={lb.loc[6, 'lb_pvalue']:.3f}, "
            f"p(12)={lb.loc[12, 'lb_pvalue']:.3f}"
        )

    print(f"\n-- UJI 2C: PREDICTABILITY DARI LAG EKSTRA L{l1}-L{l2} --")
    ext_vars = [
        "d_log_ipi", "d_log_cpi", "d_log_usdidr", "d_log_ihsg",
        "d_interbank_rate", "d_fed_funds_rate", "d_log_vix",
    ] + (["d_log_brent"] if has_brent else [])
    for sc in FINAL_SHOCK_COLS:
        reg = {"y": df[sc]}
        for v in ext_vars:
            reg[f"{v}_L{l1}"] = df[v].shift(l1)
            reg[f"{v}_L{l2}"] = df[v].shift(l2)
        reg_df = pd.DataFrame(reg).dropna()
        res = sm.OLS(reg_df["y"], sm.add_constant(reg_df.drop(columns=["y"]))).fit(cov_type="HC3")
        fv, fp = run_wald_joint(res)
        print(
            f"  {sc:<22} (L{l1}-L{l2}, N={int(res.nobs)}) | R2={res.rsquared:.3f} | "
            f"Joint F={fv:.2f}, p={fp:.4f}"
        )

    print(f"\n-- UJI 4: PLACEBO NON-CIRCULAR (t-{l1+1}->t-{l1} & t-{l2+1}->t-{l2}) --")
    for pv in ["log_ipi", "log_cpi", "log_usdidr", "log_ihsg", "interbank_rate"]:
        for hb in (l1, l2):
            y_pre = df[pv].shift(hb) - df[pv].shift(hb + 1)
            reg = pd.concat([y_pre.rename("y"), df[FINAL_SHOCK_COLS]], axis=1).dropna()
            res_pl = sm.OLS(reg["y"], sm.add_constant(reg[FINAL_SHOCK_COLS])).fit(
                cov_type="HAC", cov_kwds={"maxlags": 2}
            )
            cells = [
                f"{sc}={res_pl.params[sc]:+.3f} (p={res_pl.pvalues[sc]:.3f})"
                for sc in FINAL_SHOCK_COLS
            ]
            print(f"  {pv:<14} t-{hb+1}->t-{hb} [N={int(res_pl.nobs)}] | " + " | ".join(cells))

    print("\n-- UJI RELEVANSI: d_bi_rate_bps (MONTHLY AGG) --")
    sub_b = df[["d_bi_rate_bps", *FINAL_SHOCK_COLS]].dropna()
    res_b = sm.OLS(sub_b["d_bi_rate_bps"], sm.add_constant(sub_b[FINAL_SHOCK_COLS])).fit(cov_type="HC3")
    print(f"  d_bi_rate_bps (N={int(res_b.nobs)}) | R2={res_b.rsquared:.3f}")
    for sc in FINAL_SHOCK_COLS:
        t_sq = (res_b.params[sc] / res_b.bse[sc]) ** 2
        print(
            f"    - {sc:<22}: coef={res_b.params[sc]:+.2f} bps (SE={res_b.bse[sc]:.2f}), "
            f"p={res_b.pvalues[sc]:.4f}, t^2={t_sq:.1f}"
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
        # Kontrol global masuk L0 (kontemporer di dalam LP)
        for gv in ["fed_funds_rate", "log_vix"] + (["log_brent"] if has_brent else []):
            reg_dict[f"{gv}_L0"] = df[gv]
        reg_df = pd.DataFrame(reg_dict).dropna()
        mod = sm.OLS(reg_df["y"], sm.add_constant(reg_df.drop(columns=["y"]))).fit(
            cov_type="HAC", cov_kwds={"maxlags": max(h, 1)}
        )
        b, se, p = mod.params[target_shock], mod.bse[target_shock], mod.pvalues[target_shock]
        st = "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.10 else ""))
        return f"{b:+.3f}{st} ({se:.3f}) [N={int(mod.nobs)}]"

    print(f"\n-- UJI 6: LOCAL PROJECTIONS (FINAL: '{spec_name}') --")
    checks = [
        ("Policy -> IPI (h=1)", "log_ipi", "shock_policy_std", 1),
        ("Policy -> IPI (h=3)", "log_ipi", "shock_policy_std", 3),
        ("Growth Info -> IPI (h=6)", "log_ipi", "shock_growth_info_std", 6),
        ("Growth Info -> IHSG (h=6)", "log_ihsg", "shock_growth_info_std", 6),
        ("FX Shock -> USD/IDR (h=1)", "log_usdidr", "shock_fx_pressure_std", 1),
        ("FX Shock -> USD/IDR (h=3)", "log_usdidr", "shock_fx_pressure_std", 3),
        ("FX Shock -> IHSG (h=1)", "log_ihsg", "shock_fx_pressure_std", 1),
    ]
    for lbl, tv, final_col, h in checks:
        print(
            f"  {lbl:<27} | overlap: {run_lp(FINAL_SHOCK_COLS, tv, final_col, h, 'overlap'):<26} | "
            f"strict post: {run_lp(FINAL_SHOCK_COLS, tv, final_col, h, 'post')}"
        )

    if has_baseline_rob:
        rob_map = dict(zip(FINAL_SHOCK_COLS, ROB_RENAME_COLS))
        print("\n-- Pembanding Robustness: spec='baseline' (K=19) --")
        for lbl, tv, final_col, h in checks:
            print(
                f"  {lbl:<27} | overlap: {run_lp(ROB_RENAME_COLS, tv, rob_map[final_col], h, 'overlap'):<26} | "
                f"strict post: {run_lp(ROB_RENAME_COLS, tv, rob_map[final_col], h, 'post')}"
            )

    if has_old:
        old_map = dict(zip(FINAL_SHOCK_COLS, OLD_RENAME_COLS))
        print("\n-- Pembanding Shock LAMA (eps_*_z) --")
        for lbl, tv, final_col, h in checks:
            print(
                f"  {lbl:<27} | overlap: {run_lp(OLD_RENAME_COLS, tv, old_map[final_col], h, 'overlap'):<26} | "
                f"strict post: {run_lp(OLD_RENAME_COLS, tv, old_map[final_col], h, 'post')}"
            )


def main() -> None:
    df_m = build_meeting_panel()
    df_p = pd.read_csv(PANEL_FILE)
    df_p["ym"] = df_p["ym"].astype(str).str.strip()

    run_meeting_checks(df_m, df_p)
    df_base, has_brent, has_old = prepare_monthly_base(df_m, df_p)

    print(f"\n=== PURGING INOVASI NARATIF (Brent={has_brent}) ===")
    purge_base = run_purge(df_base, has_brent, spec="baseline")
    purge_ext = run_purge(df_base, has_brent, spec="extended_l3")

    compare_placebo_specs(df_base, purge_base, purge_ext)

    selected = purge_base if PURGE_SPEC == "baseline" else purge_ext
    df_eval = pd.merge(
        df_base.drop(columns=FINAL_SHOCK_COLS, errors="ignore"),
        selected[["ym", *FINAL_SHOCK_COLS]],
        on="ym",
        how="left",
    )

    has_baseline_rob = False
    if PURGE_SPEC != "baseline":
        df_eval = pd.merge(
            df_eval,
            purge_base[["ym", *FINAL_SHOCK_COLS]].rename(
                columns=dict(zip(FINAL_SHOCK_COLS, ROB_RENAME_COLS))
            ),
            on="ym",
            how="left",
        )
        has_baseline_rob = True

    run_diagnostics_and_lp(df_eval, has_brent, has_old, PURGE_SPEC, has_baseline_rob)

    selected[["ym", *FINAL_SHOCK_COLS]].to_csv(OUT_SHOCK_FILE, index=False)
    print(f"\nTersimpan: '{OUT_SHOCK_FILE}' ({len(selected)} bulan, spec='{PURGE_SPEC}')")
    if PURGE_SPEC != "baseline":
        purge_base[["ym", *FINAL_SHOCK_COLS]].to_csv(OUT_BASELINE_FILE, index=False)
        print(f"Tersimpan (robustness): '{OUT_BASELINE_FILE}' ({len(purge_base)} bulan, spec='baseline')")


if __name__ == "__main__":
    main()
