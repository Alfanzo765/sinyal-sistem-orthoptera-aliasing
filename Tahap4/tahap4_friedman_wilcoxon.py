#!/usr/bin/env python3
"""Tahap 4 - Pengujian Hipotesis Statistik Non-Parametrik (Baseline Seragam 48 kHz).

Input (otomatis terdeteksi dari Tahap1/ & Tahap3/):
  - Tahap1/subset_5_spesies_fs_min48k.csv + subset_orthoptera_wav/
  - Tahap3/hasil_svm_4fs_2cara.csv
  - Tahap3/fitur_lengkap_4fs_2cara.csv
Output (Tahap4/):
  - laporan_lengkap_friedman_wilcoxon.csv             (delimiter ';')
  - ringkasan_uji_statistik_tahap4.png                (300 dpi, 2 panel)
  - lsd_berpasangan_klip.csv                          (LSD 0-4 kHz semua klip x 3 fs target)
  - tabel3_wilcoxon_lsd_holm.csv                      (Wilcoxon 1-sisi + Holm-Bonferroni + r)
  - Gambar4_Spektrogram_Aliasing_48k_vs_16k.png       (300 dpi, 3 panel + anotasi alias)
  - Gambar5_Boxplot_LSD_Berpasangan_per_Spesies.png   (300 dpi, 3 panel per fs target)
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import matplotlib

if "get_ipython" not in globals():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import soundfile as sf  # noqa: E402
from scipy import signal, stats  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ROOT_DIR = BASE_DIR.parent if BASE_DIR.name == "Tahap4" else BASE_DIR
OUT_REPORT_CSV = BASE_DIR / "laporan_lengkap_friedman_wilcoxon.csv"
OUT_SUMMARY_PNG = BASE_DIR / "ringkasan_uji_statistik_tahap4.png"
OUT_LSD_CSV = BASE_DIR / "lsd_berpasangan_klip.csv"
OUT_TABEL3_CSV = BASE_DIR / "tabel3_wilcoxon_lsd_holm.csv"
OUT_FIG4_PNG = BASE_DIR / "Gambar4_Spektrogram_Aliasing_48k_vs_16k.png"
OUT_FIG5_PNG = BASE_DIR / "Gambar5_Boxplot_LSD_Berpasangan_per_Spesies.png"

FS_BASE = 48_000
FS_LEVELS = ["48000", "22050", "16000", "8000"]
FS_TARGETS = ["22050", "16000", "8000"]
FS_TARGETS_INT = [22_050, 16_000, 8_000]
METHODS = ["with_aa", "no_aa"]
ALPHA = 0.05

CLIP_SEC, MAX_CLIPS = 2.0, 15
BUTTER_ORDER, CUTOFF_FRAC = 8, 0.9
WELCH_WIN_SEC = 0.020
LSD_GRID_HZ = np.linspace(0.0, 4_000.0, 81)  # Pita bersama 0-4 kHz (df = 50 Hz)


def resolve_inputs() -> tuple[Path, Path, Path, Path]:
    t3_dirs = [BASE_DIR, BASE_DIR / "Tahap3", ROOT_DIR / "Tahap3"]
    t1_dirs = [BASE_DIR, BASE_DIR / "Tahap1", ROOT_DIR / "Tahap1"]
    svm = next((d / "hasil_svm_4fs_2cara.csv" for d in t3_dirs if (d / "hasil_svm_4fs_2cara.csv").is_file()), None)
    feat = next((d / "fitur_lengkap_4fs_2cara.csv" for d in t3_dirs if (d / "fitur_lengkap_4fs_2cara.csv").is_file()), None)
    t1_csv = next((d / "subset_5_spesies_fs_min48k.csv" for d in t1_dirs if (d / "subset_5_spesies_fs_min48k.csv").is_file()), None)
    t1_wav = next((d / "subset_orthoptera_wav" for d in t1_dirs if (d / "subset_orthoptera_wav").is_dir()), None)
    if not all((svm, feat, t1_csv, t1_wav)):
        raise FileNotFoundError("Input Tahap 1 atau Tahap 3 tidak lengkap.")
    return svm, feat, t1_csv, t1_wav


def safe_wilcoxon(x: np.ndarray, y: np.ndarray, alt: str = "two-sided") -> tuple[float, float]:
    if np.allclose(x - y, 0.0):
        return 0.0, 1.0
    res = stats.wilcoxon(x, y, zero_method="wilcox", alternative=alt)
    return float(res.statistic), float(res.pvalue)


def fmt_p(p: float) -> str:
    return "-" if pd.isna(p) else (f"{p:.2e}" if p < 1e-4 else f"{p:.4f}")


def holm_bonferroni_numpy(p_values: np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    p_sorted = p[order]
    adj_sorted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for i in range(m):
        val = min(1.0, (m - i) * p_sorted[i])
        running_max = max(running_max, val)
        adj_sorted[i] = running_max
    adj = np.empty(m, dtype=np.float64)
    adj[order] = adj_sorted
    return adj


def resample_with_aa(y: np.ndarray, fs_orig: int, fs_target: int) -> np.ndarray:
    if fs_orig == fs_target:
        return np.asarray(y, dtype=np.float64)
    sos = signal.butter(BUTTER_ORDER, CUTOFF_FRAC * fs_target / 2.0, btype="low", fs=fs_orig, output="sos")
    g = math.gcd(fs_orig, fs_target)
    return signal.resample_poly(signal.sosfiltfilt(sos, y), fs_target // g, fs_orig // g).astype(np.float64, copy=False)


def resample_no_aa(y: np.ndarray, fs_orig: int, fs_target: int) -> np.ndarray:
    idx = np.round(np.arange(0, len(y), fs_orig / fs_target)).astype(np.int64)
    return y[idx[idx < len(y)]].astype(np.float64, copy=False)


def standardize_to_base(y: np.ndarray, fs_raw: int) -> np.ndarray:
    return resample_with_aa(y, fs_raw, FS_BASE) if fs_raw > FS_BASE else np.asarray(y, dtype=np.float64)


def segment_clips(y: np.ndarray, fs: int) -> list[tuple[int, float, np.ndarray]]:
    n_clip = int(round(CLIP_SEC * fs))
    if len(y) < n_clip:
        starts, segs = [0], [np.pad(y, (0, n_clip - len(y)))]
    else:
        k = min(MAX_CLIPS, len(y) // n_clip)
        starts = [(len(y) - n_clip) // 2] if k == 1 else np.round(np.linspace(0, len(y) - n_clip, k)).astype(np.int64).tolist()
        segs = [y[s : s + n_clip] for s in starts]
    out = []
    for idx, (s, seg) in enumerate(zip(starts, segs)):
        seg = np.asarray(seg, dtype=np.float64)
        peak = float(np.max(np.abs(seg)))
        out.append((idx, s / fs, seg / peak if peak > 0 else seg))
    return out


def compute_lsd_db(x_ref: np.ndarray, fs_ref: int, x_test: np.ndarray, fs_test: int) -> float:
    def _psd_db_on_grid(x: np.ndarray, fs: int) -> np.ndarray:
        nperseg = min(len(x), max(64, int(round(WELCH_WIN_SEC * fs))))
        f, pxx = signal.welch(x, fs=fs, window="hann", nperseg=nperseg, noverlap=nperseg // 2, scaling="density", detrend=False)
        p_interp = np.interp(LSD_GRID_HZ, f, np.maximum(pxx, 0.0), left=0.0, right=0.0)
        return 10.0 * np.log10(np.maximum(p_interp, 1e-16))

    p_ref_db = _psd_db_on_grid(x_ref, fs_ref)
    p_test_db = _psd_db_on_grid(x_test, fs_test)
    return float(np.sqrt(np.mean((p_ref_db - p_test_db) ** 2)))


def make_row(
    bagian: str, metode: str, metrik: str, hip: str, k1: str, k2: str,
    a: np.ndarray, b: np.ndarray, stat: float, p_two: float, p_one: float, status: str, note: str,
) -> dict:
    return {
        "bagian_uji": bagian, "metode_uji": metode, "metrik": metrik,
        "hipotesis_atau_pasangan": hip, "kondisi_1": k1, "kondisi_2": k2, "n_sampel": len(a),
        "mean_1": float(a.mean()), "median_1": float(np.median(a)),
        "mean_2": float(b.mean()), "median_2": float(np.median(b)),
        "selisih_mean": float(a.mean() - b.mean()), "statistik": stat,
        "p_value_two_sided": p_two, "p_value_one_sided": p_one, "alpha": ALPHA,
        "signifikan_two_sided": bool(p_two < ALPHA),
        "signifikan_one_sided": np.nan if pd.isna(p_one) else bool(p_one < ALPHA),
        "status_ringkas": status, "catatan_statistik": note,
    }


def run_friedman(df_svm: pd.DataFrame) -> tuple[list[dict], dict[str, dict[str, float]]]:
    print("\n[BAGIAN 1] UJI FRIEDMAN — Pengaruh Penurunan fs (dari Baseline 48 kHz) terhadap Macro F1")
    rows, summary = [], {}
    for cara in METHODS:
        piv = df_svm[df_svm["cara"] == cara].pivot(index="fold", columns="fs_label", values="macro_f1")[FS_LEVELS].sort_index()
        ranks = pd.Series(np.vstack([stats.rankdata(r) for r in piv.to_numpy(float)]).mean(axis=0), index=FS_LEVELS)
        chi2, p_f = map(float, stats.friedmanchisquare(*[piv[c].to_numpy() for c in FS_LEVELS]))
        kw = chi2 / (len(piv) * (len(FS_LEVELS) - 1))
        summary[cara] = {"chi2": chi2, "p_value": p_f, "kendall_w": kw}

        tbl = pd.DataFrame({
            "fs": FS_LEVELS, "mean_f1": piv.mean().values, "std_f1": piv.std(ddof=1).values,
            "mean_rank(4=max)": ranks.values,
        })
        print(f"\n>>> {cara}: chi2_F={chi2:.4f} | p={p_f:.4f} | Kendall's W={kw:.4f} | {'SIGNIFIKAN' if p_f < ALPHA else 'Tidak Signifikan'}")
        print(tbl.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

        rank_str = ", ".join(f"{k}={ranks[k]:.2f}" for k in FS_LEVELS)
        rows.append(make_row(
            "Friedman (F1 antar 4 fs)", "Friedman chi-square", "macro_f1",
            f"H1: Minimal 1 tingkat fs berbeda ({cara})", f"48000 ({cara})", f"22.05k / 16k / 8k ({cara})",
            piv["48000"].to_numpy(), piv["8000"].to_numpy(), chi2, p_f, np.nan,
            "Signifikan (p < 0.05)" if p_f < ALPHA else "Tidak Signifikan",
            f"Mean Rank (4=tertinggi): {rank_str} | Kendall's W={kw:.3f}",
        ))
    return rows, summary


def run_wilcoxon_f1(df_svm: pd.DataFrame) -> list[dict]:
    rows = []
    print("\n[BAGIAN 2A] UJI WILCOXON — Degradasi Macro F1 vs Baseline (48 kHz)")
    for cara in METHODS:
        piv = df_svm[df_svm["cara"] == cara].pivot(index="fold", columns="fs_label", values="macro_f1").sort_index()
        s0 = piv["48000"].to_numpy(float)
        for ft in FS_TARGETS:
            sd = piv[ft].to_numpy(float)
            w, p2 = safe_wilcoxon(s0, sd, "two-sided")
            _, p1 = safe_wilcoxon(s0, sd, "greater")
            nd, n = int(np.sum(s0 > sd)), len(s0)
            if n == 5 and np.isclose(w, 0.0) and np.isclose(p2, 2.0 / 32.0):
                status = "Signifikan Searah (one-sided p=0.0313; batas two-sided N=5=0.0625)"
                note = f"Turun di {nd}/5 fold (W=0); p two-sided tertahan di batas 2/2^5=0.0625, signifikan searah (p={p1:.5f})."
            elif p2 < ALPHA:
                status, note = "Signifikan (two-sided p < 0.05)", f"Turun signifikan di {nd}/{n} fold."
            elif p1 < ALPHA:
                status, note = "Signifikan Searah (one-sided p < 0.05)", f"Turun konsisten di {nd}/{n} fold."
            else:
                status, note = "Tidak Signifikan", f"Turun di {nd}/{n} fold; belum signifikan pada alpha={ALPHA}."
            rows.append(make_row(
                "Wilcoxon Uji A (Degradasi F1 vs 48 kHz)", "Wilcoxon signed-rank", "macro_f1",
                f"48000 vs {ft} Hz ({cara}) [H1: 48000 > {ft}]", f"48000_{cara}", f"{ft}_{cara}",
                s0, sd, w, p2, p1, status, note,
            ))

    print("\n[BAGIAN 2B] UJI WILCOXON — Perbandingan Metode pada F1 (with_aa vs no_aa)")
    for ft in FS_TARGETS:
        piv = df_svm[df_svm["fs_label"] == ft].pivot(index="fold", columns="cara", values="macro_f1").sort_index()
        a, b = piv["with_aa"].to_numpy(float), piv["no_aa"].to_numpy(float)
        w, p2 = safe_wilcoxon(a, b, "two-sided")
        status = "Signifikan (p < 0.05)" if p2 < ALPHA else "Tidak Signifikan"
        note = "Tidak berbeda signifikan pada F1 per-klip; verifikasi keutuhan sinyal fisik pada Uji C." if p2 >= ALPHA else "Berbeda signifikan pada alpha=0.05."
        rows.append(make_row(
            "Wilcoxon Uji B (F1 with_aa vs no_aa)", "Wilcoxon signed-rank", "macro_f1",
            f"with_aa vs no_aa @ {ft} Hz", f"{ft}_with_aa", f"{ft}_no_aa",
            a, b, w, p2, np.nan, status, note,
        ))
    return rows


def run_wilcoxon_spectral(df_feat: pd.DataFrame) -> tuple[list[dict], dict[str, pd.DataFrame], dict[str, float]]:
    n_klip = df_feat[df_feat["fs_label"] == "48000"]["clip_id"].nunique()
    print(f"\n[BAGIAN 2C] UJI WILCOXON — Lonjakan Error Spektral Pita 0-4 kHz (N={n_klip} Klip)")
    rows, paired, pvals = [], {}, {}
    for ft in FS_TARGETS:
        piv = df_feat[df_feat["fs_label"] == ft].pivot(index="clip_id", columns="cara", values="low_band_error_pct").dropna().sort_index()
        paired[ft] = piv
        no, aa = piv["no_aa"].to_numpy(float), piv["with_aa"].to_numpy(float)
        w, p2 = safe_wilcoxon(no, aa, "two-sided")
        _, p1 = safe_wilcoxon(no, aa, "greater")
        pvals[ft] = p2
        pct = float(np.mean(no > aa) * 100.0)
        med_no, med_aa = float(np.median(no)), float(np.median(aa))
        status = "Sangat Signifikan (p < 0.001)" if p2 < 0.001 else ("Signifikan (p < 0.05)" if p2 < ALPHA else "Tidak Signifikan")
        note = f"{pct:.1f}% klip error no_aa > with_aa (median {med_no:.2f}% vs {med_aa:.2f}%, rasio ~{med_no / max(med_aa, 1e-12):.1f}x)."
        rows.append(make_row(
            "Wilcoxon Uji C (Error Spektral 0-4 kHz)", "Wilcoxon signed-rank", "low_band_error_pct",
            f"no_aa vs with_aa @ {ft} Hz [H1: no_aa > with_aa]", f"{ft}_no_aa", f"{ft}_with_aa",
            no, aa, w, p2, p1, status, note,
        ))
    return rows, paired, pvals


def styled_boxplot(ax, data, pos, edge: str, fill: str, whis=1.5):
    return ax.boxplot(
        data, positions=pos, widths=0.30, patch_artist=True, showfliers=False, whis=whis,
        boxprops={"facecolor": fill, "edgecolor": edge, "linewidth": 1.5},
        medianprops={"color": edge, "linewidth": 2.2},
        whiskerprops={"color": edge, "linewidth": 1.3},
        capprops={"color": edge, "linewidth": 1.3},
    )


def plot_summary(df_svm: pd.DataFrame, f_sum: dict, paired: dict[str, pd.DataFrame], p_spec: dict[str, float]) -> None:
    n_klip = len(paired[FS_TARGETS[0]])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.8), dpi=300)
    c_aa, f_aa, c_no, f_no, off = "#1B4F72", "#AED6F1", "#B03A2E", "#F5B7B1", 0.18

    # Panel A: Boxplot F1 + Friedman
    x1 = np.arange(len(FS_LEVELS), dtype=float)
    d_aa = [df_svm[(df_svm["cara"] == "with_aa") & (df_svm["fs_label"] == l)]["macro_f1"].to_numpy() for l in FS_LEVELS]
    d_no = [df_svm[(df_svm["cara"] == "no_aa") & (df_svm["fs_label"] == l)]["macro_f1"].to_numpy() for l in FS_LEVELS]
    bp_aa = styled_boxplot(ax1, d_aa, x1 - off, c_aa, f_aa)
    bp_no = styled_boxplot(ax1, d_no, x1 + off, c_no, f_no)

    rng = np.random.default_rng(42)
    for i in range(len(FS_LEVELS)):
        ax1.scatter(np.full(len(d_aa[i]), x1[i] - off) + rng.uniform(-0.04, 0.04, len(d_aa[i])), d_aa[i], color=c_aa, s=26, alpha=0.85, zorder=5)
        ax1.scatter(np.full(len(d_no[i]), x1[i] + off) + rng.uniform(-0.04, 0.04, len(d_no[i])), d_no[i], color=c_no, marker="s", s=24, alpha=0.85, zorder=5)

    fa, fn = f_sum["with_aa"], f_sum["no_aa"]
    sig_a = "Signifikan" if fa["p_value"] < ALPHA else "Tdk Sig."
    sig_n = "Signifikan" if fn["p_value"] < ALPHA else "Tdk Sig."
    ax1.text(
        0.03, 0.04,
        f"Uji Friedman (Antar 4 tingkat fs, N=5 fold):\n"
        f"• with_aa: $\\chi^2_F$ = {fa['chi2']:.2f}, p = {fa['p_value']:.4f} ({sig_a})\n"
        f"• no_aa  : $\\chi^2_F$ = {fn['chi2']:.2f}, p = {fn['p_value']:.4f} ({sig_n})",
        transform=ax1.transAxes, fontsize=8.4, va="bottom",
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#F8F9F9", "edgecolor": "#7F8C8D", "alpha": 0.95},
    )
    ax1.set_xticks(x1)
    ax1.set_xticklabels(["Baseline\n48 kHz", "22,05 kHz", "16 kHz", "8 kHz"], fontsize=9.5)
    y_min_f1 = min(min(a.min() for a in d_aa), min(b.min() for b in d_no))
    ax1.set_ylim(max(0.45, y_min_f1 - 0.14), 1.02)
    ax1.set(xlabel="Tingkat Frekuensi Sampling (fs)", ylabel="Macro F1-Score (5-Fold CV)")
    ax1.set_title("A. Distribusi Macro F1-Score & Uji Friedman (Baseline 48 kHz)", fontsize=10.8, fontweight="bold", pad=10)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.55)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend([bp_aa["boxes"][0], bp_no["boxes"][0]], ["Dengan Anti-Aliasing (with_aa)", "Tanpa Anti-Aliasing (no_aa)"], loc="upper right", fontsize=8.5)

    # Panel B: Spectral Error Log + Wilcoxon
    x2, eps = np.arange(len(FS_TARGETS), dtype=float), 1e-2
    e_aa = [np.maximum(paired[t]["with_aa"].to_numpy(), eps) for t in FS_TARGETS]
    e_no = [np.maximum(paired[t]["no_aa"].to_numpy(), eps) for t in FS_TARGETS]
    b2_aa = styled_boxplot(ax2, e_aa, x2 - off, c_aa, f_aa, whis=(5, 95))
    b2_no = styled_boxplot(ax2, e_no, x2 + off, c_no, f_no, whis=(5, 95))
    ax2.set_yscale("log")

    y_tops = []
    for i, t in enumerate(FS_TARGETS):
        yb = max(float(np.percentile(e_aa[i], 95)), float(np.percentile(e_no[i], 95))) * 1.85
        y_tops.append(yb * 2.5)
        xa, xb = x2[i] - off, x2[i] + off
        ax2.plot([xa, xa, xb, xb], [yb * 0.78, yb, yb, yb * 0.78], color="#2C3E50", lw=1.2)
        pv = p_spec[t]
        stars = "***" if pv < 0.001 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else "ns"))
        ax2.text(x2[i], yb * 1.18, f"Wilcoxon {stars}\np = {fmt_p(pv)}", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#2C3E50")
        ax2.text(xa, max(1.5e-3, float(np.percentile(e_aa[i], 5)) * 0.62), f"Med:\n{np.median(paired[t]['with_aa']):.2f}%", ha="center", va="top", fontsize=7.5, color=c_aa, fontweight="bold")
        ax2.text(xb, max(1.5e-3, float(np.percentile(e_no[i], 5)) * 0.62), f"Med:\n{np.median(paired[t]['no_aa']):.1f}%", ha="center", va="top", fontsize=7.5, color=c_no, fontweight="bold")

    ax2.set_ylim(1.2e-3, max(y_tops) * 4.5)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["22,05 kHz", "16 kHz", "8 kHz"], fontsize=9.5)
    ax2.set(xlabel="Tingkat Frekuensi Sampling Target (fs)", ylabel="Error Spektral Pita Bersama 0–4 kHz (%, Skala Log)")
    ax2.set_title(f"B. Distorsi Aliasing Pita 0–4 kHz (N={n_klip} Klip) & Uji Wilcoxon", fontsize=10.8, fontweight="bold", pad=10)
    ax2.grid(True, axis="y", which="both", linestyle=":", alpha=0.5)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.legend([b2_aa["boxes"][0], b2_no["boxes"][0]], ["Dengan Anti-Aliasing (with_aa)", "Tanpa Anti-Aliasing (no_aa / Aliasing)"], loc="upper left", fontsize=8.5)

    fig.suptitle("Tahap 4 — Ringkasan Pengujian Hipotesis Statistik Non-Parametrik (Baseline 48 kHz, α = 0,05)", fontsize=12.6, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(OUT_SUMMARY_PNG, dpi=300)
    plt.show() if "get_ipython" in globals() else plt.close(fig)
    print(f"Grafik tersimpan (300 dpi): {OUT_SUMMARY_PNG}")


def run_lsd_and_figures(t1_csv: Path, t1_wav: Path) -> None:
    print("\n[BAGIAN 3] ANALISIS LSD (0-4 kHz), TABEL WILCOXON-HOLM, GAMBAR 4 & GAMBAR 5")
    df_meta = pd.read_csv(t1_csv, sep=";")
    lsd_rows = []
    t0 = time.time()

    for idx, row in enumerate(df_meta.itertuples(index=False), start=1):
        fname, sp = str(row.file_name).strip(), str(row.species_name).strip()
        y_raw, fs_raw = sf.read(str(t1_wav / fname), dtype="float64", always_2d=False)
        y_mono = np.mean(y_raw, axis=1) if y_raw.ndim > 1 else y_raw
        y_base = standardize_to_base(y_mono, int(fs_raw))
        stem = Path(fname).stem

        for c_idx, _, c_base in segment_clips(y_base, FS_BASE):
            cid = f"{stem}_clip{c_idx:02d}"
            for fs_t in FS_TARGETS_INT:
                x_aa = resample_with_aa(c_base, FS_BASE, fs_t)
                x_no = resample_no_aa(c_base, FS_BASE, fs_t)
                lsd_aa = compute_lsd_db(c_base, FS_BASE, x_aa, fs_t)
                lsd_no = compute_lsd_db(c_base, FS_BASE, x_no, fs_t)
                lsd_rows.append({
                    "clip_id": cid, "file_name": fname, "species_name": sp,
                    "fs_raw_hz": int(fs_raw), "fs_orig_hz": FS_BASE, "fs_target_hz": int(fs_t),
                    "lsd_with_aa_db": lsd_aa, "lsd_no_aa_db": lsd_no, "lsd_diff_db": lsd_no - lsd_aa,
                })
        if idx % 25 == 0 or idx == len(df_meta):
            print(f"  [LSD {idx:03d}/{len(df_meta)}] {fname:<44s} | {time.time() - t0:5.1f}s", flush=True)

    df_lsd = pd.DataFrame(lsd_rows)
    df_lsd.to_csv(OUT_LSD_CSV, sep=";", index=False, float_format="%.6g")
    n_klip = df_lsd["clip_id"].nunique()
    print(f"LSD tersimpan: {OUT_LSD_CSV.name} ({len(df_lsd)} baris = {n_klip} klip x {len(FS_TARGETS_INT)} fs)")

    # Tabel Wilcoxon 1-sisi + Holm-Bonferroni + Effect Size r
    fs_label_map = {22_050: "22,05 kHz", 16_000: "16 kHz", 8_000: "8 kHz"}
    raw_records = []
    for fs_t in FS_TARGETS_INT:
        sub = df_lsd[df_lsd["fs_target_hz"] == fs_t].sort_values("clip_id")
        diff = sub["lsd_diff_db"].to_numpy(dtype=np.float64)
        n_pairs = len(diff)
        med_diff = float(np.median(diff))
        res_w = stats.wilcoxon(diff, alternative="greater", zero_method="wilcox")
        p_raw = float(res_w.pvalue)
        p_safe = max(p_raw, np.finfo(np.float64).tiny)
        z_stat = float(stats.norm.isf(p_safe))
        r_eff = float(z_stat / np.sqrt(n_pairs))
        raw_records.append({
            "fs_hz": fs_t, "fs target": fs_label_map[fs_t], "n pasangan": int(n_pairs),
            "Median LSD with_aa (dB)": float(np.median(sub["lsd_with_aa_db"])),
            "Median LSD no_aa (dB)": float(np.median(sub["lsd_no_aa_db"])),
            "Median selisih LSD (dB)": med_diff, "p_raw": p_raw, "r": r_eff,
        })

    p_holm_arr = holm_bonferroni_numpy(np.array([rec["p_raw"] for rec in raw_records], dtype=np.float64))
    for rec, p_h in zip(raw_records, p_holm_arr):
        rec["p (Holm)"] = float(p_h)

    df_tabel3 = pd.DataFrame(raw_records)[
        ["fs target", "n pasangan", "Median LSD with_aa (dB)", "Median LSD no_aa (dB)", "Median selisih LSD (dB)", "p (Holm)", "r"]
    ]
    df_tabel3.to_csv(OUT_TABEL3_CSV, sep=";", index=False, float_format="%.6g")
    print("\n=== Tabel Wilcoxon Satu Sisi LSD (0-4 kHz, tanpa filter > dengan filter) ===")
    print(df_tabel3.to_string(index=False))

    # Gambar 4: Spektrogram 3 Panel Acuan 48 kHz vs 16 kHz
    fs_demo = 16_000
    cand = df_lsd[df_lsd["fs_target_hz"] == fs_demo].copy()
    cand_tett = cand[cand["species_name"] == "Tettigonia_viridissima"]
    pool = (cand_tett if not cand_tett.empty else cand).sort_values("lsd_diff_db", ascending=False)

    best_info = None
    for row in pool.head(30).itertuples(index=False):
        y_raw, fs_raw = sf.read(str(t1_wav / str(row.file_name)), dtype="float64", always_2d=False)
        y_mono = np.mean(y_raw, axis=1) if y_raw.ndim > 1 else y_raw
        y_base = standardize_to_base(y_mono, int(fs_raw))
        c_idx = int(str(row.clip_id).rsplit("_clip", 1)[1])
        x_o = segment_clips(y_base, FS_BASE)[c_idx][2]
        nper_w = min(len(x_o), max(64, int(round(WELCH_WIN_SEC * FS_BASE))))
        f_w, p_w = signal.welch(x_o, fs=FS_BASE, window="hann", nperseg=nper_w, noverlap=nper_w // 2, scaling="density")
        mask_hi = (f_w >= 8_500.0) & (f_w <= 22_500.0)
        f_hi, p_hi = f_w[mask_hi], p_w[mask_hi]
        f_asal_hz = float(f_hi[int(np.argmax(p_hi))])
        f_alias_hz = float(abs(f_asal_hz - fs_demo * round(f_asal_hz / fs_demo)))
        peak_hi_db = float(10.0 * np.log10(max(np.max(p_hi), 1e-16)))
        floor_lo_db = float(10.0 * np.log10(max(np.median(p_w[f_w <= 7_200.0]), 1e-16)))
        if 800.0 <= f_alias_hz <= 6_800.0:
            score = (peak_hi_db - floor_lo_db) + float(row.lsd_diff_db)
            if best_info is None or score > best_info["score"]:
                best_info = {
                    "score": score, "clip_id": str(row.clip_id), "file_name": str(row.file_name),
                    "species": str(row.species_name), "x_orig": x_o,
                    "f_asal_hz": f_asal_hz, "f_alias_hz": f_alias_hz, "lsd_diff_db": float(row.lsd_diff_db),
                }

    x_ref = best_info["x_orig"]
    x_16_no = resample_no_aa(x_ref, FS_BASE, fs_demo)
    x_16_aa = resample_with_aa(x_ref, FS_BASE, fs_demo)
    f_asal_khz, f_alias_khz = best_info["f_asal_hz"] / 1_000.0, best_info["f_alias_hz"] / 1_000.0
    sp_clean = best_info["species"].replace("_", " ")

    def _spec_db(x: np.ndarray, fs: int):
        nper = max(128, int(round(0.016 * fs)))
        f, t, sxx = signal.spectrogram(x, fs=fs, window="hann", nperseg=nper, noverlap=int(0.75 * nper), scaling="density")
        return f / 1_000.0, t, 10.0 * np.log10(np.maximum(sxx, 1e-16))

    f_a, t_a, s_a = _spec_db(x_ref, FS_BASE)
    f_b, t_b, s_b = _spec_db(x_16_no, fs_demo)
    f_c, t_c, s_c = _spec_db(x_16_aa, fs_demo)
    vmax = max(float(np.percentile(s_a, 99.7)), float(np.percentile(s_b, 99.7)))
    vmin = vmax - 65.0

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3), dpi=300, constrained_layout=True)
    im0 = axes[0].pcolormesh(t_a, f_a, s_a, shading="auto", cmap="magma", vmin=vmin, vmax=vmax)
    axes[0].axhline(8.0, color="#FFFFFF", ls=":", lw=1.2, alpha=0.9)
    axes[0].axhline(f_asal_khz, color="#00E5FF", ls="--", lw=1.3, alpha=0.95)
    axes[0].annotate(
        f"Asal: {f_asal_khz:.2f} kHz", xy=(1.35, f_asal_khz), xytext=(0.12, min(21.5, f_asal_khz + 3.5)),
        color="#00E5FF", fontsize=8.5, fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#00E5FF", "lw": 1.4},
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#111111", "edgecolor": "#00E5FF", "alpha": 0.78},
    )
    axes[0].text(0.06, 2.2, "Nyquist 16 kHz (8 kHz)", color="#FFFFFF", fontsize=7.6, fontweight="bold",
                 bbox={"boxstyle": "round,pad=0.18", "facecolor": "#111111", "edgecolor": "#FFFFFF", "alpha": 0.72})
    axes[0].set(title="(a) Acuan Baseline 48 kHz", xlabel="Waktu (s)", ylabel="Frekuensi (kHz)", ylim=(0, 24))

    axes[1].pcolormesh(t_b, f_b, s_b, shading="auto", cmap="magma", vmin=vmin, vmax=vmax)
    axes[1].axhline(f_alias_khz, color="#00E5FF", ls="--", lw=1.3, alpha=0.95)
    y_txt_b = f_alias_khz + 1.4 if f_alias_khz < 5.2 else f_alias_khz - 1.9
    axes[1].annotate(
        f"Alias: {f_alias_khz:.2f} kHz\n(dari {f_asal_khz:.2f} kHz)", xy=(1.30, f_alias_khz), xytext=(0.10, y_txt_b),
        color="#00E5FF", fontsize=8.3, fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#00E5FF", "lw": 1.4},
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#111111", "edgecolor": "#00E5FF", "alpha": 0.78},
    )
    axes[1].set(title="(b) 16 kHz tanpa filter", xlabel="Waktu (s)", ylabel="Frekuensi (kHz)", ylim=(0, 8))

    axes[2].pcolormesh(t_c, f_c, s_c, shading="auto", cmap="magma", vmin=vmin, vmax=vmax)
    axes[2].axhline(7.2, color="#7FB3D5", ls="-.", lw=1.2, alpha=0.95)
    axes[2].text(0.08, 7.38, "Cutoff LPF (7,2 kHz)", color="#D6EAF8", fontsize=7.8, fontweight="bold")
    axes[2].axhline(f_alias_khz, color="#AED6F1", ls=":", lw=1.0, alpha=0.7)
    axes[2].text(
        0.08, max(0.35, f_alias_khz - 1.15 if f_alias_khz > 2.0 else f_alias_khz + 0.55),
        f"Pita {f_alias_khz:.2f} kHz bersih (tanpa alias)", color="#FFFFFF", fontsize=8.0, fontweight="bold",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#1B4F72", "edgecolor": "#AED6F1", "alpha": 0.75},
    )
    axes[2].set(title="(c) 16 kHz dengan filter", xlabel="Waktu (s)", ylabel="Frekuensi (kHz)", ylim=(0, 8))

    cbar = fig.colorbar(im0, ax=axes, shrink=0.92, pad=0.015)
    cbar.set_label("PSD (dB/Hz)", fontsize=9.5, fontweight="bold")
    fig.suptitle(f"Gambar 4 — Bukti Spektrogram Aliasing pada Segmen {best_info['clip_id']} ({sp_clean}, Acuan 48 kHz)", fontsize=11.4, fontweight="bold")
    fig.savefig(OUT_FIG4_PNG, dpi=300)
    plt.close(fig)
    print(f"Gambar 4 tersimpan: {OUT_FIG4_PNG.name} (Asal={f_asal_khz:.2f} kHz -> Alias={f_alias_khz:.2f} kHz)")

    # Gambar 5: Boxplot Berpasangan LSD (0-4 kHz) per Spesies
    species_list = sorted(df_lsd["species_name"].unique())
    palette = dict(zip(species_list, ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]))
    t3_lookup = {rec["fs_hz"]: (rec["Median selisih LSD (dB)"], rec["p (Holm)"], rec["r"]) for rec in raw_records}
    y_max_global = float(max(df_lsd["lsd_with_aa_db"].max(), df_lsd["lsd_no_aa_db"].max()))

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 5.4), dpi=300, sharey=True)
    rng_j = np.random.default_rng(42)
    for ax, fs_t in zip(axes, FS_TARGETS_INT):
        sub = df_lsd[df_lsd["fs_target_hz"] == fs_t]
        vals_aa = sub["lsd_with_aa_db"].to_numpy(dtype=np.float64)
        vals_no = sub["lsd_no_aa_db"].to_numpy(dtype=np.float64)
        bp = ax.boxplot(
            [vals_aa, vals_no], positions=[0.0, 1.0], widths=0.46, patch_artist=True, showfliers=False, zorder=2,
            medianprops={"color": "#111111", "linewidth": 2.2},
            whiskerprops={"color": "#34495E", "linewidth": 1.3},
            capprops={"color": "#34495E", "linewidth": 1.3},
        )
        bp["boxes"][0].set(facecolor="#EBF5FB", edgecolor="#1B4F72", linewidth=1.6)
        bp["boxes"][1].set(facecolor="#FDEDEC", edgecolor="#922B21", linewidth=1.6)
        for sp in species_list:
            sub_sp = sub[sub["species_name"] == sp]
            n_sp = len(sub_sp)
            ax.scatter(np.zeros(n_sp) + rng_j.uniform(-0.15, 0.15, size=n_sp), sub_sp["lsd_with_aa_db"],
                       color=palette[sp], s=11, alpha=0.55, edgecolors="none", zorder=3)
            ax.scatter(np.ones(n_sp) + rng_j.uniform(-0.15, 0.15, size=n_sp), sub_sp["lsd_no_aa_db"],
                       color=palette[sp], s=11, alpha=0.55, edgecolors="none", zorder=3)
        med_d, p_h, r_val = t3_lookup[fs_t]
        p_str = f"{p_h:.2e}" if p_h < 1e-4 else f"{p_h:.4f}"
        ax.text(
            0.5, 0.96, f"Median ΔLSD = {med_d:+.2f} dB\np (Holm) = {p_str}\nr = {r_val:.3f}",
            transform=ax.transAxes, ha="center", va="top", fontsize=8.3, fontweight="bold", color="#1F2937",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FFFFFF", "edgecolor": "#BDC3C7", "alpha": 0.94}, zorder=6,
        )
        ax.set_title(f"fs target = {fs_label_map[fs_t]}", fontsize=11.0, fontweight="bold", pad=8)
        ax.set_xticks([0.0, 1.0])
        ax.set_xticklabels(["Dengan Filter\n(with_aa)", "Tanpa Filter\n(no_aa)"], fontsize=9.2)
        ax.set_xlim(-0.48, 1.48)
        ax.grid(True, axis="y", linestyle=":", alpha=0.55)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("Log-Spectral Distance 0–4 kHz — LSD (dB)", fontsize=10.3, fontweight="bold")
    axes[0].set_ylim(-0.8, y_max_global * 1.24)
    handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=palette[sp], markersize=7.5, label=sp.replace("_", " ")) for sp in species_list]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=True, framealpha=0.96, fontsize=8.6,
               title=f"Spesies Orthoptera (N = {n_klip} klip berpasangan per fs target, Baseline 48 kHz)",
               title_fontsize=9.0, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Gambar 5 — Perbandingan Distorsi Spektral LSD (dB) Dengan vs Tanpa Filter (Baseline 48 kHz)", fontsize=12.0, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0.0, 0.11, 1.0, 0.94])
    fig.savefig(OUT_FIG5_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Gambar 5 tersimpan: {OUT_FIG5_PNG.name}")


def main() -> None:
    svm_csv, feat_csv, t1_csv, t1_wav = resolve_inputs()
    df_svm = pd.read_csv(svm_csv, sep=";", dtype={"fs_label": str, "cara": str})
    df_feat = pd.read_csv(feat_csv, sep=";", dtype={"fs_label": str, "cara": str, "clip_id": str})

    r_friedman, f_sum = run_friedman(df_svm)
    r_f1 = run_wilcoxon_f1(df_svm)
    r_spec, paired, p_spec = run_wilcoxon_spectral(df_feat)

    df_rep = pd.DataFrame(r_friedman + r_f1 + r_spec)
    df_rep.to_csv(OUT_REPORT_CSV, sep=";", index=False, float_format="%.6g")

    print("\n=== RINGKASAN LENGKAP UJI FRIEDMAN & WILCOXON (TAHAP 4) ===")
    cols = ["bagian_uji", "hipotesis_atau_pasangan", "n_sampel", "statistik", "p_value_two_sided", "p_value_one_sided", "status_ringkas"]
    disp = df_rep[cols].copy()
    disp["p_value_two_sided"] = disp["p_value_two_sided"].map(fmt_p)
    disp["p_value_one_sided"] = disp["p_value_one_sided"].map(fmt_p)
    print(disp.to_string(index=False))

    plot_summary(df_svm, f_sum, paired, p_spec)
    run_lsd_and_figures(t1_csv, t1_wav)
    print(f"Selesai seluruh Tahap 4 -> {BASE_DIR}")


if __name__ == "__main__":
    main()
