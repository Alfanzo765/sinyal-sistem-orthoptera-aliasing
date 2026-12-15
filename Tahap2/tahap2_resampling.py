#!/usr/bin/env python3
"""Tahap 2 - Eksperimen resampling dari baseline seragam 48 kHz: 4 tingkat fs x 2 cara.

Input  : ../Tahap1/subset_5_spesies_fs_min48k.csv  (delimiter ';', 125 rekaman fs >= 48 kHz)
         ../Tahap1/subset_orthoptera_wav/          (audio asli, fs >= 48 kHz)
Output : log_tahap2_resampling.csv                 (delimiter ';')
         verifikasi_aliasing_contoh.png
         (opsional --save-wav -> dataset_resampled/{48000_base, 22050_with_aa, ...}/)

Standardisasi baseline : seluruh rekaman dengan fs_raw > 48 kHz di-resample dulu ke 48 kHz
                         dengan LPF anti-aliasing Butterworth orde-8 + resample_poly,
                         sedangkan rekaman yang sudah 48 kHz digunakan langsung.
Tingkat fs eksperimen  : 48 kHz (baseline) -> 22,05 kHz, 16 kHz, 8 kHz.
Cara 1 (with_aa)       : LPF Butterworth orde-8 fasa-nol (sosfiltfilt) di fc = 0,9 * fs_target/2
                         pada 48 kHz, lalu resample_poly rasional.
Cara 2 (no_aa)         : direct subsampling tanpa filter: y[round(k * fs_base / fs_target)].
"""
import argparse
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import soundfile as sf  # noqa: E402
from scipy import signal  # noqa: E402

BASE = Path(__file__).resolve().parent
TAHAP1 = BASE.parent / "Tahap1"
IN_CSV = TAHAP1 / "subset_5_spesies_fs_min48k.csv"
IN_DIR = TAHAP1 / "subset_orthoptera_wav"
OUT_ROOT = BASE / "dataset_resampled"
LOG_CSV = BASE / "log_tahap2_resampling.csv"
FIG_PNG = BASE / "verifikasi_aliasing_contoh.png"

FS_BASE = 48_000
FS_MIN = 48_000
TARGET_FS = [22_050, 16_000, 8_000]
BUTTER_ORDER = 8
CUTOFF_FRAC = 0.9          # fc = 0,9 * (fs_target / 2)
SUBTYPE_OUT = "FLOAT"      # WAV float32: tidak ada clipping
PLOT_SPECIES = "Tettigonia_viridissima"
PLOT_MAX_SEC = 5.0


# ----------------------------------------------------------------------------- DSP
def resample_with_aa(y: np.ndarray, fs_orig: int, fs_target: int) -> np.ndarray:
    """LPF anti-aliasing eksplisit (Butterworth orde-8, fasa-nol) + resample_poly rasional."""
    if fs_orig == fs_target:
        return np.asarray(y, dtype=np.float64)
    fc = CUTOFF_FRAC * fs_target / 2.0
    sos = signal.butter(BUTTER_ORDER, fc, btype="low", fs=fs_orig, output="sos")
    y_lp = signal.sosfiltfilt(sos, y)
    g = math.gcd(fs_orig, fs_target)
    up, down = fs_target // g, fs_orig // g
    return signal.resample_poly(y_lp, up, down).astype(np.float64, copy=False)


def resample_no_aa(y: np.ndarray, fs_orig: int, fs_target: int) -> np.ndarray:
    """Naive decimation: ambil sampel pada indeks waktu eksak tanpa filter (aliasing alami)."""
    idx = np.round(np.arange(0, len(y), fs_orig / fs_target)).astype(np.int64)
    idx = idx[idx <= len(y) - 1]
    return y[idx].astype(np.float64, copy=False)


def standardize_to_base(y: np.ndarray, fs_raw: int) -> np.ndarray:
    """Seragamkan sinyal masukan (fs_raw >= 48 kHz) ke baseline 48 kHz dengan filter anti-aliasing."""
    if fs_raw < FS_MIN:
        raise ValueError(f"fs_raw {fs_raw} < {FS_MIN}")
    return resample_with_aa(y, fs_raw, FS_BASE) if fs_raw > FS_BASE else np.asarray(y, dtype=np.float64)


# ----------------------------------------------------------------------------- metrik
def energy(x: np.ndarray, fs: int) -> float:
    """Energi total (Parseval, domain waktu): sum |x[n]|^2 / fs."""
    return float(np.sum(np.square(x, dtype=np.float64)) / fs)


def metrics(x: np.ndarray, fs: int) -> dict:
    return {
        "n": int(len(x)),
        "dur": len(x) / fs,
        "energy": energy(x, fs),
        "peak": float(np.max(np.abs(x))) if len(x) else 0.0,
    }


def save_wav(path: Path, x: np.ndarray, fs: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), x.astype(np.float32), fs, subtype=SUBTYPE_OUT)


def cond_dir(fs_target: int, method: str) -> Path:
    return OUT_ROOT / f"{fs_target}_{method}"


# ----------------------------------------------------------------------------- proses
def process_file(row, log_rows: list, errors: list, save_wav_flag: bool) -> None:
    name, species, fs_csv = row.file_name, row.species_name, int(row.fs_hz)
    src = IN_DIR / name
    try:
        info = sf.info(str(src))
        if info.samplerate != fs_csv:
            raise ValueError(f"fs CSV {fs_csv} != fs header {info.samplerate}")
        y_raw, fs_raw = sf.read(str(src), dtype="float64", always_2d=False)
        if y_raw.ndim > 1:
            y_raw = y_raw.mean(axis=1)
        y_base = standardize_to_base(y_raw, fs_raw)
    except Exception as e:  # noqa: BLE001
        errors.append((name, f"baca/standardisasi: {e}"))
        return

    p_base = OUT_ROOT / f"{FS_BASE}_base" / name
    if save_wav_flag:
        try:
            save_wav(p_base, y_base, FS_BASE)
        except Exception as e:  # noqa: BLE001
            errors.append((name, f"simpan base 48k: {e}"))
            return
    m0 = metrics(y_base, FS_BASE)

    for fs_t in TARGET_FS:
        rec = {
            "file_name": name, "species_name": species,
            "fs_raw": fs_raw, "fs_orig": FS_BASE, "fs_target": fs_t,
            "path_orig": str(p_base.relative_to(BASE)) if save_wav_flag else "",
            "n_orig": m0["n"], "dur_orig_s": round(m0["dur"], 6),
            "energy_orig": m0["energy"], "peak_orig": m0["peak"],
            "butter_order": BUTTER_ORDER, "cutoff_hz": CUTOFF_FRAC * fs_t / 2,
            "up": fs_t // math.gcd(FS_BASE, fs_t), "down": FS_BASE // math.gcd(FS_BASE, fs_t),
            "status": "ok",
        }
        try:
            for tag, fn in (("with_aa", resample_with_aa), ("no_aa", resample_no_aa)):
                x = fn(y_base, FS_BASE, fs_t)
                p = cond_dir(fs_t, tag) / name
                if save_wav_flag:
                    save_wav(p, x, fs_t)
                m = metrics(x, fs_t)
                rec.update({
                    f"path_{tag}": str(p.relative_to(BASE)) if save_wav_flag else "",
                    f"n_{tag}": m["n"],
                    f"dur_{tag}_s": round(m["dur"], 6),
                    f"dur_err_{tag}_s": round(m["dur"] - m0["dur"], 6),
                    f"energy_{tag}": m["energy"],
                    f"energy_ratio_{tag}": m["energy"] / m0["energy"] if m0["energy"] > 0 else np.nan,
                    f"peak_{tag}": m["peak"],
                    f"clip_{tag}": bool(m["peak"] > 1.0),
                })
                rec[f"energy_loss_{tag}"] = 1.0 - rec[f"energy_ratio_{tag}"]
        except Exception as e:  # noqa: BLE001
            rec["status"] = f"gagal: {e}"
            errors.append((name, f"fs {fs_t}: {e}"))
        log_rows.append(rec)


# ----------------------------------------------------------------------------- plot
def make_figure(df_in: pd.DataFrame, log: pd.DataFrame) -> None:
    cand = df_in[df_in["species_name"] == PLOT_SPECIES]
    cand = cand[cand["duration_sec"] >= 3].sort_values(["fs_hz", "duration_sec"], ascending=[False, True])
    ok_names = set(log.loc[log["status"] == "ok", "file_name"])
    cand = cand[cand["file_name"].isin(ok_names)]
    if cand.empty:
        print(f"[!] tidak ada contoh {PLOT_SPECIES} untuk gambar")
        return
    name = cand.iloc[0]["file_name"]
    y_raw, fs_raw = sf.read(str(IN_DIR / name), dtype="float64", always_2d=False)
    if y_raw.ndim > 1:
        y_raw = y_raw.mean(axis=1)
    y_base = standardize_to_base(y_raw, fs_raw)
    y_base = y_base[: int(PLOT_MAX_SEC * FS_BASE)]

    fs_t = 16_000
    sigs = {
        "Baseline (48 kHz)": (y_base, FS_BASE),
        f"{fs_t // 1000} kHz with_aa": (resample_with_aa(y_base, FS_BASE, fs_t), fs_t),
        f"{fs_t // 1000} kHz no_aa (aliasing)": (resample_no_aa(y_base, FS_BASE, fs_t), fs_t),
    }

    fig = plt.figure(figsize=(16, 10), constrained_layout=True)
    gs = fig.add_gridspec(2, 3)
    ax_full, ax_zoom = fig.add_subplot(gs[0, :2]), fig.add_subplot(gs[0, 2])
    colors = ["tab:gray", "tab:blue", "tab:red"]
    for (lbl, (x, fs)), c in zip(sigs.items(), colors):
        f, pxx = signal.welch(x, fs=fs, nperseg=min(4096, len(x)))
        db = 10 * np.log10(pxx + 1e-20)
        ax_full.plot(f / 1e3, db, color=c, lw=0.9, label=lbl)
        m = f <= fs_t / 2
        ax_zoom.plot(f[m] / 1e3, db[m], color=c, lw=0.9, label=lbl)
    ax_full.axvline(fs_t / 2e3, color="k", ls="--", lw=0.8, label=f"Nyquist {fs_t // 2000} kHz")
    ax_zoom.axvline(fs_t / 2e3, color="k", ls="--", lw=0.8)
    ax_full.set(title=f"PSD Welch (Baseline Seragam 48 kHz) - {name}", xlabel="Frekuensi (kHz)", ylabel="PSD (dB/Hz)")
    ax_zoom.set(title="Zoom 0 - 8 kHz (pita hasil resampling 16 kHz)", xlabel="Frekuensi (kHz)")
    ax_full.legend()
    ax_zoom.legend(fontsize=8)
    ax_full.grid(alpha=0.3)
    ax_zoom.grid(alpha=0.3)

    for i, (lbl, (x, fs)) in enumerate(sigs.items()):
        ax = fig.add_subplot(gs[1, i])
        nper = max(256, int(round(0.020 * fs)))
        f, t, sxx = signal.spectrogram(x, fs=fs, nperseg=nper, noverlap=nper // 2)
        ax.pcolormesh(t, f / 1e3, 10 * np.log10(sxx + 1e-20), shading="auto", cmap="magma")
        ax.set(title=f"Spektrogram - {lbl}", xlabel="Waktu (s)", ylabel="Frekuensi (kHz)")
    fig.suptitle("Verifikasi Aliasing (Baseline 48 kHz): Energi > 8 kHz Terlipat ke Pita Rendah pada no_aa", fontsize=14)
    fig.savefig(FIG_PNG, dpi=130)
    plt.close(fig)
    print(f"Gambar verifikasi: {FIG_PNG.name} (sumber: {name})")


# ----------------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description="Tahap 2 Resampling dari Baseline Seragam 48 kHz")
    parser.add_argument("--save-wav", action="store_true", help="Simpan WAV resampled ke dataset_resampled/.")
    args = parser.parse_args()

    df = pd.read_csv(IN_CSV, sep=";")
    need = {"file_name", "species_name", "fs_hz", "channels", "duration_sec"}
    if not need.issubset(df.columns):
        raise SystemExit(f"Kolom CSV kurang: {need - set(df.columns)}")
    if args.save_wav:
        OUT_ROOT.mkdir(parents=True, exist_ok=True)

    log_rows, errors = [], []
    t0 = time.time()
    n = len(df)
    for i, row in enumerate(df.itertuples(index=False), 1):
        process_file(row, log_rows, errors, save_wav_flag=args.save_wav)
        if i % 15 == 0 or i == n:
            print(f"[{i:3d}/{n}] {row.file_name}  ({time.time() - t0:.1f}s)", flush=True)

    log = pd.DataFrame(log_rows)
    log.to_csv(LOG_CSV, index=False, sep=";")
    print(f"\nLog: {LOG_CSV.name} ({len(log)} baris)")

    ok = log[log["status"] == "ok"]
    if not ok.empty:
        summ = ok.groupby("fs_target").agg(
            n_file=("file_name", "size"),
            rasio_E_with_aa=("energy_ratio_with_aa", "mean"),
            rugi_E_with_aa=("energy_loss_with_aa", "mean"),
            rasio_E_no_aa=("energy_ratio_no_aa", "mean"),
            rugi_E_no_aa=("energy_loss_no_aa", "mean"),
            clip_with_aa=("clip_with_aa", "sum"),
            clip_no_aa=("clip_no_aa", "sum"),
        ).sort_index(ascending=False)
        print("\n=== Rata-rata perubahan energi per fs target (rasio = E_hasil / E_48k) ===")
        print(summ.to_string(float_format=lambda v: f"{v:.4f}"))
        make_figure(df, log)

    print(f"\nSelesai: {ok['file_name'].nunique() if not ok.empty else 0}/{n} file, "
          f"{len(errors)} error, {time.time() - t0:.1f}s")
    for name, why in errors:
        print(f"  GAGAL {name}: {why}")


if __name__ == "__main__":
    main()
