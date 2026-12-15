# Deteksi Hama Padi Berbasis Sinyal Akustik — Sampling, Resampling & Aliasing (Orthoptera, Baseline Seragam 48 kHz)

Proyek eksperimen mata kuliah **Sinyal & Sistem (Topik 2: Sampling, Resampling & Aliasing)** dengan **standardisasi awal seragam 48 kHz** pada seluruh rekaman valid ($f_s \ge 48\text{ kHz}$) yang menjawab pertanyaan riset:

> **"Berapa frekuensi sampling ($f_s$) minimum agar ciri suara belalang tetap utuh?"**

## Ringkasan Metode & Alur Eksperimen

| Tahap | Deskripsi | Skrip / File Utama |
| :--- | :--- | :--- |
| **Tahap 1** | Seleksi 5 spesies Orthoptera (*InsectSet459* Validation WAV) & audit header $f_s \ge 48\text{ kHz}$ (**125 rekaman valid**, $48\text{–}384\text{ kHz}$). | `Tahap1/tahap1_orthoptera_fs.py`, `Tahap1/subset_5_spesies_fs_min48k.csv` |
| **Tahap 2** | Standardisasi seluruh rekaman ke **baseline seragam 48 kHz** (LPF Butterworth orde-8 + `resample_poly`), eksperimen resampling (`48 kHz` → `22,05 kHz`, `16 kHz`, `8 kHz` × `with_aa` vs `no_aa`), audit energi Parseval, & verifikasi visual PSD + spektrogram aliasing. | `Tahap2/tahap2_resampling.py`, `Tahap2/log_tahap2_resampling.csv`, `Tahap2/verifikasi_aliasing_contoh.png` |
| **Tahap 3** | Segmentasi **1.213 klip seragam 2,0 detik** pada baseline `48 kHz`, matriks resampling (`48 kHz`, `22,05 kHz`, `16 kHz`, `8 kHz` × `with_aa` Butterworth orde-8 vs `no_aa` *naive decimation*), ekstraksi 15 fitur (Parseval, Welch PSD 5 pita selaras Nyquist `0–2`, `2–4`, `4–8`, `8–11,025`, `11,025–24 kHz`, Hilbert *chirp rate*), & SVM RBF 5-Fold CV. | `Tahap3/tahap3_4fs_2cara_svm.py`, `Tahap3/tabel_energi_hilang_vs_fs.csv`, `Tahap3/hasil_svm_4fs_2cara.csv`, `Tahap3/kurva_f1_vs_fs.png` |
| **Tahap 4** | Pengujian hipotesis non-parametrik formal (**Friedman** + Mean Rank + Kendall's $W$; **Wilcoxon Signed-Rank** Uji A/B/C pada pita bersama `0–4 kHz`; serta analisis **Log-Spectral Distance (LSD)** dengan koreksi **Holm-Bonferroni** & *effect size* $r$). | `Tahap4/tahap4_friedman_wilcoxon.py`, `Tahap4/laporan_lengkap_friedman_wilcoxon.csv`, `Tahap4/tabel3_wilcoxon_lsd_holm.csv`, `Tahap4/Gambar4_Spektrogram_Aliasing_48k_vs_16k.png`, `Tahap4/Gambar5_Boxplot_LSD_Berpasangan_per_Spesies.png` |
| **Notebook Terpadu** | Seluruh pipeline Tahap 1 s.d. Tahap 4 + analisis Subbab 3.2 (LSD, Tabel Wilcoxon-Holm, Gambar 4, Gambar 5) dalam satu notebook siap jalan. | `serangga.ipynb` |

## Temuan Utama (Baseline Seragam 48 kHz, $N = 1.213$ Klip dari 125 Rekaman)

- **Performa SVM 5-Fold Macro F1 (`with_aa`)**: `48 kHz` (Baseline) **0,8910 ± 0,0135** → `22,05 kHz` **0,8806 ± 0,0264** → `16 kHz` **0,8029 ± 0,0191** → `8 kHz` **0,6477 ± 0,0228**.
- **Performa SVM 5-Fold Macro F1 (`no_aa`)**: `48 kHz` **0,8910 ± 0,0135** → `22,05 kHz` **0,8689 ± 0,0162** → `16 kHz` **0,8139 ± 0,0191** → `8 kHz` **0,7435 ± 0,0209**.
- **Uji Friedman ($\alpha = 0{,}05$)**: Signifikan untuk kedua metode (`with_aa`: $\chi^2_F = 13{,}56,\; p = 0{,}0036,\; W = 0{,}904$; `no_aa`: $\chi^2_F = 15{,}00,\; p = 0{,}0018,\; W = 1{,}000$).
- **Uji Wilcoxon Degradasi F1 vs Baseline 48 kHz (`with_aa`)**: Penurunan pada `22,05 kHz` **belum signifikan** ($p_{\text{two}} = 0{,}6250,\; p_{\text{one}} = 0{,}3125$), sedangkan pada `16 kHz` dan `8 kHz` turun konsisten di 5/5 fold ($W = 0,\; p_{\text{one}} = 0{,}0312$).
- **Energi Hilang (`with_aa` vs 48 kHz)**: `22,05 kHz` **25,14%**, `16 kHz` **32,60%**, `8 kHz` **57,75%**.
- **Distorsi Spektral LSD 0–4 kHz (Wilcoxon 1-sisi + Holm, $N = 1.213$ klip)**: Tanpa filter anti-aliasing (`no_aa`) secara sangat signifikan meningkatkan distorsi spektral pada seluruh $f_s$ target:
  - `22,05 kHz`: $\Delta\text{LSD} = +6{,}752\text{ dB},\; p_{\text{Holm}} = 9{,}31 \times 10^{-200},\; r = 0{,}866$
  - `16 kHz`: $\Delta\text{LSD} = +6{,}635\text{ dB},\; p_{\text{Holm}} = 9{,}31 \times 10^{-200},\; r = 0{,}866$
  - `8 kHz`: $\Delta\text{LSD} = +9{,}266\text{ dB},\; p_{\text{Holm}} = 8{,}90 \times 10^{-158},\; r = 0{,}768$
- **Rekomendasi $f_s$ Minimum**: **`22,05 kHz` dengan filter anti-aliasing (`with_aa`)** menjaga performa klasifikasi setara baseline `48 kHz` (F1 `0,8806` vs `0,8910`, belum signifikan secara statistik) dengan distorsi spektral sangat rendah (`LSD = 0,145 dB`), sedangkan **`48 kHz`** tetap optimal apabila seluruh komponen energi di atas `11 kHz` ingin dipertahankan utuh.

## Catatan Dataset Audio

File audio mentah (`Validation/`, `Tahap1/subset_orthoptera_wav/`, `Tahap2/dataset_resampled/`, `Tahap3/dataset_resampled/`) dan CSV anotasi penuh *InsectSet459* tidak disertakan pada repositori karena berukuran beberapa gigabyte (diatur melalui `.gitignore`). Seluruh kode, notebook, tabel hasil CSV, dan grafik publikasi 300 dpi tersedia lengkap di folder proyek ini.
