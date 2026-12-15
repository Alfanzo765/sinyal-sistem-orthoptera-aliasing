# Deteksi Hama Padi Berbasis Sinyal Akustik — Sampling, Resampling & Aliasing (Orthoptera)

Proyek eksperimen mata kuliah **Sinyal & Sistem (Topik 2: Sampling, Resampling & Aliasing)** yang menjawab pertanyaan riset:

> **"Berapa frekuensi sampling ($f_s$) minimum agar ciri suara belalang tetap utuh?"**

## Ringkasan Metode & Alur Eksperimen

| Tahap | Deskripsi | Skrip / File Utama |
| :--- | :--- | :--- |
| **Tahap 1** | Seleksi 5 spesies Orthoptera (*InsectSet459* Validation WAV) & audit header $f_s \ge 96\text{ kHz}$ (64 rekaman valid, $96\text{–}384\text{ kHz}$). | `Tahap1/tahap1_orthoptera_fs.py`, `Tahap1/subset_5_spesies_fs_min96k.csv` |
| **Tahap 2** | Eksperimen resampling rekaman penuh (`4 fs × 2 cara`), audit energi Parseval, & verifikasi visual PSD + spektrogram aliasing. | `Tahap2/tahap2_resampling.py`, `Tahap2/verifikasi_aliasing_contoh.png` |
| **Tahap 3** | Segmentasi 780 klip seragam 2,0 detik, matriks resampling (`orig`, `48 kHz`, `22,05 kHz`, `16 kHz` × `with_aa` Butterworth orde-8 vs `no_aa` *naive decimation*), ekstraksi 15 fitur (Parseval, Welch PSD 5 pita, Hilbert *chirp rate*), & SVM RBF 5-Fold CV. | `Tahap3/tahap3_4fs_2cara_svm.py`, `Tahap3/hasil_svm_4fs_2cara.csv`, `Tahap3/kurva_f1_vs_fs.png` |
| **Tahap 4** | Pengujian hipotesis non-parametrik formal (**Friedman** + Mean Rank + Kendall's $W$; **Wilcoxon Signed-Rank** Uji A/B/C; serta analisis **Log-Spectral Distance (LSD)** dengan koreksi **Holm-Bonferroni** & *effect size* $r$). | `Tahap4/tahap4_friedman_wilcoxon.py`, `Tahap4/laporan_lengkap_friedman_wilcoxon.csv`, `Tahap4/tabel3_wilcoxon_lsd_holm.csv` |
| **Notebook Terpadu** | Seluruh pipeline Tahap 1 s.d. Tahap 4 + analisis Subbab 3.2 (LSD, Tabel 3, Gambar 4, Gambar 5) dalam satu notebook siap jalan. | `serangga.ipynb` |

## Temuan Utama

- **Performa SVM 5-Fold Macro F1 (`with_aa`)**: `orig` **0,9390 ± 0,0152** → `48 kHz` **0,9160 ± 0,0406** → `22,05 kHz` **0,9091 ± 0,0402** → `16 kHz` **0,8359 ± 0,0433**.
- **Uji Friedman ($\alpha = 0{,}05$)**: Signifikan untuk kedua metode (`with_aa`: $\chi^2_F = 12{,}84,\; p = 0{,}0050$; `no_aa`: $\chi^2_F = 14{,}04,\; p = 0{,}0029$).
- **Distorsi Spektral LSD 0–8 kHz (Wilcoxon 1-sisi + Holm, $N = 780$ klip)**: Tanpa filter anti-aliasing (`no_aa`) secara sangat signifikan meningkatkan distorsi spektral pada seluruh $f_s$ target (`48 kHz`: $\Delta\text{LSD} = +0{,}519\text{ dB}, p = 8{,}87 \times 10^{-129}, r = 0{,}865$; `22,05 kHz`: $+7{,}585\text{ dB}, p = 5{,}55 \times 10^{-129}, r = 0{,}866$; `16 kHz`: $+5{,}495\text{ dB}, p = 1{,}22 \times 10^{-70}, r = 0{,}635$).
- **Rekomendasi $f_s$ Minimum**: **`48 kHz` dengan filter anti-aliasing (`with_aa`)** menjaga keutuhan spektral dan temporal suara belalang (energi hilang 9,14%, error pita rendah 0,07%, penurunan F1 terhadap baseline belum signifikan).

## Catatan Dataset Audio

File audio mentah (`Validation/`, `Tahap1/subset_orthoptera_wav/`, `Tahap2/dataset_resampled/`, `Tahap3/dataset_resampled/`) dan CSV anotasi penuh *InsectSet459* tidak disertakan pada repositori karena berukuran beberapa gigabyte (diatur melalui `.gitignore`). Seluruh kode, notebook, tabel hasil CSV, dan grafik publikasi 300 dpi tersedia lengkap di repositori ini.
