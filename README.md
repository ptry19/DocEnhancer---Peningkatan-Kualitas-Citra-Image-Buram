# DocEnhancer
## Peningkatan Kualitas Citra Dokumen Buram — OpenCV

---

## Cara Buka & Jalankan di VS Code

### 1. Buka Project
```
File → Open Folder → pilih folder DocEnhancer
```

### 2. Install Dependensi
Buka terminal di VS Code (`Ctrl + `` ` ``), lalu:
```bash
pip install -r requirements.txt
```

### 3. Jalankan
Ada 3 cara:

| Cara | Perintah |
|------|---------|
| **Tekan F5** | Pilih konfigurasi di dropdown (GUI / CLI / Batch) |
| **Terminal** | `python src/gui.py` |
| **Run Button** | Klik ▶ di pojok kanan atas saat buka file .py |

---

## Struktur Project

```
DocEnhancer/
├── .vscode/
│   ├── launch.json        ← konfigurasi F5 Run
│   ├── settings.json
│   └── extensions.json
├── src/
│   ├── enhancement.py     ← inti: 3 metode + metrik
│   ├── gui.py             ← GUI interaktif (Tkinter)
│   └── batch_process.py   ← proses banyak citra
├── assets/                ← taruh citra input di sini
├── output/                ← hasil otomatis tersimpan di sini
└── requirements.txt
```

---

## 3 Metode Image Enhancement

| # | Metode | Prinsip Kerja |
|---|--------|--------------|
| **1** | Median Filter | Ganti setiap piksel dengan nilai median tetangganya. Hilangkan noise salt-and-pepper tanpa merusak tepi. |
| **2** | CLAHE | Histogram equalization adaptif per tile. Tingkatkan kontras lokal. Clip limit cegah over-amplifikasi noise. |
| **3** | Median + CLAHE | Pipeline 2 langkah: denoise dulu → lalu CLAHE. Hasil paling optimal. |

---

## Parameter

| Parameter | Default | Keterangan |
|-----------|---------|-----------|
| Kernel Median | 5 | Ukuran filter, harus ganjil (3,5,7,9,11) |
| CLAHE Clip Limit | 2.5 | Batas amplifikasi, 1–8 |
| CLAHE Tile Size | 8×8 | Ukuran blok lokal |

---

## Metrik Evaluasi

| Metrik | Keterangan |
|--------|-----------|
| PSNR (dB) | Peak Signal-to-Noise Ratio. Semakin tinggi = semakin baik. |
| SSIM | Structural Similarity, 0–1. Mendekati 1 = lebih mirip asli. |
| Mean Intensity | Rata-rata kecerahan piksel |
| Waktu (ms) | Durasi komputasi |

---

## Output

Folder `output/` akan berisi:
- `*_Median_Filter.jpg`
- `*_CLAHE.jpg`
- `*_Median_dan_CLAHE.jpg`
- `*_original.jpg`
- `*_comparison.png` — grafik perbandingan 4-panel
- `*_histogram.png`  — distribusi histogram
- `*_report.json`    — laporan metrik lengkap
