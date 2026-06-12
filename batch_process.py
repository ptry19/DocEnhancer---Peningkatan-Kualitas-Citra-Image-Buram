"""
=============================================================
  batch_process.py — Proses Banyak Citra Sekaligus
  Jalankan: python src/batch_process.py   (atau F5 di VS Code)
=============================================================
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import cv2
import json
import time
from pathlib import Path

from enhancement import (
    method_median_filter,
    method_clahe,
    method_median_clahe,
    compute_metrics,
    save_comparison_figure,
    save_histogram_figure,
    create_demo_image,
    Config,
)


def batch_process(input_dir: str  = "assets",
                  output_dir: str = "output",
                  save_graphs: bool = True):
    """
    Proses semua citra di input_dir dengan 3 metode.
    Simpan hasil & laporan JSON ke output_dir.
    """
    in_path  = Path(input_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    exts   = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
    files  = sorted([f for f in in_path.iterdir() if f.suffix.lower() in exts])

    if not files:
        print(f"\n  [INFO] Tidak ada citra di '{input_dir}' → membuat demo sintetis...")
        demo = create_demo_image("assets/demo_document.jpg")
        files = [Path(demo)]

    print()
    print("=" * 62)
    print(f"  BATCH PROCESSING — {len(files)} citra ditemukan di '{input_dir}'")
    print("=" * 62)

    methods = {
        "Metode 1 — Median Filter"        : lambda i: method_median_filter(i, Config.MEDIAN_KERNEL),
        "Metode 2 — CLAHE"                : lambda i: method_clahe(i, Config.CLAHE_CLIP, Config.CLAHE_TILE),
        "Metode 3 — Median Filter + CLAHE": lambda i: method_median_clahe(
                                                          i, Config.MEDIAN_KERNEL,
                                                          Config.CLAHE_CLIP, Config.CLAHE_TILE),
    }
    labels = {
        "Metode 1 — Median Filter"        : "Median_Filter",
        "Metode 2 — CLAHE"                : "CLAHE",
        "Metode 3 — Median Filter + CLAHE": "Median_dan_CLAHE",
    }

    summary     = []
    total_start = time.perf_counter()

    for idx, img_file in enumerate(files, 1):
        print(f"\n  [{idx:02d}/{len(files):02d}] {img_file.name}")
        img = cv2.imread(str(img_file))
        if img is None:
            print("        ⚠ Gagal dibaca, dilewati.")
            continue

        h, w = img.shape[:2]
        print(f"         Resolusi: {w}×{h}")

        file_results = {}
        file_record  = {"file": img_file.name, "size": f"{w}x{h}", "methods": {}}

        for method_name, func in methods.items():
            t0      = time.perf_counter()
            result  = func(img)
            elapsed = (time.perf_counter() - t0) * 1000

            metrics = compute_metrics(img, result)
            metrics["Waktu (ms)"] = round(elapsed, 2)

            # Simpan citra hasil
            out_name = f"{img_file.stem}_{labels[method_name]}.jpg"
            cv2.imwrite(str(out_path / out_name), result)

            file_results[method_name] = {"image": result, "metrics": metrics}
            file_record["methods"][method_name] = metrics

            short = method_name.split("—")[1].strip()
            print(f"         {short:<30} | "
                  f"PSNR={metrics['PSNR (dB)']:>7.3f} dB  "
                  f"SSIM={metrics['SSIM']:.4f}  "
                  f"{elapsed:>6.1f} ms")

        summary.append(file_record)

        # Simpan citra asli
        cv2.imwrite(str(out_path / f"{img_file.stem}_original.jpg"), img)

        # Grafik (opsional)
        if save_graphs:
            save_comparison_figure(img, file_results, img_file.stem, out_path)
            save_histogram_figure(img, file_results, img_file.stem, out_path)
            print(f"         Grafik disimpan.")

    total_time = time.perf_counter() - total_start

    # Laporan JSON
    report = {
        "total_images"    : len(files),
        "total_time_sec"  : round(total_time, 3),
        "parameter"       : {
            "MEDIAN_KERNEL": Config.MEDIAN_KERNEL,
            "CLAHE_CLIP"   : Config.CLAHE_CLIP,
            "CLAHE_TILE"   : list(Config.CLAHE_TILE),
        },
        "results": summary,
    }
    report_path = out_path / "batch_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print()
    print("=" * 62)
    print(f"  ✅ Selesai dalam {total_time:.2f} detik")
    print(f"  📊 Laporan : {report_path}")
    print(f"  📁 Output  : {out_path.resolve()}/")
    print("=" * 62)
    print()

    return summary


# ============================================================
#  ENTRY POINT
# ============================================================
if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "assets"
    batch_process(input_dir=folder)
