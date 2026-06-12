"""
=============================================================
  enhancement.py — Inti Pemrosesan Citra
  Metode:
    1. Median Filter
    2. CLAHE
    3. Median Filter + CLAHE (Kombinasi)
  Berbasis OpenCV
=============================================================
"""

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")          # render tanpa display (aman di semua OS)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import time
import json


# -----------------------------------------------------------
#  KONFIGURASI DEFAULT
# -----------------------------------------------------------
class Config:
    MEDIAN_KERNEL = 5        # ukuran kernel median filter (harus ganjil)
    CLAHE_CLIP    = 2.5      # clip limit CLAHE
    CLAHE_TILE    = (8, 8)   # tile grid size CLAHE
    
    BASE_DIR = Path(__File__).resolve().parent
    
    OUTPUT_DIR = Path.home() / "DocEnhancer_Output"
    ASSETS_DIR    = Path("assets")


# -----------------------------------------------------------
#  METODE 1 — MEDIAN FILTER
# -----------------------------------------------------------
def method_median_filter(image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """
    Median Filter
    -------------
    Mengganti setiap piksel dengan nilai MEDIAN dari tetangganya
    dalam window berukuran kernel_size × kernel_size.

    Kelebihan : efektif menghilangkan noise salt-and-pepper,
                mempertahankan tepi (edge-preserving).
    Parameter : kernel_size — harus bilangan ganjil (3, 5, 7, ...)
    """
    if len(image.shape) == 3:
        channels = cv2.split(image)
        filtered = [cv2.medianBlur(ch, kernel_size) for ch in channels]
        return cv2.merge(filtered)
    return cv2.medianBlur(image, kernel_size)


# -----------------------------------------------------------
#  METODE 2 — CLAHE
# -----------------------------------------------------------
def method_clahe(image: np.ndarray,
                 clip_limit: float = 2.5,
                 tile_size: tuple  = (8, 8)) -> np.ndarray:
    """
    CLAHE — Contrast Limited Adaptive Histogram Equalization
    ---------------------------------------------------------
    Membagi citra menjadi tile kecil, lalu lakukan histogram
    equalization per tile. Clip limit mencegah amplifikasi
    noise berlebihan.

    Untuk citra berwarna: dikonversi ke LAB, lalu channel L
    (luminance) di-equalize, lalu dikonversi kembali ke BGR.

    Kelebihan : meningkatkan kontras lokal, ideal untuk dokumen
                dengan pencahayaan tidak merata.
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
    if len(image.shape) == 3:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l_eq = clahe.apply(l)
        return cv2.cvtColor(cv2.merge([l_eq, a, b]), cv2.COLOR_LAB2BGR)
    return clahe.apply(image)


# -----------------------------------------------------------
#  METODE 3 — MEDIAN FILTER + CLAHE (Kombinasi)
# -----------------------------------------------------------
def method_median_clahe(image: np.ndarray,
                        kernel_size: int  = 5,
                        clip_limit: float = 2.5,
                        tile_size: tuple  = (8, 8)) -> np.ndarray:
    """
    Median Filter → CLAHE (Pipeline 2-Langkah)
    -------------------------------------------
    Langkah 1 : Median Filter menghilangkan noise terlebih dahulu.
    Langkah 2 : CLAHE meningkatkan kontras pada citra yang sudah
                lebih bersih, sehingga hasilnya lebih optimal.

    Kelebihan : menghasilkan citra dokumen paling bersih & tajam,
                noise tidak ikut diperkuat saat CLAHE bekerja.
    """
    denoised = method_median_filter(image, kernel_size)
    return method_clahe(denoised, clip_limit, tile_size)


# -----------------------------------------------------------
#  METRIK KUALITAS
# -----------------------------------------------------------
def compute_metrics(original: np.ndarray, enhanced: np.ndarray) -> dict:
    """Hitung PSNR, SSIM, Mean Intensity, dan Std Dev."""
    def to_gray(img):
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img

    og = to_gray(original)
    eh = to_gray(enhanced)

    return {
        "PSNR (dB)"        : round(float(psnr(og, eh, data_range=255)), 4),
        "SSIM"             : round(float(ssim(og, eh, data_range=255)), 4),
        "Mean Intensity"   : round(float(np.mean(eh)), 2),
        "Std Dev Intensity": round(float(np.std(eh)), 2),
    }


# -----------------------------------------------------------
#  SIMPAN GRAFIK PERBANDINGAN
# -----------------------------------------------------------
def save_comparison_figure(original: np.ndarray,
                           results: dict,
                           stem: str,
                           out_dir: Path = Config.OUTPUT_DIR) -> Path:
    """Simpan grafik 4-panel perbandingan visual + bar chart metrik."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(20, 10), facecolor="#0d0d0d")
    fig.suptitle(
        "PENINGKATAN KUALITAS CITRA DOKUMEN BURAM\n"
        "Perbandingan 3 Metode Image Enhancement",
        fontsize=16, fontweight="bold", color="white", y=0.98
    )

    gs     = gridspec.GridSpec(2, 4, figure=fig, hspace=0.38, wspace=0.08)
    imgs   = [("Citra Original\n(Buram)", original)] + \
             [(k.split("—")[1].strip(), v["image"]) for k, v in results.items()]
    clrs   = ["#888888", "#4fc3f7", "#81c784", "#ffb74d"]

    for idx, (title, img) in enumerate(imgs):
        ax = fig.add_subplot(gs[0, idx])
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(title, color=clrs[idx], fontsize=10, fontweight="bold", pad=8)
        ax.axis("off")
        for sp in ax.spines.values():
            sp.set_edgecolor(clrs[idx]); sp.set_linewidth(2)

    metric_keys = ["PSNR (dB)", "SSIM", "Mean Intensity", "Std Dev Intensity"]
    bar_clrs    = ["#4fc3f7", "#81c784", "#ffb74d"]
    method_keys = list(results.keys())

    for mi, mkey in enumerate(metric_keys):
        ax = fig.add_subplot(gs[1, mi])
        ax.set_facecolor("#1a1a1a")
        vals = [results[k]["metrics"][mkey] for k in method_keys]
        bars = ax.bar(range(3), vals, color=bar_clrs, width=0.55, zorder=3)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["Median\nFilter", "CLAHE", "Med+\nCLAHE"],
                           color="white", fontsize=8)
        ax.set_title(mkey, color="white", fontsize=9, fontweight="bold")
        ax.tick_params(colors="white")
        for sp in ["bottom", "left"]:
            ax.spines[sp].set_color("#444")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color="#333", linewidth=0.5, zorder=0)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(vals) * 0.01,
                    f"{val:.2f}", ha="center", va="bottom",
                    color="white", fontsize=8)

    out = out_dir / f"{stem}_comparison.png"
    fig.savefig(str(out), dpi=150, bbox_inches="tight", facecolor="#0d0d0d")
    plt.close(fig)
    return out



# -----------------------------------------------------------
#  SIMPAN GRAFIK HISTOGRAM
# -----------------------------------------------------------
def save_histogram_figure(original: np.ndarray,
                          results: dict,
                          stem: str,
                          out_dir: Path = Config.OUTPUT_DIR) -> Path:
    """Simpan grafik distribusi histogram intensitas piksel."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(20, 4), facecolor="#0d0d0d")
    fig.suptitle("Distribusi Histogram Intensitas Piksel",
                 fontsize=13, fontweight="bold", color="white")

    imgs = [("Original", original)] + \
           [(k.split("—")[1].strip(), v["image"]) for k, v in results.items()]
    clrs = ["#aaaaaa", "#4fc3f7", "#81c784", "#ffb74d"]

    for ax, (title, img), c in zip(axes, imgs, clrs):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
        ax.fill_between(range(256), hist, color=c, alpha=0.5)
        ax.plot(range(256), hist, color=c, linewidth=1)
        ax.set_facecolor("#1a1a1a")
        ax.set_title(title, color=c, fontsize=9, fontweight="bold")
        ax.tick_params(colors="white")
        for sp in ax.spines.values():
            sp.set_color("#444")
        ax.set_xlim(0, 255)

    plt.tight_layout()
    out = out_dir / f"{stem}_histogram.png"
    fig.savefig(str(out), dpi=150, bbox_inches="tight", facecolor="#0d0d0d")
    plt.close(fig)
    return out


# -----------------------------------------------------------
#  BUAT CITRA DEMO SINTETIS
# -----------------------------------------------------------
def create_demo_image(out_path: str = "assets/demo_document.jpg") -> str:
    """Buat citra dokumen buram sintetis untuk pengujian."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    img = np.ones((480, 640, 3), dtype=np.uint8) * 240

    # Simulasi baris teks
    for y in range(60, 420, 28):
        length  = np.random.randint(300, 560)
        x_start = np.random.randint(30, 60)
        cv2.line(img, (x_start, y), (x_start + length, y),
                 (30, 30, 30), np.random.randint(1, 3))

    # Simulasi blok kata
    for _ in range(12):
        x, y   = np.random.randint(30, 560), np.random.randint(60, 400)
        w_, h_ = np.random.randint(30, 80), np.random.randint(8, 15)
        cv2.rectangle(img, (x, y - h_), (x + w_, y + 2), (20, 20, 20), -1)

    # Noise Gaussian
    noise = np.random.normal(0, 25, img.shape).astype(np.int16)
    img   = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Blur (simulasi buram)
    img = cv2.GaussianBlur(img, (7, 7), 2.5)

    # Salt-and-pepper noise
    mask = np.random.random(img.shape[:2])
    img[mask < 0.02] = 255
    img[mask > 0.98] = 0

    cv2.imwrite(out_path, img)
    print(f"  [DEMO] Citra sintetis dibuat: {out_path}")
    return out_path


# -----------------------------------------------------------
#  FUNGSI UTAMA PEMROSESAN SATU CITRA
# -----------------------------------------------------------
def process_image(image_path: str,
                  kernel_size: int  = Config.MEDIAN_KERNEL,
                  clip_limit: float = Config.CLAHE_CLIP,
                  tile_size: tuple  = Config.CLAHE_TILE) -> dict:
    """
    Proses satu citra dengan ketiga metode.
    Kembalikan dict berisi hasil & metrik setiap metode.
    """
    Config.OUTPUT_DIR.mkdir(exist_ok=True)
    img_path = Path(image_path)

    print(f"\n{'=' * 60}")
    print(f"  Memproses : {img_path.name}")
    print(f"{'=' * 60}")

    image = cv2.imread(str(img_path))
    if image is None:
        raise FileNotFoundError(f"Gagal membaca citra: {image_path}")

    h, w = image.shape[:2]
    print(f"  Resolusi  : {w} x {h} piksel")
    print(f"  Parameter : kernel={kernel_size}, clip={clip_limit}, tile={tile_size}")

    methods = {
        "Metode 1 — Median Filter"        : lambda i: method_median_filter(i, kernel_size),
        "Metode 2 — CLAHE"                : lambda i: method_clahe(i, clip_limit, tile_size),
        "Metode 3 — Median Filter + CLAHE": lambda i: method_median_clahe(i, kernel_size,
                                                                            clip_limit, tile_size),
    }

    results = {}
    for name, func in methods.items():
        t0      = time.perf_counter()
        output  = func(image)
        elapsed = (time.perf_counter() - t0) * 1000

        metrics = compute_metrics(image, output)
        metrics["Waktu (ms)"] = round(elapsed, 2)
        results[name] = {"image": output, "metrics": metrics}

        # Simpan citra hasil
        suffix   = name.split("—")[1].strip().replace(" ", "_").replace("+", "dan")
        out_name = f"{img_path.stem}_{suffix}.jpg"
        cv2.imwrite(str(Config.OUTPUT_DIR / out_name), output)

        print(f"\n  [{name}]")
        for k, v in metrics.items():
            print(f"    {k:<25}: {v}")

    # Simpan citra asli
    cv2.imwrite(str(Config.OUTPUT_DIR / f"{img_path.stem}_original.jpg"), image)

    # Simpan grafik
    p1 = save_comparison_figure(image, results, img_path.stem)
    p2 = save_histogram_figure(image, results, img_path.stem)
    print(f"\n  Grafik perbandingan : {p1}")
    print(f"  Grafik histogram    : {p2}")
    
def export_graphs(original, results, filename):
    """
    Export seluruh grafik ke folder output
    """

    Config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    comparison_file = save_comparison_figure(
        original,
        results,
        filename
    )

    histogram_file = save_histogram_figure(
        original,
        results,
        filename
    )

    return {
        "comparison": str(comparison_file),
        "histogram": str(histogram_file)
    }

    # Simpan laporan JSON
    report = {k: v["metrics"] for k, v in results.items()}
    json_path = Config.OUTPUT_DIR / f"{img_path.stem}_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"  Laporan JSON        : {json_path}")

    return results


# -----------------------------------------------------------
#  ENTRY POINT (jalankan langsung / F5 di VS Code)
# -----------------------------------------------------------
if __name__ == "__main__":
    import sys

    print()
    print("=" * 60)
    print("  PENINGKATAN KUALITAS CITRA DOKUMEN BURAM")
    print("  Median Filter | CLAHE | Median + CLAHE | OpenCV")
    print("=" * 60)

    if len(sys.argv) > 1:
        img_file = sys.argv[1]
    else:
        print("\n  [INFO] Tidak ada argumen → membuat citra demo...")
        img_file = create_demo_image()

    process_image(img_file)

    print("\n  Selesai! Hasil ada di folder 'output/'")
    print()
