"""
=============================================================
  gui.py — Aplikasi GUI Interaktif
  Jalankan: python src/gui.py   (atau F5 di VS Code)
=============================================================
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))   # agar bisa import enhancement

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
from pathlib import Path
import threading
import time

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


# ============================================================
#  PALET WARNA
# ============================================================
BG      = "#0f1117"
PANEL   = "#181b27"
CARD    = "#1e2235"
BORDER  = "#2a2f45"
ACCENT  = "#38bdf8"   # biru terang
GREEN   = "#4ade80"
AMBER   = "#fbbf24"
RED     = "#f87171"
MUTED   = "#6b7280"
WHITE   = "#e8eaf6"
FONT_MONO = ("Consolas", 9)
FONT_UI   = ("Segoe UI", 9)
FONT_TITLE = ("Segoe UI Semibold", 11)


# ============================================================
#  WIDGET PEMBANTU
# ============================================================
def make_sep(parent, color=BORDER):
    tk.Frame(parent, bg=color, height=1).pack(fill="x", padx=12, pady=4)


def make_label(parent, text, fg=MUTED, font=FONT_UI, **kw):
    return tk.Label(parent, text=text, bg=PANEL, fg=fg, font=font, **kw)


def make_card_label(parent, text, fg=MUTED, font=FONT_UI, **kw):
    return tk.Label(parent, text=text, bg=CARD, fg=fg, font=font, **kw)


# ============================================================
#  APLIKASI UTAMA
# ============================================================
class App(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title("DocEnhancer — Peningkatan Kualitas Citra Dokumen Buram")
        self.geometry("1300x840")
        self.minsize(1000, 680)
        self.configure(bg=BG)

        # State
        self.original_cv   = None
        self.image_path    = None
        self.results       = {}
        self.view_key      = tk.StringVar(value="original")

        # Parameter
        self.p_kernel  = tk.IntVar(value=5)
        self.p_clip    = tk.DoubleVar(value=2.5)
        self.p_tile    = tk.IntVar(value=8)

        self._build()
        self.bind("<Configure>", lambda e: self._refresh_preview())

    # --------------------------------------------------------
    #  BANGUN LAYOUT
    # --------------------------------------------------------
    def _build(self):
        # ── Header ──────────────────────────────────────────
        hdr = tk.Frame(self, bg=PANEL, height=52)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)

        tk.Label(hdr, text="⬡", bg=PANEL, fg=ACCENT,
                 font=("Segoe UI", 18)).pack(side="left", padx=(16, 6), pady=10)
        tk.Label(hdr, text="DocEnhancer", bg=PANEL, fg=WHITE,
                 font=("Segoe UI Semibold", 13)).pack(side="left", pady=10)
        tk.Label(hdr, text="  Peningkatan Kualitas Citra Dokumen Buram  ·  OpenCV",
                 bg=PANEL, fg=MUTED, font=FONT_UI).pack(side="left", pady=10)

        # tombol bantuan di kanan
        tk.Button(hdr, text="?  Panduan", bg=BORDER, fg=WHITE, relief="flat",
                  font=FONT_UI, padx=10, cursor="hand2",
                  command=self._show_help).pack(side="right", padx=12, pady=10)

        # ── Body ────────────────────────────────────────────
        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=10, pady=8)

        # Kiri
        left = tk.Frame(body, bg=PANEL, width=256)
        left.pack(side="left", fill="y", padx=(0, 8))
        left.pack_propagate(False)
        self._build_left(left)

        # Tengah
        mid = tk.Frame(body, bg=BG)
        mid.pack(side="left", fill="both", expand=True)
        self._build_center(mid)

        # Kanan
        right = tk.Frame(body, bg=PANEL, width=230)
        right.pack(side="left", fill="y", padx=(8, 0))
        right.pack_propagate(False)
        self._build_right(right)

        # ── Status bar ──────────────────────────────────────
        sb = tk.Frame(self, bg=PANEL, height=24)
        sb.pack(fill="x", side="bottom")
        self.status_var = tk.StringVar(value="Siap. Buka citra atau buat demo untuk memulai.")
        tk.Label(sb, textvariable=self.status_var,
                 bg=PANEL, fg=MUTED, font=("Segoe UI", 8)).pack(side="left", padx=10)
        self.progress = ttk.Progressbar(sb, mode="indeterminate", length=120)
        self.progress.pack(side="right", padx=10, pady=3)

    # --------------------------------------------------------
    #  PANEL KIRI — KONTROL
    # --------------------------------------------------------
    def _build_left(self, p):
        def sec(txt):
            tk.Frame(p, bg=BORDER, height=1).pack(fill="x", padx=0, pady=(10, 2))
            tk.Label(p, text=txt, bg=PANEL, fg=ACCENT,
                     font=("Segoe UI Semibold", 8)).pack(anchor="w", padx=12, pady=(2, 4))

        # ── Input ──
        sec("INPUT CITRA")
        self._btn(p, "📂  Buka File Citra", self._open_image, ACCENT)
        self._btn(p, "🎲  Buat Demo Sintetis", self._create_demo)

        # ── Parameter ──
        sec("PARAMETER")
        self._slider(p, "Kernel Median (ganjil)", self.p_kernel,
                     3, 11, 2, AMBER, lambda v: f"{v}")
        self._slider(p, "CLAHE Clip Limit", self.p_clip,
                     1.0, 8.0, 0.5, GREEN, lambda v: f"{float(v):.1f}")
        self._slider(p, "CLAHE Tile Size", self.p_tile,
                     4, 32, 4, ACCENT, lambda v: f"{v}×{v}")

        # ── Aksi ──
        sec("AKSI")
        self._btn(p, "▶  Proses Semua Metode", self._run, ACCENT)
        self._btn(p, "💾  Simpan Semua Hasil", self._save)
        self._btn(p, "📊  Ekspor Grafik", self._export)

        # ── Tampilkan ──
        sec("TAMPILKAN")
        views = [
            ("Citra Original (Buram)", "original", "#888"),
            ("Metode 1 — Median Filter", "m1", ACCENT),
            ("Metode 2 — CLAHE",         "m2", GREEN),
            ("Metode 3 — Med + CLAHE",   "m3", AMBER),
        ]
        for lbl, val, c in views:
            rb = tk.Radiobutton(p, text=lbl, variable=self.view_key, value=val,
                                command=self._refresh_preview,
                                bg=PANEL, fg=WHITE, selectcolor=CARD,
                                activebackground=PANEL, activeforeground=WHITE,
                                indicatoron=1, font=FONT_UI,
                                highlightthickness=0)
            rb.pack(anchor="w", padx=14, pady=2)

    def _btn(self, parent, text, cmd, accent=None):
        c  = accent or BORDER
        fg = BG if accent else WHITE
        b  = tk.Button(parent, text=text, command=cmd,
                       bg=c, fg=fg, relief="flat",
                       font=FONT_UI, padx=8, pady=5,
                       cursor="hand2", activebackground=CARD,
                       activeforeground=WHITE)
        b.pack(fill="x", padx=12, pady=2)
        b.bind("<Enter>", lambda e: b.config(bg=CARD if not accent else c))
        return b

    def _slider(self, parent, label, var, lo, hi, res, color, fmt):
        tk.Label(parent, text=label, bg=PANEL, fg=MUTED,
                 font=("Segoe UI", 8)).pack(anchor="w", padx=14, pady=(6, 0))
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill="x", padx=12)
        lbl = tk.Label(row, text=fmt(var.get()), bg=PANEL, fg=color,
                       font=("Consolas", 10, "bold"), width=6, anchor="e")
        lbl.pack(side="right")
        s = tk.Scale(row, variable=var, from_=lo, to=hi, resolution=res,
                     orient="horizontal", bg=PANEL, fg=WHITE,
                     highlightthickness=0, troughcolor=CARD,
                     activebackground=color, showvalue=False,
                     command=lambda v: lbl.config(text=fmt(v)))
        s.pack(side="left", fill="x", expand=True)

    # --------------------------------------------------------
    #  PANEL TENGAH — PREVIEW
    # --------------------------------------------------------
    def _build_center(self, p):
        # Tab bar
        tab_bar = tk.Frame(p, bg=BG)
        tab_bar.pack(fill="x", pady=(0, 6))

        self.tab_btns = {}
        tabs = [
            ("Original",       "original", "#888"),
            ("Median Filter",  "m1",       ACCENT),
            ("CLAHE",          "m2",       GREEN),
            ("Med + CLAHE",    "m3",       AMBER),
        ]
        for lbl, val, c in tabs:
            b = tk.Button(tab_bar, text=lbl,
                          bg=CARD, fg=c, relief="flat",
                          font=("Segoe UI", 9), padx=14, pady=5,
                          cursor="hand2",
                          command=lambda v=val: self._switch_tab(v))
            b.pack(side="left", padx=(0, 2))
            self.tab_btns[val] = (b, c)

        # Canvas frame
        self.canvas_frame = tk.Frame(p, bg=CARD, bd=0)
        self.canvas_frame.pack(fill="both", expand=True)

        self.img_label = tk.Label(self.canvas_frame, bg=CARD,
                                  text="Buka citra atau klik  🎲 Buat Demo Sintetis",
                                  fg=MUTED, font=("Segoe UI", 11))
        self.img_label.pack(fill="both", expand=True)

        # Info strip
        info = tk.Frame(p, bg=PANEL, height=26)
        info.pack(fill="x", pady=(4, 0))
        self.lbl_imginfo = tk.Label(info, text="—", bg=PANEL, fg=MUTED,
                                    font=FONT_MONO)
        self.lbl_imginfo.pack(side="left", padx=10)

    def _switch_tab(self, val):
        self.view_key.set(val)
        self._refresh_preview()

    # --------------------------------------------------------
    #  PANEL KANAN — METRIK
    # --------------------------------------------------------
    def _build_right(self, p):
        tk.Label(p, text="METRIK KUALITAS", bg=PANEL, fg=ACCENT,
                 font=("Segoe UI Semibold", 9)).pack(anchor="w", padx=12, pady=(14, 2))
        tk.Frame(p, bg=BORDER, height=1).pack(fill="x")

        self.metric_labels = {}
        cards = [
            ("METODE 1\nMedian Filter",   "m1", ACCENT),
            ("METODE 2\nCLAHE",           "m2", GREEN),
            ("METODE 3\nMed + CLAHE",     "m3", AMBER),
        ]
        for title, key, color in cards:
            c = tk.Frame(p, bg=CARD, bd=0)
            c.pack(fill="x", padx=8, pady=5)
            tk.Label(c, text=title, bg=CARD, fg=color,
                     font=("Segoe UI Semibold", 8)).pack(anchor="w", padx=10, pady=(8, 3))

            lbls = {}
            for mk in ["PSNR (dB)", "SSIM", "Mean Intensity", "Waktu (ms)"]:
                row = tk.Frame(c, bg=CARD)
                row.pack(fill="x", padx=10, pady=1)
                tk.Label(row, text=mk, bg=CARD, fg=MUTED,
                         font=("Segoe UI", 7), width=15, anchor="w").pack(side="left")
                lbl = tk.Label(row, text="—", bg=CARD, fg=WHITE,
                               font=FONT_MONO)
                lbl.pack(side="right")
                lbls[mk] = lbl

            tk.Frame(c, bg=CARD, height=6).pack()
            self.metric_labels[key] = lbls

        # Ringkasan
        tk.Frame(p, bg=BORDER, height=1).pack(fill="x", padx=8, pady=(8, 2))
        tk.Label(p, text="REKOMENDASI", bg=PANEL, fg=ACCENT,
                 font=("Segoe UI Semibold", 9)).pack(anchor="w", padx=12, pady=4)
        self.lbl_rekomendasi = tk.Label(p, text="Proses citra untuk melihat\nrekomendasi metode terbaik.",
                                        bg=PANEL, fg=MUTED, font=("Segoe UI", 8),
                                        wraplength=200, justify="left")
        self.lbl_rekomendasi.pack(anchor="w", padx=12)

    # --------------------------------------------------------
    #  AKSI
    # --------------------------------------------------------
    def _open_image(self):
        path = filedialog.askopenfilename(
            title="Pilih Citra Dokumen",
            filetypes=[("Gambar", "*.jpg *.jpeg *.png *.bmp *.tiff *.tif"),
                       ("Semua", "*.*")]
        )
        if not path:
            return
        img = cv2.imread(path)
        if img is None:
            messagebox.showerror("Error", f"Gagal membaca file:\n{path}")
            return
        self.original_cv = img
        self.image_path  = Path(path)
        self.results     = {}
        self.view_key.set("original")
        self._refresh_preview()
        self._clear_metrics()
        self.status_var.set(
            f"Dibuka: {self.image_path.name}  "
            f"({img.shape[1]}×{img.shape[0]} px)"
        )

    def _create_demo(self):
        path = create_demo_image("assets/demo_document.jpg")
        self.original_cv = cv2.imread(path)
        self.image_path  = Path(path)
        self.results     = {}
        self.view_key.set("original")
        self._refresh_preview()
        self._clear_metrics()
        self.status_var.set("Citra demo sintetis dibuat: assets/demo_document.jpg")

    def _run(self):
        if self.original_cv is None:
            messagebox.showwarning("Perhatian", "Buka citra terlebih dahulu.")
            return
        self.status_var.set("⏳ Memproses tiga metode...")
        self.progress.start(10)
        threading.Thread(target=self._process_thread, daemon=True).start()

    def _process_thread(self):
        img  = self.original_cv.copy()
        k    = self.p_kernel.get()
        cl   = self.p_clip.get()
        tile = (self.p_tile.get(), self.p_tile.get())

        pairs = [
            ("m1", lambda i: method_median_filter(i, k)),
            ("m2", lambda i: method_clahe(i, cl, tile)),
            ("m3", lambda i: method_median_clahe(i, k, cl, tile)),
        ]
        self.results = {}
        for key, func in pairs:
            t0  = time.perf_counter()
            out = func(img)
            ms  = (time.perf_counter() - t0) * 1000
            m   = compute_metrics(img, out)
            m["Waktu (ms)"] = round(ms, 2)
            self.results[key] = {"image": out, "metrics": m}
            self.after(0, self._update_card, key, m)

        self.after(0, self._after_process)

    def _after_process(self):
        self.progress.stop()
        self._refresh_preview()
        self._update_recommendation()
        self.status_var.set("✅ Pemrosesan selesai!")

    def _save(self):
        if not self.results:
            messagebox.showwarning("Perhatian", "Proses citra terlebih dahulu.")
            return
        Config.OUTPUT_DIR.mkdir(exist_ok=True)
        stem   = self.image_path.stem if self.image_path else "output"
        labels = {"m1": "Median_Filter", "m2": "CLAHE", "m3": "Median_dan_CLAHE"}
        for key, data in self.results.items():
            cv2.imwrite(str(Config.OUTPUT_DIR / f"{stem}_{labels[key]}.jpg"),
                        data["image"])
        cv2.imwrite(str(Config.OUTPUT_DIR / f"{stem}_original.jpg"), self.original_cv)
        messagebox.showinfo("Berhasil",
                            f"Semua citra disimpan di:\n{Config.OUTPUT_DIR.resolve()}/")

    def _export(self):
        if not self.results:
            messagebox.showwarning("Perhatian", "Proses citra terlebih dahulu.")
            return
        Config.OUTPUT_DIR.mkdir(exist_ok=True)
        stem = self.image_path.stem if self.image_path else "output"

        # format results agar cocok dengan fungsi di enhancement.py
        fmt_results = {
            "Metode 1 — Median Filter"        : self.results.get("m1", {}),
            "Metode 2 — CLAHE"                : self.results.get("m2", {}),
            "Metode 3 — Median Filter + CLAHE": self.results.get("m3", {}),
        }
        p1 = save_comparison_figure(self.original_cv, fmt_results, stem)
        p2 = save_histogram_figure(self.original_cv, fmt_results, stem)
        messagebox.showinfo("Berhasil",
                            f"Grafik disimpan:\n• {p1.name}\n• {p2.name}\n\n"
                            f"Folder: {Config.OUTPUT_DIR.resolve()}/")

    def _show_help(self):
        win = tk.Toplevel(self)
        win.title("Panduan Penggunaan")
        win.geometry("520x460")
        win.configure(bg=BG)
        win.resizable(False, False)
        tk.Label(win, text="Panduan Penggunaan DocEnhancer",
                 bg=BG, fg=ACCENT, font=("Segoe UI Semibold", 12)).pack(pady=(20, 10))
        txt = tk.Text(win, bg=CARD, fg=WHITE, font=("Segoe UI", 9),
                      relief="flat", padx=16, pady=12, wrap="word",
                      state="normal", height=22)
        txt.pack(fill="both", expand=True, padx=16, pady=(0, 16))
        help_text = """\
LANGKAH PENGGUNAAN
──────────────────
1. Klik "Buka File Citra" untuk memilih citra dokumen,
   ATAU klik "Buat Demo Sintetis" untuk uji coba.

2. Atur parameter jika diinginkan:
   • Kernel Median — ukuran filter (harus ganjil: 3,5,7...)
   • CLAHE Clip Limit — batas amplifikasi kontras
   • CLAHE Tile Size — ukuran blok pemrosesan lokal

3. Klik "Proses Semua Metode" untuk menjalankan
   ketiga metode sekaligus.

4. Klik tab di atas preview untuk melihat hasil
   masing-masing metode.

5. Panel kanan menampilkan metrik kualitas:
   • PSNR (dB)  — semakin tinggi semakin baik
   • SSIM       — 0–1, mendekati 1 lebih baik
   • Mean       — rata-rata kecerahan
   • Waktu (ms) — durasi komputasi

6. Gunakan tombol "Simpan" & "Ekspor Grafik"
   untuk menyimpan hasil ke folder output/.

METODE
──────
① Median Filter   → hilangkan noise salt-and-pepper
② CLAHE           → tingkatkan kontras secara adaptif
③ Median + CLAHE  → kombinasi terbaik keduanya
"""
        txt.insert("1.0", help_text)
        txt.config(state="disabled")

    # --------------------------------------------------------
    #  UPDATE UI
    # --------------------------------------------------------
    def _refresh_preview(self):
        key = self.view_key.get()

        if key == "original":
            img_cv = self.original_cv
        else:
            img_cv = self.results.get(key, {}).get("image")

        # Highlight tab aktif
        for k, (btn, c) in self.tab_btns.items():
            if k == key:
                btn.config(bg=BORDER)
            else:
                btn.config(bg=CARD)

        if img_cv is None:
            return

        cw = max(self.canvas_frame.winfo_width(),  100)
        ch = max(self.canvas_frame.winfo_height(), 100)
        h, w = img_cv.shape[:2]
        scale = min(cw / w, ch / h, 1.0)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))

        rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb).resize((nw, nh), Image.LANCZOS)
        self._tk_img = ImageTk.PhotoImage(pil)
        self.img_label.config(image=self._tk_img, text="")

        gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY) if len(img_cv.shape) == 3 else img_cv
        self.lbl_imginfo.config(
            text=f"Resolusi: {w}×{h}  |  Ch: {'BGR' if len(img_cv.shape)==3 else 'Gray'}"
                 f"  |  Mean: {np.mean(gray):.1f}  |  Std: {np.std(gray):.1f}"
        )

    def _update_card(self, key, metrics):
        if key not in self.metric_labels:
            return
        for mk, lbl in self.metric_labels[key].items():
            lbl.config(text=str(metrics.get(mk, "—")))

    def _clear_metrics(self):
        for labels in self.metric_labels.values():
            for lbl in labels.values():
                lbl.config(text="—")
        self.lbl_rekomendasi.config(
            text="Proses citra untuk melihat\nrekomendasi metode terbaik."
        )

    def _update_recommendation(self):
        if not self.results:
            return
        # Pilih berdasarkan SSIM tertinggi
        best_key  = max(self.results, key=lambda k: self.results[k]["metrics"]["SSIM"])
        names = {"m1": "Median Filter", "m2": "CLAHE", "m3": "Median + CLAHE"}
        best_name = names[best_key]
        ssim_val  = self.results[best_key]["metrics"]["SSIM"]
        colors    = {"m1": ACCENT, "m2": GREEN, "m3": AMBER}
        self.lbl_rekomendasi.config(
            text=f"✦ {best_name}\n  SSIM terbaik: {ssim_val:.4f}",
            fg=colors[best_key]
        )


# ============================================================
#  ENTRY POINT
# ============================================================
if __name__ == "__main__":
    app = App()
    app.mainloop()
