# -*- coding: utf-8 -*-
"""
plot_bab4_figures.py
====================
Regenerasi 3 gambar Bab 4 dengan angka RE-BASELINE (protokol tunggal:
forced-language + pad<2dtk + anti-loop, test 8.163).

Mode perbandingan augmentasi CS sintetis (Edge):
  fig01_wer_baseline_vs_finetuned   — WER: Baseline vs Trilingual (tanpa vs dengan CS sintetis)
  fig04_mer_cer_comparison          — MER & CER: ketiga model (idem)
  fig06_mono_vs_cs                  — WER: Baseline vs Monolingual vs Trilingual (1 model, pilih --model)

Berjalan LOKAL (matplotlib saja):
  "../deployment/DATA_Hybrid/env-test-310/Scripts/python.exe" plot_bab4_figures.py
  python plot_bab4_figures.py --model baru   # fig06 pakai trilingual dengan-Edge
  python plot_bab4_figures.py --out image/bab4/asr   # langsung ke folder LaTeX

Output PNG (300 dpi) memakai NAMA yang sama dengan di bab4.tex.
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ─── ANGKA RE-BASELINE (protokol tunggal) ─────────────────────────────────────
BASELINE = {
    "wer": {"ID": 23.93, "AR": 38.05, "EN": 7.56, "CS": 124.71, "Overall": 41.10},
    "mer": {"ID": 22.93, "AR": 37.14, "EN": 7.40, "CS": 97.25},
    "cer": {"ID": 7.40,  "AR": 13.11, "EN": 3.08, "CS": 83.59},
}
TRILINGUAL = {
    "lama": {  # TANPA CS sintetis (Edge) — tetap memuat CS nyata
        "wer": {"ID": 7.50, "AR": 15.52, "EN": 3.92, "CS": 35.69, "Overall": 13.94},
        "mer": {"ID": 7.41, "AR": 15.11, "EN": 3.89, "CS": 33.97},
        "cer": {"ID": 2.42, "AR": 5.46,  "EN": 1.91, "CS": 18.07},
    },
    "baru": {  # DENGAN CS sintetis (Edge)
        "wer": {"ID": 7.78, "AR": 15.82, "EN": 3.94, "CS": 36.45, "Overall": 14.30},
        "mer": {"ID": 7.69, "AR": 15.42, "EN": 3.91, "CS": 34.51},
        "cer": {"ID": 2.49, "AR": 5.54,  "EN": 1.92, "CS": 18.46},
    },
}
MONO = {"wer": {"ID": 6.93, "AR": 15.82, "EN": 5.06},
        "mer": {"ID": 6.85, "AR": 15.48, "EN": 4.98},
        "cer": {"ID": 2.19, "AR": 5.50,  "EN": 2.96}}

# Warna & label
C_BASE   = "#9aa0a6"  # abu  — baseline
C_NOEDGE = "#2563eb"  # biru — tanpa CS sintetis
C_EDGE   = "#ea580c"  # oranye — dengan CS sintetis
C_MONO   = "#16a34a"  # hijau — monolingual
L_BASE   = "Base"
L_NOEDGE = "TRI2"
L_EDGE   = "TRI2-CS"
LBL = {"ID": "Indonesia", "AR": "Arab", "EN": "Inggris", "CS": "Code-Switching", "Overall": "Keseluruhan"}


def _labels(ax, rects, fs=7):
    for r in rects:
        h = r.get_height()
        ax.annotate(f"{h:.1f}", xy=(r.get_x() + r.get_width()/2, h),
                    xytext=(0, 2), textcoords="offset points",
                    ha="center", va="bottom", fontsize=fs)


def fig01(out):
    """WER: Baseline vs Trilingual tanpa vs dengan CS sintetis (3 batang)."""
    langs = ["ID", "AR", "EN", "CS", "Overall"]
    x = np.arange(len(langs)); w = 0.27
    fig, ax = plt.subplots(figsize=(10, 5))
    r1 = ax.bar(x - w, [BASELINE["wer"][l] for l in langs], w, label=L_BASE, color=C_BASE)
    r2 = ax.bar(x,     [TRILINGUAL["lama"]["wer"][l] for l in langs], w, label=L_NOEDGE, color=C_NOEDGE)
    r3 = ax.bar(x + w, [TRILINGUAL["baru"]["wer"][l] for l in langs], w, label=L_EDGE, color=C_EDGE)
    for r in (r1, r2, r3): _labels(ax, r)
    ax.set_ylabel("WER (%)")
    ax.set_title("Perbandingan WER per Bahasa (Base vs TRI2 vs TRI2-CS)")
    ax.set_xticks(x); ax.set_xticklabels([LBL[l] for l in langs])
    ax.set_ylim(0, 135); ax.legend(fontsize=9); ax.grid(axis="y", ls=":", alpha=0.5)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig01_wer_baseline_vs_finetuned.png"), dpi=300)
    plt.close(fig)


def fig04(out):
    """MER dan CER sebagai DUA gambar TERPISAH (lebih terbaca di laporan)."""
    langs = ["ID", "AR", "EN", "CS"]
    x = np.arange(len(langs)); w = 0.27
    for metric, name, fname in [("mer", "MER", "fig04_mer_comparison.png"),
                                ("cer", "CER", "fig04_cer_comparison.png")]:
        fig, ax = plt.subplots(figsize=(9, 5))
        r1 = ax.bar(x - w, [BASELINE[metric][l] for l in langs], w, label=L_BASE, color=C_BASE)
        r2 = ax.bar(x,     [TRILINGUAL["lama"][metric][l] for l in langs], w, label=L_NOEDGE, color=C_NOEDGE)
        r3 = ax.bar(x + w, [TRILINGUAL["baru"][metric][l] for l in langs], w, label=L_EDGE, color=C_EDGE)
        for r in (r1, r2, r3): _labels(ax, r)
        ax.set_ylabel(f"{name} (%)")
        ax.set_title(f"Perbandingan {name} per Bahasa (Base vs TRI2 vs TRI2-CS)")
        ax.set_xticks(x); ax.set_xticklabels([LBL[l] for l in langs])
        ax.legend(fontsize=9); ax.grid(axis="y", ls=":", alpha=0.5)
        fig.tight_layout(); fig.savefig(os.path.join(out, fname), dpi=300)
        plt.close(fig)


def fig06(tri, out):
    """WER: Baseline vs Monolingual vs Trilingual (1 model trilingual terpilih)."""
    langs = ["ID", "AR", "EN"]
    x = np.arange(len(langs)); w = 0.27
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    r1 = ax.bar(x - w, [BASELINE["wer"][l] for l in langs], w, label=L_BASE, color=C_BASE)
    r2 = ax.bar(x,      [MONO["wer"][l] for l in langs],     w, label="Mono", color=C_MONO)
    r3 = ax.bar(x + w, [tri["wer"][l] for l in langs],       w, label="TRI2-CS", color=C_EDGE)
    for r in (r1, r2, r3): _labels(ax, r, fs=8)
    ax.set_ylabel("WER (%)")
    ax.set_title("Perbandingan WER per Bahasa (Base vs Mono vs TRI2-CS)")
    ax.set_xticks(x); ax.set_xticklabels([LBL[l] for l in langs])
    ax.set_ylim(0, max(BASELINE["wer"][l] for l in langs) * 1.18)
    ax.legend(); ax.grid(axis="y", ls=":", alpha=0.5)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig06_mono_vs_cs.png"), dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["lama", "baru"], default="baru",
                    help="Trilingual untuk fig06 (mono vs tri): lama=TRI2 (tanpa Edge) | baru=TRI2-CS (dengan Edge)")
    ap.add_argument("--out", default="figures_bab4_rebaseline",
                    help="Folder output PNG (default folder baru agar tidak menimpa gambar lama)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    fig01(args.out)                          # perbandingan tanpa vs dengan Edge
    fig04(args.out)                          # perbandingan tanpa vs dengan Edge
    fig06(TRILINGUAL[args.model], args.out)  # mono vs tri (1 model)
    print(f"[OK] 4 gambar tersimpan di: {os.path.abspath(args.out)}")
    print("  fig01_wer_baseline_vs_finetuned.png  (WER: baseline/tanpa/dengan)")
    print("  fig04_mer_comparison.png             (MER: baseline/tanpa/dengan)")
    print("  fig04_cer_comparison.png             (CER: baseline/tanpa/dengan)")
    print(f"  fig06_mono_vs_cs.png                 (baseline/mono/trilingual {args.model})")
    print("\nCatatan: fig04_mer_cer_comparison.png LAMA (gabungan) sudah tidak dipakai.")
    print("Setelah ditinjau, salin ke image/bab4/asr/ lalu kompilasi.")


if __name__ == "__main__":
    main()
