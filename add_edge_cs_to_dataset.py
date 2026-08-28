# -*- coding: utf-8 -*-
"""
add_edge_cs_to_dataset.py
=========================
Menambahkan dataset CS Edge-native (synthesize_cs_edge.py) ke TRAIN split
HF Dataset yang sudah ada, sebagai persiapan retrain Phase 2 (Opsi A).

Meniru pola add_mms_to_dataset.py, tetapi:
  - Sumber  : manifest_*.jsonl Edge-native (bukan train.csv MMS)
  - Label   : sudah aksara Arab untuk bagian Arab (kunci perbaikan bug aksara)
  - HANYA train — dev/test sintetis tidak ada & tidak dibuat (jaga validitas eval)

ATURAN PENTING (sama seperti MMS):
  - Data sintetis HANYA masuk TRAIN, tidak ke dev/test.
  - Jalankan build_hf_dataset.py LEBIH DULU agar hf_dataset berisi data NYATA
    yang bersih. JANGAN menumpuk di atas hf_dataset yang sudah memuat MMS lama —
    rebuild dulu bila perlu.

Jalankan (di server):
  python add_edge_cs_to_dataset.py
  python verify_dataset.py            # verifikasi setelah selesai
"""

import json
import os
from collections import defaultdict
from pathlib import Path

# ─── KONFIGURASI — SESUAIKAN PATH SERVER ─────────────────────────────────────
# Folder yang memuat cs_synthetic/ (hasil synthesize_cs_edge.py di server)
EDGE_BASE_DIR  = "/experiment-storage/chaidir/ammar-willy-2026/Ammar/DATA_Hybrid"
HF_DATASET_DIR = "/experiment-storage/chaidir/ammar-willy-2026/Ammar/hf_dataset"
OUTPUT_DIR     = "/experiment-storage/chaidir/ammar-willy-2026/Ammar"
SEED           = 777

# Tipe CS yang diintegrasikan (manifest_<TYPE>.jsonl di cs_synthetic/)
EDGE_TYPES = ["ID-AR", "ID-AR-EN"]

MIN_DUR = 1.0    # detik
MAX_DUR = 30.0   # detik (batas keras Whisper)


def load_edge_records(edge_base: str) -> list:
    """Baca semua manifest_*.jsonl Edge-native → records format HF Dataset."""
    cs_dir = Path(edge_base) / "cs_synthetic"
    all_records = []
    stats = defaultdict(lambda: {"total": 0, "kept": 0, "skip_dur": 0, "skip_audio": 0})

    for cs_type in EDGE_TYPES:
        mf = cs_dir / f"manifest_{cs_type}.jsonl"
        if not mf.exists():
            print(f"  [{cs_type}] manifest tidak ditemukan: {mf} — skip")
            continue

        with open(mf, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                e = json.loads(line)
                stats[cs_type]["total"] += 1

                # Rekonstruksi path audio relatif ke server (abaikan path absolut lama)
                fname     = os.path.basename(e.get("audio", ""))
                audio_abs = str(cs_dir / cs_type / fname)

                if not os.path.exists(audio_abs):
                    stats[cs_type]["skip_audio"] += 1
                    continue

                try:
                    dur = float(e.get("duration", 0.0))
                except (TypeError, ValueError):
                    stats[cs_type]["skip_dur"] += 1
                    continue
                if not (MIN_DUR <= dur <= MAX_DUR):
                    stats[cs_type]["skip_dur"] += 1
                    continue

                text = (e.get("text", "") or "").strip()
                if not text or len(text) < 2:
                    stats[cs_type]["skip_dur"] += 1
                    continue

                all_records.append({
                    "audio":       audio_abs,
                    "text":        text,
                    "language":    "cs",
                    "dataset_key": f"cs_edge_{cs_type.lower().replace('-', '_')}",
                    "duration":    round(dur, 3),
                })
                stats[cs_type]["kept"] += 1

    print(f"\n  {'Tipe':<12} {'Total':>8} {'Dipakai':>8} {'Skip dur':>9} {'Skip wav':>9}")
    print(f"  {'-'*12} {'-'*8} {'-'*8} {'-'*9} {'-'*9}")
    kept_total = 0
    for cs_type in EDGE_TYPES:
        s = stats[cs_type]
        print(f"  {cs_type:<12} {s['total']:>8,} {s['kept']:>8,} "
              f"{s['skip_dur']:>9,} {s['skip_audio']:>9,}")
        kept_total += s["kept"]
    print(f"  {'-'*12} {'-'*8} {'-'*8} {'-'*9} {'-'*9}")
    print(f"  {'TOTAL':<12} {sum(s['total'] for s in stats.values()):>8,} {kept_total:>8,}")
    return all_records


def merge_to_hf_dataset(edge_records: list, hf_dataset_dir: str):
    """Tambahkan edge_records ke TRAIN split; dev & test tidak disentuh."""
    from datasets import Dataset, DatasetDict, load_from_disk, concatenate_datasets
    import shutil

    hf_dir    = Path(hf_dataset_dir)
    full_path = hf_dir / "full"

    print("\n  Membaca HF Dataset yang sudah ada...", end=" ", flush=True)
    if full_path.exists():
        ds = load_from_disk(str(full_path))
        train_old, dev_ds, test_ds = ds["train"], ds["dev"], ds["test"]
    else:
        train_old = Dataset.load_from_disk(str(hf_dir / "train"))
        dev_ds    = Dataset.load_from_disk(str(hf_dir / "dev"))
        test_ds   = Dataset.load_from_disk(str(hf_dir / "test"))
    print("OK")

    n_before = len(train_old)
    print(f"  Train sebelum : {n_before:,}")

    edge_ds   = Dataset.from_list(edge_records)
    train_new = concatenate_datasets([train_old, edge_ds]).shuffle(seed=SEED)
    n_after   = len(train_new)
    print(f"  Train sesudah : {n_after:,} (+{n_after - n_before:,})")
    print(f"  Dev/Test      : {len(dev_ds):,}/{len(test_ds):,} (tidak berubah)")

    print("\n  Menyimpan train...", end=" ", flush=True)
    train_new.save_to_disk(str(hf_dir / "train"))
    print("OK")

    tmp = full_path.parent / "full_tmp"
    print("  Menyimpan full DatasetDict (via temp)...", end=" ", flush=True)
    DatasetDict({"train": train_new, "dev": dev_ds, "test": test_ds}).save_to_disk(str(tmp))
    if full_path.exists():
        shutil.rmtree(str(full_path))
    shutil.move(str(tmp), str(full_path))
    print("OK")
    return n_before, n_after


def save_report(edge_records, n_before, n_after):
    dist = defaultdict(lambda: {"n": 0, "h": 0.0})
    for r in edge_records:
        dist[r["dataset_key"]]["n"] += 1
        dist[r["dataset_key"]]["h"] += r["duration"] / 3600
    lines = [
        "LAPORAN PENAMBAHAN DATA EDGE-NATIVE CS",
        "=" * 55,
        "Data CS Edge-native (aksara Arab benar) ditambahkan ke TRAIN.",
        "Dev & test TIDAK diubah (mencegah data leakage).",
        "",
        f"Training set sebelum : {n_before:,}",
        f"Edge CS ditambahkan  : {len(edge_records):,}",
        f"Training set sesudah : {n_after:,}",
        "",
        "Rincian per tipe:",
    ]
    for k in sorted(dist):
        s = dist[k]
        lines.append(f"  {k:<18} {s['n']:>8,} utt  {s['h']:>7.2f}h")
    lines += [
        "",
        "CATATAN:",
        "  - SINTETIS (Edge-TTS native per bahasa, voice paired per gender).",
        "  - Hanya untuk training; evaluasi tetap pada data nyata.",
        "  - Bagian Arab berlabel AKSARA ARAB (perbaikan bug romanisasi).",
    ]
    p = Path(OUTPUT_DIR) / "edge_cs_added_report.txt"
    p.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n  Laporan: {p}")


def main():
    print("=" * 60)
    print("  TAMBAH DATA EDGE-NATIVE CS KE TRAINING SET")
    print("=" * 60)
    print(f"  Edge dir : {EDGE_BASE_DIR}")
    print(f"  HF dir   : {HF_DATASET_DIR}")
    print("  Hanya    : train (dev/test tidak disentuh)")

    print("\nSTEP 1: Membaca manifest Edge-native...")
    recs = load_edge_records(EDGE_BASE_DIR)
    if not recs:
        print("\nERROR: tidak ada record valid. Cek EDGE_BASE_DIR & file WAV.")
        return

    print("\nSTEP 2: Menggabungkan ke TRAIN split...")
    n_before, n_after = merge_to_hf_dataset(recs, HF_DATASET_DIR)
    save_report(recs, n_before, n_after)

    print("\n" + "=" * 60)
    print(f"  SELESAI: train {n_before:,} -> {n_after:,} (+{n_after-n_before:,})")
    print("=" * 60)
    print("\nLangkah berikutnya:")
    print("  1. python verify_dataset.py")
    print("  2. retrain Phase 2 dari best_phase1 -> simpan ke DIREKTORI BARU")


if __name__ == "__main__":
    main()
