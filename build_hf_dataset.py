"""
build_hf_dataset.py
====================
Konversi balanced manifests (format JSON teman) → HuggingFace Dataset
untuk fine-tuning Whisper Small trilingual ID-AR-EN.

Alur kerja:
  1. Baca semua *_manifest.json dari folder balanced/
  2. Bersihkan teks per dataset (sindodsc, dll)
  3. Tangani cs_escwa yang dev-nya hanya 9 utterances
  4. Gabungkan semua split train/dev/test
  5. Simpan sebagai HuggingFace Dataset ke disk

Output:
  hf_dataset/
    train/   → dipakai Seq2SeqTrainer
    dev/     → untuk evaluasi per-epoch
    test/    → JANGAN disentuh sampai evaluasi final

Jalankan:
  python build_hf_dataset.py

Author  : Ammar Qurthuby (adaptasi pipeline)
Seed    : 777 (konsisten dengan preprocessing)
"""

import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

# ─── KONFIGURASI — SESUAIKAN JIKA PERLU ─────────────────────────────────────
MANIFEST_DIR = "/experiment-storage/chaidir/ammar-willy-2026/dataset/processed/manifests/balanced"
OUTPUT_DIR   = "/experiment-storage/chaidir/ammar-willy-2026/Ammar/hf_dataset"
SEED         = 777

# Root untuk resolusi path relatif di manifest.
# wav_path di manifest: ./dataset/processed/ar/clartts/xxx.wav
# akan menjadi       : /experiment-storage/.../dataset/processed/ar/clartts/xxx.wav
WAV_ROOT = "/experiment-storage/chaidir/ammar-willy-2026"


def resolve_wav_path(wav_path: str) -> str:
    """Ubah wav_path relatif di manifest menjadi path absolut."""
    if os.path.isabs(wav_path):
        return wav_path
    # Buang './' di awal jika ada, lalu gabung dengan WAV_ROOT
    clean = wav_path.lstrip("./").lstrip("/")
    return os.path.join(WAV_ROOT, clean)


# Pemetaan dataset_key → kode bahasa ISO untuk Whisper
# Whisper menggunakan kode ini untuk token bahasa (<|id|>, <|ar|>, <|en|>)
LANG_MAP = {
    "id_cv":          "id",
    "id_fleurs":      "id",
    "id_titml":       "id",
    "id_indocsc":     "id",
    "id_sindodsc":    "id",
    "ar_cv":          "ar",
    "ar_fleurs":      "ar",
    "ar_clartts":     "ar",
    "en_librispeech": "en",
    "en_fleurs":      "en",
    "en_cv_spon":     "en",
    "cs_escwa":       "cs",
    "cs_hari":        "cs",
    "cs_homostoria":  "cs",
}

# Dataset yang perlu pembersihan teks khusus
NEEDS_TEXT_CLEANING = {
    "id_sindodsc",  # ada timestamp [0.0,3.5] dan speaker tag
}

# ─── UTILITAS PEMBERSIHAN TEKS ────────────────────────────────────────────────

# Pattern untuk strip timestamp [start,end] dan speaker label di sindodsc
_SINDODSC_PATTERN = re.compile(
    r'\[\s*[\d.]+\s*,\s*[\d.]+\s*\]\s*'  # [0.0,3.5]
    r'(?:\S+\s+\S+\s*)?'                  # SPK01 F (opsional)
)

def clean_text(text: str, dataset_key: str) -> str:
    """
    Bersihkan teks transkripsi per dataset.

    - id_sindodsc : buang timestamp dan speaker label
    - semua       : strip whitespace, normalisasi spasi ganda
    - TIDAK lowercase EN — Whisper butuh mixed-case untuk EN
    """
    if dataset_key == "id_sindodsc":
        # Buang semua [start,end] SPK00 G prefix
        text = _SINDODSC_PATTERN.sub("", text)

    # Normalisasi whitespace
    text = " ".join(text.split())
    return text.strip()


def is_valid_record(record: dict, dataset_key: str) -> bool:
    """Validasi record sebelum dimasukkan ke dataset."""
    text = record.get("text", "").strip()
    wav  = record.get("wav_path", "")
    dur  = record.get("duration", 0.0)

    if not text or len(text) < 2:
        return False
    if not wav:
        return False
    if dur <= 0:
        return False
    # Whisper hanya bisa handle ≤30 detik; pipeline preprocessing sudah filter ini
    # tapi double-check untuk keamanan
    if dur > 30.5:
        return False
    return True


# ─── PEMBACA MANIFEST ────────────────────────────────────────────────────────

def load_manifest(manifest_path: str) -> dict:
    """Baca satu file *_manifest.json."""
    with open(manifest_path, encoding="utf-8") as f:
        return json.load(f)


def manifest_to_records(manifest: dict, split: str) -> list:
    """
    Konversi satu split dari manifest ke list of records siap HuggingFace.

    Format output per record:
      {
        "audio":       str  — path absolut ke file .wav,
        "text":        str  — transkripsi bersih,
        "language":    str  — "id" / "ar" / "en" / "cs",
        "dataset_key": str  — e.g. "id_cv" untuk tracking,
        "duration":    float
      }
    """
    dataset_key = manifest.get("dataset_key", "unknown")
    lang        = LANG_MAP.get(dataset_key, "id")
    raw_records = manifest.get(split, [])

    out = []
    skipped = 0

    for rec in raw_records:
        if not is_valid_record(rec, dataset_key):
            skipped += 1
            continue

        text = clean_text(rec["text"], dataset_key)
        if not text:
            skipped += 1
            continue

        out.append({
            "audio":       resolve_wav_path(rec["wav_path"]),
            "text":        text,
            "language":    lang,
            "dataset_key": dataset_key,
            "duration":    round(rec.get("duration", 0.0), 3),
        })

    if skipped:
        print(f"    [{dataset_key}/{split}] {skipped} record dilewati (teks kosong / durasi 0)")

    return out


# ─── LOGIKA KHUSUS CS_ESCWA ──────────────────────────────────────────────────

def fix_escwa_split(escwa_manifest: dict) -> tuple:
    """
    cs_escwa memiliki dev hanya 9 utterances (fallback 1 speaker).
    Solusi: pindahkan 9 utt itu ke train. Dev CS pakai cs_hari + cs_homostoria.

    Returns: (train_records, dev_records_EMPTY, test_records)
    """
    train = manifest_to_records(escwa_manifest, "train")
    dev   = manifest_to_records(escwa_manifest, "dev")    # hanya 9 utt
    test  = manifest_to_records(escwa_manifest, "test")

    n_moved = len(dev)
    train  += dev   # pindahkan 9 utt ke train
    dev_empty = []  # dev dikosongkan, akan diisi dari hari+homostoria

    if n_moved:
        print(f"    [cs_escwa] {n_moved} utt dari dev dipindahkan ke train (1-speaker fallback)")

    return train, dev_empty, test


# ─── PIPELINE UTAMA ──────────────────────────────────────────────────────────

def build_splits(manifest_dir: str) -> tuple:
    """
    Baca semua manifest dan bangun tiga split gabungan.

    Returns: (all_train, all_dev, all_test) — list of dicts
    """
    manifest_dir = Path(manifest_dir)
    manifest_files = sorted(manifest_dir.glob("*_manifest.json"))

    if not manifest_files:
        print(f"ERROR: Tidak ada *_manifest.json di {manifest_dir}")
        sys.exit(1)

    print(f"\nDitemukan {len(manifest_files)} manifest files:")
    for mf in manifest_files:
        print(f"  {mf.name}")

    all_train, all_dev, all_test = [], [], []

    # Statistik per bahasa
    stats = defaultdict(lambda: {"train": 0, "dev": 0, "test": 0,
                                  "train_h": 0.0, "dev_h": 0.0, "test_h": 0.0})

    for mf_path in manifest_files:
        manifest    = load_manifest(str(mf_path))
        dataset_key = manifest.get("dataset_key", mf_path.stem.replace("_manifest", ""))
        lang        = LANG_MAP.get(dataset_key, "?")

        print(f"\n  [{dataset_key}] lang={lang}")

        # Tangani cs_escwa secara khusus
        if dataset_key == "cs_escwa":
            train, dev, test = fix_escwa_split(manifest)
        else:
            train = manifest_to_records(manifest, "train")
            dev   = manifest_to_records(manifest, "dev")
            test  = manifest_to_records(manifest, "test")

        all_train += train
        all_dev   += dev
        all_test  += test

        # Catat statistik
        for split_name, recs in [("train", train), ("dev", dev), ("test", test)]:
            stats[lang][split_name]         += len(recs)
            stats[lang][f"{split_name}_h"]  += sum(r["duration"] for r in recs) / 3600

        print(f"    train={len(train):,}  dev={len(dev):,}  test={len(test):,}")

    return all_train, all_dev, all_test, stats


def print_summary(all_train, all_dev, all_test, stats):
    """Tampilkan ringkasan dataset yang akan disimpan."""
    print("\n" + "=" * 65)
    print("RINGKASAN DATASET")
    print("=" * 65)

    total_train_h = sum(r["duration"] for r in all_train) / 3600
    total_dev_h   = sum(r["duration"] for r in all_dev)   / 3600
    total_test_h  = sum(r["duration"] for r in all_test)  / 3600

    print(f"\n{'Bahasa':<8} {'Train (utt/h)':>18} {'Dev (utt/h)':>16} {'Test (utt/h)':>16}")
    print("-" * 65)

    for lang in ["id", "ar", "en", "cs"]:
        s = stats[lang]
        print(f"{lang.upper():<8} "
              f"{s['train']:>7,} / {s['train_h']:>5.1f}h   "
              f"{s['dev']:>6,} / {s['dev_h']:>5.1f}h   "
              f"{s['test']:>6,} / {s['test_h']:>5.1f}h")

    print("-" * 65)
    print(f"{'TOTAL':<8} "
          f"{len(all_train):>7,} / {total_train_h:>5.1f}h   "
          f"{len(all_dev):>6,} / {total_dev_h:>5.1f}h   "
          f"{len(all_test):>6,} / {total_test_h:>5.1f}h")
    print("=" * 65)

    # Cek distribusi bahasa di training set
    lang_count = defaultdict(int)
    for r in all_train:
        lang_count[r["language"]] += 1
    total = len(all_train)
    print("\nDistribusi bahasa di TRAIN set:")
    for lang, count in sorted(lang_count.items()):
        pct = count / total * 100
        print(f"  {lang.upper()}: {count:,} ({pct:.1f}%)")


def save_as_hf_dataset(all_train, all_dev, all_test, output_dir: str):
    """
    Simpan ke disk sebagai HuggingFace DatasetDict.
    Menggunakan datasets.Dataset.from_list() + save_to_disk().
    """
    try:
        from datasets import Dataset, DatasetDict
    except ImportError:
        print("\nERROR: Library 'datasets' tidak terinstall.")
        print("Jalankan: pip install datasets")
        sys.exit(1)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nMenyimpan ke: {output_dir}")

    splits = {
        "train": all_train,
        "dev":   all_dev,
        "test":  all_test,
    }

    for split_name, records in splits.items():
        split_dir = output_dir / split_name
        print(f"  Menyimpan {split_name} ({len(records):,} records)...", end=" ", flush=True)

        ds = Dataset.from_list(records)
        ds.save_to_disk(str(split_dir))
        print("✓")

    # Simpan juga DatasetDict untuk kemudahan loading
    print("  Menyimpan DatasetDict...", end=" ", flush=True)
    dataset_dict = DatasetDict({
        "train": Dataset.from_list(all_train),
        "dev":   Dataset.from_list(all_dev),
        "test":  Dataset.from_list(all_test),
    })
    dataset_dict.save_to_disk(str(output_dir / "full"))
    print("✓")

    print(f"\nSelesai. Load dengan:")
    print(f"  from datasets import load_from_disk")
    print(f"  ds = load_from_disk('{output_dir}/full')")
    print(f"  train_ds = ds['train']")


def save_as_json_fallback(all_train, all_dev, all_test, output_dir: str):
    """
    Fallback: simpan sebagai JSONL jika 'datasets' library tidak tersedia.
    Bisa dipakai langsung oleh training script custom.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for split_name, records in [("train", all_train), ("dev", all_dev), ("test", all_test)]:
        out_path = output_dir / f"{split_name}.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"  Saved {split_name}.jsonl ({len(records):,} records) → {out_path}")


# ─── VERIFIKASI CEPAT ────────────────────────────────────────────────────────

def spot_check(all_train, all_dev, all_test, n: int = 3):
    """Tampilkan beberapa sampel untuk verifikasi manual."""
    import random
    random.seed(SEED)

    print("\n" + "=" * 65)
    print(f"SPOT CHECK — {n} sampel acak per split")
    print("=" * 65)

    for split_name, records in [("TRAIN", all_train), ("DEV", all_dev), ("TEST", all_test)]:
        print(f"\n[{split_name}]")
        samples = random.sample(records, min(n, len(records)))
        for i, rec in enumerate(samples, 1):
            wav_exists = os.path.exists(rec["audio"])
            status = "✓" if wav_exists else "✗ FILE TIDAK ADA"
            text_preview = rec["text"][:80] + ("..." if len(rec["text"]) > 80 else "")
            print(f"  {i}. [{rec['language'].upper()}] [{rec['dataset_key']}] {status}")
            print(f"     Text : {text_preview}")
            print(f"     Audio: {rec['audio']}")
            print(f"     Dur  : {rec['duration']:.2f}s")


# ─── ENTRY POINT ─────────────────────────────────────────────────────────────

def main():
    print("=" * 65)
    print("BUILD HF DATASET — Trilingual ASR ID-AR-EN")
    print("=" * 65)
    print(f"  Manifest dir : {MANIFEST_DIR}")
    print(f"  Output dir   : {OUTPUT_DIR}")

    # 1. Bangun semua split
    print("\nSTEP 1: Membaca dan memproses manifest...")
    all_train, all_dev, all_test, stats = build_splits(MANIFEST_DIR)

    # 2. Tampilkan ringkasan
    print_summary(all_train, all_dev, all_test, stats)

    # 3. Spot check
    spot_check(all_train, all_dev, all_test, n=2)

    # 4. Simpan
    print("\nSTEP 2: Menyimpan dataset...")
    try:
        save_as_hf_dataset(all_train, all_dev, all_test, OUTPUT_DIR)
    except ImportError:
        print("  'datasets' tidak ada, fallback ke JSONL...")
        save_as_json_fallback(all_train, all_dev, all_test, OUTPUT_DIR)

    print("\n✓ Pipeline selesai.")
    print(f"  Dataset tersimpan di: {OUTPUT_DIR}")
    print("\nLangkah berikutnya:")
    print("  python verify_dataset.py   ← cek integritas audio")
    print("  python train_whisper.py    ← mulai fine-tuning")


if __name__ == "__main__":
    main()
