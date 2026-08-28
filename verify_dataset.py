"""
verify_dataset.py
==================
Verifikasi integritas dataset setelah build_hf_dataset.py dijalankan.
Cek file audio yang hilang, teks kosong, dan distribusi durasi.

Jalankan SEBELUM training:
  python verify_dataset.py

Output:
  - Ringkasan per split
  - List file audio yang hilang (jika ada)
  - verify_report.txt untuk arsip

PERBAIKAN:
  - Bug #1: Hapus mekanisme sampling (step > 1) di verify_hf_dataset.
            Sebelumnya hanya membaca ~1/13 record TRAIN karena step=13,
            tapi result["total"] tetap membaca len(ds) → inkonsistensi header vs breakdown.
  - Bug #2: Tambah logging unique dataset_key agar dataset seperti cs_escwa
            yang memiliki nilai field berbeda bisa terdeteksi.
"""

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

OUTPUT_DIR = "/experiment-storage/chaidir/ammar-willy-2026/Ammar/hf_dataset"


def verify_jsonl(split_name: str, jsonl_path: str) -> dict:
    """Verifikasi satu file JSONL — membaca SEMUA baris."""
    result = {
        "total": 0,
        "missing_audio": [],
        "empty_text": [],
        "duration_dist": defaultdict(int),
        "lang_dist": defaultdict(int),
        "dataset_dist": defaultdict(int),
        "total_hours": 0.0,
        "unknown_dataset_keys": set(),
    }

    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            result["total"] += 1
            result["total_hours"] += rec.get("duration", 0) / 3600

            # Cek audio
            if not os.path.exists(rec.get("audio", "")):
                result["missing_audio"].append(rec.get("audio", ""))

            # Cek teks
            if not rec.get("text", "").strip():
                result["empty_text"].append(rec.get("audio", ""))

            # Distribusi durasi
            dur = rec.get("duration", 0)
            if dur < 5:
                result["duration_dist"]["<5s"] += 1
            elif dur < 10:
                result["duration_dist"]["5-10s"] += 1
            elif dur < 15:
                result["duration_dist"]["10-15s"] += 1
            elif dur < 20:
                result["duration_dist"]["15-20s"] += 1
            else:
                result["duration_dist"]["20s+"] += 1

            result["lang_dist"][rec.get("language", "?")] += 1

            # Perbaikan Bug #2: tangkap nilai dataset_key apa adanya
            ds_key = rec.get("dataset_key", "").strip()
            if ds_key:
                result["dataset_dist"][ds_key] += 1
            else:
                result["dataset_dist"]["<empty>"] += 1

    return result


def verify_hf_dataset(split_name: str, split_dir: str) -> dict:
    """
    Verifikasi HuggingFace Dataset dari disk.

    PERBAIKAN Bug #1:
      Dihapus mekanisme sampling (sample_size / step).
      Sebelumnya: step = max(1, len(ds) // 5000) → untuk TRAIN step=13,
      sehingga hanya ~5.024 dari 65.309 record yang dibaca, tapi
      result["total"] = len(ds) = 65.309 → header vs breakdown tidak konsisten.
      Sekarang: iterasi seluruh dataset menggunakan ds.iter(batch_size=500)
      agar efisien tanpa kehilangan akurasi.
    """
    try:
        from datasets import load_from_disk
        ds = load_from_disk(split_dir)

        result = {
            "total": len(ds),
            "missing_audio": [],
            "empty_text": [],
            "duration_dist": defaultdict(int),
            "lang_dist": defaultdict(int),
            "dataset_dist": defaultdict(int),
            "total_hours": 0.0,
            "unknown_dataset_keys": set(),
        }

        print(f"  Verifikasi {len(ds):,} records...", end=" ", flush=True)

        # --- PERBAIKAN Bug #1: iterasi penuh via batching ---
        for batch in ds.iter(batch_size=500):
            n = len(batch["audio"])
            for i in range(n):
                audio_path = batch["audio"][i] if isinstance(batch["audio"][i], str) \
                             else batch["audio"][i].get("path", "")
                text       = batch.get("text", [""] * n)[i] or ""
                duration   = batch.get("duration", [0] * n)[i] or 0
                language   = batch.get("language", ["?"] * n)[i] or "?"

                result["total_hours"] += duration / 3600

                if not os.path.exists(audio_path):
                    result["missing_audio"].append(audio_path)

                if not text.strip():
                    result["empty_text"].append(audio_path)

                dur = duration
                if dur < 5:
                    result["duration_dist"]["<5s"] += 1
                elif dur < 10:
                    result["duration_dist"]["5-10s"] += 1
                elif dur < 15:
                    result["duration_dist"]["10-15s"] += 1
                elif dur < 20:
                    result["duration_dist"]["15-20s"] += 1
                else:
                    result["duration_dist"]["20s+"] += 1

                result["lang_dist"][language] += 1

                # --- PERBAIKAN Bug #2: tangkap dataset_key apa adanya ---
                ds_key = (batch.get("dataset_key", [""] * n)[i] or "").strip()
                if ds_key:
                    result["dataset_dist"][ds_key] += 1
                else:
                    result["dataset_dist"]["<empty>"] += 1
                    result["unknown_dataset_keys"].add(audio_path)

        print("✓")
        return result

    except Exception as e:
        print(f"  Error loading HF dataset: {e}")
        return None


def print_result(split_name: str, result: dict, report_lines: list):
    """Tampilkan dan catat hasil verifikasi."""
    def log(msg=""):
        print(msg)
        report_lines.append(msg)

    log(f"\n{'─'*55}")
    log(f"  {split_name.upper()} — {result['total']:,} utterances | {result['total_hours']:.2f}h")
    log(f"{'─'*55}")

    # Jumlah record yang benar-benar diiterasi (dari distribusi)
    iterated = sum(result["lang_dist"].values())
    if iterated != result["total"]:
        log(f"  ⚠ Record diiterasi: {iterated:,} dari {result['total']:,} total")

    n_missing = len(result["missing_audio"])
    n_empty   = len(result["empty_text"])

    if n_missing == 0 and n_empty == 0:
        log("  ✓ Semua audio ditemukan, semua teks valid")
    else:
        if n_missing > 0:
            log(f"  ✗ {n_missing} file audio HILANG")
            for p in result["missing_audio"][:10]:
                log(f"    {p}")
            if n_missing > 10:
                log(f"    ... dan {n_missing - 10} lainnya")
        if n_empty > 0:
            log(f"  ✗ {n_empty} teks KOSONG")

    # Distribusi bahasa
    log("\n  Distribusi bahasa:")
    total = result["total"]
    for lang in ["id", "ar", "en", "cs"]:
        count = result["lang_dist"].get(lang, 0)
        if count:
            pct = count / total * 100
            bar = "█" * int(pct / 3)
            log(f"    {lang.upper()} {bar:<34} {count:>7,} ({pct:>5.1f}%)")

    # Distribusi durasi
    log("\n  Distribusi durasi:")
    for bucket in ["<5s", "5-10s", "10-15s", "15-20s", "20s+"]:
        count = result["duration_dist"].get(bucket, 0)
        if count:
            pct = count / total * 100
            log(f"    {bucket:<8} {count:>7,} ({pct:>5.1f}%)")

    # Dataset breakdown
    log("\n  Per dataset:")
    for ds_key, count in sorted(result["dataset_dist"].items()):
        pct = count / total * 100
        log(f"    {ds_key:<22} {count:>7,} ({pct:>5.1f}%)")

    # Peringatan dataset_key kosong (Bug #2 helper)
    if result.get("unknown_dataset_keys"):
        n_unk = len(result["unknown_dataset_keys"])
        log(f"\n  ⚠ {n_unk} record memiliki dataset_key kosong.")
        log(f"    Periksa field 'dataset_key' di build_hf_dataset.py.")
        for p in list(result["unknown_dataset_keys"])[:5]:
            log(f"    contoh: {p}")

    return n_missing, n_empty


def diagnose_dataset_keys(split_dir: str, split_name: str):
    """
    Helper diagnosis Bug #2: cetak semua nilai unik dataset_key
    beserta jumlahnya agar dataset yang salah nama mudah diidentifikasi.
    """
    try:
        from datasets import load_from_disk
        ds = load_from_disk(split_dir)
        if "dataset_key" not in ds.column_names:
            print(f"  ⚠ [{split_name}] Kolom 'dataset_key' tidak ditemukan!")
            return
        from collections import Counter
        counter = Counter(ds["dataset_key"])
        print(f"\n  [{split_name}] Semua nilai unik 'dataset_key':")
        for k, v in sorted(counter.items(), key=lambda x: -x[1]):
            print(f"    {str(k):<25} {v:>7,}")
    except Exception as e:
        print(f"  Error diagnosa dataset_key: {e}")


def main():
    output_dir = Path(OUTPUT_DIR)
    report_lines = [
        "VERIFY REPORT — Trilingual ASR Dataset",
        "=" * 55,
        f"Output dir: {OUTPUT_DIR}",
    ]

    print("=" * 55)
    print("VERIFIKASI DATASET")
    print("=" * 55)

    # --- Diagnosis awal dataset_key (bantu deteksi Bug #2) ---
    print("\n[DIAGNOSIS] Nilai unik dataset_key per split:")
    for split_name in ["train", "dev", "test"]:
        hf_path = output_dir / split_name
        if hf_path.exists():
            diagnose_dataset_keys(str(hf_path), split_name)

    print()

    total_missing = 0
    total_empty   = 0

    for split_name in ["train", "dev", "test"]:
        hf_path    = output_dir / split_name
        jsonl_path = output_dir / f"{split_name}.jsonl"

        if hf_path.exists():
            print(f"\n[{split_name}] Membaca dari HF Dataset...")
            result = verify_hf_dataset(split_name, str(hf_path))
        elif jsonl_path.exists():
            print(f"\n[{split_name}] Membaca dari JSONL...")
            result = verify_jsonl(split_name, str(jsonl_path))
        else:
            print(f"\n[{split_name}] TIDAK DITEMUKAN di {output_dir}")
            print(f"  Jalankan build_hf_dataset.py terlebih dahulu.")
            continue

        if result:
            n_m, n_e = print_result(split_name, result, report_lines)
            total_missing += n_m
            total_empty   += n_e

    # Kesimpulan akhir
    print("\n" + "=" * 55)
    if total_missing == 0 and total_empty == 0:
        print("✓ DATASET SIAP — tidak ada error ditemukan.")
        print("  Langkah berikutnya: python train_whisper.py")
        report_lines.append("\nHASIL: PASS — Dataset siap untuk training.")
    else:
        print(f"✗ DITEMUKAN MASALAH:")
        print(f"  {total_missing} file audio hilang")
        print(f"  {total_empty} teks kosong")
        print("  Perbaiki masalah di atas sebelum training.")
        report_lines.append(
            f"\nHASIL: FAIL — {total_missing} audio hilang, {total_empty} teks kosong."
        )

    # Simpan report
    report_path = output_dir / "verify_report.txt"
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
    print(f"\n  Report disimpan: {report_path}")


if __name__ == "__main__":
    main()