# -*- coding: utf-8 -*-
from typing import Optional
"""
evaluate_whisper.py
====================
Evaluasi final model fine-tuned Whisper pada test set.
Menghitung WER, CER, dan MER per bahasa (id, ar, en, cs).

PENTING: Jalankan ini HANYA di akhir penelitian.
         Jangan gunakan test set untuk hyperparameter tuning.

Output:
  - Tabel WER/CER/MER per bahasa
  - Perbandingan baseline (zero-shot) vs fine-tuned
  - evaluation_results.json untuk laporan

Jalankan:
  # Evaluasi model fine-tuned vs baseline zero-shot
  python evaluate_whisper.py --model_dir ./checkpoints/best_phase2

  # Hanya fine-tuned (skip baseline)
  python evaluate_whisper.py --model_dir ./checkpoints/best_phase2 --skip_baseline
"""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import torch

HF_DATASET_DIR = "/experiment-storage/chaidir/ammar-willy-2026/Ammar/hf_dataset"
OUTPUT_DIR     = "/experiment-storage/chaidir/ammar-willy-2026/Ammar"
MODEL_NAME     = "openai/whisper-small"
SEED           = 777


# ─── NORMALISASI TEKS SEBELUM WER ────────────────────────────────────────────

def normalize_for_wer(text: str, lang: str) -> str:
    """
    Normalisasi teks sebelum menghitung WER.
    Mengikuti konvensi evaluasi Whisper resmi.
    """
    import re
    text = text.strip()
    # Lowercase untuk ID dan EN (bukan AR — karena tidak ada kapital)
    if lang in ["id", "en", "cs"]:
        text = text.lower()
    # Hapus tanda baca berlebih
    text = re.sub(r"[^\w\s\u0600-\u06FF]", " ", text)
    # Normalisasi whitespace
    text = " ".join(text.split())
    return text


# ─── EVALUATOR ────────────────────────────────────────────────────────────────

class WhisperEvaluator:
    def __init__(self, model_dir: str, device: str = "cuda",
                 cs_no_repeat_ngram: int = 0, cs_repetition_penalty: float = 1.0,
                 no_force_lang: bool = False):
        # Penjaga anti-loop OPSIONAL khusus jalur CS (default mati → perilaku lama).
        self.cs_no_repeat_ngram    = cs_no_repeat_ngram
        self.cs_repetition_penalty = cs_repetition_penalty
        # OPSIONAL: matikan forced language token (reproduksi kondisi eval tanpa forced-AR)
        self.no_force_lang         = no_force_lang
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        import evaluate, os

        print(f"  Loading model dari: {model_dir}")
        # Cek vocab.json — jika tidak ada (best_phaseX), load processor dari original
        if os.path.exists(os.path.join(model_dir, "vocab.json")):
            processor_source = model_dir
        else:
            processor_source = "openai/whisper-small"
            print(f"  (vocab tidak ditemukan di checkpoint — load processor dari {processor_source})")

        # Load komponen terpisah untuk hindari konflik processor_config.json
        from transformers import WhisperFeatureExtractor, WhisperTokenizer
        feature_extractor = WhisperFeatureExtractor.from_pretrained(processor_source)
        tokenizer_        = WhisperTokenizer.from_pretrained(processor_source)
        self.processor    = WhisperProcessor(feature_extractor=feature_extractor,
                                             tokenizer=tokenizer_)
        self.model = WhisperForConditionalGeneration.from_pretrained(model_dir)

        # KRITIS: clear forced_decoder_ids dari model config
        # agar tidak konflik dengan forced_decoder_ids di generate()
        self.model.config.forced_decoder_ids = None
        self.model.generation_config.forced_decoder_ids = None
        self.model.eval()
        self.model.to(device)
        self.device = device

        self.wer_metric = evaluate.load("wer")
        self.cer_metric = evaluate.load("cer")

    def transcribe_batch(self, audio_paths: list, lang: str) -> list:
        """
        Transkripsi batch audio.
        Fix AR: forced language + pad segmen pendek + no_repeat_ngram anti-halusinasi.
        """
        import librosa, numpy as np

        lang_token_map = {"id": "indonesian", "ar": "arabic", "en": "english", "cs": None}
        # Jika no_force_lang aktif → JANGAN paksa bahasa (biarkan auto-detect Whisper)
        whisper_lang = None if self.no_force_lang else lang_token_map.get(lang)

        if whisper_lang:
            forced_decoder_ids = self.processor.get_decoder_prompt_ids(
                language=whisper_lang, task="transcribe"
            )
        else:
            forced_decoder_ids = None

        results = []
        for path in audio_paths:
            try:
                waveform, _ = librosa.load(path, sr=16000, mono=True)
                dur = len(waveform) / 16000

                # Segmen < 2 detik: pad ke 2 detik
                # mencegah halusinasi di awal decoding (terutama AR)
                if dur < 2.0:
                    pad_len = int((2.0 - dur) * 16000)
                    waveform = np.concatenate([
                        waveform, np.zeros(pad_len, dtype=waveform.dtype)
                    ])

                inputs = self.processor.feature_extractor(
                    waveform, sampling_rate=16000,
                    return_tensors="pt",
                    padding="max_length",
                    truncation=True,
                ).input_features.to(self.device)

                generate_kwargs = dict(
                    forced_decoder_ids=forced_decoder_ids,
                    max_new_tokens=225,
                )
                # AR: no_repeat_ngram mencegah pengulangan token halusinasi
                if lang == "ar":
                    generate_kwargs["no_repeat_ngram_size"] = 3

                # CS: penjaga anti-loop OPSIONAL (aktif hanya bila flag di-set)
                if lang == "cs":
                    if self.cs_no_repeat_ngram > 0:
                        generate_kwargs["no_repeat_ngram_size"] = self.cs_no_repeat_ngram
                    if self.cs_repetition_penalty and self.cs_repetition_penalty != 1.0:
                        generate_kwargs["repetition_penalty"] = self.cs_repetition_penalty

                with torch.no_grad():
                    predicted_ids = self.model.generate(inputs, **generate_kwargs)

                transcript = self.processor.batch_decode(
                    predicted_ids, skip_special_tokens=True
                )[0]
                results.append(transcript)
            except Exception as e:
                print(f"    WARNING: Gagal transkripsi {path}: {e}")
                results.append("")

        return results

    def evaluate_split(self, records: list, lang_filter: Optional[str] = None) -> dict:
        """Evaluasi semua record, opsional filter per bahasa."""
        from tqdm import tqdm

        if lang_filter:
            records = [r for r in records if r["language"] == lang_filter]

        if not records:
            return {"wer": None, "mer": None, "cer": None, "n": 0}

        all_preds  = []
        all_labels = []

        batch_size = 4  # kecil untuk hemat VRAM saat inference
        lang = lang_filter or "cs"

        for i in tqdm(range(0, len(records), batch_size),
                      desc=f"  Evaluating {lang_filter or 'all'}"):
            batch    = records[i:i+batch_size]
            paths    = [r["audio"] for r in batch]
            refs     = [normalize_for_wer(r["text"], r["language"]) for r in batch]

            preds    = self.transcribe_batch(paths, lang)
            preds    = [normalize_for_wer(p, lang) for p in preds]

            all_preds.extend(preds)
            all_labels.extend(refs)

        # Filter pasangan kosong
        pairs = [(p, r) for p, r in zip(all_preds, all_labels) if r.strip()]
        if not pairs:
            return {"wer": None, "mer": None, "cer": None, "n": 0}

        preds_clean  = [p for p, _ in pairs]
        labels_clean = [r for _, r in pairs]

        wer = self.wer_metric.compute(predictions=preds_clean, references=labels_clean)
        cer = self.cer_metric.compute(predictions=preds_clean, references=labels_clean)

        # MER (Match Error Rate) via jiwer
        try:
            from jiwer import mer as _mer
            mer = _mer(labels_clean, preds_clean)
        except ImportError:
            mer = wer  # fallback: MER ≈ WER

        return {
            "wer": round(wer * 100, 2),
            "mer": round(mer * 100, 2),
            "cer": round(cer * 100, 2),
            "n":   len(pairs),
        }


# ─── LOAD TEST SET ────────────────────────────────────────────────────────────

def load_test_records(hf_dataset_dir: str) -> list:
    """Load test set dari disk."""
    dataset_dir = Path(hf_dataset_dir)

    full_path = dataset_dir / "full"
    if full_path.exists():
        from datasets import load_from_disk
        ds = load_from_disk(str(full_path))
        return [ds["test"][i] for i in range(len(ds["test"]))]
    else:
        jsonl_path = dataset_dir / "test.jsonl"
        records = []
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                records.append(json.loads(line))
        return records


# ─── PRINT TABEL ─────────────────────────────────────────────────────────────

def _compute_overall(results: dict, keys: list) -> dict:
    """Hitung rata-rata tertimbang WER/MER/CER dari beberapa bahasa."""
    total_n = sum(results.get(k, {}).get("n", 0) for k in keys)
    if total_n == 0:
        return {"wer": None, "mer": None, "cer": None, "n": 0}

    def wavg(metric):
        vals = [(results.get(k, {}).get(metric), results.get(k, {}).get("n", 0))
                for k in keys]
        valid = [(v, n) for v, n in vals if v is not None and n > 0]
        if not valid:
            return None
        return round(sum(v * n for v, n in valid) / sum(n for _, n in valid), 2)

    return {
        "wer": wavg("wer"),
        "mer": wavg("mer"),
        "cer": wavg("cer"),
        "n":   total_n,
    }


def print_comparison_table(baseline_results: dict, finetuned_results: dict):
    """Tampilkan tabel perbandingan lengkap sesuai proposal penelitian."""
    print("\n" + "=" * 70)
    print("HASIL EVALUASI FINAL — Whisper Small Fine-Tuned Trilingual ID-AR-EN")
    print("Semua metrik dalam % — lebih rendah = lebih baik")
    print("=" * 70)
    # ── Tabel WER ─────────────────────────────────────────────────────────────
    print(f"\n{'─'*70}")
    print(f"  WER (Word Error Rate) — lebih rendah = lebih baik")
    print(f"{'─'*70}")
    print(f"  {'Bahasa':<8} {'Baseline':>10} {'Fine-tuned':>11} {'Δ WER':>8} {'N':>7}")
    print(f"  {'─'*8} {'─'*10} {'─'*11} {'─'*8} {'─'*7}")
    for lang in ["id", "ar", "en", "cs"]:
        b = baseline_results.get(lang, {})
        f = finetuned_results.get(lang, {})
        b_wer = b.get("wer"); f_wer = f.get("wer"); n = f.get("n", 0)
        b_s = f"{b_wer:.1f}%" if b_wer is not None else "N/A"
        f_s = f"{f_wer:.1f}%" if f_wer is not None else "N/A"
        if b_wer is not None and f_wer is not None:
            delta = f_wer - b_wer
            d_s = f"{delta:+.1f}%"; ok = "✓" if delta < 0 else "✗"
        else:
            d_s = "N/A"; ok = ""
        print(f"  {lang.upper():<8} {b_s:>10} {f_s:>11} {d_s:>8} {n:>7,}  {ok}")

    # ── Tabel MER ─────────────────────────────────────────────────────────────
    print(f"\n{'─'*70}")
    print(f"  MER (Match Error Rate) — proporsi kata salah dari total kata")
    print(f"{'─'*70}")
    print(f"  {'Bahasa':<8} {'Baseline':>10} {'Fine-tuned':>11} {'Δ MER':>8}")
    print(f"  {'─'*8} {'─'*10} {'─'*11} {'─'*8}")
    for lang in ["id", "ar", "en", "cs"]:
        b = baseline_results.get(lang, {})
        f = finetuned_results.get(lang, {})
        b_mer = b.get("mer"); f_mer = f.get("mer")
        b_s = f"{b_mer:.1f}%" if b_mer is not None else "N/A"
        f_s = f"{f_mer:.1f}%" if f_mer is not None else "N/A"
        if b_mer is not None and f_mer is not None:
            delta = f_mer - b_mer
            d_s = f"{delta:+.1f}%"; ok = "✓" if delta < 0 else "✗"
        else:
            d_s = "N/A"; ok = ""
        print(f"  {lang.upper():<8} {b_s:>10} {f_s:>11} {d_s:>8}  {ok}")

    # ── Tabel CER ─────────────────────────────────────────────────────────────
    print(f"\n{'─'*70}")
    print(f"  CER (Character Error Rate) — penting untuk bahasa Arab")
    print(f"{'─'*70}")
    print(f"  {'Bahasa':<8} {'Baseline':>10} {'Fine-tuned':>11} {'Δ CER':>8}")
    print(f"  {'─'*8} {'─'*10} {'─'*11} {'─'*8}")
    for lang in ["id", "ar", "en", "cs"]:
        b = baseline_results.get(lang, {})
        f = finetuned_results.get(lang, {})
        b_cer = b.get("cer"); f_cer = f.get("cer")
        b_s = f"{b_cer:.1f}%" if b_cer is not None else "N/A"
        f_s = f"{f_cer:.1f}%" if f_cer is not None else "N/A"
        if b_cer is not None and f_cer is not None:
            delta = f_cer - b_cer
            d_s = f"{delta:+.1f}%"; ok = "✓" if delta < 0 else "✗"
        else:
            d_s = "N/A"; ok = ""
        print(f"  {lang.upper():<8} {b_s:>10} {f_s:>11} {d_s:>8}  {ok}")

    # ── WER: tambah baris OVERALL (rata-rata tertimbang semua bahasa) ──────────
    b_all = _compute_overall(baseline_results,  ["id", "ar", "en", "cs"])
    f_all = _compute_overall(finetuned_results, ["id", "ar", "en", "cs"])
    b_s = f"{b_all['wer']:.1f}%" if b_all["wer"] is not None else "N/A"
    f_s = f"{f_all['wer']:.1f}%" if f_all["wer"] is not None else "N/A"
    d_s, ok = ("N/A", "")
    if b_all["wer"] and f_all["wer"]:
        delta = f_all["wer"] - b_all["wer"]
        d_s = f"{delta:+.1f}%"; ok = "✓" if delta < 0 else "✗"
    print(f"  {'─'*8} {'─'*10} {'─'*11} {'─'*8} {'─'*7}")
    print(f"  {'OVERALL':<8} {b_s:>10} {f_s:>11} {d_s:>8} {f_all['n']:>7,}  {ok}")

    # ── Analisis komparatif: Monolingual vs Code-Switching ───────────────────
    print(f"\n{'─'*70}")
    print(f"  KOMPARATIF: Monolingual vs Code-Switching")
    print(f"{'─'*70}")
    print(f"  {'Segmen':<16} {'Baseline WER':>13} {'Fine-tuned WER':>15} {'Δ':>7} {'MER':>7} {'CER':>7}")
    print(f"  {'─'*16} {'─'*13} {'─'*15} {'─'*7} {'─'*7} {'─'*7}")

    b_mono = _compute_overall(baseline_results,  ["id", "ar", "en"])
    f_mono = _compute_overall(finetuned_results, ["id", "ar", "en"])
    b_cs   = _compute_overall(baseline_results,  ["cs"])
    f_cs   = _compute_overall(finetuned_results, ["cs"])

    for label, b_r, f_r in [
        ("Monolingual",    b_mono, f_mono),
        ("Code-Switching", b_cs,   f_cs),
    ]:
        b_w = f"{b_r['wer']:.1f}%" if b_r["wer"] is not None else "N/A"
        f_w = f"{f_r['wer']:.1f}%" if f_r["wer"] is not None else "N/A"
        f_m = f"{f_r['mer']:.1f}%" if f_r["mer"] is not None else "N/A"
        f_c = f"{f_r['cer']:.1f}%" if f_r["cer"] is not None else "N/A"
        if b_r["wer"] and f_r["wer"]:
            delta = f_r["wer"] - b_r["wer"]
            d_s = f"{delta:+.1f}%"; ok = "✓" if delta < 0 else "✗"
        else:
            d_s = "N/A"; ok = ""
        print(f"  {label:<16} {b_w:>13} {f_w:>15} {d_s:>6}{ok} {f_m:>7} {f_c:>7}")

    print(f"\n{'='*70}")
    print("  Target penelitian:")
    print("  WER monolingual (ID/AR/EN) : ≤ 20%  ← target ideal")
    print("  WER code-switching (CS)    : ≤ 30%  ← target minimal")
    print("  MER monolingual            : ≤ 25%")
    print("  CER bahasa Arab            : ≤ 15%  ← penting untuk skrip Arab")


# ─── MAIN ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Evaluasi Whisper fine-tuned")
    parser.add_argument("--model_dir", type=str, required=True,
                        help="Path ke model fine-tuned")
    parser.add_argument("--skip_baseline", action="store_true",
                        help="Skip evaluasi baseline (zero-shot)")
    parser.add_argument("--lang", type=str, default=None,
                        help="Evaluasi satu bahasa saja: id/ar/en/cs")
    parser.add_argument("--gpu", type=int, default=1,
                        help="GPU ID yang dipakai (default=1)")
    parser.add_argument("--cs_no_repeat_ngram", type=int, default=0,
                        help="Penjaga anti-loop jalur CS (mis. 3). Default 0 = mati (perilaku lama).")
    parser.add_argument("--cs_repetition_penalty", type=float, default=1.0,
                        help="Penalti repetisi jalur CS (mis. 1.1). Default 1.0 = mati.")
    parser.add_argument("--no_force_lang", action="store_true",
                        help="Matikan forced language token (auto-detect). Untuk uji "
                             "reproduksi kondisi eval lama tanpa forced-AR.")
    args = parser.parse_args()

    # Pilih GPU yang kosong — sama dengan train_whisper.py
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} (GPU {args.gpu})")

    # Load test set
    print("\nLoading test set...")
    test_records = load_test_records(HF_DATASET_DIR)
    print(f"  {len(test_records):,} test utterances")

    lang_dist = defaultdict(int)
    for r in test_records:
        lang_dist[r["language"]] += 1
    for lang, count in sorted(lang_dist.items()):
        print(f"  {lang.upper()}: {count:,}")

    results = {}

    # Evaluasi baseline (zero-shot Whisper Small)
    if not args.skip_baseline:
        print(f"\nEVALUASI BASELINE (zero-shot {MODEL_NAME})...")
        baseline_eval = WhisperEvaluator(MODEL_NAME, device,
                                         cs_no_repeat_ngram=args.cs_no_repeat_ngram,
                                         cs_repetition_penalty=args.cs_repetition_penalty,
                                         no_force_lang=args.no_force_lang)
        baseline_results = {}
        langs_to_eval = [args.lang] if args.lang else ["id", "ar", "en", "cs"]

        for lang in langs_to_eval:
            print(f"\n  [{lang.upper()}]")
            baseline_results[lang] = baseline_eval.evaluate_split(test_records, lang)
            if baseline_results[lang]["wer"] is not None:
                r = baseline_results[lang]
                print(f"    WER: {r['wer']:.2f}%  MER: {r.get('mer', 0):.2f}%  CER: {r['cer']:.2f}%  N: {r['n']:,}")

        results["baseline"] = baseline_results
        # Hapus model baseline dari GPU memory sebelum load fine-tuned
        del baseline_eval
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  GPU memory dibersihkan.")

    # Evaluasi model fine-tuned
    print(f"\nEVALUASI MODEL FINE-TUNED ({args.model_dir})...")
    finetuned_eval = WhisperEvaluator(args.model_dir, device,
                                      cs_no_repeat_ngram=args.cs_no_repeat_ngram,
                                      cs_repetition_penalty=args.cs_repetition_penalty,
                                      no_force_lang=args.no_force_lang)
    finetuned_results = {}
    langs_to_eval = [args.lang] if args.lang else ["id", "ar", "en", "cs"]

    for lang in langs_to_eval:
        print(f"\n  [{lang.upper()}]")
        finetuned_results[lang] = finetuned_eval.evaluate_split(test_records, lang)
        if finetuned_results[lang]["wer"] is not None:
                r = finetuned_results[lang]
                print(f"    WER: {r['wer']:.2f}%  MER: {r.get('mer', 0):.2f}%  CER: {r['cer']:.2f}%  N: {r['n']:,}")

    results["finetuned"] = finetuned_results

    # Tabel perbandingan
    if not args.skip_baseline:
        print_comparison_table(
            results.get("baseline", {}),
            results.get("finetuned", {}),
        )

    # ── Simpan JSON lengkap ──────────────────────────────────────────────────
    out_path = os.path.join(OUTPUT_DIR, "evaluation_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n✓ JSON disimpan: {out_path}")

    # ── Simpan tabel teks untuk laporan skripsi (bisa langsung dikopi) ───────
    import io, sys
    txt_path = os.path.join(OUTPUT_DIR, "evaluation_report.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("LAPORAN EVALUASI MODEL\n")
        f.write("Judul  : Fine-Tuning Whisper Small untuk ASR Trilingual ID-AR-EN\n")
        f.write("Metode : WER, MER, CER per bahasa + komparatif mono vs CS\n")
        f.write("=" * 70 + "\n\n")

        for model_key, res in results.items():
            label = "BASELINE (zero-shot)" if model_key == "baseline" else "FINE-TUNED"
            f.write(f"[{label}]\n")
            f.write(f"  {'Bahasa':<10} {'WER':>8} {'MER':>8} {'CER':>8} {'N':>8}\n")
            f.write(f"  {'─'*10} {'─'*8} {'─'*8} {'─'*8} {'─'*8}\n")
            for lang in ["id", "ar", "en", "cs"]:
                r = res.get(lang, {})
                wer = f"{r['wer']:.2f}%" if r.get("wer") is not None else "N/A"
                mer = f"{r.get('mer', 0):.2f}%" if r.get("mer") is not None else "N/A"
                cer = f"{r['cer']:.2f}%" if r.get("cer") is not None else "N/A"
                n   = r.get("n", 0)
                f.write(f"  {lang.upper():<10} {wer:>8} {mer:>8} {cer:>8} {n:>8,}\n")

            # Overall
            overall = _compute_overall(res, ["id", "ar", "en", "cs"])
            wer = f"{overall['wer']:.2f}%" if overall["wer"] else "N/A"
            mer = f"{overall.get('mer', 0):.2f}%" if overall.get("mer") else "N/A"
            cer = f"{overall['cer']:.2f}%" if overall.get("cer") else "N/A"
            f.write(f"  {'─'*10} {'─'*8} {'─'*8} {'─'*8} {'─'*8}\n")
            f.write(f"  {'OVERALL':<10} {wer:>8} {mer:>8} {cer:>8} {overall['n']:>8,}\n\n")

            # Mono vs CS (guard None saat hanya satu bahasa dievaluasi via --lang)
            mono = _compute_overall(res, ["id", "ar", "en"])
            cs   = _compute_overall(res, ["cs"])
            mono_w = f"{mono['wer']:.2f}%" if mono.get("wer") is not None else "N/A"
            cs_w   = f"{cs['wer']:.2f}%"   if cs.get("wer")   is not None else "N/A"
            f.write(f"  Monolingual avg WER: {mono_w} | CS WER: {cs_w}\n")
            f.write("\n")

    print(f"✓ Laporan teks disimpan: {txt_path}")
    print(f"  (Bisa langsung dikopi ke Word/LaTeX untuk laporan skripsi)")


if __name__ == "__main__":
    main()