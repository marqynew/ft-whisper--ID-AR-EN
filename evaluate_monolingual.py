# -*- coding: utf-8 -*-
"""
evaluate_monolingual.py
========================
Evaluasi model monolingual dan buat tabel perbandingan lengkap
terhadap baseline zero-shot dan model trilingual.

Evaluasi per model:
  - Monolingual ID → hanya test_id  (2.848 utterances)
  - Monolingual AR → hanya test_ar  (3.015 utterances)
  - Monolingual EN → hanya test_en  (1.149 utterances)

Metrik: WER, MER, CER (identik dengan eksperimen trilingual)

Output:
  results/monolingual_results.json       ← hasil per model
  results/full_comparison_table.txt      ← tabel lengkap untuk BAB 4
  results/full_comparison_table.json     ← tabel dalam format JSON

Jalankan:
  # Evaluasi satu bahasa
  python3 evaluate_monolingual.py --lang id --gpu 2
  python3 evaluate_monolingual.py --lang ar --gpu 2
  python3 evaluate_monolingual.py --lang en --gpu 2

  # Setelah semua selesai, generate tabel perbandingan
  python3 evaluate_monolingual.py --compare_only
"""

# ── EARLY GPU SETUP ───────────────────────────────────────────────────────────
# HARUS dilakukan sebelum import torch/transformers
# agar CUDA_VISIBLE_DEVICES efektif sebelum CUDA diinisialisasi
import os, sys
_gpu_id = 3  # default
for i, arg in enumerate(sys.argv):
    if arg == "--gpu" and i + 1 < len(sys.argv):
        try:
            _gpu_id = int(sys.argv[i + 1])
        except ValueError:
            pass
os.environ["CUDA_VISIBLE_DEVICES"] = str(_gpu_id)
# ─────────────────────────────────────────────────────────────────────────────

import argparse
import json
import os
from pathlib import Path
from typing import Optional

import librosa
import numpy as np
import torch
from tqdm import tqdm
from transformers import (WhisperFeatureExtractor, WhisperForConditionalGeneration,
                           WhisperProcessor, WhisperTokenizer)

# ─── KONFIGURASI ─────────────────────────────────────────────────────────────
BASE_DIR   = "/experiment-storage/chaidir/ammar-willy-2026/Ammar"
HF_DATASET = f"{BASE_DIR}/hf_dataset/full"
BASE_MODEL = "openai/whisper-small"

# Direktori model monolingual (output dari train_monolingual.py)
MONO_BEST = {
    "id": f"{BASE_DIR}/checkpoints/monolingual/id/best",
    "ar": f"{BASE_DIR}/checkpoints/monolingual/ar/best",
    "en": f"{BASE_DIR}/checkpoints/monolingual/en/best",
}

# Direktori model trilingual yang sudah ada
TRILINGUAL_MODELS = {
    "phase1": f"{BASE_DIR}/checkpoints/best_phase1",
    "phase2": f"{BASE_DIR}/checkpoints/best_phase2",
}

# Direktori output hasil evaluasi
RESULTS_DIR = f"{BASE_DIR}/results"

# Hasil evaluasi trilingual yang sudah ada (dari eksperimen sebelumnya)
# Diisi manual dari evaluation_report.txt yang sudah ada
EXISTING_RESULTS = {
    "baseline": {
        "id": {"wer": 23.79, "mer": 22.86, "cer": 7.67,  "n": 2848},
        "ar": {"wer": 38.28, "mer": 37.46, "cer": 12.87, "n": 3015},
        "en": {"wer": 7.61,  "mer": 7.45,  "cer": 2.98,  "n": 1149},
        "cs": {"wer": 211.33,"mer": 98.32, "cer": 141.48,"n": 1154},
    },
    "trilingual_phase2": {
        "id": {"wer": 11.68, "mer": 11.51, "cer": 3.61,  "n": 2848},
        "ar": {"wer": 22.54, "mer": 21.90, "cer": 7.51,  "n": 3015},
        "en": {"wer": 4.23,  "mer": 4.20,  "cer": 1.95,  "n": 1149},
        "cs": {"wer": 38.07, "mer": 35.01, "cer": 20.69, "n": 1154},
    },
}

LANG_NAME = {"id": "Indonesia", "ar": "Arab", "en": "Inggris"}
LANG_FORCED = {"id": "indonesian", "ar": "arabic", "en": "english"}


# ─── GPU SETUP ────────────────────────────────────────────────────────────────

def setup_gpu(gpu_id: int) -> str:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    if not torch.cuda.is_available():
        print(f"WARNING: GPU {gpu_id} tidak tersedia. Evaluasi di CPU.")
        return "cpu"
    print(f"  GPU: GPU {gpu_id} — {torch.cuda.get_device_name(0)}")
    return "cuda"


# ─── MODEL LOADER ─────────────────────────────────────────────────────────────

class WhisperEvaluator:
    """Wrapper evaluasi Whisper yang konsisten dengan eksperimen trilingual."""

    def __init__(self, model_dir: str, device: str):
        print(f"  Loading model dari: {model_dir}")

        # Load processor dari BASE_MODEL (vocab mungkin tidak ada di checkpoint)
        if os.path.exists(os.path.join(model_dir, "vocab.json")):
            proc_source = model_dir
        else:
            proc_source = BASE_MODEL
            print(f"  (vocab tidak ada di checkpoint → load processor dari {BASE_MODEL})")

        fe            = WhisperFeatureExtractor.from_pretrained(proc_source)
        tok           = WhisperTokenizer.from_pretrained(proc_source)
        self.processor = WhisperProcessor(feature_extractor=fe, tokenizer=tok)
        self.model     = WhisperForConditionalGeneration.from_pretrained(model_dir)

        # Clear forced_decoder_ids agar tidak konflik dengan generate()
        self.model.config.forced_decoder_ids           = None
        self.model.generation_config.forced_decoder_ids = None

        self.model.eval()
        self.model.to(device)
        self.device = device

        vram = torch.cuda.memory_allocated(0)/1e9 if torch.cuda.is_available() else 0
        print(f"  Model siap | VRAM: {vram:.1f}GB")

    def transcribe(self, audio_path: str, lang: str) -> str:
        """
        Transkripsi satu file audio.
        Metode identik dengan evaluate_whisper.py (eksperimen trilingual).
        """
        try:
            wav, _ = librosa.load(audio_path, sr=16000, mono=True)
            dur    = len(wav) / 16000

            # Pad segmen <2 detik — identik dengan evaluasi trilingual
            if dur < 2.0:
                pad = int((2.0 - dur) * 16000)
                wav = np.concatenate([wav, np.zeros(pad, dtype=wav.dtype)])

            inputs = self.processor.feature_extractor(
                wav, sampling_rate=16000,
                return_tensors="pt", padding="max_length", truncation=True,
            ).input_features.to(self.device)

            # Force language token — identik dengan evaluasi per bahasa trilingual
            forced_ids = self.processor.get_decoder_prompt_ids(
                language=LANG_FORCED[lang], task="transcribe"
            )

            gen_kwargs = dict(
                forced_decoder_ids=forced_ids,
                max_new_tokens=225,
                num_beams=5,
                no_repeat_ngram_size=3 if lang == "ar" else 0,
            )

            with torch.no_grad():
                ids = self.model.generate(inputs, **gen_kwargs)

            return self.processor.batch_decode(ids, skip_special_tokens=True)[0].strip()

        except Exception as e:
            return ""

    def evaluate(self, records: list, lang: str) -> dict:
        """
        Evaluasi pada list records, return WER/MER/CER.
        Metode normalisasi identik dengan evaluate_whisper.py.
        """
        import re

        def normalize(text: str, lang: str) -> str:
            text = text.strip()
            if lang in ["id", "en"]:
                text = text.lower()
            text = re.sub(r"[^\w\s\u0600-\u06FF]", " ", text)
            return " ".join(text.split())

        try:
            import evaluate as hf_eval
            wer_metric = hf_eval.load("wer")
            cer_metric = hf_eval.load("cer")
            _has_eval  = True
        except Exception:
            _has_eval = False

        all_preds, all_refs = [], []
        batch_size = 4

        for i in tqdm(range(0, len(records), batch_size),
                      desc=f"  Evaluating {lang.upper()}"):
            batch = records[i:i+batch_size]
            for rec in batch:
                hyp = self.transcribe(rec["audio"], lang)
                ref = normalize(rec["text"], lang)
                hyp = normalize(hyp, lang)
                if ref.strip():
                    all_preds.append(hyp)
                    all_refs.append(ref)

        if not all_preds:
            return {"wer": None, "mer": None, "cer": None, "n": 0}

        if _has_eval:
            wer = wer_metric.compute(predictions=all_preds, references=all_refs)
            cer = cer_metric.compute(predictions=all_preds, references=all_refs)
            if isinstance(wer, dict): wer = wer["wer"]
            if isinstance(cer, dict): cer = cer["cer"]
        else:
            from jiwer import wer as _wer, cer as _cer
            wer = _wer(all_refs, all_preds)
            cer = _cer(all_refs, all_preds)

        try:
            from jiwer import mer as _mer
            mer = _mer(all_refs, all_preds)
        except ImportError:
            mer = wer

        return {
            "wer": round(wer * 100, 2),
            "mer": round(mer * 100, 2),
            "cer": round(cer * 100, 2),
            "n":   len(all_preds),
        }


# ─── LOAD TEST SET ────────────────────────────────────────────────────────────

def load_test_by_lang(hf_dataset_path: str, lang: str) -> list:
    """Load test set hanya untuk satu bahasa."""
    from datasets import load_from_disk
    print(f"  Loading test set [{lang.upper()}]...", end=" ", flush=True)
    ds   = load_from_disk(hf_dataset_path)
    recs = [ds["test"][i] for i in range(len(ds["test"]))
            if ds["test"][i]["language"] == lang]
    print(f"✓ {len(recs):,} utterances")
    return recs


# ─── SAVE RESULTS ────────────────────────────────────────────────────────────

def save_result(lang: str, result: dict):
    """Simpan hasil evaluasi satu bahasa ke file JSON."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, f"monolingual_{lang}_result.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"lang": lang, "model": "monolingual", **result}, f, indent=2)
    print(f"  Hasil disimpan: {out_path}")


def load_mono_results() -> dict:
    """Load semua hasil evaluasi monolingual yang sudah tersimpan."""
    results = {}
    for lang in ["id", "ar", "en"]:
        path = os.path.join(RESULTS_DIR, f"monolingual_{lang}_result.json")
        if os.path.exists(path):
            with open(path) as f:
                results[lang] = json.load(f)
    return results


# ─── COMPARISON TABLE ─────────────────────────────────────────────────────────

def generate_comparison_table(mono_results: dict):
    """
    Generate tabel perbandingan lengkap:
    Baseline | Monolingual | Trilingual Phase 2
    untuk setiap bahasa.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)

    lines = []
    def log(s=""): lines.append(s); print(s)

    log("="*75)
    log("TABEL PERBANDINGAN LENGKAP — WER (%) SEMUA MODEL")
    log("="*75)
    log("Catatan:")
    log("  - Monolingual: evaluasi HANYA pada test set bahasa sendiri")
    log("  - Trilingual : evaluasi pada test set masing-masing bahasa")
    log("  - CS         : hanya tersedia untuk model trilingual")
    log("  - '—'        : tidak dievaluasi (tidak relevan)")
    log()

    # ── Tabel 1: WER ───────────────────────────────────────────────────────────
    log("─"*75)
    log("  TABLE 1: WORD ERROR RATE (WER %)")
    log("─"*75)
    log(f"  {'Model':<30} {'ID':>8} {'AR':>8} {'EN':>8} {'CS':>10}")
    log(f"  {'─'*30} {'─'*8} {'─'*8} {'─'*8} {'─'*10}")

    # Baseline
    b = EXISTING_RESULTS["baseline"]
    log(f"  {'Baseline (zero-shot)':<30} "
        f"{b['id']['wer']:>8.2f} {b['ar']['wer']:>8.2f} "
        f"{b['en']['wer']:>8.2f} {b['cs']['wer']:>10.2f}")

    # Monolingual
    for lang in ["id", "ar", "en"]:
        r = mono_results.get(lang)
        row = [f"  {'Monolingual '+LANG_NAME[lang]:<30}"]
        for col_lang in ["id", "ar", "en"]:
            if col_lang == lang and r:
                row.append(f"{r['wer']:>8.2f}")
            else:
                row.append(f"{'—':>8}")
        row.append(f"{'—':>10}")
        log("".join(row))

    # Trilingual Phase 2
    t = EXISTING_RESULTS["trilingual_phase2"]
    log(f"  {'Trilingual Phase 2 (ours)':<30} "
        f"{t['id']['wer']:>8.2f} {t['ar']['wer']:>8.2f} "
        f"{t['en']['wer']:>8.2f} {t['cs']['wer']:>10.2f}")
    log()

    # ── Tabel 2: MER ───────────────────────────────────────────────────────────
    log("─"*75)
    log("  TABLE 2: MATCH ERROR RATE (MER %)")
    log("─"*75)
    log(f"  {'Model':<30} {'ID':>8} {'AR':>8} {'EN':>8} {'CS':>10}")
    log(f"  {'─'*30} {'─'*8} {'─'*8} {'─'*8} {'─'*10}")

    b = EXISTING_RESULTS["baseline"]
    log(f"  {'Baseline (zero-shot)':<30} "
        f"{b['id']['mer']:>8.2f} {b['ar']['mer']:>8.2f} "
        f"{b['en']['mer']:>8.2f} {b['cs']['mer']:>10.2f}")

    for lang in ["id", "ar", "en"]:
        r = mono_results.get(lang)
        row = [f"  {'Monolingual '+LANG_NAME[lang]:<30}"]
        for col_lang in ["id", "ar", "en"]:
            if col_lang == lang and r:
                row.append(f"{r['mer']:>8.2f}")
            else:
                row.append(f"{'—':>8}")
        row.append(f"{'—':>10}")
        log("".join(row))

    t = EXISTING_RESULTS["trilingual_phase2"]
    log(f"  {'Trilingual Phase 2 (ours)':<30} "
        f"{t['id']['mer']:>8.2f} {t['ar']['mer']:>8.2f} "
        f"{t['en']['mer']:>8.2f} {t['cs']['mer']:>10.2f}")
    log()

    # ── Tabel 3: CER ───────────────────────────────────────────────────────────
    log("─"*75)
    log("  TABLE 3: CHARACTER ERROR RATE (CER %)")
    log("─"*75)
    log(f"  {'Model':<30} {'ID':>8} {'AR':>8} {'EN':>8} {'CS':>10}")
    log(f"  {'─'*30} {'─'*8} {'─'*8} {'─'*8} {'─'*10}")

    b = EXISTING_RESULTS["baseline"]
    log(f"  {'Baseline (zero-shot)':<30} "
        f"{b['id']['cer']:>8.2f} {b['ar']['cer']:>8.2f} "
        f"{b['en']['cer']:>8.2f} {b['cs']['cer']:>10.2f}")

    for lang in ["id", "ar", "en"]:
        r = mono_results.get(lang)
        row = [f"  {'Monolingual '+LANG_NAME[lang]:<30}"]
        for col_lang in ["id", "ar", "en"]:
            if col_lang == lang and r:
                row.append(f"{r['cer']:>8.2f}")
            else:
                row.append(f"{'—':>8}")
        row.append(f"{'—':>10}")
        log("".join(row))

    t = EXISTING_RESULTS["trilingual_phase2"]
    log(f"  {'Trilingual Phase 2 (ours)':<30} "
        f"{t['id']['cer']:>8.2f} {t['ar']['cer']:>8.2f} "
        f"{t['en']['cer']:>8.2f} {t['cs']['cer']:>10.2f}")
    log()

    # ── Tabel 4: Selisih Monolingual vs Trilingual (WER) ──────────────────────
    log("─"*75)
    log("  TABLE 4: SELISIH WER — Monolingual vs Trilingual Phase 2")
    log("  (negatif = monolingual lebih baik, positif = trilingual lebih baik)")
    log("─"*75)
    log(f"  {'Bahasa':<15} {'Mono WER':>10} {'Tri WER':>10} {'Selisih':>10} {'Kesimpulan'}")
    log(f"  {'─'*15} {'─'*10} {'─'*10} {'─'*10} {'─'*25}")

    for lang in ["id", "ar", "en"]:
        r = mono_results.get(lang)
        t_wer = EXISTING_RESULTS["trilingual_phase2"][lang]["wer"]
        if r and r.get("wer") is not None:
            m_wer   = r["wer"]
            selisih = m_wer - t_wer
            if selisih < -2:
                kesimpulan = "Mono lebih baik"
            elif selisih > 2:
                kesimpulan = "Trilingual lebih baik"
            else:
                kesimpulan = "Setara (<2pp)"
            log(f"  {LANG_NAME[lang]:<15} {m_wer:>10.2f} {t_wer:>10.2f} "
                f"{selisih:>+10.2f}  {kesimpulan}")
        else:
            log(f"  {LANG_NAME[lang]:<15} {'(belum dievaluasi)':>35}")

    log()
    log("="*75)
    log("  CATATAN METODOLOGI:")
    log("  - Semua model monolingual dilatih dari Whisper Small zero-shot")
    log("  - Data training identik jumlahnya dengan porsi di trilingual Phase 1")
    log("  - Hyperparameter identik: LR=1e-5, epoch=5, batch=8, grad_acc=4")
    log("  - Evaluasi menggunakan metode normalisasi teks yang sama")
    log("="*75)

    # Simpan tabel teks
    txt_path = os.path.join(RESULTS_DIR, "full_comparison_table.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\nTabel disimpan: {txt_path}")

    # Simpan JSON untuk processing lebih lanjut
    full_results = {
        "baseline":           EXISTING_RESULTS["baseline"],
        "trilingual_phase2":  EXISTING_RESULTS["trilingual_phase2"],
        "monolingual":        mono_results,
    }
    json_path = os.path.join(RESULTS_DIR, "full_comparison_table.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(full_results, f, indent=2, ensure_ascii=False)
    print(f"JSON disimpan : {json_path}")


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Evaluasi model monolingual dan perbandingan dengan trilingual"
    )
    parser.add_argument("--lang", type=str, default=None,
                        choices=["id", "ar", "en"],
                        help="Bahasa yang dievaluasi")
    parser.add_argument("--gpu",  type=int, default=2,
                        help="GPU ID (default: 2)")
    parser.add_argument("--compare_only", action="store_true",
                        help="Hanya generate tabel perbandingan dari hasil yang sudah ada")
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ── Mode: hanya generate tabel ────────────────────────────────────────────
    if args.compare_only:
        print("\n" + "="*60)
        print("  GENERATE TABEL PERBANDINGAN")
        print("="*60)
        mono_results = load_mono_results()
        if not mono_results:
            print("  WARNING: Tidak ada hasil monolingual yang tersimpan.")
            print("  Jalankan evaluasi per bahasa dulu.")
        generate_comparison_table(mono_results)
        return

    # ── Mode: evaluasi satu bahasa ────────────────────────────────────────────
    if not args.lang:
        parser.error("Tentukan --lang (id/ar/en) atau --compare_only")

    lang = args.lang

    print("\n" + "="*60)
    print(f"  EVALUASI MONOLINGUAL {LANG_NAME[lang].upper()}")
    print("="*60)

    # Verifikasi model ada
    model_dir = MONO_BEST[lang]
    if not Path(model_dir).exists():
        print(f"\nERROR: Model monolingual {lang.upper()} belum ada.")
        print(f"  Path: {model_dir}")
        print(f"  Jalankan training dulu:")
        print(f"  python3 train_monolingual.py --lang {lang} --gpu {args.gpu}")
        return

    device = setup_gpu(args.gpu)

    # Load model monolingual
    print(f"\n  Loading model monolingual [{lang.upper()}]...")
    evaluator = WhisperEvaluator(model_dir, device)

    # Load test set (hanya bahasa yang relevan)
    test_records = load_test_by_lang(HF_DATASET, lang)

    # Evaluasi
    print(f"\n  Evaluasi WER/MER/CER [{lang.upper()}]...")
    result = evaluator.evaluate(test_records, lang)

    # Tampilkan hasil
    print(f"\n  {'─'*50}")
    print(f"  HASIL EVALUASI — Monolingual {LANG_NAME[lang].upper()}")
    print(f"  {'─'*50}")
    print(f"  WER : {result['wer']:.2f}%")
    print(f"  MER : {result['mer']:.2f}%")
    print(f"  CER : {result['cer']:.2f}%")
    print(f"  N   : {result['n']:,} utterances")

    # Bandingkan dengan baseline dan trilingual
    b_wer = EXISTING_RESULTS["baseline"][lang]["wer"]
    t_wer = EXISTING_RESULTS["trilingual_phase2"][lang]["wer"]
    m_wer = result["wer"]

    print(f"\n  Perbandingan WER [{lang.upper()}]:")
    print(f"  {'Baseline zero-shot':<25}: {b_wer:.2f}%")
    print(f"  {'Monolingual (this)':<25}: {m_wer:.2f}%  "
          f"({'↓' if m_wer < b_wer else '↑'}{abs(m_wer-b_wer):.2f}pp vs baseline)")
    print(f"  {'Trilingual Phase 2':<25}: {t_wer:.2f}%")

    selisih = m_wer - t_wer
    if selisih < -2:
        verdict = f"Monolingual lebih baik dari trilingual ({selisih:+.2f}pp)"
    elif selisih > 2:
        verdict = f"Trilingual lebih baik dari monolingual ({selisih:+.2f}pp)"
    else:
        verdict = f"Keduanya setara (selisih {selisih:+.2f}pp < 2pp)"
    print(f"\n  Kesimpulan: {verdict}")

    # Simpan hasil
    save_result(lang, result)

    # Cek apakah semua evaluasi sudah selesai
    mono_results = load_mono_results()
    all_done = all(lang_key in mono_results for lang_key in ["id", "ar", "en"])

    if all_done:
        print(f"\n  Semua evaluasi monolingual selesai.")
        print(f"  Generate tabel perbandingan lengkap...")
        generate_comparison_table(mono_results)
    else:
        done    = list(mono_results.keys())
        pending = [l for l in ["id", "ar", "en"] if l not in done]
        print(f"\n  Selesai: {done}")
        print(f"  Pending: {pending}")
        print(f"  Jalankan evaluasi untuk bahasa yang tersisa:")
        for l in pending:
            print(f"    python3 evaluate_monolingual.py --lang {l} --gpu {args.gpu}")
        print(f"\n  Setelah semua selesai, generate tabel:")
        print(f"    python3 evaluate_monolingual.py --compare_only")


if __name__ == "__main__":
    main()
