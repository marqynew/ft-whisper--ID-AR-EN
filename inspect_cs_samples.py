# -*- coding: utf-8 -*-
"""
inspect_cs_samples.py
=====================
Diagnostik bug aksara Arab pada segmen Code-Switching (CS).

Tujuan: WER agregat naik/turun TIDAK bisa membedakan dua hal:
  (1) model benar2 lebih buruk, atau
  (2) model kini menulis AKSARA ARAB sementara referensi test masih LATIN
      -> WER melonjak karena mismatch ortografi, padahal transkrip benar.

Skrip ini menampilkan REF vs HYP per sampel CS + deteksi aksara, lalu
merangkum: berapa % referensi test CS yang sudah beraksara Arab, dan
berapa % prediksi model yang beraksara Arab. Itu yang menentukan diagnosis.

Tidak mengubah pipeline inti. Aman dijalankan kapan saja (test set read-only).

Jalankan di server:
  python inspect_cs_samples.py --model_dir ./checkpoints/best_phase2 --n 40
  # bandingkan model lama:
  python inspect_cs_samples.py --model_dir ./checkpoints/best_phase2_lama_cadangan --n 40
"""

import argparse
import json
import os
import re
from pathlib import Path

import torch

HF_DATASET_DIR = "/experiment-storage/chaidir/ammar-willy-2026/Ammar/hf_dataset"
MODEL_NAME     = "openai/whisper-small"

ARABIC_RE = re.compile(r"[؀-ۿ]")
LATIN_RE  = re.compile(r"[A-Za-z]")


def has_arabic(text: str) -> bool:
    return bool(ARABIC_RE.search(text or ""))


def has_latin(text: str) -> bool:
    return bool(LATIN_RE.search(text or ""))


def script_tag(text: str) -> str:
    a, l = has_arabic(text), has_latin(text)
    if a and l:
        return "MIX"
    if a:
        return "ARAB"
    if l:
        return "LATIN"
    return "—"


def load_test_records(hf_dataset_dir: str) -> list:
    dataset_dir = Path(hf_dataset_dir)
    full_path = dataset_dir / "full"
    if full_path.exists():
        from datasets import load_from_disk
        ds = load_from_disk(str(full_path))
        return [ds["test"][i] for i in range(len(ds["test"]))]
    jsonl_path = dataset_dir / "test.jsonl"
    records = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    return records


class Transcriber:
    def __init__(self, model_dir: str, device: str = "cuda",
                 no_repeat_ngram: int = 0, repetition_penalty: float = 1.0):
        self.no_repeat_ngram = no_repeat_ngram
        self.repetition_penalty = repetition_penalty
        from transformers import (WhisperForConditionalGeneration,
                                  WhisperProcessor, WhisperFeatureExtractor,
                                  WhisperTokenizer)
        if os.path.exists(os.path.join(model_dir, "vocab.json")):
            processor_source = model_dir
        else:
            processor_source = MODEL_NAME
        fe = WhisperFeatureExtractor.from_pretrained(processor_source)
        tok = WhisperTokenizer.from_pretrained(processor_source)
        self.processor = WhisperProcessor(feature_extractor=fe, tokenizer=tok)
        self.model = WhisperForConditionalGeneration.from_pretrained(model_dir)
        # CS = tanpa forced language token (mengikuti evaluate_whisper.py)
        self.model.config.forced_decoder_ids = None
        self.model.generation_config.forced_decoder_ids = None
        self.model.eval()
        self.model.to(device)
        self.device = device

    def transcribe(self, path: str) -> str:
        import librosa, numpy as np
        waveform, _ = librosa.load(path, sr=16000, mono=True)
        dur = len(waveform) / 16000
        if dur < 2.0:
            pad = int((2.0 - dur) * 16000)
            waveform = np.concatenate([waveform, np.zeros(pad, dtype=waveform.dtype)])
        feats = self.processor.feature_extractor(
            waveform, sampling_rate=16000, return_tensors="pt",
            padding="max_length", truncation=True,
        ).input_features.to(self.device)
        gen_kwargs = dict(forced_decoder_ids=None, max_new_tokens=225)
        if self.no_repeat_ngram > 0:
            gen_kwargs["no_repeat_ngram_size"] = self.no_repeat_ngram
        if self.repetition_penalty and self.repetition_penalty != 1.0:
            gen_kwargs["repetition_penalty"] = self.repetition_penalty
        with torch.no_grad():
            ids = self.model.generate(feats, **gen_kwargs)
        return self.processor.batch_decode(ids, skip_special_tokens=True)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--n", type=int, default=40, help="jumlah sampel CS ditampilkan")
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--hf_dataset_dir", default=HF_DATASET_DIR)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--arab_only", action="store_true",
                    help="HANYA evaluasi sampel CS yang referensinya mengandung "
                         "aksara Arab (di sinilah bug aksara Arab hidup)")
    ap.add_argument("--no_repeat_ngram", type=int, default=0,
                    help="Penjaga anti-loop saat decoding (mis. 3). Default 0 = mati.")
    ap.add_argument("--repetition_penalty", type=float, default=1.0,
                    help="Penalti repetisi (mis. 1.1). Default 1.0 = mati.")
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} (GPU {args.gpu})")
    print(f"Model : {args.model_dir}\n")

    records = load_test_records(args.hf_dataset_dir)
    cs = [r for r in records if r.get("language") == "cs"]
    print(f"Total CS test utterances: {len(cs)}")

    # ── Ringkasan ortografi SELURUH referensi CS (tidak butuh model) ──────────
    ref_tags = [script_tag(r["text"]) for r in cs]
    n = len(ref_tags) or 1
    print("\n=== ORTOGRAFI REFERENSI TEST CS (ground-truth) ===")
    for t in ["ARAB", "MIX", "LATIN", "—"]:
        c = ref_tags.count(t)
        print(f"  {t:<6}: {c:>5}  ({100*c/n:5.1f}%)")
    ref_has_arab = sum(1 for t in ref_tags if t in ("ARAB", "MIX"))
    print(f"  -> Referensi mengandung aksara Arab: {ref_has_arab}/{len(cs)} "
          f"({100*ref_has_arab/n:.1f}%)")

    # ── Pilih populasi yang ditranskripsi ─────────────────────────────────────
    import random
    random.seed(args.seed)
    if args.arab_only:
        pool = [r for r in cs if script_tag(r["text"]) in ("ARAB", "MIX")]
        print(f"\n[--arab_only] Sampel CS dengan aksara Arab di REF: {len(pool)}")
        # tampilkan SEMUA (atau hingga n) sampel ber-aksara Arab
        sample = pool if len(pool) <= args.n else random.sample(pool, args.n)
    else:
        sample = random.sample(cs, min(args.n, len(cs)))

    tr = Transcriber(args.model_dir, device,
                     no_repeat_ngram=args.no_repeat_ngram,
                     repetition_penalty=args.repetition_penalty)
    if args.no_repeat_ngram or args.repetition_penalty != 1.0:
        print(f"  [anti-loop] no_repeat_ngram_size={args.no_repeat_ngram}, "
              f"repetition_penalty={args.repetition_penalty}")
    mode = "REF ber-AKSARA-ARAB" if args.arab_only else f"acak, seed={args.seed}"
    print(f"\n=== {len(sample)} CONTOH CS: REF vs HYP ({mode}) ===\n")
    hyp_arab = 0
    both_arab = 0
    ref_arab_n = 0
    for i, r in enumerate(sample, 1):
        ref = r["text"]
        hyp = tr.transcribe(r["audio"])
        rt, ht = script_tag(ref), script_tag(hyp)
        if ht in ("ARAB", "MIX"):
            hyp_arab += 1
        if rt in ("ARAB", "MIX"):
            ref_arab_n += 1
            if ht in ("ARAB", "MIX"):
                both_arab += 1
        print(f"[{i:>3}] REF({rt:<5}): {ref}")
        print(f"      HYP({ht:<5}): {hyp}")
        print()

    sn = len(sample) or 1
    print("=== RINGKASAN SAMPEL ===")
    print(f"  HYP beraksara Arab : {hyp_arab}/{len(sample)} ({100*hyp_arab/sn:.1f}%)")
    if ref_arab_n:
        print(f"  Saat REF beraksara Arab, HYP juga Arab: "
              f"{both_arab}/{ref_arab_n} ({100*both_arab/ref_arab_n:.1f}%)")
    print("\nINTERPRETASI:")
    print("  - REF mayoritas LATIN + HYP banyak ARAB  -> WER CS naik karena")
    print("    mismatch ortografi (bug FIX berhasil, metrik menyesatkan).")
    print("  - REF banyak ARAB + HYP masih LATIN       -> bug belum teratasi.")
    print("  - REF & HYP sama2 ARAB                     -> fix berhasil & terukur.")


if __name__ == "__main__":
    main()
