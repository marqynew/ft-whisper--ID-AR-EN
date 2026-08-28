# -*- coding: utf-8 -*-
"""
compare_models_audio.py
=======================
Bandingkan transkripsi MODEL LAMA vs MODEL BARU pada satu folder audio
(mis. TEST_AUDIO_PULUHAN). Tidak butuh ground-truth.

Menampilkan, per file: output kedua model berdampingan + deteksi aksara
(ARAB/LATIN/MIX) + tanda SAMA/BEDA. Berguna untuk melihat apakah model
baru benar-benar beda (mis. menulis aksara Arab) dibanding model lama.

Decoding IDENTIK untuk kedua model (adil): forced_decoder_ids=None,
num_beams=5, no_repeat_ngram_size=3, repetition_penalty=1.1, pad<2dtk.
(Sama dengan pipeline deployment inference.py.)

Read-only terhadap model (hanya from_pretrained). Tidak menyentuh pipeline inti.

Jalankan di server:
  cd /experiment-storage/chaidir/ammar-willy-2026/Ammar
  python -u compare_models_audio.py --audio_dir TEST_AUDIO_PULUHAN --gpu 2 2>&1 | tee compare_models.txt

  # batasi jumlah file:
  python -u compare_models_audio.py --audio_dir TEST_AUDIO_PULUHAN --limit 10 --gpu 2
"""

import argparse
import glob
import os
import re

import torch

ARABIC_RE = re.compile(r"[؀-ۿ]")
LATIN_RE  = re.compile(r"[A-Za-z]")


def script_tag(t: str) -> str:
    a, l = bool(ARABIC_RE.search(t or "")), bool(LATIN_RE.search(t or ""))
    return "MIX" if a and l else "ARAB" if a else "LATIN" if l else "—"


def list_audio(d: str) -> list:
    exts = ("*.wav", "*.WAV", "*.mp3", "*.m4a", "*.flac", "*.ogg")
    files = []
    for e in exts:
        files += glob.glob(os.path.join(d, e))
    return sorted(set(files))


def load_model(model_dir: str, device: str):
    from transformers import (WhisperForConditionalGeneration, WhisperProcessor,
                              WhisperFeatureExtractor, WhisperTokenizer)
    src = model_dir if os.path.exists(os.path.join(model_dir, "vocab.json")) else "openai/whisper-small"
    fe  = WhisperFeatureExtractor.from_pretrained(src)
    tok = WhisperTokenizer.from_pretrained(src)
    proc = WhisperProcessor(feature_extractor=fe, tokenizer=tok)
    model = WhisperForConditionalGeneration.from_pretrained(model_dir)
    model.config.forced_decoder_ids = None
    model.generation_config.forced_decoder_ids = None
    model.eval().to(device)
    return model, proc


def transcribe(path: str, model, proc, device: str) -> str:
    import librosa, numpy as np
    wav, _ = librosa.load(path, sr=16000, mono=True)
    if len(wav) / 16000 < 2.0:
        pad = int((2.0 - len(wav) / 16000) * 16000)
        wav = np.concatenate([wav, np.zeros(pad, dtype=wav.dtype)])
    feats = proc.feature_extractor(
        wav, sampling_rate=16000, return_tensors="pt",
        padding="max_length", truncation=True,
    ).input_features.to(device)
    with torch.no_grad():
        ids = model.generate(
            feats, forced_decoder_ids=None, max_new_tokens=444,
            num_beams=5, no_repeat_ngram_size=3, repetition_penalty=1.1,
        )
    return proc.batch_decode(ids, skip_special_tokens=True)[0].strip()


def run_all(model_dir: str, files: list, device: str) -> dict:
    import gc
    print(f"  Memuat model: {model_dir}")
    model, proc = load_model(model_dir, device)
    out = {}
    for i, f in enumerate(files, 1):
        try:
            out[f] = transcribe(f, model, proc, device)
        except Exception as e:
            out[f] = f"<ERROR: {e}>"
        print(f"    [{i}/{len(files)}] {os.path.basename(f)}")
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio_dir", default="TEST_AUDIO_PULUHAN")
    ap.add_argument("--old", default="./checkpoints/best_phase2_lama_cadangan")
    ap.add_argument("--new", default="./checkpoints/best_phase2")
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="0 = semua file")
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    files = list_audio(args.audio_dir)
    if args.limit:
        files = files[:args.limit]

    print(f"Device: {device} (GPU {args.gpu})")
    print(f"Folder: {args.audio_dir} | {len(files)} file audio\n")
    if not files:
        print("Tidak ada audio ditemukan. Cek path/ekstensi (.wav/.mp3/.m4a/.flac/.ogg).")
        return

    print("=== Transkripsi MODEL LAMA (best_phase2_lama_cadangan) ===")
    old = run_all(args.old, files, device)
    print("\n=== Transkripsi MODEL BARU (best_phase2) ===")
    new = run_all(args.new, files, device)

    n_diff = n_arab_old = n_arab_new = 0
    print("\n" + "=" * 70)
    print("PERBANDINGAN PER FILE")
    print("=" * 70)
    for f in files:
        o, n = old[f], new[f]
        same = (o == n)
        n_diff += (not same)
        ot, nt = script_tag(o), script_tag(n)
        n_arab_old += ot in ("ARAB", "MIX")
        n_arab_new += nt in ("ARAB", "MIX")
        print(f"\n[{os.path.basename(f)}]  {'— SAMA' if same else '>> BEDA'}")
        print(f"  LAMA ({ot:<5}): {o}")
        print(f"  BARU ({nt:<5}): {n}")

    N = len(files)
    print("\n" + "=" * 70)
    print("RINGKASAN")
    print("=" * 70)
    print(f"  Transkripsi BEDA          : {n_diff}/{N}")
    print(f"  Output beraksara Arab LAMA: {n_arab_old}/{N}")
    print(f"  Output beraksara Arab BARU: {n_arab_new}/{N}")
    print("\nCatatan: Claude tidak bisa mendengar audio — kebenaran transkripsi")
    print("(terutama Arab) harus dinilai manusia. Skrip ini menyajikan output")
    print("kedua model + deteksi aksara secara objektif untuk dibandingkan.")


if __name__ == "__main__":
    main()
