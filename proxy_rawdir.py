# -*- coding: utf-8 -*-
"""Proxy ASR untuk folder berisi WAV tanpa manifest (READ-ONLY)."""
import sys, io, glob, os, argparse
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
import librosa, numpy as np, torch
from transformers import (WhisperForConditionalGeneration, WhisperProcessor,
                          WhisperFeatureExtractor, WhisperTokenizer)
SR = 16000; BASE = "openai/whisper-small"
proc = WhisperProcessor(
    feature_extractor=WhisperFeatureExtractor.from_pretrained(BASE),
    tokenizer=WhisperTokenizer.from_pretrained(BASE))
model = WhisperForConditionalGeneration.from_pretrained(BASE)
model.config.forced_decoder_ids = None
model.generation_config.forced_decoder_ids = None
dev = "cuda" if torch.cuda.is_available() else "cpu"
model.eval().to(dev)
print(f"[proxy] Whisper-small zero-shot di {dev.upper()}")

def tx(wav, lang=None):
    if len(wav) < 2 * SR:
        wav = np.concatenate([wav, np.zeros(2 * SR - len(wav), dtype=wav.dtype)])
    feats = proc.feature_extractor(wav, sampling_rate=SR, return_tensors="pt").input_features.to(dev)
    kw = dict(max_new_tokens=200, num_beams=1, no_repeat_ngram_size=3)
    if lang:
        kw["language"] = lang; kw["task"] = "transcribe"
    else:
        kw["forced_decoder_ids"] = None
    with torch.no_grad():
        ids = model.generate(feats, **kw)
    return proc.batch_decode(ids, skip_special_tokens=True)[0].strip()

ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); a = ap.parse_args()
for f in sorted(glob.glob(os.path.join(a.dir, "*.wav"))):
    wav, _ = librosa.load(f, sr=SR, mono=True)
    print(f"\nFILE: {os.path.basename(f)} ({len(wav)/SR:.1f}s)")
    print("  nat:", tx(wav))
    print("  ar :", tx(wav, "arabic"))
    print("  en :", tx(wav, "english"))
    print("  id :", tx(wav, "indonesian"))
print("\n[selesai]")
