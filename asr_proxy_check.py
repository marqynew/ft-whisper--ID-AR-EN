# -*- coding: utf-8 -*-
"""
asr_proxy_check.py — cek inteligibilitas audio sintetis dgn Whisper netral (zero-shot).
READ-ONLY: hanya membaca audio & manifest, tidak menulis/mengubah apa pun.
"""
import sys, io, json, glob, os, argparse
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
import librosa, numpy as np, torch
from transformers import (WhisperForConditionalGeneration, WhisperProcessor,
                          WhisperFeatureExtractor, WhisperTokenizer)

SR = 16000
BASE = "openai/whisper-small"
proc = WhisperProcessor(
    feature_extractor=WhisperFeatureExtractor.from_pretrained(BASE),
    tokenizer=WhisperTokenizer.from_pretrained(BASE),
)
model = WhisperForConditionalGeneration.from_pretrained(BASE)
model.config.forced_decoder_ids = None
model.generation_config.forced_decoder_ids = None
dev = "cuda" if torch.cuda.is_available() else "cpu"
model.eval().to(dev)
print(f"[proxy] Whisper-small (zero-shot) di {dev.upper()}")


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


import random

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="cs_synthetic")
ap.add_argument("--limit", type=int, default=0,
                help="Jumlah sampel acak yang diuji (0 = semua)")
ap.add_argument("--seed", type=int, default=777)
a = ap.parse_args()

# Kumpulkan semua record dari semua manifest
records = []
for mf in sorted(glob.glob(os.path.join(a.dir, "manifest_*.jsonl"))):
    for line in open(mf, encoding="utf-8"):
        line = line.strip()
        if line:
            records.append(json.loads(line))

# Ambil subset acak bila --limit > 0
if a.limit and a.limit < len(records):
    random.seed(a.seed)
    records = random.sample(records, a.limit)
    print(f"[proxy] Menguji {a.limit} sampel ACAK dari total (seed={a.seed})")
else:
    print(f"[proxy] Menguji semua {len(records)} sampel")

ok = 0
for i, r in enumerate(records, 1):
    # Rekonstruksi path audio relatif ke --dir (kuat lintas mesin/server)
    cs_type = r.get("cs_type", "")
    fname   = os.path.basename(r.get("audio", ""))
    cand    = os.path.join(a.dir, cs_type, fname)
    audio_path = cand if os.path.exists(cand) else r.get("audio", "")
    try:
        wav, _ = librosa.load(audio_path, sr=SR, mono=True)
    except Exception as e:
        print(f"\n[{i}] GAGAL load {fname}: {e}")
        continue
    has_en = "en" in r.get("lang_seq", [])
    print("\n" + "-" * 72)
    print(f"[{i}/{len(records)}] {cs_type}  {fname}")
    print("LABEL :", r["text"])
    print("nat   :", tx(wav))
    print("ar    :", tx(wav, "arabic"))
    if has_en:
        print("en    :", tx(wav, "english"))
    print("id    :", tx(wav, "indonesian"))
    ok += 1

print(f"\n[selesai] {ok}/{len(records)} sampel diproses — tidak ada file yang diubah.")
