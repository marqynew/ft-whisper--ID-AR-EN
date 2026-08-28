# -*- coding: utf-8 -*-
"""
ablation_postcorrect.py
=======================
ABLATION: mengukur kontribusi post-correction LLM (restorasi aksara Arab)
pada output ASR code-switching. Ini SOLUSI yang benar-benar berfungsi untuk
romanisasi Arab — ablation ini mengkuantifikasi manfaatnya untuk Bab 4.

Untuk tiap audio:
  (1) RAW   = transkripsi Whisper mentah (sering meromanisasi Arab → Latin)
  (2) CORR  = RAW setelah post-correction LLM (Qwen3-32B via Groq; fallback kamus)

Metrik utama (tanpa perlu ground-truth):
  - RASIO OUTPUT BERAKSARA ARAB: berapa % output mengandung aksara Arab,
    RAW vs CORR. Lonjakan = bukti post-correction memulihkan aksara.
Metrik tambahan (bila ada referensi mixed-script):
  - CER RAW vs CER CORR terhadap referensi → perbaikan terukur.

Self-contained (tidak mengimpor deployment/). Read-only terhadap model.

Jalankan di server (butuh internet + GROQ_API_KEY untuk LLM; tanpa itu pakai
fallback kamus tertutup):
  export GROQ_API_KEY=...    # opsional tapi disarankan
  python -u ablation_postcorrect.py --audio_dir TEST_AUDIO_PULUHAN \
         --model_dir ./checkpoints/best_phase2_lama_cadangan --gpu 2 \
         2>&1 | tee ablation_postcorrect.txt

  # dengan referensi (json {nama_file_tanpa_ext: "teks mixed-script"}):
  python -u ablation_postcorrect.py --audio_dir TEST_AUDIO_PULUHAN --refs refs.json ...
"""

import argparse
import glob
import json
import os
import re

import torch

ARABIC_RE = re.compile(r"[؀-ۿ]")
LATIN_RE  = re.compile(r"[A-Za-z]")


def has_arabic(t): return bool(ARABIC_RE.search(t or ""))
def script_tag(t):
    a, l = has_arabic(t), bool(LATIN_RE.search(t or ""))
    return "MIX" if a and l else "ARAB" if a else "LATIN" if l else "—"


# ─── Whisper (decoding produksi: forced=None + anti-loop) ─────────────────────

def load_whisper(model_dir, device):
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


def transcribe(path, model, proc, device):
    import librosa, numpy as np
    wav, _ = librosa.load(path, sr=16000, mono=True)
    if len(wav) / 16000 < 2.0:
        wav = np.concatenate([wav, np.zeros(int((2.0 - len(wav)/16000)*16000), dtype=wav.dtype)])
    feats = proc.feature_extractor(wav, sampling_rate=16000, return_tensors="pt",
                                   padding="max_length", truncation=True).input_features.to(device)
    with torch.no_grad():
        ids = model.generate(feats, forced_decoder_ids=None, max_new_tokens=444,
                             num_beams=5, no_repeat_ngram_size=3, repetition_penalty=1.1)
    return proc.batch_decode(ids, skip_special_tokens=True)[0].strip()


# ─── Post-correction (Groq Qwen3-32B; fallback kamus) — disalin dari inference.py ─

ARABIC_CLOSED_LIST = {
    "ya akhi": "يا أخي", "ya aqi": "يا أخي", "shukran": "شكراً", "syukran": "شكراً",
    "inshallah": "إن شاء الله", "insyaallah": "إن شاء الله", "alhamdulillah": "الحمد لله",
    "bismillah": "بسم الله", "uridu": "أريد", "hal": "هل", "ila": "إلى",
    "afdal": "أفضل", "afdol": "أفضل",
}
_SYSTEM_PROMPT = (
    "Anda korektor pasca-ASR untuk transkripsi code-switching Indonesia–Arab–Inggris.\n"
    "TUGAS: ubah kata Arab romanisasi Latin → aksara Arab asli. Kata Indonesia & "
    "Inggris tetap Latin apa adanya.\n"
    "ATURAN: nama tempat (jeddah, makkah, dll) tetap Latin; jangan tambah/hapus/ubah "
    "urutan kata; bersihkan artefak ([music],[BLANK],uh,um,repetisi); output HANYA "
    "teks hasil koreksi tanpa penjelasan."
)


def _fallback(text):
    out = text
    for lat, ar in ARABIC_CLOSED_LIST.items():
        out = re.sub(rf"\b{re.escape(lat)}\b", ar, out, flags=re.IGNORECASE)
    return out


def post_correct(text):
    """RAW → aksara Arab. Pakai Groq jika ada, kalau tidak fallback kamus."""
    if not text.strip():
        return text, "kosong"
    api_key = os.environ.get("GROQ_API_KEY")
    model_name = os.environ.get("GROQ_MODEL", "qwen/qwen3-32b")
    if not api_key:
        return _fallback(text), "fallback-kamus (no GROQ_API_KEY)"
    try:
        from groq import Groq
    except ImportError:
        return _fallback(text), "fallback-kamus (paket groq belum ada)"
    try:
        client = Groq(api_key=api_key)
        msgs = [{"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": text}]
        try:
            resp = client.chat.completions.create(model=model_name, messages=msgs,
                                                  temperature=0.0, max_tokens=1024,
                                                  reasoning_effort="none")
        except TypeError:
            resp = client.chat.completions.create(model=model_name, messages=msgs,
                                                  temperature=0.0, max_tokens=1024)
        out = (resp.choices[0].message.content or "").strip()
        out = re.sub(r"</?think>.*?</think>", "", out, flags=re.DOTALL).strip()
        return (out, "LLM") if out else (_fallback(text), "fallback (LLM kosong)")
    except Exception as e:
        return _fallback(text), f"fallback (error LLM: {e})"


def cer(ref, hyp):
    try:
        from jiwer import cer as _c
        return round(_c(ref, hyp) * 100, 2)
    except Exception:
        return None


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio_dir", default="TEST_AUDIO_PULUHAN")
    ap.add_argument("--model_dir", default="./checkpoints/best_phase2_lama_cadangan")
    ap.add_argument("--refs", default="", help="json opsional {basename: ref_text}")
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    refs = {}
    if args.refs and os.path.exists(args.refs):
        refs = json.load(open(args.refs, encoding="utf-8"))

    files = []
    for e in ("*.wav", "*.WAV", "*.mp3", "*.m4a", "*.flac"):
        files += glob.glob(os.path.join(args.audio_dir, e))
    files = sorted(set(files))
    if args.limit:
        files = files[:args.limit]
    print(f"Device {device} | {len(files)} audio | LLM key: {'ADA' if os.environ.get('GROQ_API_KEY') else 'TIDAK (fallback kamus)'}\n")
    if not files:
        print("Tidak ada audio."); return

    print("Memuat Whisper...")
    model, proc = load_whisper(args.model_dir, device)

    raw_arab = corr_arab = 0
    cer_raw_sum = cer_corr_sum = cer_n = 0
    print("\n" + "=" * 70)
    for i, f in enumerate(files, 1):
        base = os.path.splitext(os.path.basename(f))[0]
        raw = transcribe(f, model, proc, device)
        corr, note = post_correct(raw)
        raw_arab  += has_arabic(raw)
        corr_arab += has_arabic(corr)
        print(f"\n[{i}/{len(files)}] {base}   (post-correct: {note})")
        print(f"  RAW  ({script_tag(raw):<5}): {raw}")
        print(f"  CORR ({script_tag(corr):<5}): {corr}")
        if base in refs:
            ref = refs[base]
            cr, cc = cer(ref, raw), cer(ref, corr)
            print(f"  REF         : {ref}")
            print(f"  CER  RAW={cr}  CORR={cc}")
            if cr is not None and cc is not None:
                cer_raw_sum += cr; cer_corr_sum += cc; cer_n += 1

    N = len(files)
    print("\n" + "=" * 70)
    print("RINGKASAN ABLATION POST-CORRECTION")
    print("=" * 70)
    print(f"  Output beraksara Arab — RAW : {raw_arab}/{N} ({100*raw_arab/N:.1f}%)")
    print(f"  Output beraksara Arab — CORR: {corr_arab}/{N} ({100*corr_arab/N:.1f}%)")
    print(f"  >> Perbaikan rasio aksara   : +{100*(corr_arab-raw_arab)/N:.1f} poin")
    if cer_n:
        print(f"  CER rata-rata (n={cer_n}) — RAW {cer_raw_sum/cer_n:.2f}%  →  CORR {cer_corr_sum/cer_n:.2f}%")
    print("\nINTERPRETASI: kenaikan rasio aksara Arab (RAW→CORR) = kontribusi")
    print("kuantitatif post-correction terhadap masalah romanisasi. Bila ada REF,")
    print("penurunan CER memperkuat bukti. Kebenaran linguistik Arab tetap perlu")
    print("dinilai penutur (Claude tidak bisa mendengar/menilai mutlak).")


if __name__ == "__main__":
    main()
