# -*- coding: utf-8 -*-
"""
Test Lokal V3: Gender-Aligned Multi-Speaker Hybrid (Edge-TTS + XTTS-v2)
"""

import argparse
import asyncio
import hashlib
import json
import os
import random
import re
import sys
import tempfile
import glob
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

# --- BYPASS PYTORCH 2.6+ WEIGHTS_ONLY ERROR ---
_original_load = torch.load
def _patched_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _original_load(*args, **kwargs)
torch.load = _patched_load
# ----------------------------------------------

from tqdm import tqdm

# ── Konfigurasi ───────────────────────────────────────────────────────────────
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["COQUI_TOS_AGREED"] = "1"

BASE_DIR        = Path(".") 
OUTPUT_DIR      = BASE_DIR / "local_output"
MANIFEST_FILE   = BASE_DIR / "local_manifest.jsonl"
REF_VOICES_DIR  = BASE_DIR / "reference_voices_clean"

SAMPLE_RATE_OUT = 16000
CROSSFADE_MS    = 30
SILENCE_MS      = 80

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
AR_PATTERN = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]+")

# Mapping Gender ke Edge-TTS Engine
VOICES_MAP = {
    "female": "id-ID-GadisNeural",
    "male": "id-ID-ArdiNeural"
}

# ── Kamus Kata Pemicu Bahasa (Trigger Words) ──────────────────────────────────
ID_TRIGGERS = {"dan", "di", "ke", "dari", "yang", "untuk", "pada", "adalah", "bahwa", "dalam", "kita", "kami", "ini", "itu", "atau", "juga", "dengan", "karena", "sebagai", "bisa", "akan", "sudah", "saya", "kamu"}
EN_TRIGGERS = {"the", "is", "in", "at", "of", "on", "and", "a", "to", "we", "will", "or", "as", "our", "by", "this", "about", "very", "according", "concept", "finance", "teaching", "today", "seminar", "together"}

# ── Template Teks ─────────────────────────────────────────────────────────────
TEMPLATES_ID_AR = [
    "الحمد لله dan syukur kita panjatkan kepada Allah subhanahu wa taala",
    "إن الحمد لله نحمده ونستعينه mari kita awali pertemuan ini dengan doa",
    "بسم الله الرحمن الرحيم hari ini kita akan membahas tentang akhlak",
    "hukumnya adalah فرض عين artinya wajib bagi setiap individu muslim",
    "menurut jumhur ulama perbuatan ini adalah حرام secara mutlak",
]

TEMPLATES_ID_AR_EN = [
    "الحمد لله today we will discuss about the importance of طهارة in Islam",
    "bismillah let us start this session with الفاتحة together",
    "in this seminar we will cover فقه muamalah dan modern finance",
]

# ── Segmentasi Kata Kunci ─────────────────────────────────────────────────────
def segment_by_language(text: str) -> list:
    tokens = text.split()
    if not tokens: return []

    tagged_words = []
    current_latin_lang = "id"

    for tok in tokens:
        clean = tok.strip(".,!?;:()[]\"'،؟")
        if AR_PATTERN.search(clean):
            tagged_words.append((tok, "ar"))
            current_latin_lang = "id" # Reset ke ID setelah arab
        else:
            lower_clean = clean.lower()
            if lower_clean in EN_TRIGGERS:
                current_latin_lang = "en"
            elif lower_clean in ID_TRIGGERS:
                current_latin_lang = "id"
            tagged_words.append((tok, current_latin_lang))

    segments = []
    cur_lang = tagged_words[0][1]
    cur_words = [tagged_words[0][0]]

    for word, lang in tagged_words[1:]:
        if lang == cur_lang:
            cur_words.append(word)
        else:
            segments.append((" ".join(cur_words), cur_lang))
            cur_lang, cur_words = lang, [word]
    segments.append((" ".join(cur_words), cur_lang))
    return segments

# ── Engine Audio ──────────────────────────────────────────────────────────────
async def generate_edge_tts(text: str, voice: str, out_path: str) -> bool:
    import edge_tts
    try:
        communicate = edge_tts.Communicate(text, voice)
        await communicate.save(out_path)
        return True
    except Exception as e:
        tqdm.write(f"    ⚠ Edge-TTS error [{voice}]: {e}")
        return False

def mp3_to_wav_numpy(mp3_path: str, target_sr: int = 16000) -> np.ndarray:
    import librosa
    audio, _ = librosa.load(mp3_path, sr=target_sr, mono=True)
    return audio.astype(np.float32)

def concat_with_crossfade(segments_audio: list) -> np.ndarray:
    if not segments_audio: return np.zeros(SAMPLE_RATE_OUT, dtype=np.float32)
    if len(segments_audio) == 1: return segments_audio[0][0]

    crossfade_samples = int(SAMPLE_RATE_OUT * CROSSFADE_MS / 1000)
    silence_samples   = int(SAMPLE_RATE_OUT * SILENCE_MS / 1000)
    result = segments_audio[0][0]

    for i in range(1, len(segments_audio)):
        audio_next, lang_next = segments_audio[i]
        audio_prev_lang       = segments_audio[i - 1][1]

        if lang_next != audio_prev_lang:
            result = np.concatenate([result, np.zeros(silence_samples, dtype=np.float32)])

        if len(result) >= crossfade_samples and len(audio_next) >= crossfade_samples:
            fade_out = np.linspace(1, 0, crossfade_samples)
            fade_in  = np.linspace(0, 1, crossfade_samples)
            overlap  = result[-crossfade_samples:] * fade_out + audio_next[:crossfade_samples] * fade_in
            result   = np.concatenate([result[:-crossfade_samples], overlap, audio_next[crossfade_samples:]])
        else:
            result = np.concatenate([result, audio_next])
    return result.astype(np.float32)

# ── Membaca Bank Suara Nyata Berdasarkan Gender ────────────────────────────────
def load_real_speaker_banks():
    """Mengelompokkan 15 file donor suara nyata ke subfolder male/female"""
    banks = {"male": [], "female": []}
    for gender in ["male", "female"]:
        path_pattern = str(REF_VOICES_DIR / gender / "*.wav")
        files = glob.glob(path_pattern)
        banks[gender] = files
    return banks

def synthesize_utterance(text: str, gender: str, ref_wav: str, xtts_model) -> tuple:
    segments = segment_by_language(text)
    if not segments: return None, 0.0, []

    segments_audio = []
    lang_seq = []
    voice_edge = VOICES_MAP[gender]
    
    temp_wavs_to_cleanup = []

    for seg_text, lang in segments:
        seg_text = seg_text.strip()
        if not seg_text: continue
        
        audio = None
        if lang == "id":
            # Panggil Edge-TTS sesuai gender
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
                tmp_path = tmp.name
            ok = asyncio.run(generate_edge_tts(seg_text, voice_edge, tmp_path))
            if ok:
                audio = mp3_to_wav_numpy(tmp_path)
                Path(tmp_path).unlink(missing_ok=True)
            else:
                audio = np.zeros(int(SAMPLE_RATE_OUT * 0.2), dtype=np.float32)
        else:
            # Panggil XTTS-v2 menggunakan file donor suara nyata manusia
            xtts_lang = "ar" if lang == "ar" else "en"
            try:
                xtts_out = xtts_model.tts(text=seg_text, speaker_wav=ref_wav, language=xtts_lang)
                import librosa
                audio = librosa.resample(np.array(xtts_out, dtype=np.float32), orig_sr=24000, target_sr=SAMPLE_RATE_OUT)
            except Exception as e:
                tqdm.write(f"    ⚠ XTTS error [{lang}]: {e}")
                audio = np.zeros(int(SAMPLE_RATE_OUT * 0.5), dtype=np.float32)
        
        if audio is not None and len(audio) > 0:
            segments_audio.append((audio, lang))
            if not lang_seq or lang_seq[-1] != lang:
                lang_seq.append(lang)

    if not segments_audio: return None, 0.0, []
    combined = concat_with_crossfade(segments_audio)
    return combined, len(combined) / SAMPLE_RATE_OUT, lang_seq

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cs-type", choices=["ID-AR", "ID-AR-EN"], default="ID-AR-EN")
    args = parser.parse_args()

    print(f"\n🖥️ Mode: {DEVICE.upper()} (True Hybrid Multi-Speaker)")

    OUTPUT_DIR.mkdir(exist_ok=True)
    
    # Load bank data ustadz/pembicara nyata
    speaker_banks = load_real_speaker_banks()
    if not speaker_banks["male"] and not speaker_banks["female"]:
        print(f"❌ Error: Harap buat folder {REF_VOICES_DIR}/male/ dan female/ lalu isi dengan file .wav bersih.")
        sys.exit(1)

    print("\n[1/2] Memuat Model XTTS-v2...")
    from TTS.api import TTS
    xtts_model = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(DEVICE)
    print("  ✅ XTTS-v2 siap")
    
    print(f"\n[2/2] Memulai Sintesis Diversitas ({args.cs_type})...")
    out_dir = OUTPUT_DIR / args.cs_type
    out_dir.mkdir(exist_ok=True)
        
    texts = TEMPLATES_ID_AR if args.cs_type == "ID-AR" else TEMPLATES_ID_AR_EN
    
    with open(MANIFEST_FILE, "a", encoding="utf-8") as out_f:
        for idx, text in enumerate(tqdm(texts, desc=f"Testing {args.cs_type}")):
            text_hash = hashlib.md5(text.encode()).hexdigest()[:8]
            wav_path  = out_dir / f"multispk_{args.cs_type.replace('-','_')}_{idx:02d}_{text_hash}.wav"
            
            # 1. Pilih Gender secara acak
            gender = random.choice(["male", "female"])
            if not speaker_banks[gender]: 
                gender = "male" if gender == "female" else "female" # Fallback jika salah satu kosong
            
            # 2. Ambil 1 file donor suara acak dari bank ustadz nyata sesuai gender
            ref_wav = random.choice(speaker_banks[gender])
            
            audio, dur, lang_seq = synthesize_utterance(text, gender, ref_wav, xtts_model)
            if audio is None or dur < 0.3: continue
            
            peak = np.abs(audio).max()
            if peak > 0: audio = audio / peak * 0.85
            sf.write(str(wav_path), audio, SAMPLE_RATE_OUT)

            entry = {
                "audio_path": str(wav_path),
                "text": text,
                "cs_type": args.cs_type,
                "gender": gender,
                "donor_file": os.path.basename(ref_wav)
            }
            out_f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            out_f.flush()
            
    print(f"\n🎉 Selesai! Sampel multi-speaker tersimpan di folder '{out_dir}'.")

if __name__ == "__main__":
    main()