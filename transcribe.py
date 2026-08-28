# -*- coding: utf-8 -*-
"""
transcribe.py
==============
Transkripsi audio real menggunakan model fine-tuned Whisper trilingual.
Mendukung audio monolingual (ID/AR/EN) dan code-switching.

Jalankan:
  # Satu file audio
  python3 transcribe.py --audio rekaman.wav

  # Folder berisi banyak audio
  python3 transcribe.py --folder /path/ke/folder_audio

  # Tentukan bahasa spesifik (opsional)
  python3 transcribe.py --audio rekaman.wav --lang id

  # Mode CS — biarkan model deteksi otomatis
  python3 transcribe.py --audio rekaman_cs.wav --lang cs

  # Simpan hasil ke CSV
  python3 transcribe.py --folder /path/audio --output hasil.csv
"""

import argparse
import csv
import os
import time
from pathlib import Path

import librosa
import numpy as np
import torch
from transformers import (
    WhisperFeatureExtractor,
    WhisperForConditionalGeneration,
    WhisperProcessor,
    WhisperTokenizer,
)

# ─── KONFIGURASI ─────────────────────────────────────────────────────────────
MODEL_DIR = "/experiment-storage/chaidir/ammar-willy-2026/Ammar/checkpoints/best_phase2"
BASE_MODEL = "openai/whisper-small"

LANG_MAP = {
    "id":    "indonesian",
    "ar":    "arabic",
    "en":    "english",
    "cs":    None,      # CS: deteksi otomatis — cocok untuk ID-EN
    "ar_en": "arabic",  # AR-EN CS: force Arabic agar output huruf Arab, bukan romanisasi
    "id_ar": "arabic",  # ID-AR CS: force Arabic untuk kata-kata Arab
}

# Pasangan CS yang mengandung Arab — perlu forced Arabic untuk cegah romanisasi
CS_WITH_ARABIC = {"ar_en", "id_ar", "ar"}

SUPPORTED_FORMATS = [".wav", ".mp3", ".flac", ".m4a", ".ogg", ".webm"]


# ─── LOAD MODEL ──────────────────────────────────────────────────────────────

def load_model(model_dir: str):
    """Load model fine-tuned dan processor."""
    print(f"Loading model dari: {model_dir}")

    # Load processor dari base model (vocab tidak ada di checkpoint)
    feature_extractor = WhisperFeatureExtractor.from_pretrained(BASE_MODEL)
    tokenizer         = WhisperTokenizer.from_pretrained(BASE_MODEL)
    processor         = WhisperProcessor(
        feature_extractor=feature_extractor,
        tokenizer=tokenizer,
    )

    # Load model weights dari checkpoint fine-tuned
    model = WhisperForConditionalGeneration.from_pretrained(model_dir)

    # Clear forced_decoder_ids agar tidak konflik dengan generate()
    model.config.forced_decoder_ids      = None
    model.generation_config.forced_decoder_ids = None

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.eval()
    model.to(device)

    print(f"  Model siap di {device.upper()}")
    return model, processor, device


# ─── TRANSKRIPSI ──────────────────────────────────────────────────────────────

def detect_language_from_filename(filename: str) -> str:
    """
    Deteksi bahasa dominan dari nama file menggunakan keyword.
    
    Konvensi yang didukung (case-insensitive):
      *AR* / *ARA* / *ARABIC*   → mengandung Arab → "ar"
      *IND* / *IDN* / *INDO*    → Indonesia       → "id"
      *EN* / *ENG* / *ENGLISH*  → Inggris         → "en"
    
    Contoh:
      PR_AR3_05.wav  → "ar"  → mode ar_en (force Arabic script)
      LK_IND_02.wav  → "id"  → mode cs   (auto-detect ID-EN)
    """
    name = filename.upper()

    ar_keywords  = ["_AR_", "_AR.", "-AR_", "AR3", "AR1", "AR2",
                     "ARABIC", "_ARA", "ARA_", "ARB"]
    id_keywords  = ["_IND", "IND_", "_IDN", "IDN_", "INDO", "_ID_",
                     "ID_", "_ID.", "BAHASA"]
    en_keywords  = ["_EN_", "_ENG", "ENG_", "ENGLISH", "_EN."]

    # Cek Arab dulu (prioritas tertinggi)
    if any(kw in name for kw in ar_keywords):
        return "ar"
    if any(kw in name for kw in id_keywords):
        return "id"
    if any(kw in name for kw in en_keywords):
        return "en"

    # Fallback: cek apakah ada "AR" di manapun di nama file
    import re
    if re.search(r'AR\d', name):  # AR diikuti angka: AR3, AR1
        return "ar"

    return "id"  # default: asumsi ID-EN CS


def auto_detect_cs_lang(waveform, model, processor,
                         device: str, user_lang: str,
                         filename: str = "") -> str:
    """
    Pilih mode bahasa untuk transkripsi CS.
    Gunakan nama file sebagai sinyal utama.
    """
    if user_lang != "cs":
        return user_lang

    detected = detect_language_from_filename(filename)
    if detected == "ar":
        return "ar_en"   # force Arabic script
    return "cs"          # auto-detect untuk ID-EN



def transcribe_audio(audio_path: str, model, processor, device: str,
                     lang: str = "cs") -> dict:
    """
    Transkripsi satu file audio.

    Args:
        audio_path : path ke file audio
        model      : WhisperForConditionalGeneration
        processor  : WhisperProcessor
        device     : "cuda" atau "cpu"
        lang       : "id", "ar", "en", atau "cs" (deteksi otomatis)

    Returns:
        dict dengan keys: text, language, duration, processing_time
    """
    start_time = time.time()

    # Load audio
    try:
        waveform, sr = librosa.load(audio_path, sr=16000, mono=True)
    except Exception as e:
        return {"error": f"Gagal load audio: {e}", "text": "", "duration": 0}

    duration = len(waveform) / 16000

    # Pad segmen sangat pendek (<2 detik) untuk stabilisasi
    if duration < 2.0:
        pad_len  = int((2.0 - duration) * 16000)
        waveform = np.concatenate([waveform, np.zeros(pad_len, dtype=waveform.dtype)])

    # Ekstrak mel spectrogram
    inputs = processor.feature_extractor(
        waveform,
        sampling_rate=16000,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
    ).input_features.to(device)

    # Auto-detect bahasa jika mode CS
    # Ini menentukan apakah audio mengandung Arab (→ force Arabic script)
    # atau hanya ID-EN (→ auto-detect)
    filename      = Path(audio_path).name
    effective_lang = auto_detect_cs_lang(
        waveform, model, processor, device, lang, filename
    )

    # Tentukan language token
    # Untuk semua mode CS: TIDAK force bahasa apapun
    # Alasan: forced Arabic → semua output Arab (EN words hilang)
    #         forced English → Arab jadi Latin (kehilangan huruf Arab)
    # Solusi: biarkan model output natural sesuai training data CS
    forced_decoder_ids = None

    # Simpan info bahasa yang terdeteksi untuk logging
    whisper_lang = LANG_MAP.get(effective_lang, None)

    # Generate
    generate_kwargs = dict(
        forced_decoder_ids=forced_decoder_ids,
        max_new_tokens=448,
        num_beams=5,            # beam search untuk hasil lebih akurat
        no_repeat_ngram_size=3, # cegah halusinasi repetitif
    )

    with torch.no_grad():
        predicted_ids = model.generate(inputs, **generate_kwargs)

    # Decode
    transcript = processor.batch_decode(
        predicted_ids, skip_special_tokens=True
    )[0].strip()

    processing_time = time.time() - start_time
    rtf = processing_time / duration  # Real-Time Factor

    return {
        "text":            transcript,
        "language":        lang,
        "detected_lang":   effective_lang,
        "duration":        round(duration, 2),
        "processing_time": round(processing_time, 2),
        "rtf":             round(rtf, 3),
    }


def transcribe_folder(folder_path: str, model, processor, device: str,
                       lang: str = "cs", output_csv: str = None) -> list:
    """Transkripsi semua audio dalam folder."""
    folder = Path(folder_path)
    audio_files = []
    for fmt in SUPPORTED_FORMATS:
        audio_files.extend(folder.rglob(f"*{fmt}"))

    if not audio_files:
        print(f"Tidak ada file audio di: {folder_path}")
        return []

    print(f"\nDitemukan {len(audio_files)} file audio")
    print(f"{'─'*70}")
    print(f"{'File':<35} {'Dur':>6} {'RTF':>6} {'Lang':<7} {'Teks'}")
    print(f"{'─'*70}")

    results = []
    for audio_path in sorted(audio_files):
        result = transcribe_audio(str(audio_path), model, processor, device, lang)
        result["file"] = audio_path.name

        if "error" in result:
            print(f"{audio_path.name:<35} ERROR: {result['error']}")
        else:
            dur_str  = f"{result['duration']:.1f}s"
            rtf_str  = f"{result['rtf']:.2f}x"
            det_lang = result.get("detected_lang", lang).upper()
            text_preview = result["text"][:100] + "..." if len(result["text"]) > 35 else result["text"]
            print(f"{audio_path.name:<35} {dur_str:>6} {rtf_str:>6} [{det_lang:<5}] {text_preview}")

        results.append(result)

    # Simpan ke CSV jika diminta
    if output_csv and results:
        with open(output_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["file", "text", "language",
                                                    "duration", "processing_time", "rtf"])
            writer.writeheader()
            writer.writerows(results)
        print(f"\nHasil disimpan ke: {output_csv}")

    # Statistik
    valid = [r for r in results if "error" not in r]
    if valid:
        avg_rtf = sum(r["rtf"] for r in valid) / len(valid)
        total_dur = sum(r["duration"] for r in valid)
        print(f"\n{'─'*65}")
        print(f"Total audio  : {total_dur:.1f} detik ({total_dur/60:.1f} menit)")
        print(f"Avg RTF      : {avg_rtf:.3f}x {'(lebih cepat dari real-time ✓)' if avg_rtf < 1 else '(lebih lambat dari real-time)'}")
        print(f"Berhasil     : {len(valid)}/{len(results)}")

    return results


# ─── MAIN ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Transkripsi audio dengan Whisper fine-tuned trilingual ID-AR-EN"
    )
    parser.add_argument("--audio",  type=str, default=None,
                        help="Path ke satu file audio")
    parser.add_argument("--folder", type=str, default=None,
                        help="Path ke folder berisi banyak audio")
    parser.add_argument("--lang",   type=str, default="cs",
                        choices=["id", "ar", "en", "cs", "ar_en", "id_ar"],
                        help=(
                            "Bahasa audio:\n"
                            "  id    = Indonesia monolingual\n"
                            "  ar    = Arab monolingual\n"
                            "  en    = Inggris monolingual\n"
                            "  cs    = Code-switching ID-EN (deteksi otomatis)\n"
                            "  ar_en = Code-switching AR-EN (output huruf Arab)\n"
                            "  id_ar = Code-switching ID-AR (output huruf Arab)\n"
                            "Default: cs"
                        ))
    parser.add_argument("--output", type=str, default=None,
                        help="Simpan hasil ke file CSV (untuk --folder)")
    parser.add_argument("--model_dir", type=str, default=MODEL_DIR,
                        help=f"Path ke model (default: {MODEL_DIR})")
    parser.add_argument("--gpu", type=int, default=2,
                        help="GPU ID (default: 2)")
    args = parser.parse_args()

    if not args.audio and not args.folder:
        parser.error("Tentukan --audio atau --folder")

    # Set GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    # Load model
    model, processor, device = load_model(args.model_dir)

    if args.audio:
        # Mode satu file
        if not os.path.exists(args.audio):
            print(f"ERROR: File tidak ditemukan: {args.audio}")
            return

        print(f"\nTranskripsi: {args.audio}")
        print(f"Bahasa     : {args.lang} {'(deteksi otomatis)' if args.lang == 'cs' else ''}")
        print(f"{'─'*60}")

        result = transcribe_audio(args.audio, model, processor, device, args.lang)

        if "error" in result:
            print(f"ERROR: {result['error']}")
        else:
            print(f"Teks       : {result['text']}")
            print(f"Durasi     : {result['duration']}s")
            print(f"Waktu proc : {result['processing_time']}s")
            print(f"RTF        : {result['rtf']}x")

    elif args.folder:
        # Mode folder
        transcribe_folder(
            args.folder, model, processor, device,
            lang=args.lang,
            output_csv=args.output,
        )


if __name__ == "__main__":
    main()