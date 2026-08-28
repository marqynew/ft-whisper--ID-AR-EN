# -*- coding: utf-8 -*-
"""
asr_correct.py
==============
Pipeline audio file → Whisper ASR → Qwen3 post-correction → teks code-switching benar.

Alur:
  File Audio (.wav/.mp3/dll)
        ↓
  Whisper fine-tuned (best_phase2)   ← transkripsi, mungkin masih romanisasi Arab
        ↓
  Qwen3-32B via Groq API             ← restorasi huruf Arab, bersihkan hallucination
        ↓
  Teks CS yang benar (ID-AR-EN mixed-script)

Cara penggunaan:
  # Satu file audio
  python3 asr_correct.py --audio rekaman.wav

  # Satu file, tampilkan diff ASR vs hasil koreksi
  python3 asr_correct.py --audio rekaman.wav --verbose

  # Folder berisi banyak audio (puluhan file)
  python3 asr_correct.py --folder /path/ke/audio

  # Folder + simpan hasil ke CSV
  python3 asr_correct.py --folder /path/ke/audio --output hasil.csv

  # Folder + verbose + pilih GPU lain
  python3 asr_correct.py --folder /path/ke/audio --verbose --gpu 0

  # Skip post-correction (hanya Whisper saja, untuk perbandingan)
  python3 asr_correct.py --audio rekaman.wav --no_correct

ENV yang wajib diset:
  export GROQ_API_KEY="gsk_..."    # Daftar gratis: https://console.groq.com

Sitasi (untuk paper):
  Qwen Team. (2025). Qwen3 Technical Report. arXiv:2505.09388.
"""

import argparse
import csv
import os
import re
import sys
import time
from pathlib import Path

# ─── KONFIGURASI DEFAULT ─────────────────────────────────────────────────────

MODEL_DIR  = "/experiment-storage/chaidir/ammar-willy-2026/Ammar/checkpoints/best_phase2"
BASE_MODEL = "openai/whisper-small"
GPU_ID     = "2"

GROQ_MODEL   = "qwen/qwen3-32b"
GROQ_MAX_TOK = 512
GROQ_RETRY   = 3
GROQ_DELAY   = 5      # detik antar retry (rate limit Groq free tier)
GROQ_REQ_GAP = 2.1   # jeda antar request batch (Groq: 30 RPM free tier)

SAMPLERATE  = 16000
PAD_MIN_SEC = 2.0     # pad audio < 2 detik agar Whisper stabil

SUPPORTED_FORMATS = [".wav", ".mp3", ".flac", ".m4a", ".ogg", ".webm"]


# ─── SYSTEM PROMPT ───────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
Kamu adalah spesialis koreksi transkripsi ASR untuk percakapan trilingual \
Indonesia-Arab-Inggris (ID-AR-EN) yang mengandung fenomena code-switching (CS).

## MASALAH YANG DIPERBAIKI
Whisper sering meromanisasi kata Arab:
  "ya akhi uridu" → seharusnya "يا أخي أريد"
Tugasmu: kembalikan ke mixed-script yang benar.

## ATURAN — IKUTI KETAT

### 1. Restorasi Script Arab
Kata Arab yang masih Latin WAJIB dikembalikan ke huruf Arab Unicode.
Referensi cepat:
  ya akhi/akh   → يا أخي      |  shukran      → شكراً
  uridu/uriid   → أريد         |  inshallah    → إن شاء الله
  ila           → إلى          |  yallah       → يلا
  hal           → هل           |  habibi       → حبيبي
  ana           → أنا          |  mafi         → ما فيه
  wallah        → والله        |  mumkin       → ممكن
  yani/ya'ni    → يعني         |  tayib/tayyib → طيب
  khalas        → خلاص         |  ahlan        → أهلاً
  min fadlak    → من فضلك      |  aiwa         → أيوا
  la (Arab)     → لا           |  kaman        → كمان
  maafi mushkila → ما في مشكلة |  salam        → سلام

### 2. Pertahankan Kata Indonesia
JANGAN ubah: bisa, bantu, mau, sudah, untuk, tolong, maaf, terima kasih,
silakan, bagaimana, kenapa, karena, iya, tidak, nanti, gimana, dong, lah,
kan, juga, kalau, supaya, sini, sana, emang.

### 3. Pertahankan Kata Inggris
JANGAN ubah: book, flight, schedule, meeting, deadline, ok, please,
thank you, sorry, help, check, update, confirm, cancel, yes, no,
email, chat, call, reply, online, offline, forward, copy.

### 4. Bersihkan Artefak Whisper
- Hapus repetisi tanpa makna: "iya iya iya" → "iya"
- Hapus noise token: [music], [applause], (laughter), <unk>, [BLANK]
- Hapus filler tanpa makna: uh, um, er (kecuali jelas disengaja)
- Jangan hapus kata bermakna walau pendek

### 5. Preservasi Urutan & Isi
- Jangan susun ulang kalimat
- Jangan tambah kata yang tidak ada di input
- Jangan ubah dialek atau gaya informal

### 6. DILARANG: Substitusi Kata Latin-ke-Latin
- TUGASMU HANYA mengubah SCRIPT (Latin Arab → Unicode Arab), BUKAN mengganti
  satu kata Latin dengan kata Latin lain yang "lebih masuk akal".
- Jika sebuah kata sudah dalam bahasa Indonesia atau Inggris (huruf Latin)
  dan TIDAK termasuk daftar kosakata Arab di Aturan #1, JANGAN diubah —
  meskipun menurutmu kata itu terdengar "salah" atau "tidak nyambung".
- Contoh: jika input mengandung "tranquil umrah" atau "inklud madinah",
  JANGAN diubah menjadi "travel umrah" atau "include madinah" — itu BUKAN
  tugasmu, itu adalah kesalahan akustik model ASR yang harus dibiarkan
  apa adanya untuk keperluan evaluasi.
- Index kosakata Arab di Aturan #1 adalah DAFTAR TERTUTUP (closed list).
  Kata Latin di luar daftar itu = JANGAN disentuh, titik.

## OUTPUT
Kembalikan HANYA teks hasil koreksi.
Tanpa penjelasan, label, tanda kutip, markdown, atau komentar apapun.
Jika input kosong atau hanya noise → kembalikan string kosong.
/no_think
"""

FEW_SHOT = [
    (
        "ya akhi uridu book flight ila jeddah hal bisa bantu schedule",
        "يا أخي أريد book flight إلى جدة هل bisa bantu schedule",
    ),
    (
        "ana mau pergi ke meeting tapi mafi waktu habibi",
        "أنا mau pergi ke meeting tapi ما فيه waktu حبيبي",
    ),
    (
        "shukran kamu sudah bantu wallah ana senang sekali",
        "شكراً kamu sudah bantu والله أنا senang sekali",
    ),
    (
        "inshallah kita bisa confirm deadline besok ok",
        "إن شاء الله kita bisa confirm deadline besok ok",
    ),
    (
        "iya iya iya iya tolong check email ana ya habibi",
        "iya tolong check email أنا ya حبيبي",
    ),
    (
        "yani ana mau tanya mumkin kita reschedule meeting ini",
        "يعني أنا mau tanya ممكن kita reschedule meeting ini",
    ),
    (
        "khalas sudah selesai tayib kita lanjut besok saja",
        "خلاص sudah selesai طيب kita lanjut besok saja",
    ),
    (
        "min fadlak bisa bantu ana check file ini aiwa",
        "من فضلك bisa bantu أنا check file ini أيوا",
    ),
    (
        "aku butuh tranquil umrah simpel tapi inklud madinah visit",
        "aku butuh tranquil umrah simpel tapi inklud madinah visit",
    ),
]


def _build_user_prompt(asr_text: str) -> str:
    """Bangun user message: few-shot examples + teks target."""
    lines = ["Contoh koreksi ASR trilingual ID-AR-EN:\n"]
    for asr, ref in FEW_SHOT:
        lines.append(f"Input : {asr}")
        lines.append(f"Output: {ref}\n")
    lines += ["---", f"Input : {asr_text.strip()}", "Output:"]
    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════════
# KELAS 1 — WHISPER ASR
# ═══════════════════════════════════════════════════════════════════════════════

class WhisperASR:
    """Load Whisper fine-tuned sekali, transkripsi banyak file."""

    def __init__(self, model_dir: str, gpu_id: str):
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
        self._load(model_dir)

    def _load(self, model_dir: str):
        try:
            import torch
            from transformers import (
                WhisperFeatureExtractor,
                WhisperForConditionalGeneration,
                WhisperProcessor,
                WhisperTokenizer,
            )
        except ImportError as e:
            print(f"ERROR: {e}\n  pip install torch transformers", file=sys.stderr)
            sys.exit(1)

        print(f"[Whisper] Loading dari: {model_dir} ...")
        fe         = WhisperFeatureExtractor.from_pretrained(BASE_MODEL)
        tok        = WhisperTokenizer.from_pretrained(BASE_MODEL)
        self.proc  = WhisperProcessor(feature_extractor=fe, tokenizer=tok)
        self.model = WhisperForConditionalGeneration.from_pretrained(model_dir)
        self.model.config.forced_decoder_ids           = None
        self.model.generation_config.forced_decoder_ids = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.eval()
        self.model.to(self.device)
        self._torch = torch
        print(f"[Whisper] Siap di {self.device.upper()}\n")

    def transcribe(self, audio_path: str) -> dict:
        """
        Transkripsi satu file audio.

        Returns:
            dict: {text, duration, rtf, error (opsional)}
        """
        try:
            import librosa
            import numpy as np
        except ImportError:
            print("ERROR: pip install librosa numpy", file=sys.stderr)
            sys.exit(1)

        t_start = time.time()

        # Load audio
        try:
            wav, _ = librosa.load(audio_path, sr=SAMPLERATE, mono=True)
        except Exception as e:
            return {"text": "", "duration": 0.0, "rtf": 0.0, "error": str(e)}

        duration = len(wav) / SAMPLERATE

        # Pad audio terlalu pendek
        if duration < PAD_MIN_SEC:
            pad_len = int((PAD_MIN_SEC - duration) * SAMPLERATE)
            wav = np.concatenate([wav, np.zeros(pad_len, dtype=wav.dtype)])

        # Ekstrak fitur mel
        inputs = self.proc.feature_extractor(
            wav,
            sampling_rate=SAMPLERATE,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
        ).input_features.to(self.device)

        # Generate
        with self._torch.no_grad():
            ids = self.model.generate(
                inputs,
                forced_decoder_ids=None,
                max_new_tokens=448,
                num_beams=5,
                no_repeat_ngram_size=3,
            )

        text = self.proc.batch_decode(ids, skip_special_tokens=True)[0].strip()
        elapsed = time.time() - t_start

        return {
            "text":     text,
            "duration": round(duration, 2),
            "rtf":      round(elapsed / duration, 3) if duration > 0 else 0.0,
        }


# ═══════════════════════════════════════════════════════════════════════════════
# KELAS 2 — QWEN3 POST-CORRECTOR
# ═══════════════════════════════════════════════════════════════════════════════

class LLMCorrector:
    """Post-correction Qwen3-32B via Groq API."""

    def __init__(self, model: str = GROQ_MODEL):
        try:
            from groq import Groq
        except ImportError:
            print("ERROR: pip install groq", file=sys.stderr)
            sys.exit(1)

        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            print("ERROR: GROQ_API_KEY belum di-set.", file=sys.stderr)
            print("  1. Daftar gratis: https://console.groq.com", file=sys.stderr)
            print("  2. export GROQ_API_KEY='gsk_...'", file=sys.stderr)
            sys.exit(1)

        self.client = Groq(api_key=api_key)
        self.model  = model
        print(f"[Corrector] {model} via Groq siap\n")

    def correct(self, text: str) -> str:
        """
        Koreksi satu teks ASR.
        Jika gagal semua retry → kembalikan teks asli (fallback aman).
        """
        if not text or not text.strip():
            return ""

        user_prompt = _build_user_prompt(text)

        for attempt in range(1, GROQ_RETRY + 1):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    max_tokens=GROQ_MAX_TOK,
                    temperature=0.1,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user",   "content": user_prompt},
                    ],
                )
                out = resp.choices[0].message.content.strip()

                # Bersihkan artefak label yang mungkin muncul
                for prefix in ("Output:", "Benar:", "Hasil:"):
                    if out.startswith(prefix):
                        out = out[len(prefix):].strip()

                # Strip thinking block Qwen3 (<think>...</think>)
                if "<think>" in out:
                    out = re.sub(r"<think>.*?</think>", "", out,
                                 flags=re.DOTALL).strip()

                return out.strip('"').strip("'")

            except Exception as e:
                msg   = str(e)
                wait  = GROQ_DELAY * attempt
                label = "Rate limit" if ("rate_limit" in msg.lower() or "429" in msg) \
                        else "API error"
                print(f"  [{label}] {e} — tunggu {wait}s "
                      f"(percobaan {attempt}/{GROQ_RETRY})", file=sys.stderr)
                if attempt < GROQ_RETRY:
                    time.sleep(wait)

        # Semua retry gagal → fallback ke teks asli
        print("  [Fallback] Kembalikan teks ASR asli.", file=sys.stderr)
        return text


# ═══════════════════════════════════════════════════════════════════════════════
# FUNGSI UTAMA
# ═══════════════════════════════════════════════════════════════════════════════

def print_result(fname: str, asr: str, corrected: str,
                 duration: float, rtf: float, verbose: bool):
    """Cetak hasil ke terminal dengan format bersih."""
    if verbose:
        print(f"  File     : {fname}")
        print(f"  Durasi   : {duration}s  |  RTF: {rtf}x")
        print(f"  ASR      : {asr}")
        print(f"  Koreksi  : \033[1;32m{corrected}\033[0m")   # hijau tebal
        print()
    else:
        preview  = corrected[:65] + "…" if len(corrected) > 65 else corrected
        rtf_tag  = f"[RTF={rtf:.2f}x]"
        print(f"  {rtf_tag}  {preview}")


def run_single(audio_path: str, asr_engine: WhisperASR,
               corrector, verbose: bool):
    """Proses satu file audio."""
    if not Path(audio_path).exists():
        print(f"ERROR: File tidak ditemukan: {audio_path}", file=sys.stderr)
        sys.exit(1)

    print(f"\n{'═'*65}")
    print(f"  File  : {audio_path}")
    print(f"{'─'*65}")

    result = asr_engine.transcribe(audio_path)

    if "error" in result:
        print(f"  ERROR transkripsi: {result['error']}")
        return

    asr_text  = result["text"]
    corrected = corrector.correct(asr_text) if corrector else asr_text

    if verbose or corrector is None:
        print(f"  ASR raw : {asr_text}")
        print(f"  Koreksi : \033[1;32m{corrected}\033[0m")
        print(f"  Durasi  : {result['duration']}s  |  RTF: {result['rtf']}x")
    else:
        print(f"  ASR     : {asr_text}")
        print(f"  Koreksi : \033[1;32m{corrected}\033[0m")
        print(f"  Durasi  : {result['duration']}s  |  RTF: {result['rtf']}x")

    print(f"{'═'*65}\n")


def run_folder(folder_path: str, asr_engine: WhisperASR,
               corrector, output_csv: str, verbose: bool):
    """Proses semua file audio di folder, opsional simpan CSV."""
    folder = Path(folder_path)
    if not folder.exists():
        print(f"ERROR: Folder tidak ditemukan: {folder_path}", file=sys.stderr)
        sys.exit(1)

    # Kumpulkan semua file audio
    files = []
    for fmt in SUPPORTED_FORMATS:
        files.extend(folder.rglob(f"*{fmt}"))
    files = sorted(files)

    if not files:
        print(f"Tidak ada file audio di: {folder_path}")
        return

    do_correct = corrector is not None
    print(f"{'═'*70}")
    print(f"  Folder     : {folder_path}")
    print(f"  Ditemukan  : {len(files)} file audio")
    print(f"  Koreksi LLM: {'aktif — Qwen3-32B (Groq)' if do_correct else 'nonaktif (--no_correct)'}")
    if output_csv:
        print(f"  Output CSV : {output_csv}")
    print(f"{'─'*70}")
    print(f"  {'No':<4} {'File':<38} {'Dur':>5} {'RTF':>6}  Hasil Koreksi")
    print(f"{'─'*70}")

    results = []
    for i, fpath in enumerate(files, 1):
        print(f"  {i:<4} {fpath.name:<38}", end=" ", flush=True)

        result = asr_engine.transcribe(str(fpath))

        if "error" in result:
            print(f"ERROR: {result['error']}")
            continue

        asr_text  = result["text"]
        corrected = corrector.correct(asr_text) if do_correct else asr_text

        # Print ringkas
        dur_s   = f"{result['duration']}s"
        rtf_s   = f"{result['rtf']:.2f}x"
        preview = corrected[:30] + "…" if len(corrected) > 30 else corrected
        print(f"{dur_s:>5} {rtf_s:>6}  {preview}")

        # Verbose: cetak diff di bawahnya
        if verbose:
            print(f"       ASR    : {asr_text}")
            print(f"       Koreksi: \033[1;32m{corrected}\033[0m")

        results.append({
            "no":             i,
            "file":           fpath.name,
            "text_asr":       asr_text,
            "text_corrected": corrected,
            "duration_s":     result["duration"],
            "rtf":            result["rtf"],
        })

        # Jeda Groq rate limit (hanya jika post-correction aktif)
        if do_correct and i < len(files):
            time.sleep(GROQ_REQ_GAP)

    # ── Statistik ────────────────────────────────────────────────────────────
    if results:
        avg_rtf   = sum(r["rtf"] for r in results) / len(results)
        total_dur = sum(r["duration_s"] for r in results)
        print(f"{'─'*70}")
        print(f"  Berhasil   : {len(results)}/{len(files)} file")
        print(f"  Total audio: {total_dur:.1f}s ({total_dur/60:.1f} menit)")
        print(f"  Avg RTF    : {avg_rtf:.3f}x "
              f"({'✓ lebih cepat dari real-time' if avg_rtf < 1 else 'lebih lambat dari real-time'})")
        print(f"{'═'*70}\n")

    # ── Simpan CSV ────────────────────────────────────────────────────────────
    if output_csv and results:
        with open(output_csv, "w", newline="", encoding="utf-8") as f:
            fieldnames = ["no", "file", "text_asr", "text_corrected",
                          "duration_s", "rtf"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)
        print(f"  Hasil disimpan → {output_csv}\n")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Pipeline: Audio File → Whisper ASR → Qwen3 Post-Correction → CS Text\n"
            "Mendukung satu file (--audio) atau folder (--folder)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Contoh:\n"
            "  python3 asr_correct.py --audio rekaman.wav\n"
            "  python3 asr_correct.py --folder /data/audio --output hasil.csv --verbose\n"
            "  python3 asr_correct.py --audio rekaman.wav --no_correct\n"
        ),
    )

    # ── Mode input (salah satu wajib) ────────────────────────────────────────
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--audio",  type=str,
        help="Path ke satu file audio (wav/mp3/flac/m4a/ogg/webm)",
    )
    input_group.add_argument(
        "--folder", type=str,
        help="Path ke folder berisi banyak file audio",
    )

    # ── Output & tampilan ────────────────────────────────────────────────────
    parser.add_argument(
        "--output",  type=str, default=None,
        help="Simpan hasil ke CSV (khusus --folder, default: tidak disimpan)",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Tampilkan teks ASR asli vs hasil koreksi secara detail",
    )

    # ── Kontrol model ────────────────────────────────────────────────────────
    parser.add_argument(
        "--no_correct", action="store_true",
        help="Nonaktifkan LLM post-correction (hanya tampilkan output Whisper)",
    )
    parser.add_argument(
        "--model_dir", type=str, default=MODEL_DIR,
        help=f"Path checkpoint Whisper fine-tuned (default: {MODEL_DIR})",
    )
    parser.add_argument(
        "--llm_model", type=str, default=GROQ_MODEL,
        help=f"Model Groq untuk koreksi (default: {GROQ_MODEL})",
    )
    parser.add_argument(
        "--gpu", type=str, default=GPU_ID,
        help=f"GPU ID untuk Whisper (default: {GPU_ID})",
    )

    args = parser.parse_args()

    # ── Inisialisasi komponen ─────────────────────────────────────────────────
    asr_engine = WhisperASR(model_dir=args.model_dir, gpu_id=args.gpu)
    corrector  = None if args.no_correct else LLMCorrector(model=args.llm_model)

    # ── Jalankan pipeline ─────────────────────────────────────────────────────
    if args.audio:
        run_single(args.audio, asr_engine, corrector, verbose=args.verbose)
    else:
        run_folder(
            args.folder, asr_engine, corrector,
            output_csv=args.output,
            verbose=args.verbose,
        )


if __name__ == "__main__":
    main()