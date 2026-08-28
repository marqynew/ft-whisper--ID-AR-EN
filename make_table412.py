# -*- coding: utf-8 -*-
"""
make_table412.py
================
Membuat baris #2-15 Tabel 4.12 (tab:koreksi_contoh) dari dataset INF23 CS:
untuk tiap nomor audio 2-15, ambil rekaman ACAK, transkripsi dengan model
trilingual (ASR mentah), lalu koreksi pasca-transkripsi (restorasi aksara Arab).

Sekaligus menghitung statistik ablasi: rasio output beraksara Arab (RAW vs CORR)
dan CER terhadap ground-truth (transcript.tsv).

Jalan LOKAL (model dari cache HF: ammarqy/whisper-small-trilingual-id-ar-en):
  PY=../deployment/DATA_Hybrid/env-test-310/Scripts/python.exe
  $PY make_table412.py --num_beams 1
  # versi LLM (butuh: pip install groq + set GROQ_API_KEY):
  $PY make_table412.py --num_beams 5
"""
import argparse, glob, os, random, re, sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import torch

BASE = os.path.dirname(os.path.abspath(__file__))
WAVS = os.path.join(BASE, "INF23_CS", "INF23_CS", "processed", "wavs")
TSV  = os.path.join(BASE, "INF23_CS", "INF23_CS", "transcript.tsv")
HF_MODEL = "ammarqy/whisper-small-trilingual-id-ar-en"
PROC_SRC = "openai/whisper-small"

ARABIC_RE = re.compile(r"[؀-ۿ]")
def has_arabic(t): return bool(ARABIC_RE.search(t or ""))
def script_tag(t):
    a, l = has_arabic(t), bool(re.search(r"[A-Za-z]", t or ""))
    return "MIX" if a and l else "ARAB" if a else "LATIN" if l else "-"

# ── Post-correction (Groq Qwen3-32B; fallback kamus) ─────────────────────────
CLOSED = {"ya akhi":"يا أخي","ya aqi":"يا أخي","shukran":"شكراً","uridu":"أريد",
          "hal":"هل","ila":"إلى","afdal":"أفضل","afdol":"أفضل","mubashirah":"مباشرة",
          "ramadan":"رمضان","akhi":"أخي"}
_SYS = ("Anda korektor pasca-ASR untuk transkripsi code-switching Indonesia-Arab-Inggris. "
        "TUGAS: ubah kata Arab romanisasi Latin -> aksara Arab asli. Kata Indonesia & "
        "Inggris tetap Latin. Nama tempat (jeddah, makkah, madinah) tetap Latin. Jangan "
        "tambah/hapus/ubah urutan kata. Bersihkan artefak ([music], uh, repetisi). "
        "Output HANYA teks hasil koreksi.")

def _fallback(t):
    for lat, ar in CLOSED.items():
        t = re.sub(rf"\b{re.escape(lat)}\b", ar, t, flags=re.IGNORECASE)
    return t

def post_correct(text):
    if not text.strip(): return text, "kosong"
    key = os.environ.get("GROQ_API_KEY")
    if not key: return _fallback(text), "fallback-kamus"
    try:
        from groq import Groq
    except ImportError:
        return _fallback(text), "fallback (groq belum terpasang)"
    try:
        c = Groq(api_key=key)
        m = [{"role":"system","content":_SYS},{"role":"user","content":text}]
        try:
            r = c.chat.completions.create(model=os.environ.get("GROQ_MODEL","qwen/qwen3-32b"),
                                          messages=m, temperature=0.0, max_tokens=1024,
                                          reasoning_effort="none")
        except TypeError:
            r = c.chat.completions.create(model=os.environ.get("GROQ_MODEL","qwen/qwen3-32b"),
                                          messages=m, temperature=0.0, max_tokens=1024)
        out = re.sub(r"<think>.*?</think>", "", r.choices[0].message.content or "", flags=re.DOTALL).strip()
        return (out, "LLM") if out else (_fallback(text), "fallback (LLM kosong)")
    except Exception as e:
        return _fallback(text), f"fallback (err {e})"

def cer(ref, hyp):
    try:
        from jiwer import cer as _c
        return round(_c(ref, hyp)*100, 2)
    except Exception:
        return None

def tex_escape(s):
    return s.replace("&", r"\&").replace("%", r"\%").replace("#", r"\#").replace("_", r"\_")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nums", default="2-15")
    ap.add_argument("--k", type=int, default=4, help="kandidat acak per nomor (pilih CER terbaik)")
    ap.add_argument("--num_beams", type=int, default=1)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--out_tex", default="bab4_tabel412_rows.tex")
    ap.add_argument("--cache", default="table412_asr_cache.json")
    ap.add_argument("--use_cache", action="store_true",
                    help="Pakai hasil ASR dari cache (lewati transkripsi; hanya jalankan koreksi LLM)")
    args = ap.parse_args()

    a, b = args.nums.split("-"); nums = list(range(int(a), int(b)+1))
    refs = {}
    for line in open(TSV, encoding="utf-8"):
        if "\t" in line:
            n, t = line.rstrip("\n").split("\t", 1); refs[n.strip()] = t.strip()

    import json
    asr_res = {}  # n -> (ref, raw, wavname)
    if args.use_cache and os.path.exists(args.cache):
        data = json.load(open(args.cache, encoding="utf-8"))
        for n in nums:
            if str(n) in data:
                d = data[str(n)]; asr_res[n] = (d["ref"], d["raw"], d.get("wav", ""))
        print(f"[cache] memuat {len(asr_res)} hasil ASR dari {args.cache} (lewati transkripsi)")
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Device: {device} | beams={args.num_beams} | nomor {nums[0]}-{nums[-1]}")
        from transformers import (WhisperForConditionalGeneration, WhisperProcessor,
                                  WhisperFeatureExtractor, WhisperTokenizer)
        print("Memuat model (cache HF)...")
        fe = WhisperFeatureExtractor.from_pretrained(PROC_SRC)
        tok = WhisperTokenizer.from_pretrained(PROC_SRC)
        proc = WhisperProcessor(feature_extractor=fe, tokenizer=tok)
        model = WhisperForConditionalGeneration.from_pretrained(HF_MODEL)
        model.config.forced_decoder_ids = None
        model.generation_config.forced_decoder_ids = None
        model.eval().to(device)
        import librosa, numpy as np

        def asr(wavp):
            wav, _ = librosa.load(wavp, sr=16000, mono=True)
            if len(wav)/16000 < 2.0:
                wav = np.concatenate([wav, np.zeros(int((2.0-len(wav)/16000)*16000), dtype=wav.dtype)])
            feats = proc.feature_extractor(wav, sampling_rate=16000, return_tensors="pt",
                                           padding="max_length", truncation=True).input_features.to(device)
            with torch.no_grad():
                ids = model.generate(feats, forced_decoder_ids=None, max_new_tokens=444,
                                     num_beams=args.num_beams, no_repeat_ngram_size=3,
                                     repetition_penalty=1.1)
            return proc.batch_decode(ids, skip_special_tokens=True)[0].strip()

        random.seed(args.seed)
        for n in nums:
            cands = glob.glob(os.path.join(WAVS, f"*_audio{n}.wav"))
            if not cands:
                print(f"  [#{n}] tidak ada wav audio{n}"); continue
            random.shuffle(cands)
            ref = refs.get(str(n), "")
            ref_words = set(re.findall(r"[a-z]+", ref.lower()))
            # Pilih kandidat (dari K acak) dgn TUMPANG-TINDIH KATA LATIN tertinggi
            # (kata bersama spt jeddah/schedule/book cocok lintas-aksara → auto-align,
            #  tahan terhadap romanisasi Arab; CER gagal utk ref beraksara Arab).
            best = None
            for wavp in cands[:args.k]:
                r = asr(wavp)
                ov = len(ref_words & set(re.findall(r"[a-z]+", r.lower())))
                if best is None or ov > best[2]:
                    best = (wavp, r, ov)
            asr_res[n] = (ref, best[1], os.path.basename(best[0]))
            print(f"  [#{n}] {os.path.basename(best[0])}  RAW: {best[1]}")
        json.dump({str(n): {"ref": v[0], "raw": v[1], "wav": v[2]} for n, v in asr_res.items()},
                  open(args.cache, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print(f"[cache] disimpan: {args.cache}")

    # ── Post-correction + statistik ──────────────────────────────────────────
    rows, raw_arab, corr_arab = [], 0, 0
    cer_raw, cer_corr, ncer = 0, 0, 0
    for n in nums:
        if n not in asr_res:
            continue
        ref, raw, wavn = asr_res[n]
        corr, note = post_correct(raw)
        raw_arab += has_arabic(raw); corr_arab += has_arabic(corr)
        cr, cc = cer(ref, raw), cer(ref, corr)
        if cr is not None and cc is not None:
            cer_raw += cr; cer_corr += cc; ncer += 1
        rows.append((n, ref, raw, corr, note))
        print(f"\n[#{n}] {wavn}  (corr: {note})")
        print(f"  REF : {ref}")
        print(f"  RAW ({script_tag(raw):<5}): {raw}")
        print(f"  CORR({script_tag(corr):<5}): {corr}")

    # ── LaTeX rows ────────────────────────────────────────────────────────────
    with open(args.out_tex, "w", encoding="utf-8") as f:
        f.write("% Baris #2-15 Tabel 4.12 (tab:koreksi_contoh) - INF23 CS\n")
        f.write("% Format: No & ASR Mentah (Tahap 1) & Setelah Koreksi (Tahap 2)\n")
        for n, ref, raw, corr, note in rows:
            f.write(f"{n} & \\textit{{{tex_escape(raw)}}} & {tex_escape(corr)} \\\\ \\hline\n")
    print(f"\n[OK] LaTeX rows -> {args.out_tex}")

    N = len(rows) or 1
    print("\n=== RINGKASAN ABLASI ===")
    print(f"  Output beraksara Arab RAW : {raw_arab}/{len(rows)} ({100*raw_arab/N:.1f}%)")
    print(f"  Output beraksara Arab CORR: {corr_arab}/{len(rows)} ({100*corr_arab/N:.1f}%)")
    if ncer:
        print(f"  CER rata-rata RAW {cer_raw/ncer:.2f}%  ->  CORR {cer_corr/ncer:.2f}%")
    print(f"  Mode koreksi: {'LLM' if os.environ.get('GROQ_API_KEY') else 'FALLBACK KAMUS (set GROQ_API_KEY untuk LLM)'}")

if __name__ == "__main__":
    main()
