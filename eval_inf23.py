# -*- coding: utf-8 -*-
"""
eval_inf23.py — Evaluasi held-out INF23_CS (code-switching trilingual NYATA) untuk Bab 4.5.

Memuat model utama (best_phase2 = ammarqy/whisper-small-trilingual-id-ar-en),
mentranskripsi 571 ujaran INF23, lalu menghitung WER/MER/CER dengan PROTOKOL CS
yang sama persis dengan evaluasi skripsi (normalize_for_wer, tanpa forced-language,
padding <2 dtk, no_repeat_ngram_size=3, repetition_penalty=1.1). Juga menghitung
rasio output beraksara Arab (untuk mengkuantifikasi romanisasi) dan memecah metrik
antara ujaran yang referensinya beraksara Arab vs Latin-only.

Output:
  inf23_result.json      — ringkasan metrik
  inf23_asr_cache.json   — hasil ASR mentah per ujaran (untuk post-correction nanti)

Jalankan (env lokal baru):
  /d/asr-seminar-env/Scripts/python.exe eval_inf23.py
"""
import argparse, json, os, re, sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BASE    = os.path.dirname(os.path.abspath(__file__))
RECORDS = os.path.join(BASE, "INF23_CS", "INF23_CS", "processed", "manifests", "records.json")
WAVDIR  = os.path.join(BASE, "INF23_CS", "INF23_CS", "processed", "wavs")
HF_MODEL = "ammarqy/whisper-small-trilingual-id-ar-en"
PROC_SRC = "openai/whisper-small"

ARABIC_RE = re.compile(r"[؀-ۿ]")
def has_arabic(t): return bool(ARABIC_RE.search(t or ""))

def normalize_for_wer(text, lang="cs"):
    """Identik dengan evaluate_whisper.py: lowercase (id/en/cs), buang tanda baca
    selain \\w/\\s/aksara Arab, rapikan spasi."""
    text = (text or "").strip()
    if lang in ("id", "en", "cs"):
        text = text.lower()
    text = re.sub(r"[^\w\s؀-ۿ]", " ", text)
    return " ".join(text.split())

def metrics(idx, rows, wer_m, cer_m, jiwer_mer):
    H = [normalize_for_wer(rows[i]["hyp"]) for i in idx]
    R = [normalize_for_wer(rows[i]["ref"]) for i in idx]
    pairs = [(h, r) for h, r in zip(H, R) if r.strip()]
    if not pairs:
        return None
    Hh = [h for h, _ in pairs]; Rr = [r for _, r in pairs]
    return dict(n=len(pairs),
                WER=round(wer_m.compute(predictions=Hh, references=Rr) * 100, 2),
                MER=round(jiwer_mer(Rr, Hh) * 100, 2),
                CER=round(cer_m.compute(predictions=Hh, references=Rr) * 100, 2))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=HF_MODEL)
    ap.add_argument("--num_beams", type=int, default=1)
    ap.add_argument("--max_new_tokens", type=int, default=120)
    ap.add_argument("--limit", type=int, default=0, help="batasi N (uji cepat); 0=semua")
    ap.add_argument("--out", default="inf23_result.json")
    ap.add_argument("--cache", default="inf23_asr_cache.json")
    args = ap.parse_args()

    import numpy as np, torch, librosa
    from transformers import (WhisperForConditionalGeneration, WhisperProcessor,
                              WhisperFeatureExtractor, WhisperTokenizer)
    import evaluate as hf_eval
    from jiwer import mer as jiwer_mer
    from tqdm import tqdm

    recs = json.load(open(RECORDS, encoding="utf-8"))
    if args.limit:
        recs = recs[:args.limit]
    print(f"[data] {len(recs)} ujaran INF23_CS")

    print(f"[model] memuat {args.model} ...")
    fe  = WhisperFeatureExtractor.from_pretrained(PROC_SRC)
    tok = WhisperTokenizer.from_pretrained(PROC_SRC)
    proc = WhisperProcessor(feature_extractor=fe, tokenizer=tok)
    model = WhisperForConditionalGeneration.from_pretrained(args.model)
    model.config.forced_decoder_ids = None
    model.generation_config.forced_decoder_ids = None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.eval().to(device)
    print(f"[device] {device}  |  beams={args.num_beams}")

    def asr(path):
        wav, _ = librosa.load(path, sr=16000, mono=True)
        if len(wav) / 16000 < 2.0:
            wav = np.concatenate([wav, np.zeros(int((2.0 - len(wav) / 16000) * 16000),
                                                dtype=wav.dtype)])
        feats = proc.feature_extractor(wav, sampling_rate=16000, return_tensors="pt",
                                       padding="max_length", truncation=True
                                       ).input_features.to(device)
        with torch.no_grad():
            ids = model.generate(feats,
                                 max_new_tokens=args.max_new_tokens, num_beams=args.num_beams,
                                 no_repeat_ngram_size=3, repetition_penalty=1.1)
        return proc.batch_decode(ids, skip_special_tokens=True)[0].strip()

    # Resume: muat cache yang sudah ada (tahan-crash)
    cache_path  = os.path.join(BASE, args.cache)
    marker_path = os.path.join(BASE, "inf23_current.txt")
    done = {}
    if os.path.exists(cache_path):
        try:
            for row in json.load(open(cache_path, encoding="utf-8")):
                done[row["utt_id"]] = row
        except Exception:
            done = {}

    recmap = {r["utt_id"]: r for r in recs}
    # Jika ada marker tertinggal (ujaran yang sedang diproses saat run dimatikan/hang)
    # dan belum masuk cache -> lewati (anggap hyp kosong) supaya tak macet lagi.
    if os.path.exists(marker_path):
        stuck = open(marker_path, encoding="utf-8").read().strip()
        if stuck and stuck not in done and stuck in recmap:
            print(f"[skip-hang] {stuck} memicu hang sebelumnya -> dilewati (hyp kosong)")
            t = recmap[stuck]["text"]
            done[stuck] = {"utt_id": stuck, "ref": t, "hyp": "",
                           "ref_ar": has_arabic(t), "hyp_ar": False,
                           "note": "skipped(hang)"}
            json.dump(list(done.values()), open(cache_path, "w", encoding="utf-8"),
                      ensure_ascii=False, indent=2)
        try: os.remove(marker_path)
        except OSError: pass
    print(f"[resume] {len(done)} ujaran sudah di cache")

    pending = [r for r in recs if r.get("utt_id") not in done]
    missing = 0
    for k, r in enumerate(tqdm(pending, desc="ASR INF23"), 1):
        path = os.path.join(WAVDIR, os.path.basename(r["wav_path"]))
        if not os.path.exists(path):
            missing += 1; continue
        open(marker_path, "w", encoding="utf-8").write(r["utt_id"])  # tandai sedang proses
        try:
            hyp = asr(path)
        except Exception as e:
            print(f"[skip] {r.get('utt_id')}: {e}"); hyp = ""
        done[r["utt_id"]] = {"utt_id": r.get("utt_id"), "ref": r["text"], "hyp": hyp,
                             "ref_ar": has_arabic(r["text"]), "hyp_ar": has_arabic(hyp)}
        # tulis incremental tiap ujaran -> crash hanya kehilangan 1
        json.dump(list(done.values()), open(cache_path, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
    if os.path.exists(marker_path):
        try: os.remove(marker_path)
        except OSError: pass
    if missing:
        print(f"[warn] {missing} wav tidak ditemukan, dilewati")

    rows = [done[r["utt_id"]] for r in recs if r.get("utt_id") in done]
    if len(rows) < len(recs):
        print(f"[info] {len(rows)}/{len(recs)} selesai — jalankan lagi untuk melanjutkan sisanya.")
        if len(rows) < len(recs):
            sys.exit(2)  # sinyal 'belum selesai' untuk loop retry

    wer_m = hf_eval.load("wer"); cer_m = hf_eval.load("cer")
    n = len(rows)
    all_idx = list(range(n))
    ar_idx  = [i for i in all_idx if rows[i]["ref_ar"]]
    lat_idx = [i for i in all_idx if not rows[i]["ref_ar"]]
    overall = metrics(all_idx, rows, wer_m, cer_m, jiwer_mer)
    ref_ar  = sum(r["ref_ar"] for r in rows); hyp_ar = sum(r["hyp_ar"] for r in rows)

    out = dict(model=args.model, n=n, overall=overall,
               ref_arab=f"{ref_ar}/{n}", hyp_arab=f"{hyp_ar}/{n}",
               subset_ref_arab=metrics(ar_idx, rows, wer_m, cer_m, jiwer_mer),
               subset_latin_only=metrics(lat_idx, rows, wer_m, cer_m, jiwer_mer))
    json.dump(out, open(os.path.join(BASE, args.out), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    print("\n===== HASIL INF23_CS (held-out code-switching trilingual) =====")
    print(f"  N            : {n}")
    print(f"  WER          : {overall['WER']}%")
    print(f"  MER          : {overall['MER']}%")
    print(f"  CER          : {overall['CER']}%")
    print(f"  Ref aksara Arab : {ref_ar}/{n} ({100*ref_ar/max(n,1):.1f}%)")
    print(f"  Hyp aksara Arab : {hyp_ar}/{n} ({100*hyp_ar/max(n,1):.1f}%)  <- rendah = romanisasi")
    print(f"  Subset ref-Arab   : {out['subset_ref_arab']}")
    print(f"  Subset Latin-only : {out['subset_latin_only']}")
    print(f"\n[OK] -> {args.out} , {args.cache}")

if __name__ == "__main__":
    main()
