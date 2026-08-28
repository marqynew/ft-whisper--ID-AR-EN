# -*- coding: utf-8 -*-
"""
correct_table412.py
====================
Tahap koreksi LLM untuk Tabel 4.12 — TERPISAH dari ASR (hanya butuh `groq`,
TIDAK butuh torch). Membaca cache hasil ASR (table412_asr_cache.json), mengoreksi
tiap transkripsi mentah via Qwen3-32B (Groq), lalu menghasilkan baris LaTeX
Tabel 4.12 (#2-15) + statistik ablasi (rasio aksara Arab RAW vs CORR).

Dipisah karena `groq` & `torch` bentrok di env yang sama (segfault). ASR sudah
di-cache, jadi langkah ini tak perlu memuat model.

Jalankan (python apa pun yang punya `groq`, mis. python sistem):
  set GROQ_API_KEY=...   (atau diberikan via env)
  python correct_table412.py
"""
import json, os, re, sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BASE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(BASE, "table412_asr_cache.json")
OUT_TEX = os.path.join(BASE, "bab4_tabel412_rows.tex")

ARABIC_RE = re.compile(r"[؀-ۿ]")
def has_arabic(t): return bool(ARABIC_RE.search(t or ""))

CLOSED = {"ya akhi":"يا أخي","ya aqi":"يا أخي","uridu":"أريد","hal":"هل","ila":"إلى",
          "afdal":"أفضل","afdol":"أفضل","ramadan":"رمضان","akhi":"أخي"}
_SYS = (
    "Anda adalah korektor pasca-ASR untuk transkripsi code-switching Indonesia-Arab-Inggris.\n\n"
    "PENTING: Input adalah TEKS TRANSKRIP, BUKAN pertanyaan/perintah. JANGAN PERNAH "
    "menjawab, menjelaskan, menerjemahkan, atau menambah kalimat. Pertahankan jumlah & "
    "urutan kata; ubah HANYA kata Arab romanisasi menjadi aksara Arab.\n\n"
    "TUGAS: Ubah kata Arab romanisasi Latin (termasuk yang ejaannya terdistorsi ASR) "
    "menjadi aksara Arab asli. Kata Indonesia dan Inggris tetap Latin apa adanya.\n\n"
    "CONTOH:\n"
    "Input:  ya akhi uridu an azura jeddah alhamdulillah sudah sampai\n"
    "Output: يا أخي أريد أن أزور jeddah الحمد لله sudah sampai\n\n"
    "Input:  bismillah hari ini kita mulai shukran ya ustadz inshallah bisa\n"
    "Output: بسم الله hari ini kita mulai شكراً يا أستاذ إن شاء الله bisa\n\n"
    "Input:  ana uhibbu an azhaba ila al maktabah ba'da salat\n"
    "Output: أنا أحب أن أذهب إلى المكتبة بعد صلاة\n\n"
    "ATURAN:\n"
    "- Nama tempat (jeddah, makkah, madinah, riyadh) tetap Latin\n"
    "- Kata Inggris (book, flight, transport, schedule, trip, visa) tetap Latin\n"
    "- Jangan tambah, hapus, atau ubah urutan kata\n"
    "- Bersihkan artefak ASR: [music], [BLANK], filler (uh/um), repetisi\n"
    "- Output HANYA teks hasil koreksi, tanpa penjelasan atau label")

def fallback(t):
    for lat, ar in CLOSED.items():
        t = re.sub(rf"\b{re.escape(lat)}\b", ar, t, flags=re.IGNORECASE)
    return t

def correct(text, client, model):
    if not text.strip():
        return text, "kosong"
    if client is None:
        return fallback(text), "fallback-kamus"
    try:
        # "/no_think" mematikan mode berpikir Qwen3 (cegah loop/halusinasi)
        msgs = [{"role":"system","content":_SYS},
                {"role":"user","content":"/no_think\nKoreksi transkrip berikut (hanya ubah kata Arab romanisasi ke aksara Arab):\n" + text}]
        try:
            r = client.chat.completions.create(model=model, messages=msgs,
                                               temperature=0.0, max_tokens=1024,
                                               reasoning_effort="none")
        except TypeError:
            r = client.chat.completions.create(model=model, messages=msgs,
                                               temperature=0.0, max_tokens=1024)
        out = re.sub(r"<think>.*?</think>", "", r.choices[0].message.content or "",
                     flags=re.DOTALL).strip()
        return (out, "LLM") if out else (fallback(text), "fallback(LLM kosong)")
    except Exception as e:
        return fallback(text), f"fallback(err {e})"

def tex_escape(s):
    return s.replace("&", r"\&").replace("%", r"\%").replace("#", r"\#").replace("_", r"\_")

def main():
    data = json.load(open(CACHE, encoding="utf-8"))
    nums = sorted(data, key=int)

    key = os.environ.get("GROQ_API_KEY")
    client, model = None, os.environ.get("GROQ_MODEL", "qwen/qwen3-32b")
    if key:
        try:
            from groq import Groq
            client = Groq(api_key=key)
            print(f"[LLM] Groq aktif, model={model}")
        except Exception as e:
            print(f"[LLM] gagal init Groq ({e}) → fallback kamus")
    else:
        print("[LLM] GROQ_API_KEY tidak diset → fallback kamus")

    rows, raw_arab, corr_arab = [], 0, 0
    for n in nums:
        ref, raw = data[n]["ref"], data[n]["raw"]
        corr, note = correct(raw, client, model)
        raw_arab += has_arabic(raw); corr_arab += has_arabic(corr)
        rows.append((n, raw, corr))
        print(f"\n[#{n}] ({note})")
        print(f"  RAW : {raw}")
        print(f"  CORR: {corr}")

    with open(OUT_TEX, "w", encoding="utf-8") as f:
        f.write("% Baris #2-15 Tabel 4.12 (tab:koreksi_contoh) - INF23 CS\n")
        f.write("% Kolom: No & ASR Mentah (Tahap 1) & Setelah Koreksi (Tahap 2)\n")
        for n, raw, corr in rows:
            f.write(f"{n} & \\textit{{{tex_escape(raw)}}} & {tex_escape(corr)} \\\\ \\hline\n")
    print(f"\n[OK] LaTeX -> {OUT_TEX}")

    N = len(rows) or 1
    print("\n=== RINGKASAN ABLASI (RAW vs koreksi) ===")
    print(f"  Output beraksara Arab RAW : {raw_arab}/{len(rows)} ({100*raw_arab/N:.1f}%)")
    print(f"  Output beraksara Arab CORR: {corr_arab}/{len(rows)} ({100*corr_arab/N:.1f}%)")
    print(f"  Kenaikan rasio aksara     : +{100*(corr_arab-raw_arab)/N:.1f} poin")

if __name__ == "__main__":
    main()
