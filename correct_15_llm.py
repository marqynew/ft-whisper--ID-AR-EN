# -*- coding: utf-8 -*-
"""
correct_15_llm.py — Jalankan KOREKTOR ASLI (Qwen3-32B via Groq, dari asr_correct.py)
pada 15 ASR INF23 yang sudah di-cache, lalu bangun baris Tabel 4.12.

- TIDAK memuat Whisper (ASR sudah ada) -> tak kena isu paging/segfault.
- Pakai SYSTEM_PROMPT + FEW_SHOT + LLMCorrector milik asr_correct.py (pipeline asli).
- Output Arab dikonversi ke notasi pdflatex-safe: kata yang direstorasi -> \\underline{romanisasi}
  (karena pdflatex tak merender aksara Arab). Versi aksara Arab asli disimpan untuk verifikasi.

Wajib: GROQ_API_KEY ter-set, paket `groq` terpasang.
Jalan:  GROQ_API_KEY=gsk_... <python> correct_15_llm.py
"""
import json, os, re, sys
try: sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception: pass

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import asr_correct  # pipeline asli (prompt + LLMCorrector); torch TIDAK diimpor di tingkat modul

# Reverse-map aksara Arab -> romanisasi (untuk notasi pdflatex), dari closed-list prompt.
AR2LAT = {
    "يا أخي":"ya akhi","أريد":"uridu","إلى":"ila","هل":"hal","أنا":"ana","والله":"wallah",
    "يعني":"yani","خلاص":"khalas","من فضلك":"min fadlak","لا":"la","شكراً":"shukran","شكرا":"shukran",
    "إن شاء الله":"inshallah","يلا":"yallah","حبيبي":"habibi","ما فيه":"mafi","ممكن":"mumkin",
    "طيب":"tayib","أهلاً":"ahlan","أيوا":"aiwa","كمان":"kaman","سلام":"salam","رمضان":"ramadhan",
    "أفضل":"afdal","أخي":"akhi","غدا":"ghadan","غدًا":"ghadan","جدة":"jeddah","مكة":"makkah",
    "المدينة":"madinah","المكتبة":"al-maktabah",
}
def has_ar(t): return bool(re.search(r"[؀-ۿ]", t or ""))
def tex_escape(s):
    return s.replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%") \
            .replace("#", r"\#").replace("_", r"\_").replace("$", r"\$")

def to_notation(corrected):
    """Konversi teks ber-aksara-Arab -> baris LaTeX pdflatex-safe (\\underline{romanisasi})."""
    toks = corrected.split()
    out, i, nrest = [], 0, 0
    while i < len(toks):
        if has_ar(toks[i]):
            j = i
            while j < len(toks) and has_ar(toks[j]):
                j += 1
            run = " ".join(toks[i:j])
            lat = AR2LAT.get(run) or " ".join(AR2LAT.get(w, "Arab") for w in toks[i:j])
            out.append(r"\underline{" + tex_escape(lat) + "}")
            nrest += 1; i = j
        else:
            out.append(tex_escape(toks[i])); i += 1
    return " ".join(out), nrest

def main():
    data = json.load(open(os.path.join(BASE, "table412_15_samples.json"), encoding="utf-8"))
    corr = asr_correct.LLMCorrector()  # butuh GROQ_API_KEY
    rows, actual = [], []
    for d in data:
        raw = d["raw"]
        fixed = corr.correct(raw)               # -> mixed-script (Arab asli)
        notation, nrest = to_notation(fixed)
        rows.append((d["no"], tex_escape(raw), notation, nrest))
        actual.append({"no": d["no"], "raw": raw, "corrected_arab": fixed})
        print(f"  #{d['no']}: {nrest} restorasi")

    with open(os.path.join(BASE, "bab4_tabel412_15rows.tex"), "w", encoding="utf-8") as f:
        f.write("% Tabel 4.12 (15 sampel INF23_CS) via asr_correct.py (Qwen3-32B)\n")
        f.write("% \\underline{...} pada Tahap 2 = direstorasi ke aksara Arab pada keluaran aktual.\n")
        for no, raw, notation, _ in rows:
            f.write(f"{no} & \\textit{{{raw}}} & {notation} \\\\ \\hline\n")
    json.dump(actual, open(os.path.join(BASE, "table412_15_corrected.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"\n[OK] LaTeX -> bab4_tabel412_15rows.tex ; aktual -> table412_15_corrected.json")
    print(f"Total ujaran dengan restorasi: {sum(1 for r in rows if r[3])}/15")

if __name__ == "__main__":
    main()
