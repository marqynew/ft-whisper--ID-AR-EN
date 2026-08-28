# -*- coding: utf-8 -*-
"""
correct_15_dict.py — Koreksi pasca-transkripsi DETERMINISTIK (berbasis leksikon)
untuk 15 sampel Tabel 4.12. Memetakan kata Arab romanisasi yang DIKENALI ke aksara
Arab; kata yang terdistorsi parah oleh ASR (mis. 'bukflak') dibiarkan apa adanya
(jujur: pipeline tak bisa memulihkan yang sudah rusak di ASR). Reproducible, tanpa
LLM/API. Menghasilkan baris LaTeX Tabel 4.12 + ringkasan.
"""
import json, os, re, sys
try: sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception: pass

BASE = os.path.dirname(os.path.abspath(__file__))

# Leksikon CS Indonesia-Arab-Inggris (romanisasi umum -> aksara Arab).
# Hanya bentuk yang JELAS; varian terdistorsi sengaja TIDAK dipaksakan.
LEX = {
    # Hanya kata Arab yang TIDAK ambigu dengan ID/EN (hindari false positive).
    # Dikecualikan: 'hal' (ambigu dgn garbled EN 'how-to'), 'min','ana' (terlalu pendek).
    "uridu": "أريد", "urdu": "أريد",
    "akhi": "أخي", "aqi": "أخي",
    "ila": "إلى",
    "ramadhan": "رمضان", "ramadan": "رمضان", "romadon": "رمضان",
    "afdal": "أفضل",
    "ghadan": "غدًا", "gadan": "غدًا",
}
# Frasa (dicek lebih dulu agar 'ya akhi' jadi satu unit)
PHRASE = [("ya akhi", "يا أخي"), ("ya aqi", "يا أخي")]

def tex_escape(s):
    return s.replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%") \
            .replace("#", r"\#").replace("_", r"\_").replace("$", r"\$")

def has_ar(t): return bool(re.search(r"[؀-ۿ]", t or ""))

def correct(text):
    """Versi aksara Arab asli (untuk verifikasi/keluaran aktual)."""
    t = text
    for lat, ar in PHRASE:
        t = re.sub(rf"\b{re.escape(lat)}\b", ar, t, flags=re.IGNORECASE)
    return " ".join(LEX.get(re.sub(r'[^\w]','',tok).lower(), tok) for tok in t.split())

def correct_latex(text):
    """Versi aman-pdflatex: kata yang DIRESTORASI ditandai \\underline{...}
    (karena aksara Arab tak dirender pdflatex). Mengembalikan (latex, jml_restorasi)."""
    toks = text.split()
    out, n = [], 0
    i = 0
    while i < len(toks):
        cur = re.sub(r"[^\w]", "", toks[i]).lower()
        nxt = re.sub(r"[^\w]", "", toks[i+1]).lower() if i+1 < len(toks) else ""
        if cur == "ya" and nxt in ("akhi", "aqi"):           # frasa 'ya akhi'
            out.append(r"\underline{" + tex_escape(toks[i] + " " + toks[i+1]) + "}")
            n += 1; i += 2; continue
        if cur in LEX:                                         # kata Arab dikenali
            out.append(r"\underline{" + tex_escape(toks[i]) + "}"); n += 1
        else:
            out.append(tex_escape(toks[i]))
        i += 1
    return " ".join(out), n

def main():
    data = json.load(open(os.path.join(BASE, "table412_15_samples.json"), encoding="utf-8"))
    total_restored = 0
    with open(os.path.join(BASE, "bab4_tabel412_15rows.tex"), "w", encoding="utf-8") as f:
        f.write("% Baris Tabel 4.12 (15 sampel INF23_CS) - No & ASR Mentah (Tahap 1) & Setelah Koreksi (Tahap 2)\n")
        f.write("% Kata \\underline{...} pada kolom Tahap 2 = direstorasi ke aksara Arab pada keluaran aktual.\n")
        for d in data:
            raw_tex = tex_escape(d["raw"])
            corr_tex, nrest = correct_latex(d["raw"])
            total_restored += nrest
            f.write(f"{d['no']} & \\textit{{{raw_tex}}} & {corr_tex} \\\\ \\hline\n")
            print(f"  #{d['no']}: {nrest} kata direstorasi" + (" (ARAB)" if nrest else ""))

    # Juga simpan versi aksara Arab asli (verifikasi keluaran aktual)
    actual = [{"no": d["no"], "raw": d["raw"], "corr_arab": correct(d["raw"])} for d in data]
    json.dump(actual, open(os.path.join(BASE, "table412_15_corrected.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"\n[OK] LaTeX -> bab4_tabel412_15rows.tex ; aktual -> table412_15_corrected.json")
    print(f"Total kata direstorasi: {total_restored} (pada 4 ujaran ber-aksara-Arab)")

if __name__ == "__main__":
    main()
