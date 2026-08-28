# -*- coding: utf-8 -*-
"""
synthesize_cs_edge.py
======================
Generator data sintetis Code-Switching (CS) menggunakan strategi True Hybrid:
  - Segmen Indonesia (ID) : Edge-TTS (Microsoft Neural — Gadis/Ardi)
  - Segmen Arab (AR)      : XTTS-v2 dengan voice cloning dari suara Edge-TTS
  - Segmen Inggris (EN)   : XTTS-v2 dengan voice cloning dari suara Edge-TTS

Strategi ini menjamin konsistensi akustik 100% dalam satu kalimat —
satu suara yang sama berbicara semua bahasa.

Output manifest kompatibel dengan build_hf_dataset.py (format JSONL).

INSTALL (di server, env-310-amwil):
  pip install edge-tts TTS librosa soundfile tqdm --break-system-packages

JALANKAN:
  # Mode test — 5 utt ID-AR untuk diperiksa kualitasnya
  CUDA_VISIBLE_DEVICES=1 python3 synthesize_cs_edge.py --mode test --cs-type ID-AR

  # Mode test — 5 utt ID-AR-EN
  CUDA_VISIBLE_DEVICES=1 python3 synthesize_cs_edge.py --mode test --cs-type ID-AR-EN

  # Mode full — generate semua setelah test OK
  CUDA_VISIBLE_DEVICES=1 python3 synthesize_cs_edge.py --mode full --cs-type ID-AR
  CUDA_VISIBLE_DEVICES=1 python3 synthesize_cs_edge.py --mode full --cs-type ID-AR-EN

  # Lihat statistik output yang sudah ada
  python3 synthesize_cs_edge.py --stats

  # Resume otomatis jika proses sebelumnya terputus (jalankan ulang perintah yang sama)
  # Script akan skip file yang sudah ada secara otomatis.

OUTPUT:
  ./cs_synthetic/ID-AR/cs_id_ar_XXXXXX.wav
  ./cs_synthetic/ID-AR-EN/cs_id_ar_en_XXXXXX.wav
  ./cs_synthetic/manifest_ID-AR.jsonl
  ./cs_synthetic/manifest_ID-AR-EN.jsonl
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
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

# ── Patch torch.load untuk model XTTS yang lama ──────────────────────────────
_original_load = torch.load
def _patched_load(*args, **kwargs):
    if "weights_only" not in kwargs:
        kwargs["weights_only"] = False
    return _original_load(*args, **kwargs)
torch.load = _patched_load

from tqdm import tqdm

# ── Environment ───────────────────────────────────────────────────────────────
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["COQUI_TOS_AGREED"]     = "1"

# ── Konfigurasi ───────────────────────────────────────────────────────────────
BASE_DIR        = Path(__file__).parent
OUTPUT_DIR      = BASE_DIR / "cs_synthetic"
SAMPLE_RATE_OUT = 16000
CROSSFADE_MS    = 30   # ms crossfade antar segmen bahasa berbeda
SILENCE_MS      = 80   # ms jeda di titik code-switch (naturalness)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Regex pendeteksi token Arab
AR_PATTERN = re.compile(
    r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]+"
)

# ── Voice Pool Edge-TTS ───────────────────────────────────────────────────────
# Hanya 2 suara ID — XTTS akan clone suara ini untuk AR/EN
# sehingga konsistensi akustik terjaga dalam satu kalimat
VOICES_ID = [
    "id-ID-GadisNeural",   # Female
    "id-ID-ArdiNeural",    # Male
]

# Set suara NATIVE Edge-TTS per bahasa, dipasangkan per gender.
# AR & EN tidak lagi pakai XTTS voice-clone (kualitas buruk), melainkan suara
# native masing-masing bahasa supaya pelafalan benar.
VOICE_SETS = [
    {"id": "id-ID-ArdiNeural",  "ar": "ar-SA-HamedNeural",  "en": "en-US-GuyNeural"},   # pria
    {"id": "id-ID-GadisNeural", "ar": "ar-EG-SalmaNeural",  "en": "en-US-AriaNeural"},  # wanita
]

# ── Daftar kata EN sederhana untuk deteksi bahasa di segmentasi ───────────────
EN_WORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "must", "and", "or", "but",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as",
    "this", "that", "these", "those", "it", "we", "they", "he", "she",
    "not", "no", "yes", "very", "also", "about", "how", "what", "when",
    "where", "who", "why", "which", "if", "then", "so", "more", "very",
    "between", "within", "through", "without", "under", "over", "into",
    "concept", "important", "daily", "life", "according", "teaching",
    "session", "seminar", "discuss", "cover", "start", "let", "us",
    "today", "modern", "finance", "together", "acceptance", "key",
    "reliance", "heart", "islamic", "remind", "aspect", "practice",
    "understanding", "approach", "both", "all", "our", "their", "its",
    "here", "there", "now", "still", "just", "only", "even", "well",
    "good", "great", "clear", "true", "new", "old", "first", "last",
    "strong", "weak", "high", "low", "long", "short", "many", "much",
    "way", "time", "people", "place", "thing", "part", "point", "level",
    "matter", "world", "community", "action", "worship", "prayer", "fast",
    "pilgrimage", "zakah", "obligatory", "recommended", "forbidden",
    "permissible", "repentance", "gratitude", "patience", "trust",
    "knowledge", "wisdom", "faith", "belief", "piety", "righteousness",
}


# ═══════════════════════════════════════════════════════════════════════════════
# TEMPLATE KALIMAT CS
# Domain: pesantren, ceramah, fiqh, akidah, tasawuf, muamalah
# ═══════════════════════════════════════════════════════════════════════════════

TEMPLATES_ID_AR = [
    # ── Pembukaan ceramah / khutbah ───────────────────────────────────────────
    "الحمد لله dan syukur kita panjatkan kepada Allah subhanahu wa taala",
    "إن الحمد لله نحمده ونستعينه mari kita awali pertemuan ini dengan doa",
    "بسم الله الرحمن الرحيم hari ini kita akan membahas tentang akhlak mulia",
    "الحمد لله atas segala nikmat yang telah diberikan kepada kita semua",
    "أشهد أن لا إله إلا الله ini adalah kalimat tauhid yang harus kita jaga",
    "أشهد أن محمداً رسول الله semoga shalawat selalu tercurah kepada beliau",
    "الصلاة والسلام على رسول الله kita baca shalawat bersama-sama",
    "بسم الله نبدأ dan semoga Allah memberkahi majelis kita malam ini",
    "الحمد لله رب العالمين segala puji hanya milik Allah tuhan semesta alam",
    "اللهم صل على محمد kami memohon keberkahan dari Allah yang maha kuasa",

    # ── Hukum fiqh ────────────────────────────────────────────────────────────
    "hukumnya adalah فرض عين artinya wajib bagi setiap individu muslim",
    "perkara ini termasuk dalam kategori واجب yang harus dilaksanakan",
    "menurut jumhur ulama perbuatan ini adalah حرام secara mutlak",
    "ibadah ini statusnya adalah سنة مؤكدة sangat dianjurkan untuk dilakukan",
    "dalam mazhab الشافعي hukum perkara ini berbeda dengan mazhab lain",
    "dalilnya adalah قوله تعالى yang terdapat dalam surah Al-Baqarah",
    "amalan ini tergolong فرض كفاية jika sebagian sudah melakukan gugur kewajiban lain",
    "berdasarkan قاعدة فقهية الأمور بمقاصدها maka niat sangat menentukan nilai ibadah",
    "hukum asal segala sesuatu adalah مباح sampai ada dalil yang melarang",
    "perkara yang مشكوك فيه sebaiknya ditinggalkan sesuai prinsip kehati-hatian",
    "ada perbedaan antara الواجب dan الفرض dalam terminologi ulama Hanafiyah",
    "shalat الجمعة hukumnya فرض عين bagi laki-laki yang memenuhi syarat",
    "zakat fitrah adalah زكاة الفطر yang wajib dikeluarkan di akhir Ramadhan",
    "puasa Ramadhan adalah صوم رمضان salah satu rukun Islam yang wajib dilaksanakan",
    "haji adalah الحج الركن الخامس dari rukun Islam yang kelima",

    # ── Hadits dan riwayat ────────────────────────────────────────────────────
    "hadits yang diriwayatkan oleh imam البخاري menyebutkan tentang pentingnya niat",
    "dalam riwayat إمام مسلم disebutkan bahwa agama itu mudah tidak memberatkan",
    "في الحديث الشريف disebutkan bahwa setiap perbuatan dinilai dari niatnya",
    "Rasulullah صلى الله عليه وسلم bersabda tentang pentingnya menjaga lisan",
    "hadits رواه أبو داود ini menjelaskan tentang tata cara wudhu yang benar",
    "dalam صحيح البخاري ada ribuan hadits yang bisa kita jadikan pedoman hidup",
    "رواه الترمذي وقال حسن hadits ini derajatnya hasan menurut ulama hadits",
    "berdasarkan hadits متفق عليه yang disepakati keshahihannya oleh dua imam besar",
    "Nabi Muhammad عليه الصلاة والسلام mencontohkan langsung dalam kehidupan beliau",
    "إسناد الحديث sahih sampai kepada Rasulullah shallallahu alaihi wasallam",

    # ── Al-Quran ──────────────────────────────────────────────────────────────
    "Allah berfirman dalam surah البقرة ayat dua ratus delapan puluh",
    "في سورة الفاتحة terdapat tujuh ayat yang selalu kita baca dalam shalat",
    "kita harus meyakini dengan sepenuh hati bahwa لا إله إلا الله",
    "firman Allah dalam surah آل عمران mengandung pesan yang sangat dalam",
    "قال الله تعالى في سورة النساء tentang hak-hak perempuan dalam Islam",
    "ayat ini terdapat dalam surah الأنفال yang turun setelah perang Badr",
    "tafsir para ulama tentang surah الكهف sangat beragam dan menarik dikaji",
    "surah يس sering dibaca pada malam Jumat karena keutamaannya yang besar",
    "dalam surah الرحمن Allah menyebutkan nikmat-Nya sebanyak tiga puluh satu kali",
    "قوله تعالى في سورة الإخلاص mengandung tauhid yang paling murni",
    "membaca surah الملك setiap malam adalah amalan yang dianjurkan Nabi",
    "surah التوبة adalah satu-satunya surah yang tidak dimulai dengan بسم الله",

    # ── Rukun Islam dan Iman ──────────────────────────────────────────────────
    "أركان الإيمان ada enam yang harus diimani oleh setiap muslim",
    "أركان الإسلام ada lima yang menjadi fondasi kehidupan seorang muslim",
    "iman kepada الملائكة adalah rukun iman yang kedua setelah iman kepada Allah",
    "iman kepada الكتب السماوية meliputi Taurat Injil Zabur dan Al-Quran",
    "iman kepada الأنبياء والرسل dari nabi Adam hingga nabi Muhammad",
    "iman kepada اليوم الآخر mencakup hari kiamat surga neraka dan hari hisab",
    "iman kepada القدر خيره وشره adalah rukun iman yang keenam",
    "syahadat adalah الشهادتان yang menjadi pintu masuk ke dalam Islam",
    "shalat adalah الصلاة tiang agama yang wajib ditegakkan lima waktu sehari",
    "zakat adalah الزكاة kewajiban sosial yang mensucikan harta kita",

    # ── Akhlak dan tasawuf ────────────────────────────────────────────────────
    "sifat الصدق atau kejujuran adalah fondasi dari semua akhlak yang baik",
    "الأمانة merupakan sifat yang dimiliki oleh setiap rasul yang Allah utus",
    "kita harus menjauhi sifat الكذب karena bohong adalah pangkal dari keburukan",
    "الخيانة adalah pengkhianatan yang sangat dilarang dalam ajaran Islam",
    "في مقام التوكل seorang hamba menyerahkan semua urusan kepada Allah",
    "الزهد bukan berarti miskin tapi tidak terikat hati pada dunia yang fana",
    "مقام الرضا adalah derajat tertinggi dalam tasawuf menurut para ulama sufi",
    "الصبر والشكر adalah dua sifat yang selalu disebutkan bersama dalam Al-Quran",
    "تقوى الله adalah wasiat yang selalu disampaikan para ulama dalam ceramah",
    "الإخلاص في العبادة adalah syarat diterimanya semua amal perbuatan kita",
    "sifat الحلم atau penyabar adalah salah satu akhlak mulia yang harus diteladani",
    "الكرم atau kedermawanan adalah ciri khas orang-orang yang beriman",
    "مجالسة العلماء adalah cara terbaik untuk menimba ilmu agama",
    "الدعاء هو العبادة seperti yang disebutkan dalam hadits Rasulullah",
    "الذكر doa dan istighfar adalah obat dari segala penyakit hati yang ada",

    # ── Muamalah dan ekonomi Islam ────────────────────────────────────────────
    "dalam transaksi الربا dilarang karena mengandung unsur kezaliman",
    "akad البيع harus memenuhi syarat-syarat yang telah ditetapkan dalam fiqh",
    "transaksi السلم adalah jual beli dengan bayar di muka namun barang diterima nanti",
    "هبة atau hibah adalah pemberian sukarela tanpa imbalan apapun",
    "الوقف adalah aset yang diwakafkan untuk kepentingan umat secara berkelanjutan",
    "dalam fiqh muamalah الغرر atau ketidakpastian berlebih bisa merusak akad",
    "الشركة dalam Islam ada berbagai jenis seperti musyarakah dan mudharabah",
    "prinsip المصلحة العامة menjadi dasar banyak hukum Islam yang bersifat kontekstual",

    # ── Fiqh ibadah ───────────────────────────────────────────────────────────
    "syarat الوضوء ada delapan dan rukunnya ada enam menurut mazhab Syafii",
    "الغسل الواجب diperlukan dalam beberapa kondisi tertentu seperti setelah janabah",
    "التيمم adalah pengganti wudhu ketika tidak ada air atau tidak bisa menggunakannya",
    "waktu shalat الفجر dimulai dari terbit fajar shadiq hingga terbit matahari",
    "الأذان adalah panggilan shalat yang memiliki lafaz yang sudah ditentukan",
    "dalam shalat الجماعة pahalanya dua puluh tujuh kali lipat shalat sendirian",
    "الخشوع dalam shalat adalah inti dari ibadah yang paling utama",
    "puasa الدهر adalah puasa setahun penuh yang menurut beberapa ulama tidak dianjurkan",
    "الاعتكاف di bulan Ramadhan terutama di sepuluh hari terakhir sangat dianjurkan",
    "نية الصيام harus dilakukan sebelum terbit fajar menurut pendapat yang lebih kuat",

    # ── Doa dan dzikir ────────────────────────────────────────────────────────
    "doa أعوذ بالله dibaca sebelum memulai membaca Al-Quran",
    "اللهم إني أسألك seringkali diucapkan di awal doa yang panjang",
    "سبحان الله والحمد لله ولا إله إلا الله والله أكبر adalah kalimat yang dicintai Allah",
    "membaca أستغفر الله seratus kali sehari adalah amalan yang disunnahkan",
    "lailahaillallah atau لا إله إلا الله adalah dzikir yang paling utama",
    "الصلوات على النبي atau shalawat Nabi dianjurkan dibaca sebanyak-banyaknya",
    "doa بسم الله sebelum makan adalah adab yang diajarkan Rasulullah kepada kita",
    "الحمد لله رب العالمين adalah ungkapan syukur yang paling komprehensif",

    # ── Majelis ilmu dan pendidikan ───────────────────────────────────────────
    "في مجلس العلم kita harus duduk dengan adab dan penuh perhatian",
    "طلب العلم فريضة adalah hadits yang mewajibkan menuntut ilmu bagi setiap muslim",
    "الإسلام يحث على التعلم sehingga umat Islam harus terus belajar dan berkembang",
    "العلماء ورثة الأنبياء para ulama adalah pewaris para nabi dalam menyebarkan ilmu",
    "di pesantren kita belajar ilmu الفقه akidah dan tafsir setiap hari",
    "الكتب الفقهية seperti Minhaj al-Thalibin adalah rujukan utama di pesantren",
    "dalam kajian الأصول kita mempelajari metodologi penetapan hukum Islam",
    "الإجماع dan قياس adalah dua sumber hukum setelah Al-Quran dan hadits",
    "talaqqi atau belajar langsung dari guru adalah tradisi قديمة yang harus dijaga",
    "sanad keilmuan dalam Islam sangat penting karena اتصال السند adalah syarat",

    # ── Sejarah dan sirah ─────────────────────────────────────────────────────
    "perang بدر adalah pertempuran pertama dalam sejarah Islam yang penuh hikmah",
    "فتح مكة atau pembebasan Mekkah terjadi pada tahun delapan Hijriah",
    "الهجرة النبوية adalah titik awal perhitungan kalender Islam",
    "khulafa الراشدون ada empat yaitu Abu Bakar Umar Utsman dan Ali",
    "masa keemasan Islam atau العصر الذهبي berlangsung pada masa Abbasiyah",
    "Imam الشافعي adalah pendiri mazhab yang paling banyak diikuti di Indonesia",
    "Imam الغزالي atau Hujjatul Islam adalah salah satu ulama terbesar dalam sejarah",
    "peradaban الأندلس membuktikan bahwa Islam pernah memimpin dunia dalam ilmu pengetahuan",

    # ── Kontekstual dan kehidupan sehari-hari ─────────────────────────────────
    "dalam menjalani kehidupan sehari-hari kita harus selalu ingat bahwa الله معنا",
    "ketika menghadapi masalah bacalah حسبنا الله ونعم الوكيل karena Allah cukup",
    "jangan lupa berdoa sebelum tidur dengan membaca آية الكرسي untuk perlindungan",
    "setiap pagi bacalah أذكار الصباح agar hari kita penuh berkah dan keselamatan",
    "seorang muslim harus selalu bersyukur karena الشكر يزيد النعمة",
    "jagalah shalat lima waktu karena الصلاة عماد الدين seperti tiang pada bangunan",
    "الأسرة المسلمة adalah pondasi masyarakat yang harus dibangun dengan nilai Islam",
    "dalam mendidik anak kita harus menerapkan prinsip التربية الإسلامية yang holistik",
    "berbuat baik kepada tetangga adalah perintah agama karena الجار له حقوق",
    "Islam mengajarkan الوسطية atau moderasi dalam semua aspek kehidupan",
]


TEMPLATES_ID_AR_EN = [
    # ── Pembukaan trilingual ──────────────────────────────────────────────────
    "الحمد لله today we will discuss about the importance of طهارة in Islam",
    "bismillah let us start this session with الفاتحة together as one community",
    "in this seminar we will cover فقه muamalah dan modern Islamic finance",
    "الصلاة والسلام على رسول الله and may peace be upon us all in this gathering",
    "بسم الله we begin our lesson dan semoga Allah memberkahi pertemuan kita",

    # ── Konsep trilingual ─────────────────────────────────────────────────────
    "the concept of توكل or reliance on Allah adalah sangat penting in our daily life",
    "الصبر dan acceptance adalah kunci ketenangan hati according to Islamic teaching",
    "the term إجماع refers to scholarly consensus dan ini adalah salah satu dalil hukum",
    "قياس or analogical reasoning adalah tool penting in deriving new Islamic rulings",
    "الإخلاص means sincerity dan harus ada in every action we perform",
    "the principle of مقاصد الشريعة atau objectives of Islamic law is very important",
    "الزكاة is obligatory charity dan wajib dikeluarkan bagi yang memenuhi nishab",
    "we must understand الفقه not just as rules but as a comprehensive way of life",
    "التوبة or repentance is always open dan Allah selalu menerima hamba yang kembali",
    "الدعاء is a form of worship dan salah satu cara terbaik mendekatkan diri kepada Allah",

    # ── Fiqh kontemporer ──────────────────────────────────────────────────────
    "the fatwa about مسائل معاصرة must consider both النص dan the modern context",
    "digital transactions in Islam must avoid الربا dan unsur-unsur yang dilarang",
    "scholars discuss حكم التأمين or Islamic insurance dan berbagai pandangan ulama",
    "في عصر الرقمنة we must apply prinsip فقه المعاملات to digital economy carefully",
    "the concept of المصلحة allows flexibility dan adaptasi dalam hukum Islam modern",
    "crypto currency and الأصول الرقمية are debated among scholars dan belum ada ijma",
    "فقه الأقليات is a branch that helps Muslim minorities dan komunitas diaspora",
    "the issue of الأطعمة المستوردة requires careful study dan perlu fatwa yang jelas",

    # ── Pendidikan dan dakwah ─────────────────────────────────────────────────
    "طلب العلم is obligatory for every Muslim dan kita harus terus belajar sepanjang hayat",
    "العلماء ورثة الأنبياء and they carry the responsibility untuk menjaga ilmu Islam",
    "dakwah must combine الحكمة والموعظة الحسنة and be delivered with kindness",
    "the تجديد or renewal movement emphasizes dan mendorong ijtihad yang bertanggung jawab",
    "في مجال التعليم الإسلامي we must integrate traditional ilmu dan modern knowledge",
    "pesantren education combines kitab kuning الكلاسيكية and contemporary subjects",
    "الدراسة الإسلامية in universities must bridge traditional فقه dan applied ethics",
    "Islamic scholars should engage with العلوم الحديثة to address new challenges",

    # ── Akhlak dan spiritualitas ──────────────────────────────────────────────
    "الأخلاق الكريمة or noble character is the foundation dan harus ditanamkan sejak dini",
    "spiritual purification or تزكية النفس requires dan membutuhkan konsistensi ibadah",
    "تقوى الله is the highest virtue dan menjadi standar kemuliaan di sisi Allah",
    "the path to Allah involves مجاهدة النفس dan istiqamah dalam semua aspek hidup",
    "الرحمة والعدل are two pillars of Islamic ethics yang harus ada in every community",
    "في طريق الصلاح every small good deed matters dan Allah mencatat semuanya",
    "الشكر والصبر are twin virtues dan keduanya disebutkan berulang dalam Al-Quran",
    "being a good Muslim means الإحسان في كل شيء dan excellence in every action",

    # ── Kehidupan sehari-hari ─────────────────────────────────────────────────
    "every morning we should read أذكار الصباح dan set positive intentions for the day",
    "الأسرة المسلمة or the Muslim family is the first school dan tempat pertama belajar",
    "in building a Muslim community الأخوة الإسلامية or brotherhood must be prioritized",
    "الوقت أمانة time is a trust from Allah dan kita harus menggunakannya sebaik mungkin",
    "Islamic values like الأمانة dan kejujuran must be applied in professional life",
    "الصحة نعمة health is a blessing from Allah dan wajib kita jaga dengan baik",
    "being a responsible Muslim means جهاد النفس dan striving for self-improvement",
    "في حياتنا اليومية we constantly make choices dan setiap pilihan ada pertanggungjawabannya",
]


# ═══════════════════════════════════════════════════════════════════════════════
# AUGMENTASI TEKS — 3× lipat jumlah template
# ═══════════════════════════════════════════════════════════════════════════════

def augment_templates(templates: list) -> list:
    """
    Perluas template dengan variasi kecil:
    1. Original
    2. Tambah konteks awal (dalam majelis / ustadz berkata / perlu dipahami bahwa)
    3. Tambah penutup (wallahu alam / semoga bermanfaat / perlu kita renungkan)
    """
    prefixes_id = [
        "dalam majelis ini kita bahas bahwa",
        "ustadz menjelaskan bahwa",
        "perlu kita pahami bahwa",
        "para santri diajarkan bahwa",
        "dalam kajian fiqh disebutkan bahwa",
        "kiai mengingatkan kita bahwa",
        "penting untuk diketahui bahwa",
        "dalam khutbah tadi disebutkan bahwa",
    ]
    suffixes_id = [
        "wallahu alam bishawab",
        "semoga kita bisa mengamalkannya",
        "ini perlu kita renungkan bersama",
        "mari kita amalkan dalam kehidupan",
        "semoga Allah memberikan taufik kepada kita",
        "demikian penjelasan singkat dari saya",
        "barakallahu fikum",
    ]

    result = list(templates)  # original

    # Variasi 2: tambah prefix
    for t in templates:
        pfx = random.choice(prefixes_id)
        result.append(f"{pfx} {t}")

    # Variasi 3: tambah suffix
    for t in templates:
        sfx = random.choice(suffixes_id)
        result.append(f"{t} {sfx}")

    return result


# ═══════════════════════════════════════════════════════════════════════════════
# SEGMENTASI TEKS PER BAHASA
# ═══════════════════════════════════════════════════════════════════════════════

# Language detector untuk membedakan ID vs EN pada kata Latin (kata isi)
try:
    from langdetect import detect as _ld_detect, DetectorFactory as _LDF
    _LDF.seed = 0
    _HAS_LD = True
except Exception:
    _HAS_LD = False

# Kata penanda Indonesia (langdetect tidak andal untuk kata fungsi pendek)
ID_MARKERS = {
    "dan", "atau", "yang", "adalah", "ini", "itu", "kita", "harus", "sangat",
    "dalam", "dengan", "untuk", "dari", "pada", "akan", "semoga", "juga",
    "tidak", "ada", "ke", "sebagai", "agar", "bagi", "para", "kepada", "mari",
    "secara", "dapat", "oleh", "tentang", "setiap", "semua", "lebih", "masih",
    "sudah", "telah", "karena", "namun", "tetapi", "serta", "maupun", "yaitu",
    "bahwa", "supaya", "kehidupan", "dini", "diri", "hati", "ilmu", "wajib",
    "dikeluarkan", "ditanamkan", "amalkan", "pertemuan", "ketenangan",
    "pewaris", "menyebarkan", "kebaikan", "pilihan", "kunci",
}

# Tambahan kosakata dari template (klasifikasi manual) agar routing suara tepat.
EN_WORDS = EN_WORDS | {
    "address", "allows", "always", "among", "analogical", "applied", "apply",
    "avoid", "begin", "blessing", "branch", "bridge", "brotherhood", "building",
    "careful", "carefully", "carry", "challenges", "character", "charity",
    "choices", "combine", "combines", "comprehensive", "consensus", "consider",
    "constantly", "contemporary", "context", "crypto", "currency", "day",
    "debated", "deed", "delivered", "deriving", "diaspora", "digital", "economy",
    "education", "emphasizes", "engage", "ethics", "every", "excellence",
    "family", "flexibility", "form", "foundation", "gathering", "health",
    "helps", "highest", "importance", "insurance", "integrate", "intentions",
    "involves", "issue", "kindness", "law", "lesson", "like", "make", "matters",
    "means", "minorities", "morning", "movement", "muslim", "noble",
    "objectives", "one", "open", "path", "peace", "perform", "pillars",
    "positive", "principle", "prioritized", "professional", "purification",
    "read", "reasoning", "refers", "renewal", "requires", "responsibility",
    "responsible", "rules", "rulings", "scholarly", "scholars", "school", "set",
    "sincerity", "small", "spiritual", "striving", "study", "subjects", "term",
    "tool", "traditional", "transactions", "twin", "two", "understand",
    "universities", "upon", "values", "virtue", "virtues",
}
ID_MARKERS = ID_MARKERS | {
    "adaptasi", "aspek", "baik", "belajar", "berbagai", "bertanggung",
    "berulang", "cara", "dalil", "dilarang", "disebutkan", "hamba", "hidup",
    "hukum", "ibadah", "jaga", "jawab", "jelas", "keduanya", "kejujuran",
    "kemuliaan", "kitab", "komunitas", "konsistensi", "kuning", "memberkahi",
    "membutuhkan", "memenuhi", "mencatat", "mendekatkan", "mendorong",
    "menerima", "menggunakannya", "menjadi", "menjaga", "mungkin", "pandangan",
    "perlu", "pertama", "pertanggungjawabannya", "pesantren", "prinsip",
    "salah", "satu", "sebaik", "sejak", "selalu", "semuanya", "sepanjang",
    "sisi", "tempat", "terbaik", "terus", "standar", "dakwah", "di",
}

# Frasa/kata Arab yang sering ditulis Latin -> dikonversi ke aksara Arab agar
# LABEL cocok dengan AUDIO (yang memang diucapkan sebagai Arab). Urut: frasa
# panjang dulu, baru kata tunggal. Batas \w mencegah penggantian parsial.
ARABIC_PHRASE_MAP = [
    ("shallallahu alaihi wasallam", "صلى الله عليه وسلم"),
    ("subhanahu wa taala",          "سبحانه وتعالى"),
    ("wallahu alam bishawab",       "والله أعلم بالصواب"),
    ("barakallahu fikum",           "بارك الله فيكم"),
    ("masha allah",                 "ما شاء الله"),
    ("bismillah",                   "بسم الله"),
    ("alhamdulillah",               "الحمد لله"),
    ("insyaallah",                  "إن شاء الله"),
    ("inshallah",                   "إن شاء الله"),
    ("mashaallah",                  "ما شاء الله"),
    ("subhanallah",                 "سبحان الله"),
    ("astaghfirullah",              "أستغفر الله"),
    ("rasulullah",                  "رسول الله"),
    ("allah",                       "الله"),
]

def normalize_arabic_phrases(text: str) -> str:
    """Ganti transliterasi Latin frasa Arab umum menjadi aksara Arab."""
    out = text
    for latin, arab in ARABIC_PHRASE_MAP:
        out = re.sub(r"(?<!\w)" + re.escape(latin) + r"(?!\w)", arab, out,
                     flags=re.IGNORECASE)
    return out


def detect_token_lang(token: str, has_en_context: bool = False) -> str:
    """Deteksi bahasa satu token: AR (aksara) / EN / ID."""
    clean = token.strip(".,!?;:()[]\"'،؟—–-")
    if not clean:
        return "id"
    if AR_PATTERN.search(clean):
        return "ar"
    low = clean.lower()
    if low in ID_MARKERS:
        return "id"
    if has_en_context and low in EN_WORDS:
        return "en"
    # Kata isi: langdetect sebagai fallback untuk menangkap kata Inggris
    # yang tidak terdaftar di EN_WORDS (penyebab "logat Indo" pada EN).
    if has_en_context and _HAS_LD and len(low) >= 4:
        try:
            if _ld_detect(low) == "en":
                return "en"
        except Exception:
            pass
    return "id"


def segment_by_language(text: str, has_en: bool = False) -> list:
    """
    Pecah teks menjadi segmen berdasarkan bahasa.
    Return: list of (text_segment, lang)
    """
    tokens = text.split()
    if not tokens:
        return []

    tagged = [(tok, detect_token_lang(tok, has_en)) for tok in tokens]

    # Gabungkan token berurutan dengan bahasa yang sama
    segments = []
    cur_lang  = tagged[0][1]
    cur_words = [tagged[0][0]]

    for word, lang in tagged[1:]:
        if lang == cur_lang:
            cur_words.append(word)
        else:
            segments.append((" ".join(cur_words), cur_lang))
            cur_lang  = lang
            cur_words = [word]

    segments.append((" ".join(cur_words), cur_lang))
    return segments


# ═══════════════════════════════════════════════════════════════════════════════
# ENGINE AUDIO
# ═══════════════════════════════════════════════════════════════════════════════

async def _edge_tts_generate(text: str, voice: str, out_path: str) -> bool:
    """Generate audio dengan Edge-TTS dan simpan ke file."""
    import edge_tts
    try:
        communicate = edge_tts.Communicate(text, voice)
        await communicate.save(out_path)
        return True
    except Exception as e:
        tqdm.write(f"    ⚠ Edge-TTS [{voice}]: {e}")
        return False


def mp3_to_numpy(mp3_path: str, target_sr: int = 16000) -> np.ndarray:
    """Load MP3 → numpy float32 pada sample rate target."""
    import librosa
    audio, _ = librosa.load(mp3_path, sr=target_sr, mono=True)
    return audio.astype(np.float32)


def resample_xtts(audio_list, orig_sr: int = 24000,
                  target_sr: int = 16000) -> np.ndarray:
    """Resample output XTTS (24kHz) ke 16kHz."""
    import librosa
    arr = np.array(audio_list, dtype=np.float32)
    if orig_sr != target_sr:
        arr = librosa.resample(arr, orig_sr=orig_sr, target_sr=target_sr)
    return arr


def concat_with_crossfade(segments_audio: list) -> np.ndarray:
    """
    Gabungkan segmen antar-bahasa dengan JEDA BERSIH + fade tepi pendek.
    Tidak meng-crossfade antar suara berbeda (mencegah dua suara saling tumpang
    yang terdengar tidak alami). segments_audio: list of (np.ndarray, lang_str)
    """
    if not segments_audio:
        return np.zeros(SAMPLE_RATE_OUT, dtype=np.float32)

    sr   = SAMPLE_RATE_OUT
    gap  = np.zeros(int(sr * 40 / 1000), dtype=np.float32)    # jeda 40 ms di titik switch (natural)
    fade = max(1, int(sr * 10 / 1000))                        # fade tepi 10 ms (anti-klik)

    parts = []
    for i, (a, _lang) in enumerate(segments_audio):
        a = a.copy()
        if len(a) > 2 * fade:
            a[:fade]  *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
            a[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        if i > 0:
            parts.append(gap)
        parts.append(a)

    return np.concatenate(parts).astype(np.float32)


def normalize_audio(audio: np.ndarray, target_peak: float = 0.85) -> np.ndarray:
    """Normalisasi peak amplitude."""
    peak = np.abs(audio).max()
    if peak > 1e-6:
        audio = audio / peak * target_peak
    return audio


# ═══════════════════════════════════════════════════════════════════════════════
# PERSIAPAN REFERENSI SUARA (fallback Edge-TTS)
# ═══════════════════════════════════════════════════════════════════════════════

async def prepare_voice_references(ref_dir: Path) -> dict:
    """
    Generate WAV referensi dari Edge-TTS untuk voice cloning XTTS.
    Satu WAV per voice — dipakai sebagai donor suara untuk segmen AR/EN.
    """
    ref_dir.mkdir(parents=True, exist_ok=True)
    fallbacks = {}

    print("\n[Persiapan] Membuat referensi suara Edge-TTS untuk XTTS voice cloning...")

    # Kalimat referensi yang cukup panjang untuk kualitas kloning yang baik
    REF_TEXTS = {
        "id-ID-GadisNeural": (
            "Assalamualaikum warahmatullahi wabarakatuh, selamat datang di "
            "kajian ilmu agama hari ini, semoga kita semua mendapat berkah "
            "dan ridha dari Allah subhanahu wa taala."
        ),
        "id-ID-ArdiNeural": (
            "Bismillahirrahmanirrahim, marilah kita mulai pelajaran kita hari ini "
            "dengan penuh semangat dan rasa syukur kepada Allah yang maha kuasa "
            "atas segala nikmat yang telah dilimpahkan kepada kita semua."
        ),
    }

    for voice in VOICES_ID:
        safe   = voice.replace("-", "_")
        wav_p  = ref_dir / f"ref_{safe}.wav"
        fallbacks[voice] = str(wav_p)

        if wav_p.exists():
            print(f"  ✓ Referensi ada: {wav_p.name}")
            continue

        tmp_mp3 = str(ref_dir / f"_tmp_{safe}.mp3")
        ok = await _edge_tts_generate(REF_TEXTS[voice], voice, tmp_mp3)
        if ok:
            audio = mp3_to_numpy(tmp_mp3)
            sf.write(str(wav_p), audio, SAMPLE_RATE_OUT)
            Path(tmp_mp3).unlink(missing_ok=True)
            print(f"  ✓ Referensi dibuat: {wav_p.name}  ({len(audio)/SAMPLE_RATE_OUT:.1f}s)")
        else:
            print(f"  ✗ Gagal buat referensi untuk {voice}")

    return fallbacks


# ═══════════════════════════════════════════════════════════════════════════════
# SINTESIS SATU UTTERANCE
# ═══════════════════════════════════════════════════════════════════════════════

def synthesize_one(
    text: str,
    voice_set: dict,
    has_en: bool = False,
) -> tuple:
    """
    Sintesis satu kalimat CS dengan suara NATIVE Edge-TTS per bahasa.

    Args:
        text       : teks kalimat CS
        voice_set  : dict {"id":..., "ar":..., "en":...} suara Edge-TTS per bahasa
        has_en     : apakah ada segmen EN dalam kalimat ini

    Returns:
        (audio_np, duration_sec, lang_sequence) atau (None, 0.0, []) jika gagal
    """
    segments = segment_by_language(text, has_en=has_en)
    if not segments:
        return None, 0.0, []

    segments_audio = []
    lang_seq       = []

    for seg_text, lang in segments:
        seg_text = seg_text.strip()
        if not seg_text:
            continue

        voice = voice_set.get(lang, voice_set["id"])
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
            tmp_mp3 = f.name

        ok = asyncio.run(_edge_tts_generate(seg_text, voice, tmp_mp3))
        if ok:
            audio = mp3_to_numpy(tmp_mp3)
            # Samakan loudness antar segmen/suara agar transisi mulus
            audio = normalize_audio(audio, target_peak=0.9)
        else:
            audio = np.zeros(int(SAMPLE_RATE_OUT * 0.3), dtype=np.float32)
        Path(tmp_mp3).unlink(missing_ok=True)

        if audio is not None and len(audio) > 100:
            segments_audio.append((audio, lang))
            if not lang_seq or lang_seq[-1] != lang:
                lang_seq.append(lang)

    if not segments_audio:
        return None, 0.0, []

    combined = concat_with_crossfade(segments_audio)
    combined = normalize_audio(combined)
    duration = len(combined) / SAMPLE_RATE_OUT
    return combined, duration, lang_seq


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def print_stats(output_dir: Path):
    """Tampilkan statistik output yang sudah di-generate."""
    print("\n" + "=" * 60)
    print("  STATISTIK OUTPUT")
    print("=" * 60)
    for cs_type in ["ID-AR", "ID-AR-EN"]:
        manifest = output_dir / f"manifest_{cs_type}.jsonl"
        audio_dir = output_dir / cs_type
        if not manifest.exists():
            print(f"  {cs_type}: belum ada")
            continue
        entries = []
        with open(manifest, encoding="utf-8") as f:
            for line in f:
                try:
                    entries.append(json.loads(line))
                except Exception:
                    pass
        total_dur = sum(e.get("duration", 0) for e in entries)
        print(f"  {cs_type}:")
        print(f"    Utterance : {len(entries):,}")
        print(f"    Durasi    : {total_dur/3600:.2f} jam ({total_dur:.0f} detik)")
        print(f"    Avg dur   : {total_dur/len(entries):.1f}s" if entries else "")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="True Hybrid CS Synthesizer — Edge-TTS + XTTS-v2"
    )
    parser.add_argument(
        "--mode", choices=["test", "full"], default="test",
        help="test=5 utt untuk QC | full=2000+1000 utt untuk training"
    )
    parser.add_argument(
        "--cs-type", choices=["ID-AR", "ID-AR-EN", "both"], default="ID-AR",
        help="Jenis CS yang di-generate"
    )
    parser.add_argument(
        "--max-utt", type=int, default=None,
        help="Override jumlah utterance (opsional)"
    )
    parser.add_argument(
        "--stats", action="store_true",
        help="Tampilkan statistik output dan keluar"
    )
    parser.add_argument(
        "--gpu", type=int, default=1,
        help="GPU ID (default=1)"
    )
    args = parser.parse_args()

    # ── Stats mode ────────────────────────────────────────────────────────────
    if args.stats:
        print_stats(OUTPUT_DIR)
        return

    # ── Setup GPU ─────────────────────────────────────────────────────────────
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("\n" + "=" * 65)
    print("  TRUE HYBRID CS SYNTHESIZER")
    print("  Edge-TTS (ID) + XTTS-v2 voice clone (AR/EN)")
    print("=" * 65)
    print(f"  Mode      : {args.mode.upper()}")
    print(f"  CS Type   : {args.cs_type}")
    print(f"  Device    : {device.upper()}")
    if device == "cpu":
        print("  ⚠ CPU mode — XTTS akan berjalan lambat (~10-30s per segmen)")
    print(f"  Output    : {OUTPUT_DIR}")

    # ── Tentukan target per cs-type ───────────────────────────────────────────
    if args.mode == "test":
        targets = {"ID-AR": 5, "ID-AR-EN": 5}
    else:
        targets = {"ID-AR": 2000, "ID-AR-EN": 1000}

    if args.max_utt:
        targets = {k: args.max_utt for k in targets}

    cs_types_to_run = (
        ["ID-AR", "ID-AR-EN"] if args.cs_type == "both"
        else [args.cs_type]
    )

    # ── Persiapan direktori ───────────────────────────────────────────────────
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ref_dir = OUTPUT_DIR / "_voice_refs"

    # Versi Edge-native: tidak perlu XTTS maupun referensi voice-clone.
    print("\n[Engine] Edge-TTS native per bahasa (ID/AR/EN) — tanpa XTTS.")

    # ── Loop per CS type ──────────────────────────────────────────────────────
    for cs_type in cs_types_to_run:
        n_target  = targets[cs_type]
        has_en    = (cs_type == "ID-AR-EN")
        templates = TEMPLATES_ID_AR if cs_type == "ID-AR" else TEMPLATES_ID_AR_EN

        # Augmentasi 3× untuk perbanyak variasi teks
        all_texts = augment_templates(templates)
        random.shuffle(all_texts)

        # Jika template tidak cukup untuk target, ulangi dengan shuffle
        while len(all_texts) < n_target:
            extra = augment_templates(templates)
            random.shuffle(extra)
            all_texts.extend(extra)

        audio_dir = OUTPUT_DIR / cs_type
        audio_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = OUTPUT_DIR / f"manifest_{cs_type}.jsonl"

        # ── Hitung sudah berapa yang selesai (untuk resume) ───────────────────
        done_hashes = set()
        if manifest_path.exists():
            with open(manifest_path, encoding="utf-8") as f:
                for line in f:
                    try:
                        e = json.loads(line)
                        # hash dari teks sebagai ID unik
                        done_hashes.add(
                            hashlib.md5(e["text"].encode()).hexdigest()[:12]
                        )
                    except Exception:
                        pass
        n_done = len(done_hashes)

        if n_done >= n_target:
            print(f"\n  [{cs_type}] Sudah selesai ({n_done}/{n_target}). Skip.")
            continue

        print(f"\n{'─'*65}")
        print(f"  [{cs_type}] Target: {n_target} utt | Sudah ada: {n_done} | Sisa: {n_target-n_done}")
        print(f"{'─'*65}")

        # Manifest dibuka dalam mode append (untuk resume)
        manifest_f = open(manifest_path, "a", encoding="utf-8")

        n_generated  = n_done
        n_failed     = 0
        total_dur    = 0.0
        text_idx     = 0

        pbar = tqdm(
            total=n_target - n_done,
            desc=f"  {cs_type}",
            unit="utt",
        )

        while n_generated < n_target and text_idx < len(all_texts):
            text = all_texts[text_idx].strip()
            text_idx += 1

            if not text:
                continue

            # Konversi frasa Arab beraksara Latin -> aksara Arab (label benar)
            text = normalize_arabic_phrases(text)

            text_hash = hashlib.md5(text.encode()).hexdigest()[:12]

            # Skip jika sudah ada (resume)
            if text_hash in done_hashes:
                continue

            # Rotasi set suara per gender (pria/wanita), native per bahasa
            voice_set   = VOICE_SETS[n_generated % len(VOICE_SETS)]
            utt_idx     = n_generated
            prefix      = "cs_id_ar_en" if has_en else "cs_id_ar"
            wav_path    = audio_dir / f"{prefix}_{utt_idx:05d}_{text_hash}.wav"

            # Sintesis
            audio, dur, lang_seq = synthesize_one(
                text=text,
                voice_set=voice_set,
                has_en=has_en,
            )

            if audio is None or dur < 0.5:
                n_failed += 1
                pbar.set_postfix({"failed": n_failed})
                continue

            # Simpan WAV
            sf.write(str(wav_path), audio, SAMPLE_RATE_OUT)

            # Tulis manifest
            entry = {
                "audio":     str(wav_path),
                "text":      text,
                "language":  "cs",
                "cs_type":   cs_type,
                "voice":     voice_set,
                "duration":  round(dur, 3),
                "lang_seq":  lang_seq,
                "source":    "synthetic_edge_native",
            }
            manifest_f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            manifest_f.flush()

            done_hashes.add(text_hash)
            n_generated += 1
            total_dur   += dur
            pbar.update(1)
            pbar.set_postfix({
                "dur": f"{dur:.1f}s",
                "total": f"{total_dur/3600:.2f}h",
                "lang": "→".join(lang_seq),
            })

        pbar.close()
        manifest_f.close()

        n_success = n_generated - n_done
        print(f"\n  [{cs_type}] Selesai:")
        print(f"    Generated : {n_success:,} utt baru")
        print(f"    Total     : {n_generated:,} utt")
        print(f"    Durasi    : {total_dur/3600:.3f} jam baru")
        print(f"    Gagal     : {n_failed}")
        print(f"    Manifest  : {manifest_path}")

    # ── Ringkasan akhir ───────────────────────────────────────────────────────
    print_stats(OUTPUT_DIR)

    if args.mode == "test":
        print("\n" + "=" * 65)
        print("  MODE TEST SELESAI")
        print(f"  Dengarkan hasilnya di: {OUTPUT_DIR}")
        print()
        print("  Jika kualitas audio bagus, jalankan mode full:")
        print()
        print("  CUDA_VISIBLE_DEVICES=1 python3 synthesize_cs_edge.py \\")
        print("      --mode full --cs-type ID-AR")
        print()
        print("  CUDA_VISIBLE_DEVICES=1 python3 synthesize_cs_edge.py \\")
        print("      --mode full --cs-type ID-AR-EN")
        print("=" * 65)
    else:
        print("\n  Langkah berikutnya:")
        print("  python3 build_hf_dataset.py --add-synthetic ./cs_synthetic")


if __name__ == "__main__":
    main()
