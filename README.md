# Fine-Tuning Whisper untuk ASR Trilingual Indonesia–Arab–Inggris (Code-Switching)

Kode penelitian *fine-tuning* OpenAI Whisper Small menjadi sistem *Automatic Speech Recognition* (ASR) trilingual Indonesia (ID), Arab (AR), dan Inggris (EN), termasuk fenomena *code-switching*. Pelatihan memakai strategi *curriculum learning* dua fase (Fase 1 monolingual, Fase 2 + data *code-switching* dengan mitigasi *catastrophic forgetting*).

> **Catatan:** Kode **pra-pemrosesan data** (segmentasi audio, normalisasi teks, *split* 80/10/10) berada di repositori terpisah: [`Giant77/TRILINGUAL_ASR`](https://github.com/Giant77/TRILINGUAL_ASR). Repositori ini memuat tahap **penyusunan dataset, pelatihan, evaluasi, inferensi, sintesis data, dan pasca-koreksi**.

## Struktur & Fungsi Berkas

### Penyusunan dataset
| Berkas | Fungsi |
|---|---|
| `build_hf_dataset.py` | Konversi *manifest* hasil pra-pemrosesan menjadi HuggingFace `DatasetDict` (train/dev/test). |
| `verify_dataset.py` | Verifikasi integritas dataset (keberadaan audio, kelengkapan teks, distribusi durasi). |

### Pelatihan
| Berkas | Fungsi |
|---|---|
| `train_whisper.py` | Pelatihan trilingual dua fase (Fase 1 monolingual → Fase 2 *code-switching*), *encoder freeze* + pembatasan porsi CS per *batch*. |
| `train_whisper_v2.py` | Varian skrip pelatihan. |
| `train_monolingual.py` | Pelatihan tiga model monolingual (ID/AR/EN) sebagai pembanding. |

### Evaluasi
| Berkas | Fungsi |
|---|---|
| `evaluate_whisper.py` | Evaluasi WER/MER/CER model trilingual & *baseline* pada *test set*. |
| `evaluate_monolingual.py` | Evaluasi ketiga model monolingual + perbandingan mono vs trilingual. |
| `eval_inf23.py` | Evaluasi pada data uji independen INF23_CS (571 ujaran, pemecahan subset aksara Arab vs Latin). |
| `evaluate_whisper_lama.py` | Skrip evaluasi versi lama (protokol pra-*rebaseline*, disimpan sebagai arsip). |

### Inferensi & demo
| Berkas | Fungsi |
|---|---|
| `transcribe.py` | Transkripsi audio dengan model *fine-tuned* (RTF, *beam search*). |
| `asr_correct.py` | Pipeline dua tahap: Whisper → koreksi pasca-transkripsi Qwen3-32B (restorasi aksara Arab). |
| `compare_models_audio.py` | Perbandingan keluaran model lama vs baru pada satu folder audio. |

### Pasca-koreksi (LLM) & tabel contoh
| Berkas | Fungsi |
|---|---|
| `correct_15_llm.py` | Koreksi 15 sampel via LLM (mengimpor `asr_correct`). |
| `correct_15_dict.py` | Koreksi berbasis kamus (pembanding tanpa LLM). |
| `correct_table412.py`, `make_table412.py` | Penyusunan contoh sebelum/sesudah koreksi untuk tabel laporan. |
| `ablation_postcorrect.py` | Ablasi pasca-koreksi (LLM vs kamus vs tanpa koreksi). |
| `inspect_cs_samples.py` | Inspeksi manual sampel *code-switching*. |

### Sintesis data code-switching (Edge-TTS)
| Berkas | Fungsi |
|---|---|
| `synthesize_cs_edge.py` | Sintesis data *code-switching* ID-AR & ID-AR-EN dengan Edge-TTS (suara *native* per bahasa). |
| `add_edge_cs_to_dataset.py` | Penambahan data sintetis ke *train set*. |
| `asr_proxy_check.py`, `local_synth_test.py`, `proxy_rawdir.py` | Utilitas uji & proksi selama pengembangan sintesis. |

### Figur
| Berkas | Fungsi |
|---|---|
| `plot_bab4_figures.py` | Pembuatan grafik hasil (WER/MER/CER, kurva belajar, mono vs trilingual). |

## Kredensial

Skrip yang memakai *Large Language Model* membaca kunci dari *environment variable*, **tidak** ada kunci tertanam di kode:

```bash
export GROQ_API_KEY="gsk_..."   # untuk asr_correct.py, correct_15_llm.py, ablation_postcorrect.py
```

## Sitasi

- Radford et al. (2022). *Robust Speech Recognition via Large-Scale Weak Supervision* (Whisper).
- Qwen Team (2025). *Qwen3 Technical Report*. arXiv:2505.09388.
