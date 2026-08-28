# -*- coding: utf-8 -*-
"""
train_whisper_v2.py
===================
Retrain Fase 2 versi DIPERBAIKI (tidak menimpa apa pun yang lama).

Perbaikan desain vs train_whisper.py (lihat plan):
  1. Evaluasi WER PER-BAHASA saat training (id/ar/en/cs), bukan cuma overall.
  2. Pemilihan checkpoint BERBOBOT-CS: metric "balanced_wer" = w_cs*cs_wer +
     (1-w_cs)*mean(id,ar,en) → checkpoint seimbang, bukan epoch-1 yang berat ke mono.
  3. save_total_limit BESAR (semua checkpoint disimpan) + EARLY STOPPING + epoch lebih sedikit.
  4. Encoder freeze DIEKSPLISITKAN: default beku sepanjang Fase 2; opsi --unfreeze_after
     untuk unfreeze sungguhan (default mati).
  5. Proporsi CS konfigurabel (--cs_ratio).
  6. TensorBoard mencatat WER per-bahasa + balanced_wer.

KEAMANAN — TIDAK menimpa model lama:
  - Output ke checkpoints/phase2_v2 dan checkpoints/best_phase2_v2 (folder BARU).
  - Abort bila best_phase2_v2 sudah ada (kecuali --force).
  - best_phase1 HANYA dibaca (from_pretrained); best_phase2 / lama_cadangan /
    checkpoints/phase2 TIDAK pernah disentuh.

Jalankan (di server):
  python -u train_whisper_v2.py --resume_from ./checkpoints/best_phase1 --gpu 2 \
         --epochs 6 --cs_ratio 0.15 --w_cs 0.5 2>&1 | tee train_v2.txt

  # Uji unfreeze encoder setelah 2 epoch (eksperimental):
  python -u train_whisper_v2.py --resume_from ./checkpoints/best_phase1 --unfreeze_after 2
"""

import argparse
import datetime
import os
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch

# ─── PATH ─────────────────────────────────────────────────────────────────────
HF_DATASET_DIR = "/experiment-storage/chaidir/ammar-willy-2026/Ammar/hf_dataset"
CHECKPOINT_DIR = "/experiment-storage/chaidir/ammar-willy-2026/Ammar/checkpoints"
TB_LOG_DIR     = "/experiment-storage/chaidir/ammar-willy-2026/Ammar/logs/tensorboard_v2"
MODEL_NAME     = "openai/whisper-small"
SEED           = 777

# Folder model yang HARAM ditimpa — pengaman.
PROTECTED = {"best_phase1", "best_phase2", "best_phase2_lama_cadangan", "phase1", "phase2"}

DEFAULT_CONFIG = {
    "per_device_train_batch_size": 8,
    "per_device_eval_batch_size":  16,
    "gradient_accumulation_steps": 4,
    "fp16":                        True,
    "predict_with_generate":       True,
    "generation_max_length":       225,
    "generation_num_beams":        1,
    "logging_steps":               25,
    "eval_steps":                  1000,   # lebih sering → early stopping lebih halus
    "save_steps":                  1000,
    "save_total_limit":            12,     # simpan semua checkpoint
    "phase2_lr":                   3e-6,
    "phase2_warmup":               300,
    "phase2_weight_decay":         0.01,
}


# ─── UTIL ─────────────────────────────────────────────────────────────────────

def setup_gpu(gpu_id: int) -> str:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    if not torch.cuda.is_available():
        print(f"  WARNING: GPU {gpu_id} tidak tersedia → CPU (sangat lambat).")
        return "cpu"
    name = torch.cuda.get_device_name(0)
    total = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"  GPU {gpu_id}: {name} ({total:.1f} GB)")
    return "cuda"


def vram_str() -> str:
    if not torch.cuda.is_available():
        return "CPU"
    a = torch.cuda.memory_allocated(0) / 1e9
    t = torch.cuda.get_device_properties(0).total_memory / 1e9
    return f"{a:.1f}/{t:.1f}GB"


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ─── DATA COLLATOR (sama dgn train_whisper.py) ────────────────────────────────

@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any
    decoder_start_token_id: int

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        import librosa
        audio_arrays = []
        for feat in features:
            try:
                wav, _ = librosa.load(feat["audio"], sr=16000, mono=True)
                audio_arrays.append(wav)
            except Exception as e:
                from tqdm import tqdm
                tqdm.write(f"  WARNING audio load: {Path(feat['audio']).name} — {e}")
                audio_arrays.append(np.zeros(16000, dtype=np.float32))
        input_features = self.processor.feature_extractor(
            audio_arrays, sampling_rate=16000, return_tensors="pt",
            padding="max_length", truncation=True,
        ).input_features
        labels_batch = self.processor.tokenizer(
            [f["text"] for f in features], return_tensors="pt",
            padding=True, truncation=True, max_length=448,
        )
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100)
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]
        return {"input_features": input_features, "labels": labels}


# ─── METRIK PER-BAHASA + BALANCED (inti perbaikan #1 & #2) ────────────────────

def make_compute_metrics_v2(tokenizer, dev_langs: List[str], w_cs: float):
    """
    Hitung WER per-bahasa dari satu eval dev (mixed) memakai urutan bahasa
    `dev_langs` (selaras urutan eval, karena eval Trainer tidak di-shuffle).
    Mengembalikan: wer (overall), {id,ar,en,cs}_wer, dan balanced_wer.
    """
    import evaluate
    wer_metric = evaluate.load("wer")

    def compute_metrics(pred):
        pred_ids  = pred.predictions
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = tokenizer.pad_token_id
        pred_str  = tokenizer.batch_decode(pred_ids,  skip_special_tokens=True)
        label_str = tokenizer.batch_decode(label_ids, skip_special_tokens=True)

        n = min(len(pred_str), len(label_str), len(dev_langs))
        groups = defaultdict(lambda: {"p": [], "l": []})
        for i in range(n):
            if label_str[i].strip():
                lang = dev_langs[i]
                groups[lang]["p"].append(pred_str[i].lower() if lang in ("id", "en", "cs") else pred_str[i])
                groups[lang]["l"].append(label_str[i].lower() if lang in ("id", "en", "cs") else label_str[i])

        out, per_lang = {}, {}
        for lang, g in groups.items():
            if g["l"]:
                w = wer_metric.compute(predictions=g["p"], references=g["l"]) * 100
                out[f"{lang}_wer"] = round(w, 2)
                per_lang[lang] = w

        all_p = [p for g in groups.values() for p in g["p"]]
        all_l = [l for g in groups.values() for l in g["l"]]
        overall = wer_metric.compute(predictions=all_p, references=all_l) * 100 if all_l else 100.0
        out["wer"] = round(overall, 2)

        mono = [per_lang[l] for l in ("id", "ar", "en") if l in per_lang]
        mono_avg = sum(mono) / len(mono) if mono else overall
        cs = per_lang.get("cs", overall)
        out["mono_wer"]     = round(mono_avg, 2)
        out["balanced_wer"] = round(w_cs * cs + (1 - w_cs) * mono_avg, 2)
        return out

    return compute_metrics


# ─── CALLBACK: TensorBoard per-bahasa + ringkasan terminal ────────────────────

def make_callback(tb_log_dir: str):
    from transformers import TrainerCallback
    from torch.utils.tensorboard import SummaryWriter

    class _CB(TrainerCallback):
        def on_train_begin(self, args, state, control, **kw):
            os.makedirs(tb_log_dir, exist_ok=True)
            self.writer = SummaryWriter(log_dir=tb_log_dir)
            self.t0 = time.time()
            print(f"\n  TensorBoard: tensorboard --logdir {tb_log_dir}\n")

        def on_log(self, args, state, control, logs=None, **kw):
            if logs and "loss" in logs and self.writer:
                self.writer.add_scalar("train/loss", logs["loss"], state.global_step)
                if "learning_rate" in logs:
                    self.writer.add_scalar("train/lr", logs["learning_rate"], state.global_step)

        def on_evaluate(self, args, state, control, metrics=None, **kw):
            if not metrics:
                return
            step = state.global_step
            for k in ("eval_wer", "eval_mono_wer", "eval_balanced_wer",
                      "eval_id_wer", "eval_ar_wer", "eval_en_wer", "eval_cs_wer",
                      "eval_loss"):
                if k in metrics and self.writer:
                    self.writer.add_scalar(k.replace("eval_", "eval/"), metrics[k], step)
            if self.writer:
                self.writer.flush()
            el = str(datetime.timedelta(seconds=int(time.time() - self.t0)))
            from tqdm import tqdm
            tqdm.write(
                f"\n  ┌─ EVAL step {step} | elapsed {el}\n"
                f"  │  ID {metrics.get('eval_id_wer','-')}  AR {metrics.get('eval_ar_wer','-')}  "
                f"EN {metrics.get('eval_en_wer','-')}  CS {metrics.get('eval_cs_wer','-')}\n"
                f"  │  mono {metrics.get('eval_mono_wer','-')}  overall {metrics.get('eval_wer','-')}  "
                f"BALANCED {metrics.get('eval_balanced_wer','-')}  ← metrik pemilihan\n"
                f"  └─ VRAM {vram_str()}"
            )

        def on_train_end(self, args, state, control, **kw):
            if getattr(self, "writer", None):
                self.writer.close()

    return _CB()


# ─── CALLBACK: unfreeze encoder setelah N epoch (opsional) ─────────────────────

def make_unfreeze_callback(unfreeze_after: int):
    from transformers import TrainerCallback

    class _Unfreeze(TrainerCallback):
        def __init__(self):
            self.done = False

        def on_epoch_begin(self, args, state, control, model=None, **kw):
            if self.done or model is None:
                return
            if int(state.epoch) >= unfreeze_after:
                for p in model.model.encoder.parameters():
                    p.requires_grad = True
                self.done = True
                from tqdm import tqdm
                tqdm.write(f"\n  >> ENCODER DI-UNFREEZE pada epoch {int(state.epoch)} "
                           f"(LR rendah {DEFAULT_CONFIG['phase2_lr']:.0e}).")

    return _Unfreeze()


# ─── DATASET ──────────────────────────────────────────────────────────────────

def load_splits(hf_dataset_dir: str, cs_ratio: float, eval_per_lang: int):
    from datasets import Dataset, concatenate_datasets, load_from_disk

    dd = Path(hf_dataset_dir)
    print("  Membaca dataset...", end=" ", flush=True)
    if (dd / "full").exists():
        ds = load_from_disk(str(dd / "full"))
        train_ds, dev_ds = ds["train"], ds["dev"]
    else:
        train_ds = Dataset.from_json(str(dd / "train.jsonl"))
        dev_ds   = Dataset.from_json(str(dd / "dev.jsonl"))
    print("✓")
    print(f"  Raw → train {len(train_ds):,} | dev {len(dev_ds):,}")

    # Phase 2: batasi CS (anti-forgetting), proporsi konfigurabel
    cs   = [r for r in train_ds if r["language"] == "cs"]
    mono = [r for r in train_ds if r["language"] != "cs"]
    n_cs_target = int(len(mono) * cs_ratio / (1 - cs_ratio))
    if len(cs) > n_cs_target:
        random.seed(SEED)
        cs = random.sample(cs, n_cs_target)
    train_ds = concatenate_datasets([Dataset.from_list(mono), Dataset.from_list(cs)]).shuffle(seed=SEED)
    print(f"  CS dibatasi → {len(cs):,} ({cs_ratio*100:.0f}%) | final train {len(train_ds):,}")

    # Dev STRATIFIED per bahasa (agar cs_wer terukur) — urutan dikelompokkan, STABIL
    by_lang = defaultdict(list)
    for r in dev_ds:
        by_lang[r["language"]].append(r)
    random.seed(SEED)
    picked = []
    for lang in ["id", "ar", "en", "cs"]:
        recs = by_lang.get(lang, [])
        random.shuffle(recs)
        picked += recs[:eval_per_lang]
    dev_strat = Dataset.from_list(picked)        # urutan: semua id, lalu ar, en, cs
    dev_langs = list(dev_strat["language"])
    dist = "  ".join(f"{l.upper()}:{dev_langs.count(l)}" for l in ["id", "ar", "en", "cs"])
    print(f"  Dev eval (stratified) {len(dev_strat):,} | {dist}")

    return train_ds, dev_strat, dev_langs


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Retrain Fase 2 v2 (perbaikan seleksi checkpoint)")
    ap.add_argument("--resume_from", default="./checkpoints/best_phase1",
                    help="Checkpoint fondasi (best_phase1). HANYA dibaca.")
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--cs_ratio", type=float, default=0.15)
    ap.add_argument("--w_cs", type=float, default=0.5,
                    help="Bobot CS pada balanced_wer (0..1). 0.5 = seimbang.")
    ap.add_argument("--unfreeze_after", type=int, default=-1,
                    help="Unfreeze encoder setelah N epoch. -1 = beku sepanjang Fase 2 (default).")
    ap.add_argument("--early_stopping_patience", type=int, default=3)
    ap.add_argument("--eval_per_lang", type=int, default=250)
    ap.add_argument("--run_tag", default="", help="Suffix opsional untuk folder output.")
    ap.add_argument("--force", action="store_true", help="Izinkan menimpa output v2 yang sudah ada.")
    args = ap.parse_args()

    tag        = f"_{args.run_tag}" if args.run_tag else ""
    output_dir = os.path.join(CHECKPOINT_DIR, f"phase2_v2{tag}")
    best_dir   = os.path.join(CHECKPOINT_DIR, f"best_phase2_v2{tag}")

    # ── PENGAMAN: jangan menimpa model lama ───────────────────────────────────
    for d in (output_dir, best_dir):
        if os.path.basename(d) in PROTECTED:
            raise SystemExit(f"ABORT: '{d}' adalah folder terlindungi. Ganti --run_tag.")
    if os.path.exists(best_dir) and not args.force:
        raise SystemExit(f"ABORT: '{best_dir}' sudah ada. Pakai --run_tag lain atau --force.")

    print("=" * 65)
    print("  RETRAIN FASE 2 — v2 (seleksi checkpoint berbobot-CS)")
    print("=" * 65)
    device = setup_gpu(args.gpu)
    set_seed(SEED)
    os.environ["WANDB_DISABLED"] = "true"

    from transformers import (WhisperForConditionalGeneration, WhisperProcessor,
                              WhisperFeatureExtractor, WhisperTokenizer,
                              Seq2SeqTrainer, Seq2SeqTrainingArguments,
                              EarlyStoppingCallback)

    # ── Load fondasi (best_phase1) — HANYA dibaca ─────────────────────────────
    has_state = os.path.exists(os.path.join(args.resume_from, "trainer_state.json"))
    proc_src  = MODEL_NAME                                   # vocab/tokenizer bawaan
    model_src = args.resume_from if not has_state else args.resume_from
    fe  = WhisperFeatureExtractor.from_pretrained(proc_src)
    tok = WhisperTokenizer.from_pretrained(proc_src)
    processor = WhisperProcessor(feature_extractor=fe, tokenizer=tok)
    model = WhisperForConditionalGeneration.from_pretrained(model_src)
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens    = []
    model.config.use_cache          = False
    model.gradient_checkpointing_enable()
    model.to(device)
    print(f"  Fondasi dimuat dari: {model_src}  ({sum(p.numel() for p in model.parameters())/1e6:.0f}M)")

    # ── Encoder freeze (default: beku sepanjang Fase 2) ───────────────────────
    for p in model.model.encoder.parameters():
        p.requires_grad = False
    if args.unfreeze_after >= 0:
        print(f"  Encoder beku; akan di-unfreeze setelah epoch {args.unfreeze_after}.")
    else:
        print(f"  Encoder BEKU sepanjang Fase 2 (eksplisit, default).")

    # ── Dataset ───────────────────────────────────────────────────────────────
    train_ds, dev_ds, dev_langs = load_splits(HF_DATASET_DIR, args.cs_ratio, args.eval_per_lang)

    cfg = DEFAULT_CONFIG
    eff_batch = cfg["per_device_train_batch_size"] * cfg["gradient_accumulation_steps"]
    steps_per_epoch = max(1, len(train_ds) // eff_batch)
    print(f"\n  Epochs {args.epochs} | steps/epoch ~{steps_per_epoch:,} | "
          f"eff batch {eff_batch} | w_cs {args.w_cs} | output {best_dir}")

    targs = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=cfg["per_device_eval_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=cfg["phase2_lr"],
        warmup_steps=cfg["phase2_warmup"],
        weight_decay=cfg["phase2_weight_decay"],
        fp16=cfg["fp16"],
        evaluation_strategy="steps",
        eval_steps=cfg["eval_steps"],
        save_strategy="steps",
        save_steps=cfg["save_steps"],
        logging_steps=cfg["logging_steps"],
        predict_with_generate=cfg["predict_with_generate"],
        generation_max_length=cfg["generation_max_length"],
        generation_num_beams=cfg["generation_num_beams"],
        load_best_model_at_end=True,
        metric_for_best_model="balanced_wer",   # ← seleksi berbobot-CS
        greater_is_better=False,
        save_total_limit=cfg["save_total_limit"],
        remove_unused_columns=False,
        report_to="none",
        disable_tqdm=False,
        dataloader_num_workers=4,
        seed=SEED,
    )

    collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor, decoder_start_token_id=model.config.decoder_start_token_id)

    callbacks = [make_callback(TB_LOG_DIR),
                 EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience)]
    if args.unfreeze_after >= 0:
        callbacks.append(make_unfreeze_callback(args.unfreeze_after))

    common = dict(model=model, args=targs, train_dataset=train_ds, eval_dataset=dev_ds,
                  data_collator=collator,
                  compute_metrics=make_compute_metrics_v2(tok, dev_langs, args.w_cs),
                  callbacks=callbacks)
    try:
        trainer = Seq2SeqTrainer(processing_class=processor.feature_extractor, **common)
    except TypeError:
        trainer = Seq2SeqTrainer(tokenizer=tok, **common)

    # ── Training (mulai fresh dari fondasi; tidak resume optimizer) ────────────
    trainer.train()

    # ── Simpan model terbaik (terpilih via balanced_wer) ke folder BARU ───────
    trainer.save_model(best_dir)
    processor.save_pretrained(best_dir)
    print(f"\n  ✓ Model v2 disimpan: {best_dir}")
    print(f"  Checkpoint terbaik (balanced_wer) sudah dimuat oleh load_best_model_at_end.")
    print(f"\n  Evaluasi (protokol tunggal):")
    print(f"  python evaluate_whisper.py --model_dir {best_dir} --cs_no_repeat_ngram 3 "
          f"--cs_repetition_penalty 1.1 --gpu {args.gpu}")


if __name__ == "__main__":
    main()
