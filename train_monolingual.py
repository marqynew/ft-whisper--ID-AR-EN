# -*- coding: utf-8 -*-
"""
train_monolingual.py
=====================
Melatih tiga model monolingual (ID, AR, EN) sebagai pembanding
terhadap model trilingual yang sudah ada.

DESAIN EKSPERIMEN:
  - Semua model dimulai dari Whisper Small zero-shot (bukan dari checkpoint)
  - Jumlah data per bahasa identik dengan porsi di training trilingual Phase 1
  - Hyperparameter identik dengan Phase 1 trilingual
  - Output disimpan di direktori TERPISAH, tidak menimpa model yang ada

DIREKTORI OUTPUT (tidak menimpa apapun yang ada):
  checkpoints/monolingual/id/best/
  checkpoints/monolingual/ar/best/
  checkpoints/monolingual/en/best/

Jalankan:
  # Satu bahasa
  python3 train_monolingual.py --lang id --gpu 2
  python3 train_monolingual.py --lang ar --gpu 2
  python3 train_monolingual.py --lang en --gpu 2

  # Mode debug (validasi pipeline, ~10 menit)
  python3 train_monolingual.py --lang id --gpu 2 --debug
"""

import argparse
import datetime
import os
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Union

import librosa
import numpy as np
import torch

# ─── KONFIGURASI ─────────────────────────────────────────────────────────────
BASE_DIR      = "/experiment-storage/chaidir/ammar-willy-2026/Ammar"
HF_DATASET    = f"{BASE_DIR}/hf_dataset/full"
MODEL_NAME    = "openai/whisper-small"
SEED          = 777

# ── Direktori output — TERPISAH dari eksperimen trilingual ───────────────────
MONO_CKPT_DIR = f"{BASE_DIR}/checkpoints/monolingual"
MONO_TB_DIR   = f"{BASE_DIR}/logs/tensorboard/monolingual"

# ── Jumlah utterances per bahasa — harus identik dengan porsi trilingual ─────
# Diambil dari log training Phase 1 trilingual:
# "Lang dist : AR:24,097  EN:9,174  ID:22,739"
# Ini memastikan perbandingan fair (same data size)
MONO_UTT_LIMIT = {
    "id": 22739,
    "ar": 24097,
    "en": 9174,
}

LANG_NAME = {
    "id": "Indonesia",
    "ar": "Arab",
    "en": "Inggris",
}

# ── Hyperparameter — IDENTIK dengan Phase 1 trilingual ───────────────────────
TRAINING_CONFIG = {
    "per_device_train_batch_size": 8,
    "per_device_eval_batch_size":  16,
    "gradient_accumulation_steps": 4,
    "learning_rate":               1e-5,    # identik Phase 1
    "warmup_steps":                500,     # identik Phase 1
    "weight_decay":                0.01,
    "fp16":                        True,
    "predict_with_generate":       True,
    "generation_max_length":       225,
    "generation_num_beams":        1,       # greedy saat training
    "num_train_epochs":            5,       # identik Phase 1
    "eval_steps":                  2000,
    "save_steps":                  2000,
    "logging_steps":               25,
    "save_total_limit":            3,
    "load_best_model_at_end":      True,
    "metric_for_best_model":       "wer",
    "greater_is_better":           False,
    "eval_subset_size":            500,     # subset dev untuk monitoring
}

# ─── GPU SETUP ────────────────────────────────────────────────────────────────

def setup_gpu(gpu_id: int) -> str:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    if not torch.cuda.is_available():
        print(f"WARNING: GPU {gpu_id} tidak tersedia. Training di CPU.")
        return "cpu"
    name     = torch.cuda.get_device_name(0)
    total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    free_gb  = total_gb - torch.cuda.memory_allocated(0) / 1e9
    print(f"\n  GPU dipilih : GPU {gpu_id} — {name}")
    print(f"  VRAM bebas  : {free_gb:.1f}/{total_gb:.1f} GB")
    return "cuda"


def vram_str() -> str:
    if not torch.cuda.is_available(): return "CPU"
    return f"{torch.cuda.memory_allocated(0)/1e9:.1f}/{torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB"


def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ─── DATA LOADING ─────────────────────────────────────────────────────────────

def load_monolingual_split(hf_dataset_path: str, lang: str,
                            debug: bool = False) -> tuple:
    """
    Load data hanya untuk satu bahasa dari HF Dataset yang sudah ada.
    Batasi jumlah utterances agar identik dengan porsi di trilingual Phase 1.
    """
    from datasets import load_from_disk

    print(f"  Membaca dataset...", end=" ", flush=True)
    ds = load_from_disk(hf_dataset_path)
    print("✓")

    # Filter hanya bahasa yang diminta
    print(f"  Filter bahasa '{lang}'...", end=" ", flush=True)
    train_ds = ds["train"].filter(lambda x: x["language"] == lang,
                                  desc=f"filter train {lang}")
    dev_ds   = ds["dev"].filter(lambda x: x["language"] == lang,
                                 desc=f"filter dev   {lang}")
    test_ds  = ds["test"].filter(lambda x: x["language"] == lang,
                                  desc=f"filter test  {lang}")
    print("✓")

    print(f"  Raw → train: {len(train_ds):,} | dev: {len(dev_ds):,} | test: {len(test_ds):,}")

    # Batasi jumlah training utterances agar fair dengan trilingual
    utt_limit = MONO_UTT_LIMIT.get(lang, len(train_ds))
    if len(train_ds) > utt_limit:
        train_ds = train_ds.shuffle(seed=SEED).select(range(utt_limit))
        print(f"  Dibatasi ke {utt_limit:,} utt (identik porsi trilingual Phase 1)")

    # Debug mode: 10% data
    if debug:
        n_tr = max(50, len(train_ds) // 10)
        n_dv = max(20, len(dev_ds)   // 10)
        train_ds = train_ds.shuffle(seed=SEED).select(range(n_tr))
        dev_ds   = dev_ds.shuffle(seed=SEED).select(range(n_dv))
        print(f"  DEBUG mode → train: {n_tr} | dev: {n_dv}")

    # Subset dev untuk monitoring training
    eval_subset = TRAINING_CONFIG["eval_subset_size"]
    if len(dev_ds) > eval_subset:
        dev_ds = dev_ds.shuffle(seed=SEED).select(range(eval_subset))

    print(f"  Final → train: {len(train_ds):,} | dev (eval): {len(dev_ds):,}")

    # Hitung total jam
    train_h = sum(r["duration"] for r in train_ds) / 3600
    print(f"  Total jam training [{lang.upper()}]: {train_h:.2f}h")

    return train_ds, dev_ds, test_ds


# ─── DATA COLLATOR ────────────────────────────────────────────────────────────

@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any
    decoder_start_token_id: int

    def __call__(self, features: List[Dict[str, Union[List, torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        audio_arrays = []
        for feat in features:
            try:
                wav, _ = librosa.load(feat["audio"], sr=16000, mono=True)
                audio_arrays.append(wav)
            except Exception as e:
                audio_arrays.append(np.zeros(16000, dtype=np.float32))

        input_features = self.processor.feature_extractor(
            audio_arrays, sampling_rate=16000,
            return_tensors="pt", padding="max_length", truncation=True,
        ).input_features

        labels_batch = self.processor.tokenizer(
            [f["text"] for f in features],
            return_tensors="pt", padding=True,
            truncation=True, max_length=448,
        )
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]

        return {"input_features": input_features, "labels": labels}


# ─── METRICS ──────────────────────────────────────────────────────────────────

def make_compute_metrics(tokenizer):
    try:
        import evaluate
        wer_metric = evaluate.load("wer")
        cer_metric = evaluate.load("cer")
        _has_eval  = True
    except Exception:
        _has_eval = False

    def compute_metrics(pred):
        pred_ids  = pred.predictions
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = tokenizer.pad_token_id
        pred_str  = tokenizer.batch_decode(pred_ids,  skip_special_tokens=True)
        label_str = tokenizer.batch_decode(label_ids, skip_special_tokens=True)

        pairs = [(p, r) for p, r in zip(pred_str, label_str) if r.strip()]
        if not pairs:
            return {"wer": 100.0, "mer": 100.0, "cer": 100.0}

        preds  = [p for p, _ in pairs]
        labels = [r for _, r in pairs]

        if _has_eval:
            wer = wer_metric.compute(predictions=preds, references=labels)
            cer = cer_metric.compute(predictions=preds, references=labels)
            if isinstance(wer, dict): wer = wer["wer"]
            if isinstance(cer, dict): cer = cer["cer"]
        else:
            from jiwer import wer as _wer, cer as _cer
            wer = _wer(labels, preds)
            cer = _cer(labels, preds)

        try:
            from jiwer import mer as _mer
            mer = _mer(labels, preds)
        except ImportError:
            mer = wer

        return {
            "wer": round(wer * 100, 2),
            "mer": round(mer * 100, 2),
            "cer": round(cer * 100, 2),
        }

    return compute_metrics


# ─── PROGRESS CALLBACK ────────────────────────────────────────────────────────

def make_progress_callback(total_steps: int, num_epochs: int,
                            lang: str, gpu_id: int, tb_log_dir: str):
    from tqdm import tqdm
    from transformers import TrainerCallback
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        from tensorboardX import SummaryWriter

    class _CB(TrainerCallback):
        def __init__(self):
            self.start_time  = None
            self.step_times  = []
            self.best_wer    = float("inf")
            self.cur_epoch   = 0
            self._last_t     = None
            self.pbar_total  = None
            self.pbar_epoch  = None
            self._steps_ep   = max(1, total_steps // num_epochs)
            self.writer      = None

        def _eta(self, step):
            if len(self.step_times) < 5: return "menghitung..."
            avg = sum(self.step_times[-30:]) / len(self.step_times[-30:])
            rem = (total_steps - step) * avg
            td  = datetime.timedelta(seconds=int(rem))
            fin = datetime.datetime.now() + td
            return f"{str(td)} (selesai {fin.strftime('%d/%m %H:%M')})"

        def _tb(self, tag, val, step):
            if self.writer and val is not None:
                try: self.writer.add_scalar(tag, val, global_step=step)
                except: pass

        def on_train_begin(self, args, state, control, **kwargs):
            os.makedirs(tb_log_dir, exist_ok=True)
            self.writer     = SummaryWriter(log_dir=tb_log_dir)
            self.start_time = time.time()
            self.pbar_total = tqdm(total=total_steps, desc=f"  [{lang.upper()}] Overall",
                                   unit="step", bar_format="{l_bar}{bar:30}{r_bar}",
                                   colour="cyan", position=0, leave=True)
            print(f"\n{'='*60}")
            print(f"  MONOLINGUAL {lang.upper()} — TRAINING DIMULAI")
            print(f"  GPU : GPU {gpu_id} | VRAM: {vram_str()}")
            print(f"  Steps: {total_steps:,} | Epochs: {num_epochs}")
            print(f"  TensorBoard: {tb_log_dir}")
            print(f"{'='*60}")

        def on_epoch_begin(self, args, state, control, **kwargs):
            self.cur_epoch = int(state.epoch) + 1
            if self.pbar_epoch: self.pbar_epoch.close()
            self.pbar_epoch = tqdm(total=self._steps_ep,
                                   desc=f"  Epoch {self.cur_epoch:>2}/{num_epochs}",
                                   unit="step", bar_format="{l_bar}{bar:28}{r_bar}",
                                   colour="green", position=1, leave=False)
            tqdm.write(f"\n── Epoch {self.cur_epoch}/{num_epochs} [{lang.upper()}] ──────────────────────")

        def on_step_end(self, args, state, control, **kwargs):
            now = time.time()
            if self._last_t: self.step_times.append(now - self._last_t)
            self._last_t = now
            step = state.global_step
            if self.pbar_total: self.pbar_total.update(1)
            if self.pbar_epoch: self.pbar_epoch.update(1)

            last = next((h for h in reversed(state.log_history) if "loss" in h), {})
            loss = last.get("loss")
            lr   = last.get("learning_rate")

            if step % TRAINING_CONFIG["logging_steps"] == 0:
                if loss: self._tb(f"train_{lang}/loss", loss, step)
                if lr:   self._tb(f"train_{lang}/learning_rate", lr, step)
                if torch.cuda.is_available():
                    self._tb(f"system_{lang}/vram_gb",
                             torch.cuda.memory_allocated(0)/1e9, step)
                if self.writer: self.writer.flush()
                if loss:
                    elapsed = str(datetime.timedelta(seconds=int(time.time()-self.start_time)))
                    tqdm.write(
                        f"  [{lang.upper()}] step {step:>5}/{total_steps} "
                        f"loss={loss:.4f} lr={lr:.2e} "
                        f"VRAM={vram_str()} elapsed={elapsed} ETA={self._eta(step)}"
                    )

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            if not metrics: return
            step = state.global_step
            wer  = metrics.get("eval_wer")
            mer  = metrics.get("eval_mer")
            cer  = metrics.get("eval_cer")
            loss = metrics.get("eval_loss")

            if wer is not None and wer < self.best_wer: self.best_wer = wer
            for tag, val in [(f"eval_{lang}/wer", wer), (f"eval_{lang}/mer", mer),
                             (f"eval_{lang}/cer", cer), (f"eval_{lang}/loss", loss),
                             (f"eval_{lang}/best_wer", self.best_wer)]:
                self._tb(tag, val, step)
            if self.writer: self.writer.flush()

            elapsed = str(datetime.timedelta(seconds=int(time.time()-self.start_time)))
            marker  = "  ← BEST ✓" if wer and wer <= self.best_wer else ""
            tqdm.write(
                f"\n  ┌── EVAL [{lang.upper()}] step {step} elapsed={elapsed}\n"
                f"  │  WER: {wer:.2f}%{marker} | MER: {mer:.2f}% | CER: {cer:.2f}%\n"
                f"  │  Best WER: {self.best_wer:.2f}% | Loss: {loss:.4f}\n"
                f"  └──────────────────────────────────────────"
            )

        def on_epoch_end(self, args, state, control, **kwargs):
            if self.pbar_epoch:
                self.pbar_epoch.close()
                self.pbar_epoch = None
            losses  = [h["loss"] for h in state.log_history if "loss" in h]
            avg_loss = sum(losses)/len(losses) if losses else 0
            elapsed  = str(datetime.timedelta(seconds=int(time.time()-self.start_time)))
            self._tb(f"epoch_{lang}/avg_loss", avg_loss, self.cur_epoch)
            self._tb(f"epoch_{lang}/best_wer", self.best_wer, self.cur_epoch)
            if self.writer: self.writer.flush()
            tqdm.write(f"\n  ── Epoch {self.cur_epoch} [{lang.upper()}] selesai "
                       f"| avg_loss={avg_loss:.4f} | best_wer={self.best_wer:.2f}% | {elapsed}")

        def on_train_end(self, args, state, control, **kwargs):
            if self.pbar_total: self.pbar_total.close()
            if self.pbar_epoch: self.pbar_epoch.close()
            if self.writer: self.writer.close()
            total_time = str(datetime.timedelta(seconds=int(time.time()-self.start_time)))
            print(f"\n{'='*60}")
            print(f"  MONOLINGUAL {lang.upper()} — TRAINING SELESAI")
            print(f"  Total waktu : {total_time}")
            print(f"  Best WER    : {self.best_wer:.2f}%")
            print(f"  Total steps : {state.global_step:,}")
            print(f"{'='*60}")

        def on_save(self, args, state, control, **kwargs):
            tqdm.write(f"  💾 [{lang.upper()}] Checkpoint disimpan — step {state.global_step}")

    return _CB()


# ─── TRAINER ──────────────────────────────────────────────────────────────────

def build_trainer(model, processor, tokenizer,
                  train_ds, dev_ds, output_dir: str,
                  config: dict, callback, lang: str):
    from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments

    args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        num_train_epochs=config["num_train_epochs"],
        per_device_train_batch_size=config["per_device_train_batch_size"],
        per_device_eval_batch_size=config["per_device_eval_batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        learning_rate=config["learning_rate"],
        warmup_steps=config["warmup_steps"],
        weight_decay=config["weight_decay"],
        fp16=config["fp16"],
        evaluation_strategy="steps",
        eval_steps=config["eval_steps"],
        save_strategy="steps",
        save_steps=config["save_steps"],
        logging_steps=config["logging_steps"],
        predict_with_generate=config["predict_with_generate"],
        generation_max_length=config["generation_max_length"],
        generation_num_beams=config["generation_num_beams"],
        load_best_model_at_end=config["load_best_model_at_end"],
        metric_for_best_model=config["metric_for_best_model"],
        greater_is_better=config["greater_is_better"],
        save_total_limit=config["save_total_limit"],
        remove_unused_columns=False,
        report_to="none",
        disable_tqdm=True,
        dataloader_num_workers=4,
        seed=SEED,
    )

    collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )

    try:
        return Seq2SeqTrainer(
            model=model, args=args,
            train_dataset=train_ds, eval_dataset=dev_ds,
            processing_class=processor.feature_extractor,
            data_collator=collator,
            compute_metrics=make_compute_metrics(tokenizer),
            callbacks=[callback],
        )
    except TypeError:
        return Seq2SeqTrainer(
            model=model, args=args,
            train_dataset=train_ds, eval_dataset=dev_ds,
            tokenizer=tokenizer,
            data_collator=collator,
            compute_metrics=make_compute_metrics(tokenizer),
            callbacks=[callback],
        )


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Training monolingual sebagai pembanding model trilingual"
    )
    parser.add_argument("--lang", type=str, required=True,
                        choices=["id", "ar", "en"],
                        help="Bahasa yang dilatih: id / ar / en")
    parser.add_argument("--gpu",  type=int, default=2,
                        help="GPU ID (default: 2)")
    parser.add_argument("--debug", action="store_true",
                        help="Mode debug: 10%% data, 1 epoch")
    args = parser.parse_args()

    lang = args.lang

    # ── 1. Verifikasi direktori yang ada tidak akan disentuh ───────────────────
    protected = [
        f"{BASE_DIR}/checkpoints/best_phase1",
        f"{BASE_DIR}/checkpoints/best_phase2",
        f"{BASE_DIR}/checkpoints/phase1",
        f"{BASE_DIR}/checkpoints/phase2",
    ]
    print("\n" + "="*60)
    print(f"  MONOLINGUAL {LANG_NAME[lang].upper()} — Whisper Small Fine-Tuning")
    print("="*60)
    print("\n  Verifikasi direktori yang dilindungi:")
    for p in protected:
        exists = Path(p).exists()
        print(f"  {'✓' if exists else '?'} {p} {'(ada, tidak akan disentuh)' if exists else '(tidak ada)'}")

    # ── 2. Setup ───────────────────────────────────────────────────────────────
    device = setup_gpu(args.gpu)
    set_seed(SEED)
    os.environ["WANDB_DISABLED"] = "true"

    # ── 3. Load model dari ZERO-SHOT (bukan dari checkpoint apapun) ────────────
    from transformers import (WhisperForConditionalGeneration,
                               WhisperFeatureExtractor, WhisperProcessor,
                               WhisperTokenizer)

    print(f"\n  Loading {MODEL_NAME} (zero-shot baseline)...", end=" ", flush=True)
    fe        = WhisperFeatureExtractor.from_pretrained(MODEL_NAME)
    tokenizer = WhisperTokenizer.from_pretrained(MODEL_NAME)
    processor = WhisperProcessor(feature_extractor=fe, tokenizer=tokenizer)
    model     = WhisperForConditionalGeneration.from_pretrained(MODEL_NAME)

    # Konfigurasi multilingual — wajib
    model.config.forced_decoder_ids      = None
    model.config.suppress_tokens         = []
    model.config.use_cache               = False
    model.generation_config.forced_decoder_ids = None
    model.gradient_checkpointing_enable()
    model.to(device)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"✓ ({n_params:.0f}M params, mulai dari ZERO-SHOT)")
    print(f"  VRAM setelah model load: {vram_str()}")

    # ── 4. Load data — hanya bahasa yang dipilih ──────────────────────────────
    num_epochs = 1 if args.debug else TRAINING_CONFIG["num_train_epochs"]
    print(f"\n  Loading data [{lang.upper()}]...")
    train_ds, dev_ds, _ = load_monolingual_split(HF_DATASET, lang, debug=args.debug)

    # ── 5. Hitung steps ────────────────────────────────────────────────────────
    eff_batch       = (TRAINING_CONFIG["per_device_train_batch_size"] *
                       TRAINING_CONFIG["gradient_accumulation_steps"])
    steps_per_epoch = max(1, len(train_ds) // eff_batch)
    total_steps     = steps_per_epoch * num_epochs
    est_hours       = total_steps * 1.2 / 3600

    print(f"\n  Konfigurasi [{lang.upper()}]:")
    print(f"  {'Bahasa':<22}: {LANG_NAME[lang]}")
    print(f"  {'Checkpoint awal':<22}: {MODEL_NAME} (ZERO-SHOT)")
    print(f"  {'Epochs':<22}: {num_epochs}")
    print(f"  {'Train utterances':<22}: {len(train_ds):,}")
    print(f"  {'Steps/epoch':<22}: ~{steps_per_epoch:,}")
    print(f"  {'Total steps':<22}: ~{total_steps:,}")
    print(f"  {'Effective batch':<22}: {eff_batch}")
    print(f"  {'LR':<22}: {TRAINING_CONFIG['learning_rate']:.0e}")
    print(f"  {'Estimasi waktu':<22}: ~{est_hours:.1f} jam")

    # ── 6. Setup output dirs (TERPISAH dari trilingual) ───────────────────────
    phase_tag  = "debug" if args.debug else "training"
    output_dir = os.path.join(MONO_CKPT_DIR, lang, phase_tag)
    best_dir   = os.path.join(MONO_CKPT_DIR, lang, "best")
    tb_log_dir = os.path.join(MONO_TB_DIR, lang)

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(best_dir,   exist_ok=True)
    os.makedirs(tb_log_dir, exist_ok=True)

    print(f"  {'Output dir':<22}: {output_dir}")
    print(f"  {'Best model dir':<22}: {best_dir}")
    print(f"  {'TensorBoard':<22}: {tb_log_dir}")

    # ── 7. Build callback dan trainer ─────────────────────────────────────────
    callback = make_progress_callback(total_steps, num_epochs, lang, args.gpu, tb_log_dir)
    trainer  = build_trainer(
        model=model, processor=processor, tokenizer=tokenizer,
        train_ds=train_ds, dev_ds=dev_ds,
        output_dir=output_dir, config=TRAINING_CONFIG,
        callback=callback, lang=lang,
    )

    # ── 8. Training ───────────────────────────────────────────────────────────
    trainer.train()

    # ── 9. Simpan model terbaik ───────────────────────────────────────────────
    trainer.save_model(best_dir)
    processor.save_pretrained(best_dir)

    # Simpan info eksperimen
    import json
    exp_info = {
        "lang":             lang,
        "lang_name":        LANG_NAME[lang],
        "base_model":       MODEL_NAME,
        "checkpoint_start": "zero-shot",
        "train_utterances": len(train_ds),
        "hyperparameters":  TRAINING_CONFIG,
        "best_dir":         best_dir,
        "note": "Model monolingual sebagai pembanding eksperimen trilingual"
    }
    with open(os.path.join(best_dir, "experiment_info.json"), "w") as f:
        json.dump(exp_info, f, indent=2)

    print(f"\n  ✓ Model monolingual [{lang.upper()}] disimpan: {best_dir}")
    print(f"\n  Langkah berikutnya — evaluasi:")
    print(f"  python3 evaluate_monolingual.py --lang {lang} --gpu {args.gpu}")


if __name__ == "__main__":
    main()
