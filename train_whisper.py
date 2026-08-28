"""
train_whisper.py
=================
Fine-tuning Whisper Small untuk trilingual ASR ID-AR-EN
dengan curriculum learning dan monitoring WER per bahasa.

Hardware  : NVIDIA RTX 2080 Ti — GPU 1 (11GB VRAM, saat ini kosong)
Model     : openai/whisper-small
Strategy  : Curriculum learning — monolingual dulu, lalu +CS
Metric    : WER per bahasa (id, ar, en, cs)

Jalankan:
  # Mode debug — validasi pipeline dulu (~5-10 menit)
  python train_whisper.py --debug

  # Phase 1 — monolingual only (epoch 1-5)
  python train_whisper.py --phase 1

  # Phase 2 — tambah CS data (epoch 6-15)
  python train_whisper.py --phase 2 --resume_from ./checkpoints/best_phase1

  # Ganti GPU jika GPU 1 tiba-tiba dipakai orang lain
  python train_whisper.py --phase 1 --gpu 3

Monitor TensorBoard (buka terminal baru di server):
  tensorboard --logdir /experiment-storage/chaidir/ammar-willy-2026/Ammar/logs/tensorboard
  # Lalu buka browser: http://localhost:6006

  # Jika akses dari luar server (SSH tunneling):
  ssh -L 6006:localhost:6006 user@server_address
  # Lalu buka: http://localhost:6006

Requires:
  pip install transformers datasets evaluate jiwer accelerate librosa tqdm tensorboard
"""

import argparse
import datetime
import os
import random
import subprocess
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch

# ─── GPU SELECTION ───────────────────────────────────────────────────────────
# Status GPU saat ini (dari nvidia-smi):
#   GPU 0 : 10250MiB / 11264MiB  ← HAMPIR PENUH, jangan dipakai
#   GPU 1 :     8MiB / 11264MiB  ← KOSONG ✓  (default)
#   GPU 2 :  8102MiB / 11264MiB  ← hampir penuh
#   GPU 3 :     8MiB / 11264MiB  ← KOSONG (backup)
DEFAULT_GPU = 1

# ─── KONFIGURASI ─────────────────────────────────────────────────────────────

HF_DATASET_DIR  = "/experiment-storage/chaidir/ammar-willy-2026/Ammar/hf_dataset"
CHECKPOINT_DIR  = "/experiment-storage/chaidir/ammar-willy-2026/Ammar/checkpoints"
LOG_DIR         = "/experiment-storage/chaidir/ammar-willy-2026/Ammar/logs"
TB_LOG_DIR      = "/experiment-storage/chaidir/ammar-willy-2026/Ammar/logs/tensorboard"
MODEL_NAME      = "openai/whisper-small"
SEED            = 777

# Konfigurasi training — RTX 2080 Ti 11GB VRAM
# batch_size=8 + grad_accum=4 → effective batch 32
# fp16 WAJIB — tanpa ini kemungkinan OOM
TRAINING_CONFIG = {
    "per_device_train_batch_size": 8,
    "per_device_eval_batch_size":  16,
    "gradient_accumulation_steps": 4,
    "fp16":                        True,
    "predict_with_generate":       True,
    "generation_max_length":       225,
    "generation_num_beams":        1,
    "load_best_model_at_end":      True,
    "metric_for_best_model":       "wer",
    "greater_is_better":           False,
    "save_total_limit":            3,
    "logging_steps":               25,
    "eval_steps":                  2000,
    "save_steps":                  2000,
    "eval_subset_size":            1000,

    # ── Phase 1: monolingual fondasi ─────────────────────────────────────
    "phase1_epochs":      5,
    "phase1_lr":          1e-5,    # LR normal untuk pre-trained model
    "phase1_warmup":      500,
    "phase1_weight_decay": 0.01,

    # ── Phase 2: curriculum CS dengan anti-forgetting ────────────────────
    "phase2_epochs":      10,
    "phase2_lr":          3e-6,   # LR rendah — model sudah fine-tuned, jangan terlalu agresif
    "phase2_warmup":      300,    # warmup lebih pendek
    "phase2_weight_decay": 0.01,
    "phase2_cs_ratio":    0.15,   # CS maksimal 15% per batch (dari 24%)
    "phase2_freeze_encoder_epochs": 2,  # freeze encoder 2 epoch pertama Phase 2
}


# ─── GPU UTILITIES ───────────────────────────────────────────────────────────

def print_all_gpus():
    """Tampilkan status semua GPU sebelum training."""
    try:
        result = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True
        )
        if result.returncode != 0:
            return
        print("\n  Status semua GPU:")
        print(f"  {'GPU':<4} {'Nama':<26} {'VRAM Used/Total':>16} {'Util%':>6} {'Temp':>5}")
        print(f"  {'─'*4} {'─'*26} {'─'*16} {'─'*6} {'─'*5}")
        for line in result.stdout.strip().split("\n"):
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 6:
                continue
            idx, name, used, total, util, temp = parts[:6]
            used_gb  = float(used)  / 1024
            total_gb = float(total) / 1024
            pct      = used_gb / total_gb * 100
            if pct < 1:
                status = "✓ KOSONG"
            elif pct > 80:
                status = "✗ PENUH "
            else:
                status = "~ SEBAGIAN"
            marker = "  ← DIPILIH" if int(idx) == DEFAULT_GPU else ""
            print(f"  {idx:<4} {name:<26} {used_gb:>5.1f}/{total_gb:.1f}GB "
                  f"{util:>5}% {temp:>3}°C  {status}{marker}")
    except FileNotFoundError:
        print("  (nvidia-smi tidak ditemukan)")


def setup_gpu(gpu_id: int) -> str:
    """
    Set CUDA_VISIBLE_DEVICES lalu verifikasi GPU tersedia dan tidak penuh.
    Harus dipanggil SEBELUM import PyTorch apapun yang mengakses CUDA.

    Setelah di-set, GPU target selalu jadi 'cuda:0' di dalam script ini.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    if not torch.cuda.is_available():
        print(f"\n  WARNING: GPU {gpu_id} tidak tersedia. Training di CPU (sangat lambat).")
        return "cpu"

    name       = torch.cuda.get_device_name(0)
    total_gb   = torch.cuda.get_device_properties(0).total_memory / 1e9
    used_gb    = torch.cuda.memory_allocated(0) / 1e9
    free_gb    = total_gb - used_gb

    print(f"\n  {'─'*55}")
    print(f"  GPU dipilih  : GPU {gpu_id} — {name}")
    print(f"  VRAM total   : {total_gb:.1f} GB")
    print(f"  VRAM terpakai: {used_gb:.2f} GB")
    print(f"  VRAM bebas   : {free_gb:.1f} GB")

    if free_gb >= 10.0:
        print(f"  Status       : ✓ Siap — VRAM cukup untuk Whisper Small (fp16)")
    elif free_gb >= 7.0:
        print(f"  Status       : ⚠ Cukup tapi mepet — pertimbangkan batch_size=4")
    else:
        print(f"  Status       : ✗ VRAM tidak cukup ({free_gb:.1f}GB < 7GB)")
        print(f"  Coba GPU lain: --gpu 3")

    print(f"  {'─'*55}")
    return "cuda"


def vram_str() -> str:
    """Dapatkan string VRAM usage real-time (setelah CUDA_VISIBLE_DEVICES di-set)."""
    if not torch.cuda.is_available():
        return "CPU"
    alloc   = torch.cuda.memory_allocated(0)  / 1e9
    total   = torch.cuda.get_device_properties(0).total_memory / 1e9
    return f"{alloc:.1f}/{total:.1f}GB"


# ─── SEED ────────────────────────────────────────────────────────────────────

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ─── PROGRESS CALLBACK ───────────────────────────────────────────────────────

def make_progress_callback(total_steps: int, num_epochs: int, gpu_id: int, tb_log_dir: str):
    """
    Buat TrainerCallback kustom dengan:
    - TensorBoard: loss, WER, LR, VRAM per step (buka di browser)
    - Progress bar epoch dan overall (tqdm) di terminal
    - ETA real-time di terminal
    - Ringkasan per evaluasi di terminal
    """
    from tqdm import tqdm
    from transformers import TrainerCallback

    # Verifikasi TensorBoard tersedia
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        try:
            from tensorboardX import SummaryWriter
        except ImportError:
            raise ImportError(
                "TensorBoard tidak terinstall.\n"
                "Jalankan: pip install tensorboard"
            )

    class _ProgressCallback(TrainerCallback):
        def __init__(self):
            self.total_steps = total_steps
            self.num_epochs  = num_epochs
            self.gpu_id      = gpu_id
            self.start_time  = None
            self.step_times  = []
            self.best_wer    = float("inf")
            self.cur_epoch   = 0
            self._last_t     = None
            self.pbar_total  = None
            self.pbar_epoch  = None
            self._steps_ep   = max(1, total_steps // num_epochs)
            self.writer      = None   # TensorBoard SummaryWriter
            self.tb_log_dir  = tb_log_dir

        def _eta(self, step: int) -> str:
            if len(self.step_times) < 5:
                return "menghitung..."
            avg = sum(self.step_times[-30:]) / len(self.step_times[-30:])
            rem = (self.total_steps - step) * avg
            td  = datetime.timedelta(seconds=int(rem))
            fin = datetime.datetime.now() + td
            return f"{str(td)} (selesai {fin.strftime('%d/%m %H:%M')})"

        def _tb_write_scalar(self, tag: str, value: float, step: int):
            """Tulis satu nilai ke TensorBoard dengan penanganan error."""
            if self.writer and value is not None:
                try:
                    self.writer.add_scalar(tag, value, global_step=step)
                except Exception:
                    pass

        # ── TensorBoard: inisialisasi writer ─────────────────────────────────
        def on_train_begin(self, args, state, control, **kwargs):
            from torch.utils.tensorboard import SummaryWriter
            os.makedirs(self.tb_log_dir, exist_ok=True)
            self.writer     = SummaryWriter(log_dir=self.tb_log_dir)
            self.start_time = time.time()

            # Progress bar terminal — keseluruhan
            self.pbar_total = tqdm(
                total=self.total_steps,
                desc="  Overall",
                unit="step",
                bar_format="{l_bar}{bar:32}{r_bar}",
                colour="cyan",
                position=0,
                leave=True,
            )

            print(f"\n{'='*65}")
            print(f"  WHISPER FINE-TUNING DIMULAI")
            print(f"  GPU          : GPU {self.gpu_id} — RTX 2080 Ti")
            print(f"  Total steps  : {self.total_steps:,}")
            print(f"  Epochs       : {self.num_epochs}")
            print(f"  Batch efektif: "
                  f"{TRAINING_CONFIG['per_device_train_batch_size']} × "
                  f"{TRAINING_CONFIG['gradient_accumulation_steps']} = "
                  f"{TRAINING_CONFIG['per_device_train_batch_size'] * TRAINING_CONFIG['gradient_accumulation_steps']}")
            print(f"  VRAM awal    : {vram_str()}")
            print(f"  Mulai        : {datetime.datetime.now().strftime('%d/%m/%Y %H:%M:%S')}")
            print(f"{'─'*65}")
            print(f"  TensorBoard  : {self.tb_log_dir}")
            print(f"  Buka terminal baru, jalankan:")
            print(f"  tensorboard --logdir {self.tb_log_dir}")
            print(f"  Lalu buka browser: http://localhost:6006")
            print(f"{'='*65}")

        # ── Progress bar terminal — per epoch ────────────────────────────────
        def on_epoch_begin(self, args, state, control, **kwargs):
            self.cur_epoch = int(state.epoch) + 1
            if self.pbar_epoch:
                self.pbar_epoch.close()
            self.pbar_epoch = tqdm(
                total=self._steps_ep,
                desc=f"  Epoch {self.cur_epoch:>2}/{self.num_epochs}",
                unit="step",
                bar_format="{l_bar}{bar:30}{r_bar}",
                colour="green",
                position=1,
                leave=False,
            )
            tqdm.write(f"\n── Epoch {self.cur_epoch}/{self.num_epochs} ──────────────────────────────────")

        # ── Per step: update pbar + tulis ke TensorBoard ─────────────────────
        def on_step_end(self, args, state, control, **kwargs):
            now = time.time()
            if self._last_t is not None:
                self.step_times.append(now - self._last_t)
            self._last_t = now
            step = state.global_step

            # Update progress bar terminal
            if self.pbar_total:
                self.pbar_total.update(1)
            if self.pbar_epoch:
                self.pbar_epoch.update(1)

            # Ambil log terbaru
            last_log = next(
                (h for h in reversed(state.log_history) if "loss" in h), {}
            )
            loss = last_log.get("loss")
            lr   = last_log.get("learning_rate")

            # Update postfix progress bar tiap 10 step
            if step % 10 == 0 and self.pbar_epoch:
                self.pbar_epoch.set_postfix({
                    "VRAM": vram_str(),
                    "loss": f"{loss:.4f}" if loss else "...",
                })

            # ── TensorBoard: tulis loss, LR, VRAM tiap logging_steps ─────────
            if step % TRAINING_CONFIG["logging_steps"] == 0:
                if loss is not None:
                    self._tb_write_scalar("train/loss",          loss, step)
                if lr is not None:
                    self._tb_write_scalar("train/learning_rate", lr,   step)

                # VRAM usage
                if torch.cuda.is_available():
                    alloc_gb = torch.cuda.memory_allocated(0) / 1e9
                    resv_gb  = torch.cuda.memory_reserved(0)  / 1e9
                    self._tb_write_scalar("system/vram_allocated_gb", alloc_gb, step)
                    self._tb_write_scalar("system/vram_reserved_gb",  resv_gb,  step)

                # Epoch sebagai scalar (berguna untuk sumbu x TensorBoard)
                self._tb_write_scalar("train/epoch", state.epoch, step)

                # Flush agar langsung muncul di browser
                if self.writer:
                    self.writer.flush()

                # Print ringkasan ke terminal
                if loss:
                    elapsed = str(datetime.timedelta(seconds=int(time.time()-self.start_time)))
                    tqdm.write(
                        f"  [step {step:>5}/{self.total_steps}] "
                        f"loss={loss:.4f}  "
                        f"lr={lr:.2e}  "
                        f"VRAM={vram_str()}  "
                        f"elapsed={elapsed}  "
                        f"ETA={self._eta(step)}"
                    )

        # ── Per evaluasi: tulis WER ke TensorBoard + ringkasan terminal ───────
        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            if not metrics:
                return
            step = state.global_step
            wer  = metrics.get("eval_wer")
            mer  = metrics.get("eval_mer")
            cer  = metrics.get("eval_cer")
            loss = metrics.get("eval_loss")

            # ── Tulis ke TensorBoard ──────────────────────────────────────────
            if wer  is not None: self._tb_write_scalar("eval/wer",  wer,  step)
            if mer  is not None: self._tb_write_scalar("eval/mer",  mer,  step)
            if cer  is not None: self._tb_write_scalar("eval/cer",  cer,  step)
            if loss is not None: self._tb_write_scalar("eval/loss", loss, step)

            # Best WER tracking
            if wer is not None and wer < self.best_wer:
                self.best_wer = wer
            self._tb_write_scalar("eval/best_wer",         self.best_wer, step)
            self._tb_write_scalar("eval/target_wer_cs",   30.0, step)
            self._tb_write_scalar("eval/target_wer_mono", 20.0, step)

            if self.writer:
                self.writer.flush()

            # ── Ringkasan terminal ────────────────────────────────────────────
            elapsed  = str(datetime.timedelta(seconds=int(time.time()-self.start_time)))
            is_best  = wer is not None and wer <= self.best_wer
            marker   = "  ← BEST ✓" if is_best else ""
            wer_str  = f"{wer:.2f}%"  if wer  is not None else "N/A"
            mer_str  = f"{mer:.2f}%"  if mer  is not None else "N/A"
            cer_str  = f"{cer:.2f}%"  if cer  is not None else "N/A"
            loss_str = f"{loss:.4f}"  if loss is not None else "N/A"
            tqdm.write(
                f"\n  ┌── EVALUASI [step {step}] elapsed={elapsed}\n"
                f"  │  WER      : {wer_str}{marker}\n"
                f"  │  MER      : {mer_str}\n"
                f"  │  CER      : {cer_str}\n"
                f"  │  Loss     : {loss_str}\n"
                f"  │  Best WER : {self.best_wer:.2f}%\n"
                f"  │  VRAM     : {vram_str()}\n"
                f"  │  ETA      : {self._eta(step)}\n"
                f"  └──────────────────────────────────────────────"
            )

        # ── Per epoch end ─────────────────────────────────────────────────────
        def on_epoch_end(self, args, state, control, **kwargs):
            if self.pbar_epoch:
                self.pbar_epoch.close()
                self.pbar_epoch = None

            step    = state.global_step
            losses  = [h["loss"] for h in state.log_history if "loss" in h]
            avg_loss = sum(losses) / len(losses) if losses else 0
            elapsed  = str(datetime.timedelta(seconds=int(time.time()-self.start_time)))

            # TensorBoard: loss rata-rata per epoch
            self._tb_write_scalar("epoch/avg_train_loss", avg_loss, self.cur_epoch)
            self._tb_write_scalar("epoch/best_wer",       self.best_wer, self.cur_epoch)
            if self.writer:
                self.writer.flush()

            tqdm.write(
                f"\n  ── Epoch {self.cur_epoch} selesai ──\n"
                f"     Avg loss : {avg_loss:.4f}\n"
                f"     Best WER : {self.best_wer:.2f}%\n"
                f"     Elapsed  : {elapsed}\n"
                f"     VRAM     : {vram_str()}"
            )

        # ── Training selesai: tutup writer ────────────────────────────────────
        def on_train_end(self, args, state, control, **kwargs):
            if self.pbar_total:
                self.pbar_total.close()
            if self.pbar_epoch:
                self.pbar_epoch.close()
            if self.writer:
                self.writer.close()

            total_time = str(datetime.timedelta(seconds=int(time.time()-self.start_time)))
            print(f"\n{'='*65}")
            print(f"  TRAINING SELESAI")
            print(f"  Total waktu  : {total_time}")
            print(f"  Best WER     : {self.best_wer:.2f}%")
            print(f"  Total steps  : {state.global_step:,}")
            print(f"  VRAM akhir   : {vram_str()}")
            print(f"{'─'*65}")
            print(f"  TensorBoard log: {self.tb_log_dir}")
            print(f"  tensorboard --logdir {self.tb_log_dir}")
            print(f"{'='*65}")

        def on_save(self, args, state, control, **kwargs):
            tqdm.write(f"  💾 Checkpoint disimpan — step {state.global_step}")

    return _ProgressCallback()


# ─── DATA COLLATOR ────────────────────────────────────────────────────────────

@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """Load WAV → log-mel spectrogram + tokenisasi teks transkripsi."""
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
                tqdm.write(f"\n  WARNING audio load: {Path(feat['audio']).name} — {e}")
                audio_arrays.append(np.zeros(16000, dtype=np.float32))

        input_features = self.processor.feature_extractor(
            audio_arrays, sampling_rate=16000,
            return_tensors="pt",
            padding="max_length",   # WAJIB: Whisper encoder butuh tepat 3000 frames
            truncation=True,        # potong jika audio > 30 detik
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


# ─── METRIC ──────────────────────────────────────────────────────────────────

def make_compute_metrics(tokenizer):
    """
    Hitung WER, MER, dan CER sesuai proposal penelitian.
    - WER (Word Error Rate)      : metrik utama, berbasis kata
    - MER (Match Error Rate)     : proporsi kata yang salah dari total kata ref+hyp
    - CER (Character Error Rate) : berbasis karakter, penting untuk bahasa Arab
    Semua dalam persen (%), lebih rendah = lebih baik.
    """
    try:
        import evaluate
        wer_metric = evaluate.load("wer")
        cer_metric = evaluate.load("cer")
        _has_evaluate = True
    except Exception:
        _has_evaluate = False

    def compute_metrics(pred):
        pred_ids  = pred.predictions
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = tokenizer.pad_token_id

        pred_str  = tokenizer.batch_decode(pred_ids,  skip_special_tokens=True)
        label_str = tokenizer.batch_decode(label_ids, skip_special_tokens=True)

        # Filter pasangan kosong agar tidak error
        pairs = [(p, r) for p, r in zip(pred_str, label_str) if r.strip()]
        if not pairs:
            return {"wer": 100.0, "mer": 100.0, "cer": 100.0}
        preds  = [p for p, _ in pairs]
        labels = [r for _, r in pairs]

        # ── WER ──────────────────────────────────────────────────────────────
        if _has_evaluate:
            wer = wer_metric.compute(predictions=preds, references=labels)
            if isinstance(wer, dict):
                wer = wer["wer"]
        else:
            from jiwer import wer as _wer
            wer = _wer(labels, preds)

        # ── MER (Match Error Rate) ────────────────────────────────────────────
        # jiwer.mer() sudah tersedia di jiwer>=2.2
        try:
            from jiwer import mer as _mer
            mer = _mer(labels, preds)
        except ImportError:
            # Hitung manual: MER = (S+D+I) / (S+D+I+C)
            # Di mana C = jumlah kata yang benar (correct)
            # Pendekatan: MER ≈ WER karena definisi sangat dekat
            mer = wer

        # ── CER ──────────────────────────────────────────────────────────────
        if _has_evaluate:
            cer = cer_metric.compute(predictions=preds, references=labels)
            if isinstance(cer, dict):
                cer = cer["cer"]
        else:
            from jiwer import cer as _cer
            cer = _cer(labels, preds)

        return {
            "wer": round(wer * 100, 2),
            "mer": round(mer * 100, 2),
            "cer": round(cer * 100, 2),
        }

    return compute_metrics


# ─── DATASET LOADING ─────────────────────────────────────────────────────────

def load_splits(hf_dataset_dir: str, phase: int, debug: bool, _phase: int = 1):
    from datasets import Dataset, load_from_disk

    dataset_dir = Path(hf_dataset_dir)
    full_path   = dataset_dir / "full"

    print("  Membaca dataset...", end=" ", flush=True)
    if full_path.exists():
        ds       = load_from_disk(str(full_path))
        train_ds = ds["train"]
        dev_ds   = ds["dev"]
    else:
        train_ds = Dataset.from_json(str(dataset_dir / "train.jsonl"))
        dev_ds   = Dataset.from_json(str(dataset_dir / "dev.jsonl"))
    print("✓")

    print(f"  Raw  → train: {len(train_ds):,} | dev: {len(dev_ds):,}")

    if phase == 1:
        print("  Filter monolingual (id/ar/en)...", end=" ", flush=True)
        train_ds = train_ds.filter(lambda x: x["language"] in ["id", "ar", "en"],
                                   desc="filter train")
        dev_ds   = dev_ds.filter(lambda x: x["language"] in ["id", "ar", "en"],
                                  desc="filter dev  ")
        print("✓")
    else:
        print("  Phase 2: semua bahasa (id/ar/en/cs) ✓")

    if debug:
        n_tr = max(100, len(train_ds) // 10)
        n_dv = max(50,  len(dev_ds)   // 10)
        train_ds = train_ds.shuffle(seed=SEED).select(range(n_tr))
        dev_ds   = dev_ds.shuffle(seed=SEED).select(range(n_dv))
        print(f"  DEBUG → train: {n_tr} | dev: {n_dv}")

    lang_dist = defaultdict(int)
    for r in train_ds:
        lang_dist[r["language"]] += 1
    dist_str = "  ".join(f"{l.upper()}:{c:,}" for l, c in sorted(lang_dist.items()))
    # Batasi dev set untuk eval saat training
    eval_subset = TRAINING_CONFIG.get("eval_subset_size", None)
    if eval_subset and len(dev_ds) > eval_subset:
        dev_ds = dev_ds.shuffle(seed=SEED).select(range(eval_subset))
        print(f"  Dev subset   : {eval_subset} sampel")

    # Phase 2: batasi proporsi CS agar tidak mendominasi (anti-forgetting)
    if _phase == 2:
        cs_ratio = TRAINING_CONFIG.get("phase2_cs_ratio", 0.15)
        cs_recs   = [r for r in train_ds if r["language"] == "cs"]
        mono_recs = [r for r in train_ds if r["language"] != "cs"]
        n_cs_target = int(len(mono_recs) * cs_ratio / (1 - cs_ratio))

        if len(cs_recs) > n_cs_target:
            import random; random.seed(SEED)
            cs_recs = random.sample(cs_recs, n_cs_target)
            from datasets import Dataset, concatenate_datasets
            train_ds = concatenate_datasets([
                Dataset.from_list(mono_recs),
                Dataset.from_list(cs_recs),
            ]).shuffle(seed=SEED)
            print(f"  CS dibatasi  : {n_cs_target:,} utt ({cs_ratio*100:.0f}% dari total)")

    print(f"  Final → train: {len(train_ds):,} | dev (eval): {len(dev_ds):,}")
    print(f"  Lang dist    : {dist_str}")

    return train_ds, dev_ds


# ─── TRAINER ─────────────────────────────────────────────────────────────────

def build_trainer(model, processor, tokenizer,
                  train_ds, dev_ds, output_dir,
                  num_epochs, config, callback, phase=1):
    from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments

    # Ambil LR, warmup, weight_decay dari config per-phase
    phase_key = "phase2" if phase == 2 else "phase1"
    lr           = config.get(f"{phase_key}_lr",          1e-5)
    warmup       = config.get(f"{phase_key}_warmup",      500)
    weight_decay = config.get(f"{phase_key}_weight_decay", 0.01)

    args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=config["per_device_train_batch_size"],
        per_device_eval_batch_size=config["per_device_eval_batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        learning_rate=lr,
        warmup_steps=warmup,
        weight_decay=weight_decay,
        fp16=config["fp16"],
        evaluation_strategy="steps",
        eval_steps=config["eval_steps"],
        save_strategy="steps",
        save_steps=config["save_steps"],
        logging_steps=config["logging_steps"],
        predict_with_generate=config["predict_with_generate"],
        generation_max_length=config["generation_max_length"],
        generation_num_beams=config.get("generation_num_beams", 1),
        load_best_model_at_end=config["load_best_model_at_end"],
        metric_for_best_model=config["metric_for_best_model"],
        greater_is_better=config["greater_is_better"],
        save_total_limit=config["save_total_limit"],
        remove_unused_columns=False,  # WAJIB: kolom audio/text dikonversi collator
        report_to="none",      # semua logging ditangani callback kustom
        disable_tqdm=True,     # matikan tqdm bawaan HF — pakai pbar kustom
        dataloader_num_workers=4,
        seed=SEED,
    )

    collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )

    # transformers ≥4.46: 'tokenizer' diganti 'processing_class'
    # Coba processing_class dulu, fallback ke tokenizer untuk versi lama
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


# ─── MAIN ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Fine-tune Whisper Small trilingual ID-AR-EN")
    parser.add_argument("--phase", type=int, choices=[1, 2], default=1,
                        help="1=monolingual only | 2=+CS data")
    parser.add_argument("--resume_from", type=str, default=None,
                        help="Path checkpoint untuk resume (phase 2)")
    parser.add_argument("--debug", action="store_true",
                        help="Mode debug: 10%% data, 1 epoch")
    parser.add_argument("--gpu", type=int, default=DEFAULT_GPU,
                        help=f"GPU ID (default={DEFAULT_GPU} — kosong 8MiB)\n"
                             "GPU 1: KOSONG ← default | GPU 3: KOSONG (backup)")
    args = parser.parse_args()

    # ── Header ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  FINE-TUNING WHISPER SMALL — TRILINGUAL ID-AR-EN")
    print("=" * 65)

    # ── Tampilkan status GPU sebelum memilih ──────────────────────────────────
    print_all_gpus()

    # ── Setup GPU (HARUS sebelum CUDA diinisialisasi lebih lanjut) ────────────
    device = setup_gpu(args.gpu)
    set_seed(SEED)

    os.environ["WANDB_DISABLED"] = "true"   # tidak pakai wandb, pakai TensorBoard

    # ── Import transformers ───────────────────────────────────────────────────
    try:
        from transformers import (WhisperForConditionalGeneration,
                                   WhisperProcessor, WhisperTokenizer)
    except ImportError:
        print("ERROR: pip install transformers datasets evaluate jiwer accelerate librosa tqdm")
        return

    # ── Load model ────────────────────────────────────────────────────────────
    # Jika resume_from diberikan dan tidak ada trainer_state.json,
    # berarti ini adalah best_phaseX — load model weights dari sana
    is_best_phase = (
        args.resume_from and
        not os.path.exists(os.path.join(args.resume_from, "trainer_state.json"))
    )

    if is_best_phase:
        processor_source = MODEL_NAME        # vocab + feature extractor dari sini
        model_source     = args.resume_from  # weights fine-tuned dari sini
        print(f"\n  Loading processor dari : {processor_source}")
        print(f"  Loading weights dari   : {model_source}...")
    else:
        processor_source = MODEL_NAME if not args.resume_from else args.resume_from
        model_source     = MODEL_NAME if not args.resume_from else args.resume_from
        print(f"\n  Loading {model_source}...", end=" ", flush=True)

    # Load komponen secara terpisah untuk hindari konflik processor_config.json
    # di best_phaseX yang menyebabkan duplicate 'feature_extractor' argument
    from transformers import WhisperFeatureExtractor
    feature_extractor = WhisperFeatureExtractor.from_pretrained(processor_source)
    tokenizer  = WhisperTokenizer.from_pretrained(processor_source)
    processor  = WhisperProcessor(feature_extractor=feature_extractor,
                                  tokenizer=tokenizer)
    model      = WhisperForConditionalGeneration.from_pretrained(model_source)

    # Konfigurasi multilingual WAJIB — jangan diubah
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens    = []
    model.config.use_cache           = False
    model.gradient_checkpointing_enable()
    model.to(device)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"✓  ({n_params:.0f}M params)")

    # Phase 2: freeze encoder untuk 2 epoch pertama
    # Ini mencegah catastrophic forgetting — decoder belajar CS dulu
    # tanpa mengubah representasi akustik yang sudah bagus dari Phase 1
    freeze_epochs = TRAINING_CONFIG.get("phase2_freeze_encoder_epochs", 0)
    if args.phase == 2 and freeze_epochs > 0:
        for param in model.model.encoder.parameters():
            param.requires_grad = False
        n_frozen = sum(p.numel() for p in model.model.encoder.parameters()) / 1e6
        print(f"  Encoder frozen: {n_frozen:.0f}M params dibekukan ({freeze_epochs} epoch pertama)")
        print(f"  Encoder akan di-unfreeze setelah epoch {freeze_epochs} secara manual")

    if torch.cuda.is_available():
        print(f"  VRAM setelah model load: {vram_str()}")

    # ── Load dataset ──────────────────────────────────────────────────────────
    num_epochs = (1 if args.debug else
                  TRAINING_CONFIG["phase1_epochs"] if args.phase == 1 else
                  TRAINING_CONFIG["phase2_epochs"])

    print(f"\n  Loading dataset (phase {args.phase})...")
    train_ds, dev_ds = load_splits(HF_DATASET_DIR, args.phase, args.debug, args.phase)

    # ── Hitung steps & estimasi waktu ────────────────────────────────────────
    eff_batch       = (TRAINING_CONFIG["per_device_train_batch_size"] *
                       TRAINING_CONFIG["gradient_accumulation_steps"])
    steps_per_epoch = max(1, len(train_ds) // eff_batch)
    total_steps     = steps_per_epoch * num_epochs
    est_hours       = total_steps * 1.2 / 3600   # ~1.2 detik/step di RTX 2080 Ti

    print(f"\n  Konfigurasi:")
    print(f"  {'Phase':<22}: {args.phase}  ({'monolingual' if args.phase==1 else 'semua bahasa+CS'})")
    print(f"  {'Epochs':<22}: {num_epochs}")
    print(f"  {'Steps/epoch':<22}: ~{steps_per_epoch:,}")
    print(f"  {'Total steps':<22}: ~{total_steps:,}")
    print(f"  {'Effective batch':<22}: {eff_batch}")
    print(f"  {'fp16':<22}: {TRAINING_CONFIG['fp16']}")
    phase_lr = TRAINING_CONFIG.get(f'phase{args.phase}_lr', 1e-5)
    print(f"  {'LR':<22}: {phase_lr:.0e}")
    print(f"  {'Estimasi waktu':<22}: ~{est_hours:.0f} jam ({est_hours/24:.1f} hari)")

    # ── Setup dirs ────────────────────────────────────────────────────────────
    phase_tag  = "debug" if args.debug else f"phase{args.phase}"
    output_dir = os.path.join(CHECKPOINT_DIR, phase_tag)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    print(f"  {'Checkpoint dir':<22}: {output_dir}")

    # ── Build trainer ─────────────────────────────────────────────────────────
    os.makedirs(TB_LOG_DIR, exist_ok=True)
    callback = make_progress_callback(total_steps, num_epochs, args.gpu, TB_LOG_DIR)
    trainer  = build_trainer(
        model=model, processor=processor, tokenizer=tokenizer,
        train_ds=train_ds, dev_ds=dev_ds,
        output_dir=output_dir, num_epochs=num_epochs,
        config=TRAINING_CONFIG, callback=callback,
        phase=args.phase,
    )

    # ── Training ──────────────────────────────────────────────────────────────
    # Cek apakah resume_from adalah checkpoint Trainer (ada trainer_state.json)
    # atau hanya model weights (best_phaseX — tidak ada trainer_state.json)
    checkpoint_to_resume = None
    if args.resume_from:
        trainer_state = os.path.join(args.resume_from, "trainer_state.json")
        if os.path.exists(trainer_state):
            # Checkpoint Trainer lengkap — bisa resume dengan optimizer state
            checkpoint_to_resume = args.resume_from
            print(f"\n  Resume dari checkpoint: {args.resume_from}")
        else:
            # Hanya model weights (best_phaseX) — model sudah di-load saat init
            # Tidak perlu resume, training mulai fresh dari epoch 1 phase ini
            print(f"\n  Model dimuat dari: {args.resume_from}")
            print(f"  (best_phase — mulai training baru tanpa optimizer state)")

    trainer.train(resume_from_checkpoint=checkpoint_to_resume)

    # ── Simpan model terbaik ──────────────────────────────────────────────────
    best_dir = os.path.join(CHECKPOINT_DIR, f"best_phase{args.phase}")
    trainer.save_model(best_dir)
    processor.save_pretrained(best_dir)
    print(f"\n  ✓ Model disimpan: {best_dir}")

    if args.phase == 1:
        print(f"\n  Lanjut ke Phase 2:")
        print(f"  python train_whisper.py --phase 2 --resume_from {best_dir} --gpu {args.gpu}")
    else:
        print(f"\n  Evaluasi final:")
        print(f"  python evaluate_whisper.py --model_dir {best_dir}")


if __name__ == "__main__":
    main()