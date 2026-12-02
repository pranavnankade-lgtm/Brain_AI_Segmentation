#!/usr/bin/env python3
"""
BrainVision 3D - BraTS 2020 Multi-Modal Tumor Segmentation Training Pipeline
Part of Phase 3: Training & Validation Loop
Optimized for NVIDIA RTX 3050 (6 GB VRAM) on Windows 11

Key Features:
- ConfigurableUNet3D supporting num_levels (3, 4, 5) and Deep Supervision.
- 100% backward compatible with existing checkpoints when num_levels=4, deep_supervision=False.
- Pre-training VRAM safety benchmark guard (aborting if >5.5 GB VRAM needed).
- Patient-based random crop sampling (crops_per_patient) with safe handling of empty foregrounds.
- MONAI data augmentations (affine, elastic, gaussian noise, contrast, bias field, flips).
- Early stopping on validation mean Dice score with configurable patience and min_delta.
- Atomic checkpoint saving (best_model.pth, latest_model.pth) with rich metadata.
- Real-time telemetry: VRAM (alloc/res/peak), GPU temperature, Windows RAM.
- Two-epoch synthetic smoke test (--smoke_test) safely verifying the pipeline without touching real data.
"""

import os
import sys
import time
import json
import gc
import ctypes
import tempfile
import subprocess
import argparse
from typing import Dict, List, Tuple, Optional, Union

import yaml
import numpy as np
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

# Ensure root and backend in sys.path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
for p in [ROOT_DIR, SCRIPT_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from backend.models.unet3d import (
        ConvBlock3D, ResidualBlock3D, EncoderStage3D, DecoderStage3D,
        UNet3D, ResidualUNet3D, count_parameters
    )
    from backend.dataset import (
        BraTSDataset, get_brats_transforms, get_brats_dataloaders, resolve_dataset_dir
    )
    from backend.losses import RegionDiceBCELoss, compute_region_dice_scores
    from backend.bench_model import run_vram_benchmark
    from backend.inference import SlidingWindowInferer
except ImportError:
    from models.unet3d import (
        ConvBlock3D, ResidualBlock3D, EncoderStage3D, DecoderStage3D,
        UNet3D, ResidualUNet3D, count_parameters
    )
    from dataset import (
        BraTSDataset, get_brats_transforms, get_brats_dataloaders, resolve_dataset_dir
    )
    from losses import RegionDiceBCELoss, compute_region_dice_scores
    from bench_model import run_vram_benchmark
    from inference import SlidingWindowInferer


# ==============================================================================
# Configurable 3D U-Net with Deep Supervision
# ==============================================================================

class ConfigurableUNet3D(nn.Module):
    """
    Configurable 3D U-Net supporting 3, 4, or 5 resolution levels and Deep Supervision.

    Backward Compatibility:
    When `num_levels=4` and `deep_supervision=False`, layer names are identical to `ResidualUNet3D`:
      stem, enc1, enc2, bottleneck, dec2, dec1, dec0, out_conv
    All existing checkpoints load seamlessly with <All keys matched successfully>.

    Deep Supervision:
    When `deep_supervision=True`:
      - During training (model.train()): returns [main_logits, aux_logits_1, aux_logits_2, ...]
      - During evaluation (model.eval()): returns main_logits directly.
    """
    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 3,
        base_filters: int = 16,
        num_levels: int = 4,
        deep_supervision: bool = False,
        use_residual: bool = True,
        dropout_p: float = 0.15
    ):
        super().__init__()
        if num_levels not in (3, 4, 5):
            raise ValueError(f"num_levels must be 3, 4, or 5, got {num_levels}")

        self.num_levels = num_levels
        self.deep_supervision = deep_supervision
        self.base_filters = base_filters
        self.in_channels = in_channels
        self.out_channels = out_channels

        f = [base_filters * (2 ** i) for i in range(num_levels)]

        # Stem at full resolution
        if use_residual:
            self.stem = ResidualBlock3D(in_channels, f[0], dropout_p=0.0)
        else:
            self.stem = ConvBlock3D(in_channels, f[0], dropout_p=0.0)

        if num_levels == 3:
            self.enc1 = EncoderStage3D(f[0], f[1], use_residual=use_residual, dropout_p=dropout_p * 0.5)
            self.bottleneck = EncoderStage3D(f[1], f[2], use_residual=use_residual, dropout_p=dropout_p)
            self.dec1 = DecoderStage3D(f[2], f[1], f[1], use_residual=use_residual, dropout_p=dropout_p * 0.5)
            self.dec0 = DecoderStage3D(f[1], f[0], f[0], use_residual=use_residual, dropout_p=0.0)
            self.out_conv = nn.Conv3d(f[0], out_channels, kernel_size=1)
            if deep_supervision:
                self.ds_head1 = nn.Conv3d(f[1], out_channels, kernel_size=1)

        elif num_levels == 4:
            self.enc1 = EncoderStage3D(f[0], f[1], use_residual=use_residual, dropout_p=dropout_p * 0.5)
            self.enc2 = EncoderStage3D(f[1], f[2], use_residual=use_residual, dropout_p=dropout_p)
            self.bottleneck = EncoderStage3D(f[2], f[3], use_residual=use_residual, dropout_p=dropout_p)
            self.dec2 = DecoderStage3D(f[3], f[2], f[2], use_residual=use_residual, dropout_p=dropout_p)
            self.dec1 = DecoderStage3D(f[2], f[1], f[1], use_residual=use_residual, dropout_p=dropout_p * 0.5)
            self.dec0 = DecoderStage3D(f[1], f[0], f[0], use_residual=use_residual, dropout_p=0.0)
            self.out_conv = nn.Conv3d(f[0], out_channels, kernel_size=1)
            if deep_supervision:
                self.ds_head1 = nn.Conv3d(f[1], out_channels, kernel_size=1)
                self.ds_head2 = nn.Conv3d(f[2], out_channels, kernel_size=1)

        elif num_levels == 5:
            self.enc1 = EncoderStage3D(f[0], f[1], use_residual=use_residual, dropout_p=dropout_p * 0.5)
            self.enc2 = EncoderStage3D(f[1], f[2], use_residual=use_residual, dropout_p=dropout_p)
            self.enc3 = EncoderStage3D(f[2], f[3], use_residual=use_residual, dropout_p=dropout_p)
            self.bottleneck = EncoderStage3D(f[3], f[4], use_residual=use_residual, dropout_p=dropout_p)
            self.dec3 = DecoderStage3D(f[4], f[3], f[3], use_residual=use_residual, dropout_p=dropout_p)
            self.dec2 = DecoderStage3D(f[3], f[2], f[2], use_residual=use_residual, dropout_p=dropout_p)
            self.dec1 = DecoderStage3D(f[2], f[1], f[1], use_residual=use_residual, dropout_p=dropout_p * 0.5)
            self.dec0 = DecoderStage3D(f[1], f[0], f[0], use_residual=use_residual, dropout_p=0.0)
            self.out_conv = nn.Conv3d(f[0], out_channels, kernel_size=1)
            if deep_supervision:
                self.ds_head1 = nn.Conv3d(f[1], out_channels, kernel_size=1)
                self.ds_head2 = nn.Conv3d(f[2], out_channels, kernel_size=1)
                self.ds_head3 = nn.Conv3d(f[3], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> Union[torch.Tensor, List[torch.Tensor]]:
        s0 = self.stem(x)
        s1 = self.enc1(s0)

        if self.num_levels == 3:
            b = self.bottleneck(s1)
            d1 = self.dec1(b, s1)
            d0 = self.dec0(d1, s0)
            out = self.out_conv(d0)
            if self.deep_supervision and self.training:
                return [out, self.ds_head1(d1)]
            return out

        elif self.num_levels == 4:
            s2 = self.enc2(s1)
            b = self.bottleneck(s2)
            d2 = self.dec2(b, s2)
            d1 = self.dec1(d2, s1)
            d0 = self.dec0(d1, s0)
            out = self.out_conv(d0)
            if self.deep_supervision and self.training:
                return [out, self.ds_head1(d1), self.ds_head2(d2)]
            return out

        elif self.num_levels == 5:
            s2 = self.enc2(s1)
            s3 = self.enc3(s2)
            b = self.bottleneck(s3)
            d3 = self.dec3(b, s3)
            d2 = self.dec2(d3, s2)
            d1 = self.dec1(d2, s1)
            d0 = self.dec0(d1, s0)
            out = self.out_conv(d0)
            if self.deep_supervision and self.training:
                return [out, self.ds_head1(d1), self.ds_head2(d2), self.ds_head3(d3)]
            return out


# ==============================================================================
# Early Stopping Guard
# ==============================================================================

class EarlyStopping:
    """
    Early stops training if monitored validation metric does not improve after `patience` epochs.
    """
    def __init__(self, patience: int = 5, min_delta: float = 0.001, mode: str = "max"):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best_score: Optional[float] = None
        self.counter = 0
        self.early_stop = False

    def step(self, score: float) -> bool:
        """Returns True if score improved, False otherwise."""
        if self.best_score is None:
            self.best_score = score
            return True

        if self.mode == "max":
            improved = score > (self.best_score + self.min_delta)
        else:
            improved = score < (self.best_score - self.min_delta)

        if improved:
            self.best_score = score
            self.counter = 0
            return True
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
            return False


# ==============================================================================
# Atomic Checkpoint Saving
# ==============================================================================

def save_checkpoint_atomic(state_dict: dict, file_path: str):
    """
    Save checkpoint atomically using a temporary file and os.replace
    to prevent file corruption during sudden crashes or power cuts.
    """
    dir_name = os.path.dirname(file_path)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)
    temp_path = f"{file_path}.tmp"
    torch.save(state_dict, temp_path)
    os.replace(temp_path, file_path)


# ==============================================================================
# Hardware Telemetry Helpers (Windows 11 + NVIDIA RTX GPU)
# ==============================================================================

class WindowsMemoryStatus:
    """Windows API wrapper for physical RAM tracking without extra dependencies."""
    class _MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ('dwLength', ctypes.c_ulong),
            ('dwMemoryLoad', ctypes.c_ulong),
            ('ullTotalPhys', ctypes.c_ulonglong),
            ('ullAvailPhys', ctypes.c_ulonglong),
            ('ullTotalPageFile', ctypes.c_ulonglong),
            ('ullAvailPageFile', ctypes.c_ulonglong),
            ('ullTotalVirtual', ctypes.c_ulonglong),
            ('ullAvailVirtual', ctypes.c_ulonglong),
            ('sullAvailExtendedVirtual', ctypes.c_ulonglong),
        ]

    @classmethod
    def get_ram_info(cls) -> Dict[str, float]:
        try:
            stat = cls._MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(stat)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            total_gb = stat.ullTotalPhys / (1024 ** 3)
            avail_gb = stat.ullAvailPhys / (1024 ** 3)
            used_pct = stat.dwMemoryLoad
            return {
                "total_ram_gb": round(total_gb, 2),
                "avail_ram_gb": round(avail_gb, 2),
                "used_ram_pct": int(used_pct)
            }
        except Exception:
            return {"total_ram_gb": 16.0, "avail_ram_gb": 8.0, "used_ram_pct": 50}


def get_gpu_telemetry(device: torch.device) -> Dict[str, Optional[float]]:
    """Query live GPU VRAM usage and temperature with both instantaneous and peak metrics."""
    info = {
        "vram_alloc_mb": 0.0,
        "vram_res_mb": 0.0,
        "vram_peak_alloc_mb": 0.0,
        "vram_peak_res_mb": 0.0,
        "vram_free_mb": 0.0,
        "gpu_temp_c": None
    }
    if torch.cuda.is_available() and device.type == "cuda":
        alloc = torch.cuda.memory_allocated(device) / (1024 ** 2)
        res = torch.cuda.memory_reserved(device) / (1024 ** 2)
        peak_alloc = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        peak_res = torch.cuda.max_memory_reserved(device) / (1024 ** 2)
        tot = torch.cuda.get_device_properties(device).total_memory / (1024 ** 2)
        info["vram_alloc_mb"] = round(alloc, 1)
        info["vram_res_mb"] = round(res, 1)
        info["vram_peak_alloc_mb"] = round(peak_alloc, 1)
        info["vram_peak_res_mb"] = round(peak_res, 1)
        info["vram_free_mb"] = round(max(0.0, tot - res), 1)

        try:
            res_str = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                encoding="utf-8",
                timeout=1
            ).strip()
            info["gpu_temp_c"] = int(res_str.split("\n")[0].strip())
        except Exception:
            pass

    return info


# ==============================================================================
# CLI Argument Parser
# ==============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Train 3D U-Net on BraTS 2020 (RTX 3050 6GB Safe)")
    parser.add_argument("--config", type=str, default="backend/config.yaml",
                        help="Path to backend/config.yaml")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Total training epochs (overrides config)")
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Batch size (overrides config)")
    parser.add_argument("--lr", type=float, default=None,
                        help="Initial learning rate for AdamW (overrides config)")
    parser.add_argument("--grad_accum_steps", type=int, default=None,
                        help="Gradient accumulation steps (overrides config)")
    parser.add_argument("--save_dir", type=str, default=None,
                        help="Directory to save model checkpoints")
    parser.add_argument("--no_amp", action="store_true",
                        help="Disable Automatic Mixed Precision (AMP)")
    parser.add_argument("--device", type=str, default="auto",
                        help="'cuda', 'cpu', or 'auto'")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint (.pth) to resume training from, or 'auto' for latest_model.pth")
    parser.add_argument("--max_train_batches", type=int, default=None,
                        help="Limit train batches per epoch (for quick validation runs)")
    parser.add_argument("--max_val_batches", type=int, default=None,
                        help="Limit val batches per epoch (for quick validation runs)")
    parser.add_argument("--dry_run", action="store_true",
                        help="Run exactly 1 epoch with full telemetry and stop without full training")
    parser.add_argument("--smoke_test", action="store_true",
                        help="Run exactly 2 epochs on synthetic data in a temp dir to verify training, validation, deep supervision, early stopping, and atomic checkpoints")
    parser.add_argument("--data_dir", type=str, default=None,
                        help="Path to raw BraTS dataset directory (overrides BRATS_DIR env var)")
    return parser.parse_args()


# ==============================================================================
# Training Loop with Real-Time Telemetry & OOM Safety
# ==============================================================================

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    grad_accum_steps: int = 2,
    max_batches: Optional[int] = None,
    save_dir: str = "backend/checkpoints/run_brats2020_64p",
    epoch_idx: int = 1
) -> Dict[str, float]:
    """
    Train for one full epoch over patches with:
    - Lazy loading
    - VRAM & Temperature tracking
    - Graceful OOM handling
    """
    model.train()
    total_loss = 0.0
    total_dice_loss = 0.0
    total_bce_loss = 0.0
    wt_scores = []
    tc_scores = []
    et_scores = []

    load_times = []
    step_times = []
    peak_vram_alloc = 0.0
    peak_vram_res = 0.0
    max_gpu_temp = 0
    min_ram_avail = 999.0

    if torch.cuda.is_available() and device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    num_batches = len(loader) if max_batches is None else min(len(loader), max_batches)
    optimizer.zero_grad(set_to_none=True)

    pbar = tqdm(loader, total=num_batches, desc=f"  Train Ep {epoch_idx:02d}", leave=False, unit="batch")
    step_count = 0
    last_iter_time = time.perf_counter()

    for step, batch in enumerate(pbar):
        if max_batches is not None and step >= max_batches:
            break

        # 1. Measure data loading latency
        t_data_ready = time.perf_counter()
        load_ms = (t_data_ready - last_iter_time) * 1000.0
        load_times.append(load_ms)

        try:
            # 2. Transfer tensors to GPU
            images = batch["image"].to(device, non_blocking=True)
            targets = batch["target"].to(device, non_blocking=True)

            t_step_start = time.perf_counter()

            # 3. Forward pass with AMP
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images)
                loss, metrics = criterion(logits, targets)
                scaled_loss = loss / grad_accum_steps

            # 4. Backward pass
            scaler.scale(scaled_loss).backward()

            total_loss += loss.item()
            total_dice_loss += metrics.get("dice_loss", 0.0)
            total_bce_loss += metrics.get("bce_loss", 0.0)
            wt_scores.append(metrics.get("dice_wt", 0.0))
            tc_scores.append(metrics.get("dice_tc", 0.0))
            et_scores.append(metrics.get("dice_et", 0.0))
            step_count += 1

            # 5. Gradient accumulation optimizer step
            if (step + 1) % grad_accum_steps == 0 or (step + 1) == num_batches:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            if device.type == "cuda":
                torch.cuda.synchronize(device)

            step_ms = (time.perf_counter() - t_step_start) * 1000.0
            step_times.append(step_ms)

            # 6. Sample telemetry every 20 batches (or on first step)
            if step % 20 == 0 or step == 0:
                gpu_tel = get_gpu_telemetry(device)
                ram_tel = WindowsMemoryStatus.get_ram_info()

                alloc_mb = gpu_tel["vram_alloc_mb"]
                res_mb = gpu_tel["vram_res_mb"]
                peak_alloc_mb = gpu_tel["vram_peak_alloc_mb"]
                peak_res_mb = gpu_tel["vram_peak_res_mb"]

                if peak_alloc_mb > peak_vram_alloc: peak_vram_alloc = peak_alloc_mb
                if peak_res_mb > peak_vram_res: peak_vram_res = peak_res_mb

                temp = gpu_tel["gpu_temp_c"]
                if temp and temp > max_gpu_temp: max_gpu_temp = temp

                avail_ram = ram_tel["avail_ram_gb"]
                if avail_ram < min_ram_avail: min_ram_avail = avail_ram

                pbar.set_postfix({
                    "loss": f"{loss.item():.4f}",
                    "mean_dice": f"{metrics.get('mean_dice', 0.0):.3f}",
                    "VRAM_pk": f"{peak_vram_alloc:.0f}MB",
                    "GPU_T": f"{temp}C" if temp else "N/A"
                })

        except torch.cuda.OutOfMemoryError as oom_err:
            pbar.close()
            print(f"\n" + "!" * 68)
            print(f"[SAFETY INTERVENTION] CUDA Out-of-Memory detected at step {step}!")
            print(f"Error details: {oom_err}")
            print("Purging GPU cache and creating emergency checkpoint...")
            torch.cuda.empty_cache()
            os.makedirs(save_dir, exist_ok=True)
            emergency_path = os.path.join(save_dir, "emergency_oom_checkpoint.pth")
            save_checkpoint_atomic({
                "epoch": epoch_idx,
                "step": step,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict()
            }, emergency_path)
            print(f"Saved state to: {emergency_path}")
            print("Aborting training safely to preserve hardware stability.")
            print("!" * 68 + "\n")
            sys.exit(1)

        last_iter_time = time.perf_counter()

    pbar.close()
    n = max(1, step_count)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    final_gpu = get_gpu_telemetry(device)
    final_ram = WindowsMemoryStatus.get_ram_info()
    if final_gpu["vram_peak_alloc_mb"] > peak_vram_alloc: peak_vram_alloc = final_gpu["vram_peak_alloc_mb"]
    if final_gpu["vram_peak_res_mb"] > peak_vram_res: peak_vram_res = final_gpu["vram_peak_res_mb"]
    if final_gpu["gpu_temp_c"] and final_gpu["gpu_temp_c"] > max_gpu_temp: max_gpu_temp = final_gpu["gpu_temp_c"]

    avg_load_ms = sum(load_times) / len(load_times) if load_times else 0.0
    avg_step_ms = sum(step_times) / len(step_times) if step_times else 0.0

    return {
        "loss": total_loss / n,
        "dice_loss": total_dice_loss / n,
        "bce_loss": total_bce_loss / n,
        "train_dice_wt": sum(wt_scores) / n,
        "train_dice_tc": sum(tc_scores) / n,
        "train_dice_et": sum(et_scores) / n,
        "train_mean_dice": (sum(wt_scores) + sum(tc_scores) + sum(et_scores)) / (3.0 * n),
        "telemetry": {
            "instant_vram_alloc_mb": round(final_gpu["vram_alloc_mb"], 1),
            "peak_vram_alloc_mb": round(peak_vram_alloc, 1),
            "instant_vram_res_mb": round(final_gpu["vram_res_mb"], 1),
            "peak_vram_res_mb": round(peak_vram_res, 1),
            "max_gpu_temp_c": max_gpu_temp,
            "min_ram_avail_gb": round(min_ram_avail, 2),
            "avg_load_time_ms": round(avg_load_ms, 1),
            "avg_step_time_ms": round(avg_step_ms, 1),
            "processed_batches": step_count
        }
    }


# ==============================================================================
# Validation Loop via Memory-Safe Sliding Window (<250 MB VRAM)
# ==============================================================================

@torch.no_grad()
def validate_sliding_window(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    patch_size: Tuple[int, int, int] = (64, 64, 64),
    max_batches: Optional[int] = None
) -> Dict[str, float]:
    """
    Validate on full 3D volumes using SlidingWindowInferer.
    Keeps GPU memory strictly below 250 MB VRAM while evaluating entire 3D volume.
    """
    model.eval()
    inferer = SlidingWindowInferer(
        model=model,
        patch_size=patch_size,
        overlap=0.25,
        threshold=0.5,
        device=device,
        use_amp=use_amp
    )

    wt_scores = []
    tc_scores = []
    et_scores = []

    num_batches = len(loader) if max_batches is None else min(len(loader), max_batches)
    pbar = tqdm(loader, total=num_batches, desc="  Validation", leave=False, unit="vol")
    step_count = 0

    for step, batch in enumerate(pbar):
        if max_batches is not None and step >= max_batches:
            break

        image_np = batch["image"][0].cpu().numpy()
        target_t = batch["target"]

        pred_mask, pred_probs = inferer.predict_volume(image_np, crop_to_brain=False)
        probs_t = torch.from_numpy(pred_probs).unsqueeze(0)
        scores = compute_region_dice_scores(probs_t, target_t)

        wt_scores.append(scores["dice_wt"])
        tc_scores.append(scores["dice_tc"])
        et_scores.append(scores["dice_et"])
        step_count += 1

        pbar.set_postfix({
            "val_mean_dice": f"{scores['mean_dice']:.3f}",
            "WT": f"{scores['dice_wt']:.3f}",
            "TC": f"{scores['dice_tc']:.3f}",
            "ET": f"{scores['dice_et']:.3f}"
        })

    pbar.close()
    n = max(1, step_count)
    mean_wt = sum(wt_scores) / n
    mean_tc = sum(tc_scores) / n
    mean_et = sum(et_scores) / n
    mean_dice = (mean_wt + mean_tc + mean_et) / 3.0

    return {
        "val_loss": round(1.0 - mean_dice, 4),
        "val_dice_wt": mean_wt,
        "val_dice_tc": mean_tc,
        "val_dice_et": mean_et,
        "val_mean_dice": mean_dice
    }


# ==============================================================================
# Synthetic 2-Epoch Smoke Test Runner
# ==============================================================================

def run_smoke_test(device: torch.device, use_amp: bool):
    """
    Execute a completely isolated 2-epoch smoke test on synthetic data in a temporary directory.
    Exercises:
      - ConfigurableUNet3D with Deep Supervision
      - MONAI dataset pipeline with crops_per_patient and augmentations
      - RegionDiceBCELoss with auxiliary outputs
      - EarlyStopping
      - Real-time hardware telemetry
      - Atomic checkpoint saving (best_model.pth, latest_model.pth)
      - Sliding window validation
    Leaves real BraTS dataset and existing checkpoints completely untouched.
    """
    print("\n" + "=" * 72)
    print(" BrainVision 3D - Running Synthetic 2-Epoch Smoke Test")
    print("=" * 72)

    with tempfile.TemporaryDirectory() as tmp_dir:
        synth_data_dir = os.path.join(tmp_dir, "processed")
        save_dir = os.path.join(tmp_dir, "checkpoints")
        os.makedirs(synth_data_dir, exist_ok=True)
        os.makedirs(save_dir, exist_ok=True)

        # Generate 3 small synthetic cases (2 train, 1 val)
        pids = ["BraTS20_Synthetic_001", "BraTS20_Synthetic_002", "BraTS20_Synthetic_003"]
        shape = (32, 32, 32)
        for pid in pids:
            np.random.seed(42)
            img = np.random.randn(4, *shape).astype(np.float32)
            seg = np.random.choice([0, 1, 2, 3], size=shape, p=[0.7, 0.1, 0.1, 0.1]).astype(np.float32)
            np.savez_compressed(
                os.path.join(synth_data_dir, f"{pid}.npz"),
                image=img,
                seg=seg,
                affine=np.eye(4),
                bbox=np.array([0, shape[0], 0, shape[1], 0, shape[2]])
            )

        split_file = os.path.join(tmp_dir, "split.json")
        with open(split_file, "w") as f:
            json.dump({"train": ["BraTS20_Synthetic_001", "BraTS20_Synthetic_002"], "val": ["BraTS20_Synthetic_003"]}, f)

        # Build transforms and datasets
        patch_size = (32, 32, 32)
        train_transforms = get_brats_transforms(
            patch_size=patch_size,
            is_training=True,
            pos_sample_ratio=0.67,
            num_samples=2,
            aug_config={"enabled": True, "rand_affine_prob": 0.5, "rand_noise_prob": 0.5}
        )
        val_transforms = get_brats_transforms(patch_size=patch_size, is_training=False)

        train_ds = BraTSDataset(patient_ids=["BraTS20_Synthetic_001", "BraTS20_Synthetic_002"], processed_dir=synth_data_dir, transform=train_transforms)
        val_ds = BraTSDataset(patient_ids=["BraTS20_Synthetic_003"], processed_dir=synth_data_dir, transform=val_transforms)

        from monai.data import list_data_collate
        train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, collate_fn=list_data_collate)
        val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, collate_fn=list_data_collate)

        # Build Model with Deep Supervision
        model = ConfigurableUNet3D(
            in_channels=4,
            out_channels=3,
            base_filters=8,
            num_levels=4,
            deep_supervision=True,
            dropout_p=0.1
        ).to(device)

        criterion = RegionDiceBCELoss(
            dice_weight=1.0,
            bce_weight=1.0,
            focal_weight=0.25,
            tversky_weight=0.25,
            channel_weights=[1.0, 1.0, 1.0]
        ).to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        early_stopping = EarlyStopping(patience=5, min_delta=0.001)

        best_dice = -1.0
        history = []

        print(f"Device: {device} | AMP: {use_amp} | Patch size: {patch_size}")
        print("Starting 2-epoch smoke test loop...")

        for epoch in range(1, 3):
            t0 = time.time()
            train_metrics = train_one_epoch(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                criterion=criterion,
                scaler=scaler,
                device=device,
                use_amp=use_amp,
                grad_accum_steps=1,
                save_dir=save_dir,
                epoch_idx=epoch
            )

            val_metrics = validate_sliding_window(
                model=model,
                loader=val_loader,
                device=device,
                use_amp=use_amp,
                patch_size=patch_size
            )
            ep_sec = time.time() - t0

            # Test early stopping
            early_stopping.step(val_metrics["val_mean_dice"])

            # Test atomic save latest
            latest_path = os.path.join(save_dir, "latest_model.pth")
            save_checkpoint_atomic({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_mean_dice": val_metrics["val_mean_dice"],
                "num_levels": 4,
                "deep_supervision": True
            }, latest_path)

            # Test atomic save best
            if val_metrics["val_mean_dice"] > best_dice:
                best_dice = val_metrics["val_mean_dice"]
                best_path = os.path.join(save_dir, "best_model.pth")
                save_checkpoint_atomic({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_mean_dice": best_dice,
                    "num_levels": 4,
                    "deep_supervision": True
                }, best_path)

            log_entry = {"epoch": epoch, "duration_sec": round(ep_sec, 2), **train_metrics, **val_metrics}
            history.append(log_entry)

            print(
                f"Smoke Ep [{epoch:02d}/02] ({ep_sec:.1f}s) | "
                f"Train Loss: {train_metrics['loss']:.4f} | "
                f"Val Mean Dice: {val_metrics['val_mean_dice']:.4f} | "
                f"VRAM Peak: {train_metrics['telemetry']['peak_vram_alloc_mb']:.0f} MB"
            )

        # Verify artifacts
        assert os.path.isfile(os.path.join(save_dir, "best_model.pth")), "best_model.pth was not saved!"
        assert os.path.isfile(os.path.join(save_dir, "latest_model.pth")), "latest_model.pth was not saved!"
        print("\nSmoke Test Artifacts Verified:")
        print(f"  [OK] best_model.pth exists ({os.path.getsize(os.path.join(save_dir, 'best_model.pth'))} bytes)")
        print(f"  [OK] latest_model.pth exists ({os.path.getsize(os.path.join(save_dir, 'latest_model.pth'))} bytes)")
        print(f"  [OK] 2 Epochs executed with Deep Supervision, Early Stopping, and Telemetry.")
        print("=" * 72)
        print(" SYNTHETIC SMOKE TEST PASSED SUCCESSFULLY!")
        print("=" * 72 + "\n")


# ==============================================================================
# Main Execution Routine
# ==============================================================================

def main():
    args = parse_args()

    # Determine execution device
    if args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    use_amp = (not args.no_amp) and (device.type == "cuda")

    # If --smoke_test is specified, run synthetic 2-epoch test and stop safely
    if args.smoke_test:
        run_smoke_test(device, use_amp)
        return

    # Load configuration
    config_path = args.config
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg.get("data", {})
    train_cfg = cfg.get("training", {})
    model_cfg = cfg.get("model", {})
    loss_cfg = cfg.get("loss", {})
    es_cfg = train_cfg.get("early_stopping", {})

    is_dry_run = args.dry_run
    epochs = 1 if is_dry_run else (args.epochs or train_cfg.get("epochs", 20))
    batch_size = args.batch_size or train_cfg.get("batch_size", 1)
    lr = args.lr or train_cfg.get("learning_rate", 2e-4)
    weight_decay = train_cfg.get("weight_decay", 1e-5)
    grad_accum_steps = args.grad_accum_steps or train_cfg.get("grad_accum_steps", 2)
    save_dir = args.save_dir or train_cfg.get("checkpoints_dir", "backend/checkpoints/run_brats2020_64p")
    patch_size = tuple(train_cfg.get("patch_size", [64, 64, 64]))
    base_filters = model_cfg.get("base_filters", 16)
    num_levels = model_cfg.get("num_levels", 4)
    deep_supervision = model_cfg.get("deep_supervision", False)
    use_amp = use_amp and train_cfg.get("amp", True)

    ram_initial = WindowsMemoryStatus.get_ram_info()
    gpu_initial = get_gpu_telemetry(device)

    print("=" * 72)
    print(" BrainVision 3D - Memory-Safe 3D U-Net BraTS 2020 Training")
    print(f" Mode                       : {'DRY RUN (1 Epoch Verification)' if is_dry_run else 'Full Training'}")
    print("=" * 72)
    print(f"Device                     : {device}")
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        temp_str = f", Temp: {gpu_initial['gpu_temp_c']}C" if gpu_initial['gpu_temp_c'] else ""
        print(f"GPU Hardware               : {gpu_name} ({vram_gb:.2f} GB VRAM{temp_str})")
    print(f"System RAM Status          : {ram_initial['avail_ram_gb']} GB Free / {ram_initial['total_ram_gb']} GB Total ({ram_initial['used_ram_pct']}% used)")
    print(f"Patch Dimensions           : {patch_size}")
    print(f"Batch Size                 : {batch_size} (Accumulation: {grad_accum_steps} steps -> Eff: {batch_size*grad_accum_steps})")
    print(f"Model Levels / Deep Superv : {num_levels} levels | Deep Supervision: {deep_supervision}")
    print(f"Automatic Mixed Precision  : {use_amp}")
    print(f"Total Epochs               : {epochs}")
    print(f"Checkpoints Save Directory : {save_dir}")
    print("-" * 72)

    # 1. Pre-training VRAM Safety Benchmark Guard
    crops_per_patient = train_cfg.get("crops_per_patient", 4)
    effective_batch_size = batch_size * crops_per_patient
    print(f"Running pre-training VRAM safety benchmark guard (effective batch size: {effective_batch_size} = {batch_size} x {crops_per_patient} crops)...")
    bench_result = run_vram_benchmark(
        config_path=config_path,
        patch_size=patch_size,
        batch_size=effective_batch_size,
        base_filters=base_filters,
        num_levels=num_levels,
        deep_supervision=deep_supervision,
        use_amp=use_amp,
        device_str=str(device),
        safety_threshold_gb=5.5
    )
    print(f"  {bench_result['message']}")
    if not bench_result["safe"]:
        print("\n" + "!" * 72)
        print(" [FATAL SAFETY GUARD TRIGGERED]")
        print(f" Peak estimated VRAM ({bench_result['peak_vram_mb']} MB) exceeds safety threshold ({bench_result['threshold_mb']} MB)!")
        print(" Training aborted to prevent GPU out-of-memory or system instability.")
        print("!" * 72 + "\n")
        sys.exit(1)

    # 2. Build DataLoaders
    if args.data_dir or os.environ.get("BRATS_DIR") or data_cfg.get("raw_dir"):
        try:
            resolved_raw_dir = resolve_dataset_dir(cli_data_dir=args.data_dir, config_raw_dir=data_cfg.get("raw_dir"))
            print(f"Raw Dataset Directory      : {resolved_raw_dir}")
        except (ValueError, FileNotFoundError):
            pass

    train_loader, val_loader = get_brats_dataloaders(config_path, data_dir=args.data_dir)
    train_batches = len(train_loader) if args.max_train_batches is None else min(len(train_loader), args.max_train_batches)
    val_batches = len(val_loader) if args.max_val_batches is None else min(len(val_loader), args.max_val_batches)
    print(f"Train Patients / Batches   : {train_batches} | Validation Patients: {val_batches}")

    # 3. Build ConfigurableUNet3D Model
    model = ConfigurableUNet3D(
        in_channels=model_cfg.get("in_channels", 4),
        out_channels=model_cfg.get("out_channels", 3),
        base_filters=base_filters,
        num_levels=num_levels,
        deep_supervision=deep_supervision,
        dropout_p=0.15
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total Parameters           : {total_params:,}")
    print(f"Trainable Parameters       : {trainable_params:,}")
    print("=" * 72 + "\n")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-6)

    # 4. Build Loss Criterion with custom weights
    criterion = RegionDiceBCELoss(
        dice_weight=loss_cfg.get("dice_weight", 1.0),
        bce_weight=loss_cfg.get("bce_weight", 1.0),
        focal_weight=loss_cfg.get("focal_weight", 0.0),
        tversky_weight=loss_cfg.get("tversky_weight", 0.0),
        channel_weights=loss_cfg.get("channel_weights", None)
    ).to(device)

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # 5. Early Stopping instance
    early_stopping = None
    if es_cfg.get("enabled", True):
        early_stopping = EarlyStopping(
            patience=es_cfg.get("patience", 5),
            min_delta=es_cfg.get("min_delta", 0.001),
            mode="max"
        )
        print(f"Early Stopping active (patience={early_stopping.patience}, min_delta={early_stopping.min_delta}).")

    os.makedirs(save_dir, exist_ok=True)
    best_dice = -1.0
    history = []
    start_epoch = 1

    # Resume from checkpoint if requested
    resume_path = args.resume
    if resume_path == "auto":
        auto_candidate = os.path.join(save_dir, "latest_model.pth")
        if os.path.exists(auto_candidate):
            resume_path = auto_candidate

    if resume_path and os.path.isfile(resume_path):
        print(f"Loading checkpoint from: '{resume_path}'...")
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        if "model_state_dict" in ckpt:
            load_res = model.load_state_dict(ckpt["model_state_dict"], strict=False)
            print(f"Model state loaded: {load_res}")
        if "optimizer_state_dict" in ckpt:
            try:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            except Exception as e:
                print(f"Note: Could not restore optimizer state ({e}), re-initializing.")
        if "scheduler_state_dict" in ckpt:
            try:
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            except Exception:
                pass
        start_epoch = ckpt.get("epoch", 0) + 1
        best_dice = ckpt.get("val_mean_dice", -1.0)
        history_candidate = os.path.join(save_dir, "train_history.json")
        if os.path.isfile(history_candidate):
            try:
                with open(history_candidate, "r") as hf:
                    history = json.load(hf)
            except Exception:
                pass
        print(f"Resumed successfully at Epoch {start_epoch} (Prior Best Mean Dice: {best_dice:.4f}).\n")

    start_time = time.time()

    for epoch in range(start_epoch, epochs + 1):
        ep_start = time.time()

        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            scaler=scaler,
            device=device,
            use_amp=use_amp,
            grad_accum_steps=grad_accum_steps,
            max_batches=args.max_train_batches,
            save_dir=save_dir,
            epoch_idx=epoch
        )

        val_metrics = validate_sliding_window(
            model=model,
            loader=val_loader,
            device=device,
            use_amp=use_amp,
            patch_size=patch_size,
            max_batches=args.max_val_batches
        )

        scheduler.step()
        ep_duration = time.time() - ep_start
        current_lr = float(optimizer.param_groups[0]["lr"])

        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        log_entry = {
            "epoch": epoch,
            "duration_sec": round(ep_duration, 1),
            "lr": current_lr,
            **train_metrics,
            **val_metrics
        }
        history.append(log_entry)

        tel = train_metrics["telemetry"]
        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] ({ep_duration:5.1f}s) | "
            f"Loss: {train_metrics['loss']:.4f} | "
            f"Val WT: {val_metrics['val_dice_wt']:.3f} | "
            f"Val TC: {val_metrics['val_dice_tc']:.3f} | "
            f"Val ET: {val_metrics['val_dice_et']:.3f} | "
            f"Mean Dice: {val_metrics['val_mean_dice']:.3f} | "
            f"Peak VRAM: {tel['peak_vram_alloc_mb']:.0f}MB (res: {tel['peak_vram_res_mb']:.0f}MB) | "
            f"GPU: {tel['max_gpu_temp_c']}C"
        )

        # Atomic checkpoint metadata
        meta = {
            "epoch": epoch,
            "val_mean_dice": val_metrics["val_mean_dice"],
            "val_dice_wt": val_metrics["val_dice_wt"],
            "val_dice_tc": val_metrics["val_dice_tc"],
            "val_dice_et": val_metrics["val_dice_et"],
            "base_filters": base_filters,
            "num_levels": num_levels,
            "deep_supervision": deep_supervision,
            "patch_size": list(patch_size),
            "label_mapping": {"0": "background", "1": "NCR", "2": "ED", "3": "ET"},
            "regions": {"WT": [1, 2, 3], "TC": [1, 3], "ET": [3]},
            "config": cfg
        }

        # Atomic save latest
        latest_path = os.path.join(save_dir, "latest_model.pth")
        save_checkpoint_atomic({
            **meta,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        }, latest_path)

        # Atomic save best
        if val_metrics["val_mean_dice"] > best_dice:
            best_dice = val_metrics["val_mean_dice"]
            best_path = os.path.join(save_dir, "best_model.pth")
            save_checkpoint_atomic({
                **meta,
                "model_state_dict": model.state_dict(),
            }, best_path)
            print(f"  * New best model saved to '{best_path}' (Mean Dice: {best_dice:.4f})")

        # Save training history JSON atomically
        history_path = os.path.join(save_dir, "train_history.json")
        history_tmp = f"{history_path}.tmp"
        with open(history_tmp, "w", encoding="utf-8") as hf:
            json.dump(history, hf, indent=2)
        os.replace(history_tmp, history_path)

        # Check Early Stopping
        if early_stopping is not None:
            improved = early_stopping.step(val_metrics["val_mean_dice"])
            if early_stopping.early_stop:
                print(f"\n[EARLY STOPPING TRIGGERED] Validation mean dice did not improve for {early_stopping.patience} epochs. Halting.")
                break

    total_time = time.time() - start_time
    print("\n" + "=" * 72)
    if is_dry_run:
        print(" DRY RUN COMPLETED SUCCESSFULLY!")
    else:
        print(" Training completed successfully!")
    print(f" Total Duration            : {total_time/60:.2f} minutes")
    print(f" Best Validation Mean Dice : {best_dice:.4f}")
    print(f" Checkpoints saved to      : '{save_dir}/'")
    print("=" * 72)


if __name__ == "__main__":
    main()
