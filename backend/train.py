#!/usr/bin/env python3
"""
BrainVision 3D - BraTS 2020 Multi-Modal Tumor Segmentation Training Pipeline
Part of Phase 3: Training & Validation Loop
Optimized for NVIDIA RTX 3050 (6 GB VRAM) on Windows

Key Features:
- 3D Patch-based training (default 96^3, configurable to 128^3).
- Direct integration with Phase 1 preprocessed dataset and MONAI dataloaders.
- 3-Region targets (WT, TC, ET) with hybrid RegionDiceBCELoss.
- Automatic Mixed Precision (torch.amp.autocast + GradScaler).
- Gradient accumulation for effective batch size on 6 GB VRAM.
- Cosine Annealing learning rate scheduling.
- Full checkpoint saving: latest_model.pth, best_model.pth, and train_history.json.
- Deterministic reproducibility and graceful early exit / test flags.
"""

import os
import sys
import time
import json
import argparse
from typing import Dict, List, Tuple, Optional

import yaml
from tqdm import tqdm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Ensure root and backend in sys.path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
for p in [ROOT_DIR, SCRIPT_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from backend.models.unet3d import ResidualUNet3D, count_parameters
    from backend.dataset import get_brats_dataloaders
    from backend.losses import RegionDiceBCELoss, compute_region_dice_scores
except ImportError:
    from models.unet3d import ResidualUNet3D, count_parameters
    from dataset import get_brats_dataloaders
    from losses import RegionDiceBCELoss, compute_region_dice_scores


def parse_args():
    parser = argparse.ArgumentParser(description="Train 3D U-Net on BraTS 2020 (RTX 3050 6GB Optimized)")
    parser.add_argument("--config", type=str, default="backend/config.yaml",
                        help="Path to backend/config.yaml")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Total training epochs (overrides config)")
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Batch size (overrides config)")
    parser.add_argument("--lr", type=float, default=None,
                        help="Initial learning rate for AdamW (overrides config)")
    parser.add_argument("--grad_accum_steps", type=int, default=2,
                        help="Gradient accumulation steps (default: 2)")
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
    return parser.parse_args()


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    grad_accum_steps: int = 2,
    max_batches: Optional[int] = None
) -> Dict[str, float]:
    """Train for one full epoch over patches."""
    model.train()
    total_loss = 0.0
    total_dice_loss = 0.0
    total_bce_loss = 0.0
    wt_scores = []
    tc_scores = []
    et_scores = []

    num_batches = len(loader) if max_batches is None else min(len(loader), max_batches)
    optimizer.zero_grad(set_to_none=True)

    pbar = tqdm(loader, total=num_batches, desc="  Training", leave=False, unit="batch")
    step_count = 0

    for step, batch in enumerate(pbar):
        if max_batches is not None and step >= max_batches:
            break

        images = batch["image"].to(device, non_blocking=True)
        targets = batch["target"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images)
            loss, metrics = criterion(logits, targets)
            scaled_loss = loss / grad_accum_steps

        scaler.scale(scaled_loss).backward()

        total_loss += loss.item()
        total_dice_loss += metrics["dice_loss"]
        total_bce_loss += metrics["bce_loss"]
        wt_scores.append(metrics["dice_wt"])
        tc_scores.append(metrics["dice_tc"])
        et_scores.append(metrics["dice_et"])
        step_count += 1

        # Gradient accumulation step
        if (step + 1) % grad_accum_steps == 0 or (step + 1) == num_batches:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        pbar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "mean_dice": f"{metrics['mean_dice']:.3f}"
        })

    pbar.close()
    n = max(1, step_count)
    return {
        "loss": total_loss / n,
        "dice_loss": total_dice_loss / n,
        "bce_loss": total_bce_loss / n,
        "train_dice_wt": sum(wt_scores) / n,
        "train_dice_tc": sum(tc_scores) / n,
        "train_dice_et": sum(et_scores) / n,
        "train_mean_dice": (sum(wt_scores) + sum(tc_scores) + sum(et_scores)) / (3.0 * n)
    }


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    max_batches: Optional[int] = None
) -> Dict[str, float]:
    """Validate on validation set and compute BraTS region Dice metrics."""
    model.eval()
    total_loss = 0.0
    wt_scores = []
    tc_scores = []
    et_scores = []

    num_batches = len(loader) if max_batches is None else min(len(loader), max_batches)
    pbar = tqdm(loader, total=num_batches, desc="  Validating", leave=False, unit="vol")
    step_count = 0

    for step, batch in enumerate(pbar):
        if max_batches is not None and step >= max_batches:
            break

        images = batch["image"].to(device, non_blocking=True)
        targets = batch["target"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images)
            loss, metrics = criterion(logits, targets)

        total_loss += loss.item()
        wt_scores.append(metrics["dice_wt"])
        tc_scores.append(metrics["dice_tc"])
        et_scores.append(metrics["dice_et"])
        step_count += 1

        pbar.set_postfix({
            "val_loss": f"{loss.item():.4f}",
            "mean_dice": f"{metrics['mean_dice']:.3f}"
        })

    pbar.close()
    n = max(1, step_count)
    mean_wt = sum(wt_scores) / n
    mean_tc = sum(tc_scores) / n
    mean_et = sum(et_scores) / n
    mean_dice = (mean_wt + mean_tc + mean_et) / 3.0

    return {
        "val_loss": total_loss / n,
        "val_dice_wt": mean_wt,
        "val_dice_tc": mean_tc,
        "val_dice_et": mean_et,
        "val_mean_dice": mean_dice
    }


def main():
    args = parse_args()

    # Load configuration
    config_path = args.config
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg.get("data", {})
    train_cfg = cfg.get("training", {})
    model_cfg = cfg.get("model", {})

    epochs = args.epochs or train_cfg.get("epochs", 20)
    batch_size = args.batch_size or train_cfg.get("batch_size", 1)
    lr = args.lr or train_cfg.get("learning_rate", 2e-4)
    weight_decay = train_cfg.get("weight_decay", 1e-5)
    grad_accum_steps = args.grad_accum_steps or train_cfg.get("grad_accum_steps", 2)
    save_dir = args.save_dir or train_cfg.get("checkpoints_dir", "backend/checkpoints")
    base_filters = model_cfg.get("base_filters", 16)

    # Determine execution device
    if args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    use_amp = (not args.no_amp) and (device.type == "cuda") and train_cfg.get("amp", True)

    print("=" * 68)
    print(" BrainVision 3D - BraTS 2020 Multi-Modal Segmentation Training")
    print("=" * 68)
    print(f"Device                     : {device}")
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"GPU Model                  : {gpu_name} ({vram_gb:.2f} GB VRAM)")
    print(f"Patch Dimensions           : {tuple(train_cfg.get('patch_size', [96, 96, 96]))}")
    print(f"Batch Size                 : {batch_size} (Accumulation: {grad_accum_steps} steps -> Eff: {batch_size*grad_accum_steps})")
    print(f"Automatic Mixed Precision  : {use_amp}")
    print(f"Planned Epochs             : {epochs}")
    print(f"Checkpoints Save Directory : {save_dir}")
    print("-" * 68)

    # Build DataLoaders from Phase 1
    train_loader, val_loader = get_brats_dataloaders(config_path)
    train_batches = len(train_loader) if args.max_train_batches is None else min(len(train_loader), args.max_train_batches)
    val_batches = len(val_loader) if args.max_val_batches is None else min(len(val_loader), args.max_val_batches)
    print(f"Train Volumes / Batches    : {train_batches} | Validation Volumes: {val_batches}")

    # Build Model from Phase 2
    model = ResidualUNet3D(
        in_channels=model_cfg.get("in_channels", 4),
        out_channels=model_cfg.get("out_channels", 3),
        base_filters=base_filters,
        dropout_p=0.15
    ).to(device)

    params = count_parameters(model)
    print(f"Trainable Parameters       : {params:,}")
    print("=" * 68 + "\n")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    criterion = RegionDiceBCELoss(dice_weight=1.0, bce_weight=1.0).to(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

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
            model.load_state_dict(ckpt["model_state_dict"])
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
            max_batches=args.max_train_batches
        )

        val_metrics = validate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            use_amp=use_amp,
            max_batches=args.max_val_batches
        )

        scheduler.step()
        ep_duration = time.time() - ep_start
        current_lr = float(optimizer.param_groups[0]["lr"])

        log_entry = {
            "epoch": epoch,
            "duration_sec": round(ep_duration, 1),
            "lr": current_lr,
            **train_metrics,
            **val_metrics
        }
        history.append(log_entry)

        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] ({ep_duration:5.1f}s) | "
            f"Train Loss: {train_metrics['loss']:.4f} | "
            f"Val Loss: {val_metrics['val_loss']:.4f} | "
            f"WT: {val_metrics['val_dice_wt']:.3f} | "
            f"TC: {val_metrics['val_dice_tc']:.3f} | "
            f"ET: {val_metrics['val_dice_et']:.3f} | "
            f"Mean Dice: {val_metrics['val_mean_dice']:.3f}"
        )

        # Save latest checkpoint
        latest_path = os.path.join(save_dir, "latest_model.pth")
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "val_mean_dice": val_metrics["val_mean_dice"],
            "base_filters": base_filters,
            "config": cfg
        }, latest_path)

        # Save best checkpoint
        if val_metrics["val_mean_dice"] > best_dice:
            best_dice = val_metrics["val_mean_dice"]
            best_path = os.path.join(save_dir, "best_model.pth")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_mean_dice": best_dice,
                "val_dice_wt": val_metrics["val_dice_wt"],
                "val_dice_tc": val_metrics["val_dice_tc"],
                "val_dice_et": val_metrics["val_dice_et"],
                "base_filters": base_filters,
                "config": cfg
            }, best_path)
            print(f"  * New best model saved! (Mean Dice: {best_dice:.4f})")

        # Save training log JSON
        history_path = os.path.join(save_dir, "train_history.json")
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    total_time = time.time() - start_time
    print("\n" + "=" * 68)
    print(f" Training completed in {total_time/60:.2f} minutes.")
    print(f" Best Validation Mean Dice : {best_dice:.4f}")
    print(f" Checkpoints saved to      : '{save_dir}/'")
    print("=" * 68)


if __name__ == "__main__":
    main()
