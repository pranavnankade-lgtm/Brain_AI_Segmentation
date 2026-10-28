#!/usr/bin/env python3
"""
BrainVision 3D - Comprehensive Validation & Clinical Benchmark Evaluator
Phase 2: Validation Metrics, HD95, Dice per Sub-Region, and Hardware Latency
Optimized for NVIDIA GeForce RTX 3050 (6 GB VRAM) on Windows

Evaluates 3D U-Net against BraTS 2020 validation cases:
- Whole Tumor (WT: Labels 1, 2, 4)
- Tumor Core (TC: Labels 1, 4)
- Enhancing Tumor (ET: Label 4)
Computes:
- Dice Similarity Coefficient (DSC)
- 95th Percentile Hausdorff Distance (HD95 in mm)
- Sensitivity (Recall) & Specificity (TNR)
- True vs Predicted Volume (mL)
- GPU Inference Latency (ms per 3D scan)
"""

import os
import sys
import time
import json
import argparse
from typing import Dict, List, Tuple, Optional

import yaml
import numpy as np
import torch
from tqdm import tqdm
import monai.metrics as mm

# Ensure root and backend in sys.path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
for p in [ROOT_DIR, SCRIPT_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from backend.models.unet3d import ResidualUNet3D, count_parameters
    from backend.inference import SlidingWindowInferer, compute_volumetrics
except ImportError:
    from models.unet3d import ResidualUNet3D, count_parameters
    from inference import SlidingWindowInferer, compute_volumetrics


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate 3D U-Net on BraTS 2020 Validation Set")
    parser.add_argument("--config", type=str, default="backend/config.yaml",
                        help="Path to backend/config.yaml")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to trained model checkpoint (.pth). Defaults to best_model.pth or latest_model.pth")
    parser.add_argument("--num_cases", type=int, default=None,
                        help="Number of validation cases to evaluate (default: all)")
    parser.add_argument("--output", type=str, default="backend/checkpoints/eval_results.json",
                        help="Path to save evaluation JSON results")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to use ('cuda' or 'cpu')")
    parser.add_argument("--patch_size", type=int, nargs=3, default=[96, 96, 96],
                        help="3D patch dimensions for sliding window (default: 96 96 96)")
    parser.add_argument("--overlap", type=float, default=0.25,
                        help="Sliding window patch overlap (default: 0.25)")
    return parser.parse_args()


def compute_binary_dice_sens_spec(pred_bin: np.ndarray, gt_bin: np.ndarray, brain_mask: Optional[np.ndarray] = None):
    """Computes Dice score, Sensitivity (TPR), and Specificity (TNR)."""
    p = pred_bin.astype(bool)
    g = gt_bin.astype(bool)

    tp = float(np.logical_and(p, g).sum())
    fp = float(np.logical_and(p, ~g).sum())
    fn = float(np.logical_and(~p, g).sum())

    if brain_mask is not None:
        tn = float(np.logical_and(~p, ~g & brain_mask).sum())
    else:
        tn = float(np.logical_and(~p, ~g).sum())

    # Dice
    if p.sum() == 0 and g.sum() == 0:
        dice = 1.0
    elif (2.0 * tp + fp + fn) == 0:
        dice = 0.0
    else:
        dice = (2.0 * tp) / (2.0 * tp + fp + fn)

    # Sensitivity
    sens = tp / (tp + fn) if (tp + fn) > 0 else 1.0

    # Specificity
    spec = tn / (tn + fp) if (tn + fp) > 0 else 1.0

    return dice, sens, spec


def compute_hd95_safe(pred_bin: np.ndarray, gt_bin: np.ndarray, spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)) -> float:
    """Computes 95% Hausdorff Distance with standard boundary penalty for empty masks."""
    p_sum = pred_bin.sum()
    g_sum = gt_bin.sum()

    if p_sum == 0 and g_sum == 0:
        return 0.0
    if p_sum == 0 or g_sum == 0:
        # Standard BraTS maximum distance penalty in mm
        return 373.1

    p_t = torch.from_numpy(pred_bin.astype(bool)).unsqueeze(0).unsqueeze(0).float()
    g_t = torch.from_numpy(gt_bin.astype(bool)).unsqueeze(0).unsqueeze(0).float()

    try:
        val = mm.compute_hausdorff_distance(p_t, g_t, percentile=95.0, spacing=spacing)
        return float(val.item())
    except Exception:
        return 373.1


def evaluate():
    args = parse_args()
    device = torch.device(args.device)

    # Load configuration
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg.get("data", {})
    processed_dir = data_cfg.get("processed_dir", "backend/data/processed")
    split_file = data_cfg.get("split_file", "backend/data/split.json")

    # Locate checkpoint
    ckpt_path = args.checkpoint
    if not ckpt_path:
        for candidate in ["backend/checkpoints/best_model.pth", "backend/checkpoints/latest_model.pth"]:
            if os.path.isfile(candidate):
                ckpt_path = candidate
                break

    if not ckpt_path or not os.path.isfile(ckpt_path):
        raise FileNotFoundError("No valid checkpoint found in 'backend/checkpoints/'. Train the model first.")

    print("=" * 72)
    print(" BrainVision 3D - Comprehensive Validation & Clinical Benchmark")
    print("=" * 72)
    print(f"Device                     : {device}")
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"GPU Hardware               : {gpu_name} ({vram_gb:.2f} GB VRAM)")
    print(f"Model Checkpoint           : {ckpt_path}")
    print(f"Sliding Window Patch Size  : {tuple(args.patch_size)}")
    print(f"Patch Overlap Ratio        : {args.overlap:.2f}")
    print("-" * 72)

    # Load checkpoint and instantiate model
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    base_filters = ckpt.get("base_filters", 16)
    model = ResidualUNet3D(
        in_channels=4,
        out_channels=3,
        base_filters=base_filters,
        dropout_p=0.0
    ).to(device)

    state_dict = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state_dict)
    model.eval()
    print(f"Trainable Parameters       : {count_parameters(model):,}")

    # Build sliding window inferer
    inferer = SlidingWindowInferer(
        model=model,
        patch_size=tuple(args.patch_size),
        overlap=args.overlap,
        device=device,
        use_amp=(device.type == "cuda")
    )

    # Load validation cases from split.json
    with open(split_file, "r", encoding="utf-8") as f:
        split_data = json.load(f)

    val_cases = split_data.get("val", [])
    if args.num_cases is not None:
        val_cases = val_cases[:args.num_cases]

    print(f"Validation Cases to Test   : {len(val_cases)}")
    print("=" * 72 + "\n")

    results_per_patient = []
    latencies = []

    pbar = tqdm(val_cases, desc="Evaluating", unit="case")

    for pid in pbar:
        npz_path = os.path.join(processed_dir, f"{pid}.npz")
        if not os.path.exists(npz_path):
            continue

        npz_data = np.load(npz_path)
        image = npz_data["image"]    # (4, D, H, W)
        gt_seg = npz_data["seg"]     # (D, H, W)

        # Brain mask for specificity calculation
        brain_mask = (image[0] != 0) | (image[1] != 0) | (image[2] != 0) | (image[3] != 0)

        # Measure GPU sliding-window latency
        t0 = time.perf_counter()
        pred_mask, _ = inferer.predict_volume(image, crop_to_brain=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        latency_sec = time.perf_counter() - t0
        latency_ms = latency_sec * 1000.0
        latencies.append(latency_ms)

        # Ground truth binary masks (handling both internal label 3 and raw label 4 for ET)
        gt_wt = (gt_seg > 0)
        gt_tc = (gt_seg == 1) | (gt_seg == 3) | (gt_seg == 4)
        gt_et = (gt_seg == 3) | (gt_seg == 4)

        # Predicted binary masks (raw labels: 1=NCR, 2=ED, 4=ET)
        pred_wt = (pred_mask > 0)
        pred_tc = (pred_mask == 1) | (pred_mask == 4)
        pred_et = (pred_mask == 4)

        # Calculate Dice, Sensitivity, Specificity
        dice_wt, sens_wt, spec_wt = compute_binary_dice_sens_spec(pred_wt, gt_wt, brain_mask)
        dice_tc, sens_tc, spec_tc = compute_binary_dice_sens_spec(pred_tc, gt_tc, brain_mask)
        dice_et, sens_et, spec_et = compute_binary_dice_sens_spec(pred_et, gt_et, brain_mask)
        mean_dice = (dice_wt + dice_tc + dice_et) / 3.0

        # Calculate 95% Hausdorff Distance
        hd95_wt = compute_hd95_safe(pred_wt, gt_wt)
        hd95_tc = compute_hd95_safe(pred_tc, gt_tc)
        hd95_et = compute_hd95_safe(pred_et, gt_et)

        # Volumetrics in mL (assuming 1 mm^3 voxels)
        voxel_vol_ml = 0.001
        pred_wt_ml = round(float(pred_wt.sum() * voxel_vol_ml), 2)
        gt_wt_ml = round(float(gt_wt.sum() * voxel_vol_ml), 2)

        patient_rec = {
            "patient_id": pid,
            "latency_ms": round(latency_ms, 1),
            "dice": {
                "wt": round(dice_wt, 4),
                "tc": round(dice_tc, 4),
                "et": round(dice_et, 4),
                "mean": round(mean_dice, 4)
            },
            "hd95_mm": {
                "wt": round(hd95_wt, 2),
                "tc": round(hd95_tc, 2),
                "et": round(hd95_et, 2)
            },
            "sensitivity": {
                "wt": round(sens_wt, 4),
                "tc": round(sens_tc, 4),
                "et": round(sens_et, 4)
            },
            "specificity": {
                "wt": round(spec_wt, 4),
                "tc": round(spec_tc, 4),
                "et": round(spec_et, 4)
            },
            "volume_ml": {
                "pred_wt": pred_wt_ml,
                "gt_wt": gt_wt_ml,
                "error_ml": round(abs(pred_wt_ml - gt_wt_ml), 2)
            }
        }
        results_per_patient.append(patient_rec)
        pbar.set_postfix({"mean_dice": f"{mean_dice:.3f}", "latency_ms": f"{latency_ms:.0f}"})

    # Summary Statistics
    n_cases = len(results_per_patient)
    if n_cases == 0:
        print("No cases evaluated.")
        return

    dice_wt_all = [r["dice"]["wt"] for r in results_per_patient]
    dice_tc_all = [r["dice"]["tc"] for r in results_per_patient]
    dice_et_all = [r["dice"]["et"] for r in results_per_patient]
    dice_mean_all = [r["dice"]["mean"] for r in results_per_patient]

    hd95_wt_all = [r["hd95_mm"]["wt"] for r in results_per_patient if r["hd95_mm"]["wt"] < 300.0]
    hd95_tc_all = [r["hd95_mm"]["tc"] for r in results_per_patient if r["hd95_mm"]["tc"] < 300.0]
    hd95_et_all = [r["hd95_mm"]["et"] for r in results_per_patient if r["hd95_mm"]["et"] < 300.0]

    summary = {
        "evaluation_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "checkpoint": ckpt_path,
        "cases_evaluated": n_cases,
        "average_latency_ms": round(float(np.mean(latencies)), 1),
        "fps": round(1000.0 / float(np.mean(latencies)), 2),
        "metrics": {
            "whole_tumor": {
                "mean_dice": round(float(np.mean(dice_wt_all)), 4),
                "std_dice": round(float(np.std(dice_wt_all)), 4),
                "median_dice": round(float(np.median(dice_wt_all)), 4),
                "mean_hd95_mm": round(float(np.mean(hd95_wt_all)), 2) if hd95_wt_all else None
            },
            "tumor_core": {
                "mean_dice": round(float(np.mean(dice_tc_all)), 4),
                "std_dice": round(float(np.std(dice_tc_all)), 4),
                "median_dice": round(float(np.median(dice_tc_all)), 4),
                "mean_hd95_mm": round(float(np.mean(hd95_tc_all)), 2) if hd95_tc_all else None
            },
            "enhancing_tumor": {
                "mean_dice": round(float(np.mean(dice_et_all)), 4),
                "std_dice": round(float(np.std(dice_et_all)), 4),
                "median_dice": round(float(np.median(dice_et_all)), 4),
                "mean_hd95_mm": round(float(np.mean(hd95_et_all)), 2) if hd95_et_all else None
            },
            "overall_mean_dice": round(float(np.mean(dice_mean_all)), 4)
        },
        "per_patient": results_per_patient
    }

    # Print Formatted Results Table
    print("\n" + "=" * 76)
    print("                    CLINICAL VALIDATION RESULTS SUMMARY")
    print("=" * 76)
    print(f"{'Target Region':<22} | {'Mean Dice (DSC)':<18} | {'Median Dice':<14} | {'Mean HD95 (mm)':<14}")
    print("-" * 76)
    wt_m = summary['metrics']['whole_tumor']
    tc_m = summary['metrics']['tumor_core']
    et_m = summary['metrics']['enhancing_tumor']
    print(f"{'Whole Tumor (WT)':<22} | {wt_m['mean_dice']:.4f} +/- {wt_m['std_dice']:.4f} | {wt_m['median_dice']:.4f}{' '*8} | {str(wt_m['mean_hd95_mm']) + ' mm':<14}")
    print(f"{'Tumor Core (TC)':<22} | {tc_m['mean_dice']:.4f} +/- {tc_m['std_dice']:.4f} | {tc_m['median_dice']:.4f}{' '*8} | {str(tc_m['mean_hd95_mm']) + ' mm':<14}")
    print(f"{'Enhancing Tumor (ET)':<22} | {et_m['mean_dice']:.4f} +/- {et_m['std_dice']:.4f} | {et_m['median_dice']:.4f}{' '*8} | {str(et_m['mean_hd95_mm']) + ' mm':<14}")
    print("-" * 76)
    print(f"{'Overall Mean Dice':<22} | {summary['metrics']['overall_mean_dice']:.4f}")
    print(f"{'Inference Latency':<22} | {summary['average_latency_ms']:.1f} ms / 3D volume ({summary['fps']:.2f} volumes/sec)")
    print("=" * 76)

    # Save to JSON
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDetailed per-patient validation metrics saved to: '{args.output}'")


if __name__ == "__main__":
    evaluate()
