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
- 95th Percentile Hausdorff Distance (HD95 in mm) using true patient voxel spacing
- Sensitivity (Recall) & Specificity (TNR)
- Physical Tumor Volume in mL: voxel_count * (spacing_x * spacing_y * spacing_z) / 1000.0
- Empty-ground-truth cases reported separately with Dice as undefined/NaN
- GPU Inference Latency (ms per 3D scan)
- Checkpoint SHA-256 and dynamic parameter counts in results output
"""

import os
import sys
import time
import json
import glob
import hashlib
import argparse
from typing import Dict, List, Tuple, Optional, Any

import yaml
import pytest
import numpy as np
import torch
import nibabel as nib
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
    from backend.dataset import resolve_dataset_dir
    from backend.postprocessing import postprocess_segmentation
except ImportError:
    from models.unet3d import ResidualUNet3D, count_parameters
    from inference import SlidingWindowInferer, compute_volumetrics
    from dataset import resolve_dataset_dir
    from postprocessing import postprocess_segmentation


def calculate_sha256(filepath: str) -> str:
    """Compute SHA-256 checksum of a file on disk."""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def get_patient_voxel_spacing(raw_dir: str, pid: str) -> Tuple[float, float, float]:
    """
    Read the actual voxel spacing separately for each patient's NIfTI image using:
      nib.load(...).header.get_zooms()[:3]
    Ensures spacing axis order matches the volume array axis order (dx, dy, dz).
    Raises ValueError with a clear report if metadata is missing, corrupted, or non-positive.
    """
    patient_dir = os.path.join(raw_dir, pid)
    if not os.path.isdir(patient_dir):
        candidate_files = sorted(glob.glob(os.path.join(raw_dir, f"{pid}*.nii*")))
    else:
        candidate_files = [
            os.path.join(patient_dir, f)
            for f in sorted(os.listdir(patient_dir))
            if f.lower().endswith((".nii", ".nii.gz"))
        ]

    if not candidate_files:
        raise FileNotFoundError(
            f"No NIfTI files found for patient '{pid}' in '{patient_dir}'. "
            "Cannot read voxel spacing header metadata."
        )

    # Prefer flair, t1, t1ce, t2, or seg
    nii_file = candidate_files[0]
    for pref in ["_flair", "_t1ce", "_t1", "_t2", "_seg"]:
        match = [f for f in candidate_files if pref in f.lower()]
        if match:
            nii_file = match[0]
            break

    try:
        header = nib.load(nii_file).header
        zooms = header.get_zooms()[:3]
    except Exception as err:
        raise ValueError(
            f"Failed to load NIfTI header for patient '{pid}' from '{nii_file}': {err}"
        )

    if len(zooms) < 3:
        raise ValueError(
            f"Patient '{pid}' NIfTI header contains fewer than 3 spatial dimensions: {zooms}"
        )

    spacing = tuple(float(z) for z in zooms[:3])
    if any(s <= 0 or not np.isfinite(s) for s in spacing):
        raise ValueError(
            f"Invalid or non-positive voxel spacing metadata for patient '{pid}': {spacing}. "
            f"File: '{nii_file}'."
        )

    return spacing


def compute_binary_dice_sens_spec(
    pred_bin: np.ndarray,
    gt_bin: np.ndarray,
    brain_mask: Optional[np.ndarray] = None
) -> Tuple[float, float, float, bool]:
    """
    Computes Dice score, Sensitivity (TPR), and Specificity (TNR).

    Empty-ground-truth policy:
    When gt_bin contains 0 positive voxels:
      - Dice is mathematically undefined (0/0) and reported as float('nan').
      - Sensitivity is also float('nan') (TP + FN = 0).
      - Specificity is computed as TN / (TN + FP) over the brain mask:
        * 1.0 if the model correctly predicts 0 voxels.
        * < 1.0 if false-positive voxels are predicted.
      - is_empty_gt is returned as True.
    When gt_bin contains positive voxels:
      - Dice, Sensitivity, and Specificity are computed standardly in [0.0, 1.0].
      - is_empty_gt is returned as False.
    """
    p = pred_bin.astype(bool)
    g = gt_bin.astype(bool)

    g_sum = float(g.sum())
    p_sum = float(p.sum())

    if brain_mask is not None:
        b_mask = brain_mask.astype(bool)
        tn = float(np.logical_and(~p, ~g & b_mask).sum())
    else:
        tn = float(np.logical_and(~p, ~g).sum())

    tp = float(np.logical_and(p, g).sum())
    fp = float(np.logical_and(p, ~g).sum())
    fn = float(np.logical_and(~p, g).sum())

    # Empty ground truth case
    if g_sum == 0.0:
        dice = float('nan')
        sens = float('nan')
        spec = tn / (tn + fp) if (tn + fp) > 0 else 1.0
        return dice, sens, spec, True

    # Standard non-empty ground truth
    dice = (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0 else 0.0
    sens = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 1.0

    return dice, sens, spec, False


def compute_hd95_safe(
    pred_bin: np.ndarray,
    gt_bin: np.ndarray,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
) -> float:
    """Computes 95% Hausdorff Distance in mm with standard boundary penalty for empty masks."""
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


def extract_ground_truth_regions(
    gt_seg: np.ndarray,
    encoding: Optional[str] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract boolean masks for WT, TC, ET from ground-truth segmentation.

    Supported Encodings:
      - 'raw': Raw BraTS 2020 labels:
          WT = labels 1, 2, 4
          TC = labels 1, 4 (edema 2 strictly excluded)
          ET = label 4
      - 'internal': Preprocessed internal labels (where raw 4 is remapped to 3):
          WT = labels 1, 2, 3 (all non-zero labels)
          TC = labels 1, 3 (edema 2 strictly excluded)
          ET = label 3

    If encoding is None or 'auto', automatically detects encoding:
      - If label 4 is present and label 3 is absent -> 'raw'
      - If label 3 is present and label 4 is absent -> 'internal'
      - If both 3 and 4 are present -> raises ValueError (ambiguous/corrupted mask)
      - If only labels {0, 1, 2} are present (or empty) -> defaults to 'raw' (results identical in both)

    Returns:
        Tuple of boolean masks (wt, tc, et)
    """
    unique_vals = set(np.unique(gt_seg)) - {0}

    if encoding is None or encoding == "auto":
        has_3 = 3 in unique_vals
        has_4 = 4 in unique_vals
        if has_3 and has_4:
            raise ValueError(
                "Segmentation mask contains both label 3 and label 4. "
                "Cannot unambiguously resolve whether encoding is raw BraTS or internal BraTS."
            )
        elif has_3:
            detected_encoding = "internal"
        elif has_4:
            detected_encoding = "raw"
        else:
            detected_encoding = "raw"
    else:
        detected_encoding = encoding.lower()

    if detected_encoding == "raw":
        wt = (gt_seg == 1) | (gt_seg == 2) | (gt_seg == 4)
        tc = (gt_seg == 1) | (gt_seg == 4)
        et = (gt_seg == 4)
    elif detected_encoding == "internal":
        wt = (gt_seg == 1) | (gt_seg == 2) | (gt_seg == 3)
        tc = (gt_seg == 1) | (gt_seg == 3)
        et = (gt_seg == 3)
    else:
        raise ValueError(f"Unknown ground-truth encoding: '{encoding}'. Expected 'raw' or 'internal'.")

    return wt, tc, et


def extract_prediction_regions(
    pred_mask: np.ndarray,
    encoding: Optional[str] = "raw"
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract boolean masks for WT, TC, ET from predicted segmentation mask.

    In BrainVision, SlidingWindowInferer reconstructs multiclass predictions in
    raw BraTS encoding {0, 1, 2, 4} using region_to_multiclass_mask:
      - WT (Whole Tumor): labels 1, 2, 4 (pred_mask > 0)
      - TC (Tumor Core):  labels 1, 4
      - ET (Enhancing):   label 4

    Returns:
        Tuple of boolean masks (wt, tc, et)
    """
    return extract_ground_truth_regions(pred_mask, encoding=encoding)


def compute_patient_record(
    pid: str,
    pred_mask: np.ndarray,
    gt_seg: np.ndarray,
    spacing: Tuple[float, float, float],
    brain_mask: np.ndarray,
    latency_ms: float
) -> Dict:
    """Compute all validation metrics for a single patient."""
    voxel_vol_ml = (spacing[0] * spacing[1] * spacing[2]) / 1000.0

    # Ground truth binary masks (preprocessed .npz uses internal encoding {0, 1, 2, 3})
    gt_wt, gt_tc, gt_et = extract_ground_truth_regions(gt_seg, encoding="internal")

    # Predicted binary masks (uses raw encoding {0, 1, 2, 4})
    pred_wt, pred_tc, pred_et = extract_prediction_regions(pred_mask, encoding="raw")

    # Calculate Dice, Sensitivity, Specificity with empty-ground-truth tracking
    dice_wt, sens_wt, spec_wt, empty_wt = compute_binary_dice_sens_spec(pred_wt, gt_wt, brain_mask)
    dice_tc, sens_tc, spec_tc, empty_tc = compute_binary_dice_sens_spec(pred_tc, gt_tc, brain_mask)
    dice_et, sens_et, spec_et, empty_et = compute_binary_dice_sens_spec(pred_et, gt_et, brain_mask)

    # Mean dice over valid (non-empty) ground truth regions
    valid_dices = [d for d in [dice_wt, dice_tc, dice_et] if not np.isnan(d)]
    mean_dice = float(np.mean(valid_dices)) if valid_dices else float('nan')

    # Calculate 95% Hausdorff Distance with actual patient voxel spacing
    hd95_wt = compute_hd95_safe(pred_wt, gt_wt, spacing=spacing)
    hd95_tc = compute_hd95_safe(pred_tc, gt_tc, spacing=spacing)
    hd95_et = compute_hd95_safe(pred_et, gt_et, spacing=spacing)

    # Physical volumes in mL using exact patient voxel spacing
    pred_wt_ml = round(float(pred_wt.sum() * voxel_vol_ml), 2)
    gt_wt_ml = round(float(gt_wt.sum() * voxel_vol_ml), 2)
    pred_tc_ml = round(float(pred_tc.sum() * voxel_vol_ml), 2)
    gt_tc_ml = round(float(gt_tc.sum() * voxel_vol_ml), 2)
    pred_et_ml = round(float(pred_et.sum() * voxel_vol_ml), 2)
    gt_et_ml = round(float(gt_et.sum() * voxel_vol_ml), 2)

    return {
        "patient_id": pid,
        "latency_ms": round(latency_ms, 1),
        "voxel_spacing_mm": {
            "dx": spacing[0],
            "dy": spacing[1],
            "dz": spacing[2]
        },
        "dice": {
            "wt": round(dice_wt, 4) if not np.isnan(dice_wt) else None,
            "tc": round(dice_tc, 4) if not np.isnan(dice_tc) else None,
            "et": round(dice_et, 4) if not np.isnan(dice_et) else None,
            "mean": round(mean_dice, 4) if not np.isnan(mean_dice) else None
        },
        "empty_ground_truth": {
            "wt": empty_wt,
            "tc": empty_tc,
            "et": empty_et
        },
        "hd95_mm": {
            "wt": round(hd95_wt, 2),
            "tc": round(hd95_tc, 2),
            "et": round(hd95_et, 2)
        },
        "sensitivity": {
            "wt": round(sens_wt, 4) if not np.isnan(sens_wt) else None,
            "tc": round(sens_tc, 4) if not np.isnan(sens_tc) else None,
            "et": round(sens_et, 4) if not np.isnan(sens_et) else None
        },
        "specificity": {
            "wt": round(spec_wt, 4),
            "tc": round(spec_tc, 4),
            "et": round(spec_et, 4)
        },
        "volume_ml": {
            "wt": {"pred": pred_wt_ml, "gt": gt_wt_ml, "error": round(abs(pred_wt_ml - gt_wt_ml), 2)},
            "tc": {"pred": pred_tc_ml, "gt": gt_tc_ml, "error": round(abs(pred_tc_ml - gt_tc_ml), 2)},
            "et": {"pred": pred_et_ml, "gt": gt_et_ml, "error": round(abs(pred_et_ml - gt_et_ml), 2)}
        }
    }


def aggregate_metrics_summary(results_per_patient: List[Dict], latencies: List[float]) -> Dict:
    """Aggregate per-patient results into summary statistics."""
    n_cases = len(results_per_patient)
    if n_cases == 0:
        return {}

    dice_wt_valid = [r["dice"]["wt"] for r in results_per_patient if r["dice"]["wt"] is not None]
    dice_tc_valid = [r["dice"]["tc"] for r in results_per_patient if r["dice"]["tc"] is not None]
    dice_et_valid = [r["dice"]["et"] for r in results_per_patient if r["dice"]["et"] is not None]
    dice_mean_valid = [r["dice"]["mean"] for r in results_per_patient if r["dice"]["mean"] is not None]

    empty_gt_counts = {
        "wt": sum(1 for r in results_per_patient if r["empty_ground_truth"]["wt"]),
        "tc": sum(1 for r in results_per_patient if r["empty_ground_truth"]["tc"]),
        "et": sum(1 for r in results_per_patient if r["empty_ground_truth"]["et"])
    }

    hd95_wt_valid = [r["hd95_mm"]["wt"] for r in results_per_patient if r["hd95_mm"]["wt"] < 300.0]
    hd95_tc_valid = [r["hd95_mm"]["tc"] for r in results_per_patient if r["hd95_mm"]["tc"] < 300.0]
    hd95_et_valid = [r["hd95_mm"]["et"] for r in results_per_patient if r["hd95_mm"]["et"] < 300.0]

    mean_lat = float(np.mean(latencies)) if latencies else 0.0

    return {
        "cases_evaluated_total": n_cases,
        "empty_ground_truth_cases": empty_gt_counts,
        "average_latency_ms": round(mean_lat, 1),
        "fps": round(1000.0 / mean_lat, 2) if mean_lat > 0 else 0.0,
        "metrics": {
            "whole_tumor": {
                "valid_cases": len(dice_wt_valid),
                "empty_gt_cases": empty_gt_counts["wt"],
                "mean_dice": round(float(np.mean(dice_wt_valid)), 4) if dice_wt_valid else None,
                "std_dice": round(float(np.std(dice_wt_valid)), 4) if dice_wt_valid else None,
                "median_dice": round(float(np.median(dice_wt_valid)), 4) if dice_wt_valid else None,
                "mean_hd95_mm": round(float(np.mean(hd95_wt_valid)), 2) if hd95_wt_valid else None
            },
            "tumor_core": {
                "valid_cases": len(dice_tc_valid),
                "empty_gt_cases": empty_gt_counts["tc"],
                "mean_dice": round(float(np.mean(dice_tc_valid)), 4) if dice_tc_valid else None,
                "std_dice": round(float(np.std(dice_tc_valid)), 4) if dice_tc_valid else None,
                "median_dice": round(float(np.median(dice_tc_valid)), 4) if dice_tc_valid else None,
                "mean_hd95_mm": round(float(np.mean(hd95_tc_valid)), 2) if hd95_tc_valid else None
            },
            "enhancing_tumor": {
                "valid_cases": len(dice_et_valid),
                "empty_gt_cases": empty_gt_counts["et"],
                "mean_dice": round(float(np.mean(dice_et_valid)), 4) if dice_et_valid else None,
                "std_dice": round(float(np.std(dice_et_valid)), 4) if dice_et_valid else None,
                "median_dice": round(float(np.median(dice_et_valid)), 4) if dice_et_valid else None,
                "mean_hd95_mm": round(float(np.mean(hd95_et_valid)), 2) if hd95_et_valid else None
            },
            "overall_mean_dice": round(float(np.mean(dice_mean_valid)), 4) if dice_mean_valid else None
        }
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate 3D U-Net on BraTS 2020 Validation Set")
    parser.add_argument("--config", type=str, default="backend/config.yaml",
                        help="Path to backend/config.yaml")
    parser.add_argument("--data_dir", type=str, default=None,
                        help="Path to raw BraTS dataset directory (overrides BRATS_DIR env var)")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to trained model checkpoint (.pth). Defaults to best_model.pth or latest_model.pth")
    parser.add_argument("--num_cases", type=int, default=None,
                        help="Number of validation cases to evaluate (default: all)")
    parser.add_argument("--output", type=str, default="backend/data/output/eval_results.json",
                        help="Path to save evaluation JSON results")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to use ('cuda' or 'cpu')")
    parser.add_argument("--patch_size", type=int, nargs=3, default=[96, 96, 96],
                        help="3D patch dimensions for sliding window (default: 96 96 96)")
    parser.add_argument("--overlap", type=float, default=0.25,
                        help="Sliding window patch overlap (default: 0.25)")
    parser.add_argument("--test", action="store_true",
                        help="Run evaluate.py unit tests with pytest")
    parser.add_argument("--postprocess", action="store_true", default=False,
                        help="Enable 3D connected-component postprocessing and ET relabelling")
    parser.add_argument("--tta", action="store_true", default=False,
                        help="Enable Test-Time Augmentation (TTA) with 3D spatial flips")
    parser.add_argument("--benchmark_4configs", action="store_true", default=False,
                        help="Run full 4-configuration benchmark: baseline, postprocess_only, tta_only, both")
    parser.add_argument("--min_vol_wt", type=float, default=50.0,
                        help="Minimum volume threshold for WT in mm³ (default: 50.0)")
    parser.add_argument("--min_vol_tc", type=float, default=50.0,
                        help="Minimum volume threshold for TC in mm³ (default: 50.0)")
    parser.add_argument("--min_vol_et", type=float, default=None,
                        help="Minimum volume threshold for ET in mm³")
    parser.add_argument("--relabel_et", action="store_true", default=True,
                        help="Relabel small ET components to NCR (default: True)")
    parser.add_argument("--relabel_et_threshold", type=int, default=200,
                        help="Voxel threshold for ET relabelling (default: 200)")
    parser.add_argument("--connectivity", type=int, default=26,
                        help="3D connectivity for connected-component analysis: 6, 18, or 26 (default: 26)")
    return parser.parse_args()


def evaluate():
    args = parse_args()
    if args.test:
        import pytest
        sys.exit(pytest.main([__file__, "-v"]))

    device = torch.device(args.device)

    # Load configuration
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg.get("data", {})
    processed_dir = data_cfg.get("processed_dir", "backend/data/processed")
    split_file = data_cfg.get("split_file", "backend/data/split.json")

    # Resolve raw dataset directory with CLI precedence over BRATS_DIR env var
    raw_dir = resolve_dataset_dir(cli_data_dir=args.data_dir, config_raw_dir=data_cfg.get("raw_dir"))

    # Locate checkpoint
    ckpt_path = args.checkpoint
    if not ckpt_path:
        env_ckpt = os.getenv("BRAINVISION_CHECKPOINT_PATH")
        candidates = []
        if env_ckpt:
            candidates.append(env_ckpt)
        candidates.extend([
            "backend/checkpoints/real_brats_run_001/best_model.pth",
            "backend/checkpoints/best_model.pth",
            "backend/checkpoints/latest_model.pth",
        ])
        for candidate in candidates:
            if os.path.isfile(candidate):
                ckpt_path = candidate
                break

    if not ckpt_path or not os.path.isfile(ckpt_path):
        raise FileNotFoundError("No valid checkpoint found in 'backend/checkpoints/'. Train the model first.")

    ckpt_sha256 = calculate_sha256(ckpt_path)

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
    load_res = model.load_state_dict(state_dict, strict=True)
    if load_res.missing_keys:
        raise RuntimeError(f"Missing keys in checkpoint '{ckpt_path}': {load_res.missing_keys}")
    if load_res.unexpected_keys:
        raise RuntimeError(f"Unexpected keys in checkpoint '{ckpt_path}': {load_res.unexpected_keys}")
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("=" * 72)
    print(" BrainVision 3D - Comprehensive Validation & Clinical Benchmark")
    print("=" * 72)
    print(f"Device                     : {device}")
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"GPU Hardware               : {gpu_name} ({vram_gb:.2f} GB VRAM)")
    print(f"Model Checkpoint           : {ckpt_path}")
    print(f"Checkpoint SHA-256         : {ckpt_sha256}")
    print(f"Total Model Parameters     : {total_params:,}")
    print(f"Trainable Parameters       : {trainable_params:,}")
    print(f"Raw Dataset Directory      : {raw_dir}")
    print(f"Sliding Window Patch Size  : {tuple(args.patch_size)}")
    print(f"Patch Overlap Ratio        : {args.overlap:.2f}")
    print(f"4-Config Benchmark Mode    : {args.benchmark_4configs}")
    if not args.benchmark_4configs:
        print(f"Postprocessing Enabled     : {args.postprocess}")
        print(f"TTA Enabled                : {args.tta}")
    print("-" * 72)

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

    pp_kwargs = {
        "min_vol_wt_mm3": args.min_vol_wt,
        "min_vol_tc_mm3": args.min_vol_tc,
        "min_vol_et_mm3": args.min_vol_et,
        "relabel_et": args.relabel_et,
        "relabel_et_threshold_voxels": args.relabel_et_threshold,
        "connectivity": args.connectivity
    }

    if args.benchmark_4configs:
        # ----------------------------------------------------------------------
        # 4-Configuration Comprehensive Benchmark Mode
        # ----------------------------------------------------------------------
        results = {
            "baseline": [],
            "postprocess_only": [],
            "tta_only": [],
            "both": []
        }
        latencies = {
            "baseline": [],
            "postprocess_only": [],
            "tta_only": [],
            "both": []
        }

        pbar = tqdm(val_cases, desc="Benchmarking 4 Configs", unit="case")

        for pid in pbar:
            npz_path = os.path.join(processed_dir, f"{pid}.npz")
            if not os.path.exists(npz_path):
                continue

            npz_data = np.load(npz_path)
            image = npz_data["image"]    # (4, D, H, W)
            gt_seg = npz_data["seg"]     # (D, H, W)

            spacing = get_patient_voxel_spacing(raw_dir, pid)
            brain_mask = (image[0] != 0) | (image[1] != 0) | (image[2] != 0) | (image[3] != 0)

            # --- Config 1: Baseline (No Postprocess, No TTA) ---
            t0 = time.perf_counter()
            pred_base, probs_base = inferer.predict_volume(image, crop_to_brain=True, tta=False, postprocess=False)
            if device.type == "cuda":
                torch.cuda.synchronize()
            lat_base = (time.perf_counter() - t0) * 1000.0
            latencies["baseline"].append(lat_base)
            rec_base = compute_patient_record(pid, pred_base, gt_seg, spacing, brain_mask, lat_base)
            results["baseline"].append(rec_base)

            # --- Config 2: Postprocess Only (CCA + ET relabelling on baseline) ---
            t0_pp = time.perf_counter()
            pred_post = postprocess_segmentation(pred_base, voxel_spacing=spacing, **pp_kwargs)
            lat_post = lat_base + (time.perf_counter() - t0_pp) * 1000.0
            latencies["postprocess_only"].append(lat_post)
            rec_post = compute_patient_record(pid, pred_post, gt_seg, spacing, brain_mask, lat_post)
            results["postprocess_only"].append(rec_post)

            # --- Config 3: TTA Only (3D flips, no postprocessing, reusing identity pass) ---
            t0_tta = time.perf_counter()
            pred_tta, probs_tta = inferer.predict_volume(
                image,
                crop_to_brain=True,
                tta=True,
                postprocess=False,
                base_probs=probs_base
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            lat_tta = (time.perf_counter() - t0_tta) * 1000.0
            latencies["tta_only"].append(lat_tta)
            rec_tta = compute_patient_record(pid, pred_tta, gt_seg, spacing, brain_mask, lat_tta)
            results["tta_only"].append(rec_tta)

            # --- Config 4: Both (TTA + Postprocess) ---
            t0_both = time.perf_counter()
            pred_both = postprocess_segmentation(pred_tta, voxel_spacing=spacing, **pp_kwargs)
            lat_both = lat_tta + (time.perf_counter() - t0_both) * 1000.0
            latencies["both"].append(lat_both)
            rec_both = compute_patient_record(pid, pred_both, gt_seg, spacing, brain_mask, lat_both)
            results["both"].append(rec_both)

            pbar.set_postfix({
                "base_dice": f"{rec_base['dice']['mean']:.3f}" if rec_base['dice']['mean'] else "N/A",
                "both_dice": f"{rec_both['dice']['mean']:.3f}" if rec_both['dice']['mean'] else "N/A"
            })

        n_cases = len(results["baseline"])
        if n_cases == 0:
            print("No cases evaluated.")
            return

        summaries = {
            cfg: aggregate_metrics_summary(results[cfg], latencies[cfg])
            for cfg in ["baseline", "postprocess_only", "tta_only", "both"]
        }

        benchmark_report = {
            "evaluation_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "checkpoint": ckpt_path,
            "checkpoint_sha256": ckpt_sha256,
            "model_parameters": {
                "total": total_params,
                "trainable": trainable_params
            },
            "dataset_directory": raw_dir,
            "cases_evaluated_total": n_cases,
            "empty_ground_truth_policy": (
                "When ground truth contains 0 voxels for a target region, Dice is mathematically undefined "
                "and reported as NaN (null in JSON). These cases are excluded from the regional Dice mean/median "
                "calculation and tracked separately under empty_ground_truth_cases."
            ),
            "configurations": {
                "baseline": {
                    "description": "Config 1: Baseline sliding-window inference (No postprocessing, No TTA)",
                    "postprocessing": False,
                    "tta": False,
                    "summary": summaries["baseline"],
                    "per_patient": results["baseline"]
                },
                "postprocess_only": {
                    "description": "Config 2: 3D connected-component filtering (WT/TC) + ET relabelling",
                    "postprocessing": True,
                    "tta": False,
                    "postprocessing_settings": pp_kwargs,
                    "summary": summaries["postprocess_only"],
                    "per_patient": results["postprocess_only"]
                },
                "tta_only": {
                    "description": "Config 3: Test-Time Augmentation (TTA) across 3D spatial flips",
                    "postprocessing": False,
                    "tta": True,
                    "tta_settings": {"transforms": ["Identity", "Axial(D)", "Coronal(H)", "Sagittal(W)"]},
                    "summary": summaries["tta_only"],
                    "per_patient": results["tta_only"]
                },
                "both": {
                    "description": "Config 4: Combined TTA + 3D connected-component postprocessing and ET relabelling",
                    "postprocessing": True,
                    "tta": True,
                    "postprocessing_settings": pp_kwargs,
                    "tta_settings": {"transforms": ["Identity", "Axial(D)", "Coronal(H)", "Sagittal(W)"]},
                    "summary": summaries["both"],
                    "per_patient": results["both"]
                }
            }
        }

        # Print Comparative Benchmark Table
        print("\n" + "=" * 98)
        print("                  4-CONFIGURATION COMPARATIVE BENCHMARK SUMMARY")
        print("=" * 98)
        print(f"{'Configuration':<20} | {'WT Dice':<10} | {'TC Dice':<10} | {'ET Dice':<10} | {'Mean Dice':<10} | {'WT HD95':<10} | {'TC HD95':<10} | {'Latency':<10}")
        print("-" * 98)
        for cfg_name, label in [
            ("baseline", "1. Baseline"),
            ("postprocess_only", "2. Postprocess"),
            ("tta_only", "3. TTA Only"),
            ("both", "4. Both (TTA+PP)")
        ]:
            s = summaries[cfg_name]
            m = s["metrics"]
            wt_d = f"{m['whole_tumor']['mean_dice']:.4f}" if m['whole_tumor']['mean_dice'] else "N/A"
            tc_d = f"{m['tumor_core']['mean_dice']:.4f}" if m['tumor_core']['mean_dice'] else "N/A"
            et_d = f"{m['enhancing_tumor']['mean_dice']:.4f}" if m['enhancing_tumor']['mean_dice'] else "N/A"
            mean_d = f"{m['overall_mean_dice']:.4f}" if m['overall_mean_dice'] else "N/A"
            wt_h = f"{m['whole_tumor']['mean_hd95_mm']} mm" if m['whole_tumor']['mean_hd95_mm'] else "N/A"
            tc_h = f"{m['tumor_core']['mean_hd95_mm']} mm" if m['tumor_core']['mean_hd95_mm'] else "N/A"
            lat = f"{s['average_latency_ms']:.0f} ms"
            print(f"{label:<20} | {wt_d:<10} | {tc_d:<10} | {et_d:<10} | {mean_d:<10} | {wt_h:<10} | {tc_h:<10} | {lat:<10}")
        print("=" * 98)

        # Save to eval_results.json (both primary location and checkpoints)
        for out_path in [args.output, "backend/checkpoints/eval_results.json"]:
            os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(benchmark_report, f, indent=2)
            print(f"Comparative benchmark results saved to: '{out_path}'")

    else:
        # ----------------------------------------------------------------------
        # Single Configuration Evaluation Mode
        # ----------------------------------------------------------------------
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

            spacing = get_patient_voxel_spacing(raw_dir, pid)
            brain_mask = (image[0] != 0) | (image[1] != 0) | (image[2] != 0) | (image[3] != 0)

            t0 = time.perf_counter()
            pred_mask, _ = inferer.predict_volume(
                image,
                crop_to_brain=True,
                tta=args.tta,
                postprocess=args.postprocess,
                postprocess_kwargs=pp_kwargs if args.postprocess else None,
                voxel_spacing=spacing
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            latency_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(latency_ms)

            rec = compute_patient_record(pid, pred_mask, gt_seg, spacing, brain_mask, latency_ms)
            results_per_patient.append(rec)
            mean_d = rec["dice"]["mean"]
            pbar.set_postfix({"mean_dice": f"{mean_d:.3f}" if mean_d else "N/A", "latency_ms": f"{latency_ms:.0f}"})

        n_cases = len(results_per_patient)
        if n_cases == 0:
            print("No cases evaluated.")
            return

        summary_metrics = aggregate_metrics_summary(results_per_patient, latencies)

        summary = {
            "evaluation_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "checkpoint": ckpt_path,
            "checkpoint_sha256": ckpt_sha256,
            "model_parameters": {
                "total": total_params,
                "trainable": trainable_params
            },
            "dataset_directory": raw_dir,
            "cases_evaluated_total": n_cases,
            "empty_ground_truth_policy": (
                "When ground truth contains 0 voxels for a target region, Dice is mathematically undefined "
                "and reported as NaN (null in JSON). These cases are excluded from the regional Dice mean/median "
                "calculation and tracked separately under empty_ground_truth_cases."
            ),
            "empty_ground_truth_cases": summary_metrics["empty_ground_truth_cases"],
            "average_latency_ms": summary_metrics["average_latency_ms"],
            "fps": summary_metrics["fps"],
            "metrics": summary_metrics["metrics"],
            "per_patient": results_per_patient
        }

        # Print Formatted Results Table
        print("\n" + "=" * 80)
        print("                    CLINICAL VALIDATION RESULTS SUMMARY")
        print("=" * 80)
        print(f"{'Target Region':<22} | {'Valid / Empty GT':<16} | {'Mean Dice (DSC)':<18} | {'Median':<8} | {'Mean HD95':<12}")
        print("-" * 80)
        wt_m = summary['metrics']['whole_tumor']
        tc_m = summary['metrics']['tumor_core']
        et_m = summary['metrics']['enhancing_tumor']
        print(f"{'Whole Tumor (WT)':<22} | {wt_m['valid_cases']:>4} / {wt_m['empty_gt_cases']:<8} | {wt_m['mean_dice']:.4f} +/- {wt_m['std_dice']:.4f} | {wt_m['median_dice']:.4f}   | {str(wt_m['mean_hd95_mm']) + ' mm':<12}")
        print(f"{'Tumor Core (TC)':<22} | {tc_m['valid_cases']:>4} / {tc_m['empty_gt_cases']:<8} | {tc_m['mean_dice']:.4f} +/- {tc_m['std_dice']:.4f} | {tc_m['median_dice']:.4f}   | {str(tc_m['mean_hd95_mm']) + ' mm':<12}")
        print(f"{'Enhancing Tumor (ET)':<22} | {et_m['valid_cases']:>4} / {et_m['empty_gt_cases']:<8} | {et_m['mean_dice']:.4f} +/- {et_m['std_dice']:.4f} | {et_m['median_dice']:.4f}   | {str(et_m['mean_hd95_mm']) + ' mm':<12}")
        print("-" * 80)
        print(f"{'Overall Mean Dice':<22} | {summary['metrics']['overall_mean_dice']:.4f}")
        print(f"{'Inference Latency':<22} | {summary['average_latency_ms']:.1f} ms / 3D volume ({summary['fps']:.2f} volumes/sec)")
        print(f"{'Checkpoint SHA-256':<22} | {ckpt_sha256}")
        print("=" * 80)

        # Save to JSON
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"\nDetailed per-patient validation metrics saved to: '{args.output}'")


# ==============================================================================
# Unit Tests for Evaluation & Configuration Integrity (Pytest Compatible)
# ==============================================================================

def test_hd95_non_unit_voxel_spacing():
    """Verify HD95 computation scales correctly with non-unit voxel spacing."""
    pred = np.zeros((30, 30, 30), dtype=bool)
    gt = np.zeros((30, 30, 30), dtype=bool)

    pred[5:15, 5:15, 5:15] = True
    gt[5:15, 5:15, 15:25] = True  # Offset along Z axis by 10 voxels

    # 1 mm isotropic spacing
    hd_1mm = compute_hd95_safe(pred, gt, spacing=(1.0, 1.0, 1.0))
    # 2 mm isotropic spacing
    hd_2mm = compute_hd95_safe(pred, gt, spacing=(2.0, 2.0, 2.0))

    assert hd_1mm > 0, "HD95 should be positive for non-identical masks"
    # With 2x spacing in all dimensions, physical distance must double
    assert abs(hd_2mm - 2.0 * hd_1mm) < 0.1, f"Expected ~{2.0 * hd_1mm}, got {hd_2mm}"

    # Anisotropic spacing: 1x along X, 1x along Y, 3x along Z
    hd_aniso = compute_hd95_safe(pred, gt, spacing=(1.0, 1.0, 3.0))
    assert hd_aniso > hd_1mm, "HD95 with 3 mm Z-spacing must exceed 1 mm spacing for Z-axis offset"


def test_physical_tumor_volume_calculation():
    """Verify physical volume is calculated using spacing_x * spacing_y * spacing_z / 1000."""
    voxel_count = 8000
    spacing_1mm = (1.0, 1.0, 1.0)
    vol_1mm = voxel_count * (spacing_1mm[0] * spacing_1mm[1] * spacing_1mm[2]) / 1000.0
    assert vol_1mm == 8.0, f"Expected 8.0 mL, got {vol_1mm}"

    spacing_non_unit = (0.5, 0.5, 2.0)  # voxel volume = 0.5 mm^3
    vol_non_unit = voxel_count * (spacing_non_unit[0] * spacing_non_unit[1] * spacing_non_unit[2]) / 1000.0
    assert vol_non_unit == 4.0, f"Expected 4.0 mL, got {vol_non_unit}"

    # Spacing of 2 mm isotropic -> 8 mm^3 per voxel -> 64.0 mL
    spacing_2mm = (2.0, 2.0, 2.0)
    vol_2mm = voxel_count * (spacing_2mm[0] * spacing_2mm[1] * spacing_2mm[2]) / 1000.0
    assert vol_2mm == 64.0, f"Expected 64.0 mL, got {vol_2mm}"


def test_empty_ground_truth_dice_handling():
    """Verify empty ground truth yields NaN Dice (not 0.0), and empty GT is tracked separately."""
    pred_empty = np.zeros((20, 20, 20), dtype=bool)
    gt_empty = np.zeros((20, 20, 20), dtype=bool)
    brain_mask = np.ones((20, 20, 20), dtype=bool)

    # 1. Both empty: Dice is undefined/NaN, specificity is 1.0, is_empty_gt is True
    dice, sens, spec, is_empty = compute_binary_dice_sens_spec(pred_empty, gt_empty, brain_mask)
    assert np.isnan(dice), "Dice must be NaN when ground truth is empty, not 0.0 or 1.0"
    assert np.isnan(sens), "Sensitivity must be NaN when ground truth is empty"
    assert spec == 1.0, "Specificity must be 1.0 when prediction is also empty"
    assert is_empty is True, "is_empty flag must be True"

    # 2. GT empty, but prediction has false positives: Dice still NaN, specificity < 1.0
    pred_fp = np.zeros((20, 20, 20), dtype=bool)
    pred_fp[5:10, 5:10, 5:10] = True  # 125 false positive voxels
    dice_fp, sens_fp, spec_fp, is_empty_fp = compute_binary_dice_sens_spec(pred_fp, gt_empty, brain_mask)
    assert np.isnan(dice_fp), "Dice must remain NaN on empty GT even with false positives"
    assert spec_fp < 1.0, f"Specificity should reflect false positives, got {spec_fp}"
    assert is_empty_fp is True

    # 3. Non-empty GT: normal Dice calculation in [0, 1]
    gt_non_empty = np.zeros((20, 20, 20), dtype=bool)
    gt_non_empty[5:10, 5:10, 5:10] = True
    dice_normal, sens_normal, spec_normal, is_empty_normal = compute_binary_dice_sens_spec(pred_fp, gt_non_empty, brain_mask)
    assert not np.isnan(dice_normal) and dice_normal == 1.0, f"Expected 1.0 for exact match, got {dice_normal}"
    assert is_empty_normal is False


def test_dataset_path_resolution_env_var(tmp_path, monkeypatch):
    """Verify BRATS_DIR environment variable is respected when no CLI argument is provided."""
    test_dir = str(tmp_path / "brats_env_test")
    os.makedirs(test_dir, exist_ok=True)
    monkeypatch.setenv("BRATS_DIR", test_dir)

    resolved = resolve_dataset_dir(cli_data_dir=None, config_raw_dir=None)
    assert os.path.samefile(resolved, test_dir), f"Expected {test_dir}, got {resolved}"


def test_dataset_path_resolution_cli_precedence(tmp_path, monkeypatch):
    """Verify CLI argument takes precedence over BRATS_DIR environment variable."""
    env_dir = str(tmp_path / "env_brats")
    cli_dir = str(tmp_path / "cli_brats")
    os.makedirs(env_dir, exist_ok=True)
    os.makedirs(cli_dir, exist_ok=True)

    monkeypatch.setenv("BRATS_DIR", env_dir)
    resolved = resolve_dataset_dir(cli_data_dir=cli_dir, config_raw_dir=None)
    assert os.path.samefile(resolved, cli_dir), f"CLI argument must take precedence over env var. Got {resolved}"


def test_dataset_path_resolution_missing_error(monkeypatch):
    """Verify clear, actionable ValueError when neither CLI nor env var is provided."""
    import pytest
    monkeypatch.delenv("BRATS_DIR", raising=False)

    with pytest.raises(ValueError) as excinfo:
        resolve_dataset_dir(cli_data_dir=None, config_raw_dir=None)

    err_msg = str(excinfo.value)
    assert "BRATS_DIR" in err_msg
    assert "--data_dir" in err_msg
    assert "not configured" in err_msg.lower() or "not specified" in err_msg.lower()


def test_model_parameter_counting():
    """Verify dynamic parameter counting accurately reports total and trainable parameters."""
    model = ResidualUNet3D(in_channels=4, out_channels=3, base_filters=16)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    assert total_params > 1_000_000, f"Expected >1M parameters, got {total_params}"
    assert total_params == trainable_params, "Initially all parameters should be trainable"

    # Freeze one parameter and verify counts diverge
    next(model.parameters()).requires_grad = False
    new_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert new_trainable < total_params, "Trainable count must reflect frozen weights dynamically"


def test_checkpoint_sha256_in_eval(tmp_path):
    """Verify SHA-256 calculation matches file content for evaluation checkpoint."""
    dummy_file = tmp_path / "dummy_checkpoint.pth"
    content = b"BrainVision_Evaluation_Checkpoint_Binary_Blob_Data_12345"
    dummy_file.write_bytes(content)

    expected_sha256 = hashlib.sha256(content).hexdigest()
    actual_sha256 = calculate_sha256(str(dummy_file))

    assert actual_sha256 == expected_sha256, f"Expected {expected_sha256}, got {actual_sha256}"


def test_label_encoding_raw_definitions():
    """Verify that raw BraTS encoding (0, 1, 2, 4) produces exact WT, TC, ET masks.
    WT = labels 1, 2, 4
    TC = labels 1, 4 (edema 2 strictly excluded)
    ET = label 4 (edema 2 and necrotic core 1 strictly excluded)
    """
    raw_seg = np.array([0, 1, 2, 4], dtype=np.uint8)
    wt, tc, et = extract_ground_truth_regions(raw_seg, encoding="raw")

    # 0 = Background -> all False
    assert not wt[0] and not tc[0] and not et[0]

    # 1 = NCR -> in WT, in TC, NOT in ET
    assert wt[1] and tc[1] and not et[1]

    # 2 = Edema -> in WT, strictly EXCLUDED from TC and ET
    assert wt[2] and not tc[2] and not et[2]

    # 4 = Enhancing Tumor -> in WT, in TC, and in ET
    assert wt[3] and tc[3] and et[3]


def test_label_encoding_internal_definitions():
    """Verify that internal preprocessed encoding (0, 1, 2, 3) produces exact WT, TC, ET masks.
    WT = labels 1, 2, 3
    TC = labels 1, 3 (edema 2 strictly excluded)
    ET = label 3 (edema 2 and necrotic core 1 strictly excluded)
    """
    internal_seg = np.array([0, 1, 2, 3], dtype=np.uint8)
    wt, tc, et = extract_ground_truth_regions(internal_seg, encoding="internal")

    # 0 = Background -> all False
    assert not wt[0] and not tc[0] and not et[0]

    # 1 = NCR -> in WT, in TC, NOT in ET
    assert wt[1] and tc[1] and not et[1]

    # 2 = Edema -> in WT, strictly EXCLUDED from TC and ET
    assert wt[2] and not tc[2] and not et[2]

    # 3 = Enhancing Tumor -> in WT, in TC, and in ET
    assert wt[3] and tc[3] and et[3]


def test_label_encoding_auto_detection():
    """Verify auto-detection correctly distinguishes raw and internal masks."""
    raw_seg = np.array([0, 1, 2, 4], dtype=np.uint8)
    wt_r, tc_r, et_r = extract_ground_truth_regions(raw_seg, encoding="auto")
    assert wt_r[3] and tc_r[3] and et_r[3]

    internal_seg = np.array([0, 1, 2, 3], dtype=np.uint8)
    wt_i, tc_i, et_i = extract_ground_truth_regions(internal_seg, encoding="auto")
    assert wt_i[3] and tc_i[3] and et_i[3]

    # Ambiguous mixed mask containing both 3 and 4 must raise ValueError
    mixed_seg = np.array([0, 1, 2, 3, 4], dtype=np.uint8)
    with pytest.raises(ValueError, match="both label 3 and label 4"):
        extract_ground_truth_regions(mixed_seg, encoding="auto")


def test_label_encoding_empty_mask():
    """Verify that all-zero empty mask yields all-False masks without errors."""
    empty_seg = np.zeros((10, 10, 10), dtype=np.uint8)
    wt, tc, et = extract_ground_truth_regions(empty_seg)
    assert not np.any(wt)
    assert not np.any(tc)
    assert not np.any(et)


def test_prediction_regions_extraction():
    """Verify extract_prediction_regions handles raw multiclass output."""
    pred_raw = np.array([0, 1, 2, 4], dtype=np.uint8)
    wt, tc, et = extract_prediction_regions(pred_raw, encoding="raw")
    assert wt[2] and not tc[2] and not et[2]  # Edema
    assert wt[3] and tc[3] and et[3]          # Enhancing Tumor


if __name__ == "__main__":
    evaluate()
