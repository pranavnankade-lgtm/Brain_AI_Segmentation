#!/usr/bin/env python3
"""
BrainVision 3D - BraTS 2020 Data Preprocessing Pipeline
Part of Phase 1: Data Pipeline

Operations per patient:
1. Load 4 modalities (FLAIR, T1, T1ce, T2) + Ground Truth Seg (.nii / .nii.gz).
2. Compute 3D bounding box over non-zero brain voxels & crop empty background.
3. Z-score intensity normalize each modality over non-zero brain voxels only.
4. Remap BraTS labels: 0=Background, 1=NCR, 2=ED, 4=ET -> Internal: 0, 1, 2, 3.
5. Save compressed .npz archive to backend/data/processed/.
6. Generate patient-level 80/20 train/val split (never split by slice) -> backend/data/split.json.
7. Print comprehensive dataset statistics (patient counts, label voxel distribution, class imbalance).
"""

import os
import re
import sys
import glob
import json
import random
import logging
import argparse
from typing import Dict, List, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor

import yaml
import numpy as np
import nibabel as nib
from tqdm import tqdm

try:
    from backend.dataset import resolve_dataset_dir
except ImportError:
    from dataset import resolve_dataset_dir


def setup_logger(log_file: str) -> logging.Logger:
    """Configure file and console logging."""
    os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
    logger = logging.getLogger("prepare_data")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    # File handler
    fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh_formatter = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s")
    fh.setFormatter(fh_formatter)
    logger.addHandler(fh)

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch_formatter = logging.Formatter("%(message)s")
    ch.setFormatter(ch_formatter)
    logger.addHandler(ch)

    return logger


def find_modality_file(patient_dir: str, modality: str) -> Optional[str]:
    """
    Find specific modality file in patient folder using exact regex bounds.
    Prevents '_t1ce' from matching '_t1'.
    """
    files = os.listdir(patient_dir)
    mod_lower = modality.lower()

    if mod_lower == "t1ce":
        pattern = re.compile(r".*(?:_t1ce|_t1-ce|_t1_ce|_t1c)\.nii(?:\.gz)?$", re.IGNORECASE)
    elif mod_lower == "t1":
        pattern = re.compile(r".*_t1\.nii(?:\.gz)?$", re.IGNORECASE)
    elif mod_lower == "t2":
        pattern = re.compile(r".*_t2\.nii(?:\.gz)?$", re.IGNORECASE)
    elif mod_lower == "flair":
        pattern = re.compile(r".*_flair\.nii(?:\.gz)?$", re.IGNORECASE)
    elif mod_lower == "seg":
        pattern = re.compile(r".*_(?:seg|mask|segm)\.nii(?:\.gz)?$", re.IGNORECASE)
    else:
        pattern = re.compile(rf".*_{mod_lower}\.nii(?:\.gz)?$", re.IGNORECASE)

    for f in files:
        if pattern.match(f):
            return os.path.join(patient_dir, f)
    return None


def normalize_nonzero_voxels(volume: np.ndarray) -> np.ndarray:
    """
    Z-score intensity normalization over non-zero brain voxels only.
    Background zero voxels remain zero.
    """
    out = np.zeros_like(volume, dtype=np.float32)
    brain_mask = volume > 0
    if np.any(brain_mask):
        mean = float(np.mean(volume[brain_mask]))
        std = float(np.std(volume[brain_mask]))
        if std > 1e-6:
            out[brain_mask] = (volume[brain_mask] - mean) / std
        else:
            out[brain_mask] = volume[brain_mask] - mean
    return out


def remap_seg_labels(seg: np.ndarray) -> np.ndarray:
    """
    Remap official BraTS 2020 labels:
      0: Background -> 0
      1: Necrotic Core (NCR) -> 1
      2: Peritumoral Edema (ED) -> 2
      4: Enhancing Tumor (ET) -> 3
    Output internal labels: 0, 1, 2, 3.
    """
    remapped = np.zeros_like(seg, dtype=np.uint8)
    remapped[seg == 1] = 1
    remapped[seg == 2] = 2
    remapped[seg == 4] = 3
    return remapped


def compute_brain_bbox(
    mods: List[np.ndarray],
    seg: Optional[np.ndarray] = None,
    margin: int = 4,
    min_spatial_size: int = 96
) -> Tuple[int, int, int, int, int, int]:
    """
    Compute 3D bounding box enclosing non-zero brain voxels across all modalities.
    Expands box to at least min_spatial_size along each dimension if needed.
    """
    brain_mask = np.zeros_like(mods[0], dtype=bool)
    for m in mods:
        brain_mask |= (m > 0)
    if seg is not None:
        brain_mask |= (seg > 0)

    coords = np.argwhere(brain_mask)
    nx, ny, nz = brain_mask.shape

    if coords.size == 0:
        return 0, nx, 0, ny, 0, nz

    min_x, min_y, min_z = coords.min(axis=0)
    max_x, max_y, max_z = coords.max(axis=0) + 1

    # Apply margin
    min_x = max(0, min_x - margin)
    min_y = max(0, min_y - margin)
    min_z = max(0, min_z - margin)
    max_x = min(nx, max_x + margin)
    max_y = min(ny, max_y + margin)
    max_z = min(nz, max_z + margin)

    # Ensure bounding box is at least min_spatial_size along each axis
    for axis, (min_v, max_v, max_bound) in enumerate([
        (min_x, max_x, nx),
        (min_y, max_y, ny),
        (min_z, max_z, nz)
    ]):
        size = max_v - min_v
        if size < min_spatial_size:
            diff = min_spatial_size - size
            pad_left = diff // 2
            pad_right = diff - pad_left
            new_min = max(0, min_v - pad_left)
            new_max = min(max_bound, max_v + pad_right)
            # Rebalance if hitting boundary
            if new_min == 0:
                new_max = min(max_bound, min_spatial_size)
            if new_max == max_bound:
                new_min = max(0, max_bound - min_spatial_size)

            if axis == 0:
                min_x, max_x = new_min, new_max
            elif axis == 1:
                min_y, max_y = new_min, new_max
            else:
                min_z, max_z = new_min, new_max

    return int(min_x), int(max_x), int(min_y), int(max_y), int(min_z), int(max_z)


def process_single_patient(
    patient_dir: str,
    output_path: str,
    modalities: List[str],
    logger: logging.Logger
) -> Optional[Dict]:
    """
    Process one patient volume: load, crop, normalize, remap labels, and save as .npz.
    Returns voxel count stats if successful, None if skipped or corrupted.
    """
    pid = os.path.basename(patient_dir)

    # 1. Locate all 4 modalities and segmentation mask
    mod_paths = {}
    for mod in modalities:
        fpath = find_modality_file(patient_dir, mod)
        if not fpath:
            logger.warning(f"[{pid}] Missing modality '{mod}'. Skipping patient.")
            return None
        mod_paths[mod] = fpath

    seg_path = find_modality_file(patient_dir, "seg")
    if not seg_path:
        logger.warning(f"[{pid}] Missing ground truth segmentation ('_seg.nii'). Skipping patient.")
        return None

    # 2. Load NIfTI volumes
    try:
        loaded_mods = []
        affine = None
        for mod in modalities:
            img = nib.load(mod_paths[mod])
            arr = img.get_fdata(dtype=np.float32)
            if affine is None:
                affine = img.affine
            loaded_mods.append(arr)

        seg_img = nib.load(seg_path)
        seg_arr = np.asanyarray(seg_img.dataobj).astype(np.float32)

    except Exception as err:
        logger.error(f"[{pid}] Corrupted NIfTI file or read error: {err}. Skipping.")
        return None

    # Verify identical dimensions
    shape = loaded_mods[0].shape
    for idx, mod in enumerate(modalities[1:], start=1):
        if loaded_mods[idx].shape != shape:
            logger.error(f"[{pid}] Dimension mismatch: {modalities[idx]} shape {loaded_mods[idx].shape} != {shape}. Skipping.")
            return None
    if seg_arr.shape != shape:
        logger.error(f"[{pid}] Dimension mismatch: seg shape {seg_arr.shape} != {shape}. Skipping.")
        return None

    # 3. Crop empty background
    min_x, max_x, min_y, max_y, min_z, max_z = compute_brain_bbox(loaded_mods, seg_arr)

    cropped_mods = [m[min_x:max_x, min_y:max_y, min_z:max_z] for m in loaded_mods]
    cropped_seg = seg_arr[min_x:max_x, min_y:max_y, min_z:max_z]

    # 4. Z-score normalize non-zero voxels per modality
    normed_mods = [normalize_nonzero_voxels(m) for m in cropped_mods]
    image_4ch = np.stack(normed_mods, axis=0).astype(np.float32)  # Shape: (4, X, Y, Z)

    # 5. Remap labels (0, 1, 2, 4 -> 0, 1, 2, 3)
    remapped_seg = remap_seg_labels(cropped_seg)

    # 6. Save compressed .npz archive
    bbox = np.array([min_x, max_x, min_y, max_y, min_z, max_z], dtype=np.int32)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    np.savez_compressed(
        output_path,
        image=image_4ch,
        seg=remapped_seg,
        patient_id=pid,
        affine=affine,
        bbox=bbox
    )

    # 7. Compute voxel statistics for this patient
    total_voxels = remapped_seg.size
    count_0 = int(np.sum(remapped_seg == 0))
    count_1 = int(np.sum(remapped_seg == 1))  # NCR
    count_2 = int(np.sum(remapped_seg == 2))  # ED
    count_3 = int(np.sum(remapped_seg == 3))  # ET (remapped from 4)

    return {
        "patient_id": pid,
        "raw_shape": list(shape),
        "cropped_shape": list(image_4ch.shape[1:]),
        "total_voxels": total_voxels,
        "label_counts": {
            0: count_0,
            1: count_1,
            2: count_2,
            3: count_3
        }
    }


def create_patient_split(
    patient_ids: List[str],
    val_split: float = 0.2,
    seed: int = 42,
    split_file: str = "backend/data/split.json"
) -> Dict:
    """
    Generate deterministic patient-level 80/20 train/validation split.
    Guarantees: Never splits by slice. Patient volumes remain strictly separate.
    """
    sorted_pids = sorted(patient_ids)
    rng = random.Random(seed)
    shuffled = sorted_pids.copy()
    rng.shuffle(shuffled)

    val_count = max(1, int(len(shuffled) * val_split))
    val_pids = sorted(shuffled[:val_count])
    train_pids = sorted(shuffled[val_count:])

    split_data = {
        "random_seed": seed,
        "val_split": val_split,
        "total_patients": len(sorted_pids),
        "train_count": len(train_pids),
        "val_count": len(val_pids),
        "train": train_pids,
        "val": val_pids
    }

    os.makedirs(os.path.dirname(os.path.abspath(split_file)), exist_ok=True)
    with open(split_file, "w", encoding="utf-8") as f:
        json.dump(split_data, f, indent=2)

    return split_data


def print_dataset_statistics(stats: List[Dict], split_data: Dict):
    """Print comprehensive dataset statistics and class imbalance ratios."""
    total_patients = len(stats)
    total_voxels = sum(s["total_voxels"] for s in stats)

    total_bg = sum(s["label_counts"][0] for s in stats)
    total_ncr = sum(s["label_counts"][1] for s in stats)
    total_ed = sum(s["label_counts"][2] for s in stats)
    total_et = sum(s["label_counts"][3] for s in stats)

    total_wt = total_ncr + total_ed + total_et  # Whole Tumor
    total_tc = total_ncr + total_et             # Tumor Core

    print("\n" + "=" * 68)
    print("           BraTS 2020 Dataset Summary & Statistics")
    print("=" * 68)
    print(f"Total Processed Patients : {total_patients}")
    print(f"Train / Validation Split : {split_data['train_count']} Train ({100*(1-split_data['val_split']):.0f}%) | {split_data['val_count']} Val ({100*split_data['val_split']:.0f}%)")
    print(f"Fixed Random Seed        : {split_data['random_seed']} (Patient-level partition)")
    print("-" * 68)
    print("Cropped Voxel Distribution Across Processed Dataset:")
    print(f"  Total Cropped Voxels   : {total_voxels:>14,}")
    print(f"  Background / Normal (0): {total_bg:>14,} ({total_bg/total_voxels*100:6.2f}%)")
    print(f"  Necrotic Core (NCR, 1) : {total_ncr:>14,} ({total_ncr/total_voxels*100:6.2f}%)")
    print(f"  Peritumoral Edema(ED,2): {total_ed:>14,} ({total_ed/total_voxels*100:6.2f}%)")
    print(f"  Enhancing Tumor (ET, 3): {total_et:>14,} ({total_et/total_voxels*100:6.2f}%)")
    print("-" * 68)
    print("Clinical Target Sub-regions (BraTS Benchmark Standard):")
    print(f"  Whole Tumor (WT: 1+2+3): {total_wt:>14,} ({total_wt/total_voxels*100:6.2f}%)")
    print(f"  Tumor Core  (TC: 1+3)  : {total_tc:>14,} ({total_tc/total_voxels*100:6.2f}%)")
    print(f"  Enhancing   (ET: 3)    : {total_et:>14,} ({total_et/total_voxels*100:6.2f}%)")
    print("-" * 68)
    print("Class Imbalance Analysis:")
    if total_wt > 0:
        print(f"  Background : Whole Tumor Imbalance Ratio : {total_bg / total_wt:.1f} : 1")
    if total_et > 0:
        print(f"  Whole Tumor : Enhancing Tumor Ratio      : {total_wt / total_et:.1f} : 1")
    if total_ncr > 0:
        print(f"  Tumor Core : Necrotic Core Ratio         : {total_tc / total_ncr:.1f} : 1")
    print("=" * 68 + "\n")


def run_preprocessing(
    config_path: str = "backend/config.yaml",
    max_patients: Optional[int] = None,
    force: bool = False,
    num_workers: int = 4,
    data_dir: Optional[str] = None
):
    """Main preprocessing execution function."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg.get("data", {})
    raw_dir = resolve_dataset_dir(cli_data_dir=data_dir, config_raw_dir=data_cfg.get("raw_dir"))
    processed_dir = data_cfg.get("processed_dir", "backend/data/processed")
    split_file = data_cfg.get("split_file", "backend/data/split.json")
    modalities = data_cfg.get("modalities", ["flair", "t1", "t1ce", "t2"])
    val_split = data_cfg.get("val_split", 0.2)
    seed = data_cfg.get("random_seed", 42)

    log_file = os.path.join(os.path.dirname(split_file), "prepare_data.log")
    logger = setup_logger(log_file)

    logger.info("=" * 60)
    logger.info(" Starting BraTS 2020 Data Preprocessing Pipeline")
    logger.info(f" Raw Directory       : {raw_dir}")
    logger.info(f" Processed Directory : {processed_dir}")
    logger.info(f" Split File Target   : {split_file}")
    logger.info(f" Worker Threads      : {num_workers}")
    logger.info("=" * 60)

    if not os.path.exists(raw_dir):
        logger.error(f"Raw data directory '{raw_dir}' does not exist.")
        sys.exit(1)

    # Scan patient folders
    patient_folders = [
        os.path.join(raw_dir, entry)
        for entry in sorted(os.listdir(raw_dir))
        if os.path.isdir(os.path.join(raw_dir, entry)) and not entry.startswith(".")
    ]

    if max_patients is not None and max_patients > 0:
        patient_folders = patient_folders[:max_patients]
        logger.info(f"Processing limit applied: first {max_patients} patients.")

    logger.info(f"Found {len(patient_folders)} candidate patient folders.")

    all_stats = []
    successful_pids = []

    def process_task(patient_dir: str) -> Optional[Dict]:
        pid = os.path.basename(patient_dir)
        out_npz = os.path.join(processed_dir, f"{pid}.npz")

        # Skip already processed if not force
        if not force and os.path.exists(out_npz):
            try:
                npz = np.load(out_npz)
                seg = npz["seg"]
                return {
                    "patient_id": pid,
                    "total_voxels": int(seg.size),
                    "label_counts": {
                        0: int(np.sum(seg == 0)),
                        1: int(np.sum(seg == 1)),
                        2: int(np.sum(seg == 2)),
                        3: int(np.sum(seg == 3))
                    }
                }
            except Exception:
                pass  # Re-process if file was corrupted

        return process_single_patient(patient_dir, out_npz, modalities, logger)

    if num_workers > 1:
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            for stat in tqdm(executor.map(process_task, patient_folders), total=len(patient_folders), desc="Preprocessing Patients", unit="patient"):
                if stat is not None:
                    all_stats.append(stat)
                    successful_pids.append(stat["patient_id"])
    else:
        for patient_dir in tqdm(patient_folders, desc="Preprocessing Patients", unit="patient"):
            stat = process_task(patient_dir)
            if stat is not None:
                all_stats.append(stat)
                successful_pids.append(stat["patient_id"])

    logger.info(f"Successfully processed {len(successful_pids)} / {len(patient_folders)} patients.")

    if len(successful_pids) == 0:
        logger.error("No patients were successfully processed.")
        sys.exit(1)

    # Generate patient-level 80/20 train/val split
    split_data = create_patient_split(successful_pids, val_split=val_split, seed=seed, split_file=split_file)
    logger.info(f"Saved patient-level split to '{split_file}': {split_data['train_count']} train, {split_data['val_count']} val.")

    # Print statistics
    print_dataset_statistics(all_stats, split_data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BraTS 2020 Data Preprocessing Pipeline")
    parser.add_argument("--config", type=str, default="backend/config.yaml", help="Path to config.yaml")
    parser.add_argument("--data_dir", type=str, default=None, help="Path to raw BraTS dataset directory (overrides BRATS_DIR env var)")
    parser.add_argument("--max_patients", type=int, default=None, help="Process up to N patients (for testing)")
    parser.add_argument("--force", action="store_true", help="Force re-processing of already processed .npz files")
    parser.add_argument("--num_workers", type=int, default=4, help="Number of worker threads (default: 4)")
    args = parser.parse_args()

    run_preprocessing(
        config_path=args.config,
        max_patients=args.max_patients,
        force=args.force,
        num_workers=args.num_workers,
        data_dir=args.data_dir
    )
