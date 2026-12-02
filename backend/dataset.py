#!/usr/bin/env python3
"""
BrainVision 3D - BraTS 2020 Medical Dataset & MONAI Data Pipeline
Part of Phase 1: Data Pipeline
Optimized for NVIDIA RTX 3050 (6 GB VRAM) on Windows

Key Features:
1. Lazy loading of preprocessed .npz files (under 500 MB RAM overhead).
2. Random 3D patch crops (default 96^3, configurable to 128^3).
3. Foreground-biased oversampling (pos_sample_ratio=0.67: 2:1 tumor:normal ratio).
4. Light 3D augmentations: random flips across all 3 spatial axes, intensity shift/scale.
5. Conversion from internal labels (0, 1, 2, 3) to 3 clinical target region channels:
   - WT (Whole Tumor): labels 1, 2, 3 (Necrotic Core + Edema + Enhancing Tumor)
   - TC (Tumor Core):  labels 1, 3    (Necrotic Core + Enhancing Tumor)
   - ET (Enhancing):   label 3         (Enhancing Tumor, remapped from raw 4)
6. Reconstruction helper: converting 3 region channels back to official BraTS raw labels (0, 1, 2, 4).
7. Windows-safe multiprocessing (num_workers=0).
"""

import os
import json
from typing import Dict, List, Tuple, Optional, Union

import yaml
import numpy as np
import torch
from torch.utils.data import Dataset

import monai
import nibabel as nib
from monai.transforms import (
    Compose,
    SpatialPadd,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandShiftIntensityd,
    RandScaleIntensityd,
    RandAffined,
    Rand3DElasticd,
    RandGaussianNoised,
    RandAdjustContrastd,
    RandBiasFieldd,
    EnsureTyped,
    MapTransform
)
from monai.data import DataLoader, list_data_collate


def resolve_dataset_dir(
    cli_data_dir: Optional[str] = None,
    config_raw_dir: Optional[str] = None
) -> str:
    """
    Resolve the BraTS raw dataset directory according to precedence:
      1. Explicit CLI argument (--data_dir)
      2. Environment variable (BRATS_DIR)
      3. Config entry (if specified, non-empty, and not null)

    Raises a clear, actionable ValueError if neither environment variable nor CLI argument is supplied.
    Raises FileNotFoundError if the resolved path does not exist on disk.
    """
    data_dir = None

    # 1. CLI argument takes highest precedence
    if cli_data_dir is not None and str(cli_data_dir).strip():
        data_dir = str(cli_data_dir).strip()
    # 2. BRATS_DIR environment variable
    elif os.environ.get("BRATS_DIR", "").strip():
        data_dir = os.environ.get("BRATS_DIR").strip()
    # 3. Config fallback if specified and non-empty
    elif config_raw_dir is not None and str(config_raw_dir).strip():
        data_dir = str(config_raw_dir).strip()

    if not data_dir:
        raise ValueError(
            "BraTS dataset directory not configured. Please supply the dataset path using the "
            "--data_dir command-line argument or by setting the BRATS_DIR environment variable "
            "(e.g. export BRATS_DIR=/path/to/BraTS2020 or set BRATS_DIR=C:\\path\\to\\BraTS2020)."
        )

    resolved_path = os.path.abspath(data_dir)
    if not os.path.exists(resolved_path):
        raise FileNotFoundError(
            f"Specified BraTS dataset directory does not exist: '{resolved_path}'. "
            "Please verify the path passed via --data_dir or BRATS_DIR."
        )

    return resolved_path


def raw_to_model_labels(seg: np.ndarray) -> np.ndarray:
    """Map BraTS raw labels (0, 1, 2, 4) to contiguous model indices (0, 1, 2, 3)."""
    out = np.zeros_like(seg, dtype=np.int64)
    out[seg == 1] = 1
    out[seg == 2] = 2
    out[seg == 4] = 3
    return out


def model_to_raw_labels(seg: np.ndarray) -> np.ndarray:
    """Map model predicted indices (0, 1, 2, 3) back to official BraTS raw labels (0, 1, 2, 4)."""
    out = np.zeros_like(seg, dtype=np.uint8)
    out[seg == 1] = 1
    out[seg == 2] = 2
    out[seg == 3] = 4
    return out


def normalize_intensity(volume: np.ndarray) -> np.ndarray:
    """Z-score intensity normalization on non-zero brain voxels."""
    out = np.zeros_like(volume, dtype=np.float32)
    mask = volume > 0
    if np.any(mask):
        mean = float(np.mean(volume[mask]))
        std = float(np.std(volume[mask]))
        if std > 1e-6:
            out[mask] = (volume[mask] - mean) / std
        else:
            out[mask] = volume[mask] - mean
    return out


def extract_brain_bbox(volume_4ch: np.ndarray, margin: int = 5) -> Tuple[slice, slice, slice]:
    """Compute minimal 3D bounding box enclosing the brain."""
    mask = np.any(volume_4ch > 0, axis=0)
    coords = np.argwhere(mask)
    if coords.size == 0:
        return slice(None), slice(None), slice(None)

    d_min, h_min, w_min = coords.min(axis=0)
    d_max, h_max, w_max = coords.max(axis=0) + 1

    D, H, W = mask.shape
    d_min = max(0, d_min - margin)
    h_min = max(0, h_min - margin)
    w_min = max(0, w_min - margin)

    d_max = min(D, d_max + margin)
    h_max = min(H, h_max + margin)
    w_max = min(W, w_max + margin)

    return slice(d_min, d_max), slice(h_min, h_max), slice(w_min, w_max)


def generate_synthetic_case(
    output_dir: str,
    subject_id: str = "BraTS20_Synthetic_001",
    shape: Tuple[int, int, int] = (240, 240, 155)
) -> str:
    """Generate realistic synthetic BraTS 2020 multi-modal volume and ground-truth segmentation."""
    os.makedirs(output_dir, exist_ok=True)
    subj_folder = os.path.join(output_dir, subject_id)
    os.makedirs(subj_folder, exist_ok=True)

    nx, ny, nz = shape
    x = np.linspace(-1, 1, nx, dtype=np.float32)[:, None, None]
    y = np.linspace(-1, 1, ny, dtype=np.float32)[None, :, None]
    z = np.linspace(-1, 1, nz, dtype=np.float32)[None, None, :]

    r_brain = (x / 0.8)**2 + (y / 0.88)**2 + (z / 0.75)**2
    brain_mask = r_brain <= 1.0

    parenchyma = np.where(brain_mask, 100.0 + 30.0 * np.sin(x * 5) * np.cos(y * 5), 0.0).astype(np.float32)

    r_vent = (np.abs(x) / 0.15)**2 + ((y + 0.05) / 0.35)**2 + (z / 0.3)**2
    vent_mask = brain_mask & (r_vent <= 1.0) & (np.abs(x) > 0.02)

    lx, ly, lz = 0.28, 0.15, 0.20
    lr_x, lr_y, lr_z = 0.18, 0.15, 0.16
    r_tumor = ((x - lx) / lr_x)**2 + ((y - ly) / lr_y)**2 + ((z - lz) / lr_z)**2

    seg = np.zeros(shape, dtype=np.uint8)
    seg[brain_mask & (r_tumor <= 1.0)] = 2        # Edema (ED = 2)
    seg[brain_mask & (r_tumor < 0.65)] = 4        # Enhancing Tumor (ET = 4)
    seg[brain_mask & (r_tumor < 0.30)] = 1        # Necrotic Core (NCR = 1)

    t1 = parenchyma.copy()
    t1[vent_mask] = 20.0
    t1[seg == 1] = 30.0
    t1[seg == 2] = 70.0
    t1[seg == 4] = 95.0

    t1ce = t1.copy()
    t1ce[seg == 4] = 220.0

    t2 = parenchyma * 0.8
    t2[vent_mask] = 240.0
    t2[seg == 2] = 210.0
    t2[seg == 1] = 160.0
    t2[seg == 4] = 140.0

    flair = parenchyma * 0.85
    flair[vent_mask] = 15.0
    flair[seg == 2] = 230.0
    flair[seg == 4] = 180.0
    flair[seg == 1] = 120.0

    affine = np.diag([1.0, 1.0, 1.0, 1.0])

    files = {
        f"{subject_id}_t1.nii.gz": t1,
        f"{subject_id}_t1ce.nii.gz": t1ce,
        f"{subject_id}_t2.nii.gz": t2,
        f"{subject_id}_flair.nii.gz": flair,
        f"{subject_id}_seg.nii.gz": seg
    }

    for fname, arr in files.items():
        fpath = os.path.join(subj_folder, fname)
        img = nib.Nifti1Image(arr, affine)
        nib.save(img, fpath)

    return subj_folder


class ConvertToBraTSTargetsd(MapTransform):
    """
    MONAI MapTransform to convert segmentation mask into 3 binary region channels:
      Channel 0: WT (Whole Tumor) -> labels 1, 2, 3
      Channel 1: TC (Tumor Core)  -> labels 1, 3
      Channel 2: ET (Enhancing)   -> label 3
    Input seg shape: (1, D, H, W) or (D, H, W)
    Output target shape: (3, D, H, W) float32
    """
    def __init__(self, keys: Union[str, List[str]] = "seg", target_key: str = "target"):
        super().__init__(keys)
        self.target_key = target_key

    def __call__(self, data: Dict) -> Dict:
        d = dict(data)
        for key in self.keys:
            seg = d[key]
            if isinstance(seg, torch.Tensor):
                s = seg.squeeze(0) if seg.ndim == 4 else seg
                wt = (s >= 1).to(torch.float32)
                tc = ((s == 1) | (s == 3)).to(torch.float32)
                et = (s == 3).to(torch.float32)
                target = torch.stack([wt, tc, et], dim=0)
            else:
                s = np.squeeze(seg, axis=0) if seg.ndim == 4 else seg
                wt = (s >= 1).astype(np.float32)
                tc = ((s == 1) | (s == 3)).astype(np.float32)
                et = (s == 3).astype(np.float32)
                target = np.stack([wt, tc, et], axis=0)

            d[self.target_key] = target
        return d


def region_to_multiclass_mask(
    pred_3ch: Union[torch.Tensor, np.ndarray],
    threshold: float = 0.5
) -> np.ndarray:
    r"""
    Invert model predicted 3-region channels back to official BraTS raw labels:
      WT (Whole Tumor) : channel 0
      TC (Tumor Core)  : channel 1
      ET (Enhancing)   : channel 2

    Standard BraTS Hierarchy:
      - 0: Background
      - 2: Peritumoral Edema (WT \ TC)
      - 1: Necrotic & Non-Enhancing Core (TC \ ET)
      - 4: Enhancing Tumor (ET)

    Args:
        pred_3ch: Tensor or ndarray of shape (3, D, H, W) with probabilities or logits.
        threshold: Binarization threshold (default: 0.5)

    Returns:
        Multi-class segmentation mask of shape (D, H, W) with values in {0, 1, 2, 4}.
    """
    if isinstance(pred_3ch, torch.Tensor):
        pred_3ch = pred_3ch.detach().cpu().numpy()

    if pred_3ch.ndim != 4 or pred_3ch.shape[0] != 3:
        raise ValueError(f"Expected shape (3, D, H, W), got {pred_3ch.shape}")

    wt = pred_3ch[0] >= threshold
    tc = pred_3ch[1] >= threshold
    et = pred_3ch[2] >= threshold

    out = np.zeros(pred_3ch.shape[1:], dtype=np.uint8)
    # BraTS Hierarchical Assignment
    out[wt] = 2       # Whole Tumor area defaults to Edema (2)
    out[tc] = 1       # Tumor Core overrides to Necrotic Core (1)
    out[et] = 4       # Enhancing Tumor overrides to ET (4)

    return out


class BraTSDataset(Dataset):
    """
    Lazy-loading PyTorch Dataset for preprocessed BraTS .npz files.
    Conserves laptop memory by loading volumes from disk only on demand.

    Args:
        patient_ids: List of BraTS subject IDs (e.g. ['BraTS20_Training_001', ...])
        processed_dir: Directory containing <patient_id>.npz files
        transform: MONAI transformation pipeline to apply to volume dict
    """
    def __init__(
        self,
        patient_ids: List[str],
        processed_dir: str = "backend/data/processed",
        transform: Optional[Compose] = None
    ):
        super().__init__()
        self.patient_ids = sorted(patient_ids)
        self.processed_dir = processed_dir
        self.transform = transform

        # Validate that corresponding files exist
        self.valid_ids = []
        for pid in self.patient_ids:
            fpath = os.path.join(self.processed_dir, f"{pid}.npz")
            if os.path.exists(fpath):
                self.valid_ids.append(pid)

        if len(self.valid_ids) == 0:
            raise FileNotFoundError(
                f"No valid .npz files found in '{processed_dir}' for provided {len(patient_ids)} patient IDs. "
                "Run 'python backend/prepare_data.py' first."
            )

    def __len__(self) -> int:
        return len(self.valid_ids)

    def __getitem__(self, idx: int) -> Union[Dict, List[Dict]]:
        pid = self.valid_ids[idx]
        npz_path = os.path.join(self.processed_dir, f"{pid}.npz")

        with np.load(npz_path) as npz:
            image = npz["image"].astype(np.float32)         # Shape: (4, D, H, W)
            seg = npz["seg"][None, ...].astype(np.float32)  # Shape: (1, D, H, W)
            affine = npz["affine"] if "affine" in npz else np.eye(4)
            bbox = npz["bbox"] if "bbox" in npz else np.zeros(6, dtype=int)

        item = {
            "image": image,
            "seg": seg,
            "patient_id": pid,
            "affine": affine,
            "bbox": bbox
        }

        if self.transform is not None:
            item = self.transform(item)

        return item


def get_brats_transforms(
    patch_size: Tuple[int, int, int] = (64, 64, 64),
    is_training: bool = True,
    pos_sample_ratio: float = 0.67,
    num_samples: int = 1,
    aug_config: Optional[Dict] = None
) -> Compose:
    """
    Build MONAI Compose transforms pipeline for BraTS 2020.

    Epoch Length and Sampling Calculation:
    --------------------------------------
    When training on N_train patients with `crops_per_patient = K` (num_samples=K)
    and DataLoader batch_size B:
      - Each patient volume yields K 3D patches per epoch.
      - Total training samples drawn per epoch = N_train * K.
      - Number of DataLoader batches per epoch = ceil(N_train / B).
      - Effective batch size with gradient accumulation G = B * G.
      - Number of optimizer updates per epoch = ceil(ceil(N_train / B) / G).

    Augmentation Safety:
    --------------------
    Spatial transforms (RandAffined, Rand3DElasticd) use mode=["bilinear", "nearest"]
    so segmentation masks are nearest-neighbor interpolated, strictly preserving integer labels {0, 1, 2, 3}.
    Intensity transforms (noise, contrast, bias field) are applied strictly to 'image', never 'seg'.

    Args:
        patch_size: 3D patch dimensions (default: 64^3)
        is_training: If True, applies random foreground crops and augmentations
        pos_sample_ratio: Ratio for tumor-containing patch oversampling (0.67 = 2:1 ratio)
        num_samples: Number of patches extracted per volume (crops_per_patient)
        aug_config: Optional dictionary configuring probabilities for MONAI augmentations.

    Returns:
        MONAI Compose pipeline.
    """
    spatial_size = tuple(patch_size)

    if is_training:
        pos_weight = float(pos_sample_ratio)
        neg_weight = max(1e-4, 1.0 - pos_weight)

        transforms = [
            # 1. Pad spatial dimensions if smaller than patch size
            SpatialPadd(keys=["image", "seg"], spatial_size=spatial_size, mode="constant"),

            # 2. Random 3D patch crop biased towards foreground tumor voxels
            # Note: num_samples configures crops_per_patient
            RandCropByPosNegLabeld(
                keys=["image", "seg"],
                label_key="seg",
                spatial_size=spatial_size,
                pos=pos_weight,
                neg=neg_weight,
                num_samples=num_samples,
                image_key="image",
                image_threshold=0
            ),
        ]

        # Extract augmentation flags/probabilities
        cfg = aug_config or {}
        aug_enabled = cfg.get("enabled", True)

        if aug_enabled:
            # Spatial transforms: rotate +-15 degrees (~0.26 rad), scale 0.9 - 1.1
            p_affine = cfg.get("rand_affine_prob", 0.2)
            if p_affine > 0:
                transforms.append(
                    RandAffined(
                        keys=["image", "seg"],
                        prob=p_affine,
                        rotate_range=(0.26, 0.26, 0.26),
                        scale_range=(0.1, 0.1, 0.1),
                        mode=["bilinear", "nearest"],
                        padding_mode="border"
                    )
                )

            # 3D Elastic deformation: sigma 5-7, magnitude 50-150
            p_elastic = cfg.get("rand_elastic_prob", 0.0)
            if p_elastic > 0:
                transforms.append(
                    Rand3DElasticd(
                        keys=["image", "seg"],
                        prob=p_elastic,
                        sigma_range=(5, 7),
                        magnitude_range=(50, 150),
                        mode=["bilinear", "nearest"],
                        padding_mode="border"
                    )
                )

            # Random 3D Flips across all spatial axes
            p_flip = cfg.get("rand_flip_prob", 0.5)
            if p_flip > 0:
                transforms.extend([
                    RandFlipd(keys=["image", "seg"], prob=p_flip, spatial_axis=0),
                    RandFlipd(keys=["image", "seg"], prob=p_flip, spatial_axis=1),
                    RandFlipd(keys=["image", "seg"], prob=p_flip, spatial_axis=2),
                ])

            # Gaussian Noise (applied ONLY to image)
            p_noise = cfg.get("rand_noise_prob", 0.15)
            if p_noise > 0:
                transforms.append(RandGaussianNoised(keys=["image"], prob=p_noise, std=0.1))

            # Adjust Contrast / Gamma (applied ONLY to image)
            p_contrast = cfg.get("rand_contrast_prob", 0.15)
            if p_contrast > 0:
                transforms.append(RandAdjustContrastd(keys=["image"], prob=p_contrast, gamma=(0.7, 1.5)))

            # Bias Field (applied ONLY to image)
            p_bias = cfg.get("rand_bias_field_prob", 0.0)
            if p_bias > 0:
                transforms.append(RandBiasFieldd(keys=["image"], prob=p_bias))

            # Intensity shift & scale
            p_shift = cfg.get("rand_shift_prob", 0.5)
            if p_shift > 0:
                transforms.append(RandShiftIntensityd(keys=["image"], offsets=0.1, prob=p_shift))

            p_scale = cfg.get("rand_scale_prob", 0.5)
            if p_scale > 0:
                transforms.append(RandScaleIntensityd(keys=["image"], factors=0.1, prob=p_scale))

        # Convert segmentation mask to 3 binary region channels (WT, TC, ET)
        transforms.append(ConvertToBraTSTargetsd(keys=["seg"], target_key="target"))
        transforms.append(EnsureTyped(keys=["image", "target", "seg"], dtype=torch.float32))

    else:
        # Validation / Evaluation Pipeline: strictly deterministic (no random cropping, no augmentations)
        transforms = [
            SpatialPadd(keys=["image", "seg"], spatial_size=spatial_size, mode="constant"),
            ConvertToBraTSTargetsd(keys=["seg"], target_key="target"),
            EnsureTyped(keys=["image", "target", "seg"], dtype=torch.float32)
        ]

    return Compose(transforms)


def get_brats_dataloaders(
    config_path: str = "backend/config.yaml",
    data_dir: Optional[str] = None
) -> Tuple[DataLoader, DataLoader]:
    """
    Factory function to construct training and validation PyTorch DataLoaders.

    Args:
        config_path: Path to backend/config.yaml
        data_dir: Optional override for raw dataset directory

    Returns:
        Tuple of (train_loader, val_loader)
    """
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg.get("data", {})
    # If data_dir or BRATS_DIR is provided, it can be resolved/validated
    if data_dir or os.environ.get("BRATS_DIR"):
        try:
            resolve_dataset_dir(cli_data_dir=data_dir, config_raw_dir=data_cfg.get("raw_dir"))
        except (ValueError, FileNotFoundError):
            pass
    train_cfg = cfg.get("training", {})

    processed_dir = data_cfg.get("processed_dir", "backend/data/processed")
    split_file = data_cfg.get("split_file", "backend/data/split.json")

    patch_size = tuple(train_cfg.get("patch_size", [64, 64, 64]))
    batch_size = train_cfg.get("batch_size", 1)
    num_workers = train_cfg.get("num_workers", 0)  # 0 recommended on Windows
    pos_sample_ratio = train_cfg.get("pos_sample_ratio", 0.67)
    crops_per_patient = train_cfg.get("crops_per_patient", 4)
    aug_config = train_cfg.get("augmentation", None)

    if not os.path.exists(split_file):
        raise FileNotFoundError(
            f"Split file '{split_file}' not found. Run 'python backend/prepare_data.py' first."
        )

    with open(split_file, "r", encoding="utf-8") as f:
        split_data = json.load(f)

    train_pids = split_data.get("train", [])
    val_pids = split_data.get("val", [])

    train_transforms = get_brats_transforms(
        patch_size=patch_size,
        is_training=True,
        pos_sample_ratio=pos_sample_ratio,
        num_samples=crops_per_patient,
        aug_config=aug_config
    )
    val_transforms = get_brats_transforms(
        patch_size=patch_size,
        is_training=False
    )

    train_ds = BraTSDataset(patient_ids=train_pids, processed_dir=processed_dir, transform=train_transforms)
    val_ds = BraTSDataset(patient_ids=val_pids, processed_dir=processed_dir, transform=val_transforms)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=list_data_collate,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=list_data_collate,
        pin_memory=torch.cuda.is_available()
    )

    return train_loader, val_loader


if __name__ == "__main__":
    print("=" * 60)
    print(" BrainVision 3D - BraTS 2020 MONAI DataLoader Self-Test")
    print("=" * 60)

    config_file = "backend/config.yaml"
    try:
        train_loader, val_loader = get_brats_dataloaders(config_file)
        print(f"Train batches: {len(train_loader)} | Val volumes: {len(val_loader)}")

        # Fetch one training batch
        batch = next(iter(train_loader))
        img = batch["image"]
        target = batch["target"]
        seg = batch["seg"]
        pid = batch["patient_id"]

        print(f"Batch Loaded for Subject: {pid}")
        print(f"  Input  Image  Shape : {tuple(img.shape)} (dtype: {img.dtype})")
        print(f"  Target Regions Shape: {tuple(target.shape)} (dtype: {target.dtype})")
        print(f"  Single Seg Mask Shape: {tuple(seg.shape)} (dtype: {seg.dtype})")

        wt_voxels = int(torch.sum(target[0, 0]))
        tc_voxels = int(torch.sum(target[0, 1]))
        et_voxels = int(torch.sum(target[0, 2]))

        print(f"  Sampled Patch Target Voxel Counts:")
        print(f"    - Whole Tumor (WT: 1+2+3): {wt_voxels:,} voxels")
        print(f"    - Tumor Core  (TC: 1+3)  : {tc_voxels:,} voxels")
        print(f"    - Enhancing   (ET: 3)    : {et_voxels:,} voxels")

        # Test region inversion helper
        reconstructed_mask = region_to_multiclass_mask(target[0])
        print(f"  Reconstructed Multi-Class Unique Labels: {np.unique(reconstructed_mask)}")
        print("DataLoader self-test PASSED successfully!")
    except Exception as e:
        print(f"DataLoader self-test encountered an error: {e}")
    print("=" * 60)
