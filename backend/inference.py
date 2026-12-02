#!/usr/bin/env python3
"""
BrainVision 3D - Patch-Based 3D Sliding Window Inference Engine for BraTS 2020
Part of Phase 4: Volumetric Inference & Post-Processing
Optimized for NVIDIA RTX 3050 (6 GB VRAM) on Windows

Key Features:
- 3D Patch-based sliding window inference with Gaussian boundary blending.
- Direct support for 3-region network outputs (WT, TC, ET) -> official BraTS labels (0, 1, 2, 4).
- Memory-safe execution (< 1 GB VRAM with AMP) and rapid CPU fallback.
- Brain bounding box optimization (~1 second full 3D scan inference on RTX 3050).
- Volumetric quantitative analysis (mL / cm³) for NCR, ED, ET, and WT.
- Lesion centroid calculation in physical millimeter (RAS) coordinates.
- Export to compressed NIfTI (.nii.gz) preserving input affine and header geometry.
"""

import os
import sys
import math
import time
import argparse
from typing import Dict, Tuple, Optional, Union, List

import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F

# Ensure root and backend in sys.path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
for p in [ROOT_DIR, SCRIPT_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from backend.models.unet3d import ResidualUNet3D, UNet3D
    from backend.dataset import (
        normalize_intensity,
        region_to_multiclass_mask,
        model_to_raw_labels,
        extract_brain_bbox
    )
    from backend.postprocessing import postprocess_segmentation
except ImportError:
    from models.unet3d import ResidualUNet3D, UNet3D
    from dataset import (
        normalize_intensity,
        region_to_multiclass_mask,
        model_to_raw_labels,
        extract_brain_bbox
    )
    from postprocessing import postprocess_segmentation


def create_gaussian_weight_window(
    patch_size: Tuple[int, int, int],
    sigma_scale: float = 0.125
) -> torch.Tensor:
    """
    Generate a 3D Gaussian weight map for smooth patch overlap blending.
    Center voxels receive higher weights, edges decay smoothly to eliminate seam artifacts.
    """
    pd, ph, pw = patch_size
    d_coords = torch.linspace(-1, 1, pd)
    h_coords = torch.linspace(-1, 1, ph)
    w_coords = torch.linspace(-1, 1, pw)

    d_grid, h_grid, w_grid = torch.meshgrid(d_coords, h_coords, w_coords, indexing="ij")
    dist_sq = d_grid ** 2 + h_grid ** 2 + w_grid ** 2
    weight = torch.exp(-dist_sq / (2 * (sigma_scale ** 2)))
    # Ensure minimum positive weight at boundaries to prevent division by zero
    weight = torch.clamp(weight, min=1e-4)
    return weight


class SlidingWindowInferer:
    """
    Sliding window inferer for 3D volumetric segmentation on memory-constrained GPUs.

    Args:
        model: Trained UNet3D / ResidualUNet3D PyTorch model
        patch_size: 3D patch dimensions (default: (96, 96, 96))
        overlap: Overlap fraction between adjacent patches (default: 0.5)
        threshold: Binarization threshold for region probabilities (default: 0.5)
        device: 'cuda' or 'cpu'
        use_amp: Whether to use automatic mixed precision (fp16/bf16)
    """
    def __init__(
        self,
        model: torch.nn.Module,
        patch_size: Tuple[int, int, int] = (96, 96, 96),
        overlap: float = 0.5,
        threshold: float = 0.5,
        device: Optional[str] = None,
        use_amp: bool = True
    ):
        if device is None:
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model = model.to(self.device).eval()
        self.patch_size = tuple(patch_size)
        self.overlap = overlap
        self.threshold = threshold
        self.use_amp = use_amp and ("cuda" in str(self.device))

        self.gaussian_weight = create_gaussian_weight_window(self.patch_size).to(self.device)

        # Detect model output channels
        if hasattr(self.model, "out_conv") and hasattr(self.model.out_conv, "out_channels"):
            self.out_channels = self.model.out_conv.out_channels
        else:
            self.out_channels = 3  # Default to BraTS 3-region target

    def _sliding_window_pass(
        self,
        cropped_vol: np.ndarray,
        d_steps: List[int],
        h_steps: List[int],
        w_steps: List[int],
        pd: int,
        ph: int,
        pw: int,
        cD: int,
        cH: int,
        cW: int
    ) -> torch.Tensor:
        """Execute a single sliding-window patch pass over the volume."""
        prob_accum = torch.zeros((self.out_channels, cD, cH, cW), dtype=torch.float32, device=self.device)
        count_accum = torch.zeros((1, cD, cH, cW), dtype=torch.float32, device=self.device)
        weight = self.gaussian_weight.unsqueeze(0)  # Shape: (1, pd, ph, pw)

        for d in d_steps:
            for h in h_steps:
                for w in w_steps:
                    patch = cropped_vol[:, d:d+pd, h:h+ph, w:w+pw]
                    patch_t = torch.from_numpy(patch).unsqueeze(0).to(self.device).float()

                    if self.use_amp:
                        with torch.amp.autocast("cuda"):
                            logits = self.model(patch_t)
                    else:
                        logits = self.model(patch_t)

                    # Compute patch probabilities
                    if self.out_channels == 3:
                        # 3-Region Model: Sigmoid per channel (WT, TC, ET)
                        probs = torch.sigmoid(logits).squeeze(0)
                    else:
                        # 4-Class Model: Softmax across classes
                        probs = F.softmax(logits, dim=1).squeeze(0)

                    # Weighted accumulation
                    prob_accum[:, d:d+pd, h:h+ph, w:w+pw] += probs * weight
                    count_accum[:, d:d+pd, h:h+ph, w:w+pw] += weight

        # Normalize accumulated probabilities
        prob_accum /= torch.clamp(count_accum, min=1e-5)
        return prob_accum

    @torch.no_grad()
    def predict_volume(
        self,
        volume_4ch: np.ndarray,
        crop_to_brain: bool = True,
        tta: bool = False,
        tta_flip_axes: Optional[List[Tuple[int, ...]]] = None,
        postprocess: bool = False,
        postprocess_kwargs: Optional[Dict] = None,
        voxel_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        base_probs: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run patch-based sliding window inference on 4-channel MRI volume with optional TTA and postprocessing.

        Args:
            volume_4ch: Shape (4, D, H, W) float32 array (z-score normalized)
            crop_to_brain: If True, crops to non-zero brain bounding box first
            tta: Whether to apply Test-Time Augmentation across 3D spatial flips
            tta_flip_axes: Spatial axis tuples to flip along. Default: [(), (0,), (1,), (2,)]
                           where 0=D (axial), 1=H (coronal), 2=W (sagittal).
            postprocess: Whether to apply 3D connected-component filtering & ET relabelling
            postprocess_kwargs: Keyword arguments passed to postprocess_segmentation
            voxel_spacing: Physical voxel spacing in mm for physical volume conversion
            base_probs: Optional precomputed unaugmented probability map to avoid re-evaluating identity pass

        Returns:
            pred_mask: Shape (D, H, W) uint8 array with BraTS raw labels (0, 1, 2, 4)
            pred_probs: Shape (C, D, H, W) float32 probability map
        """
        orig_shape = volume_4ch.shape[1:]  # (D, H, W)
        D, H, W = orig_shape
        pd, ph, pw = self.patch_size

        if crop_to_brain:
            s_d, s_h, s_w = extract_brain_bbox(volume_4ch, margin=6)
            cropped_vol = volume_4ch[:, s_d, s_h, s_w]
        else:
            s_d, s_h, s_w = slice(0, D), slice(0, H), slice(0, W)
            cropped_vol = volume_4ch

        cD, cH, cW = cropped_vol.shape[1:]

        # Pad volume if smaller than patch size
        pad_d = max(0, pd - cD)
        pad_h = max(0, ph - cH)
        pad_w = max(0, pw - cW)

        if pad_d > 0 or pad_h > 0 or pad_w > 0:
            cropped_vol = np.pad(
                cropped_vol,
                ((0, 0), (0, pad_d), (0, pad_h), (0, pad_w)),
                mode="constant",
                constant_values=0
            )
            cD, cH, cW = cropped_vol.shape[1:]

        # Stride computation based on overlap
        step_d = max(1, int(pd * (1.0 - self.overlap)))
        step_h = max(1, int(ph * (1.0 - self.overlap)))
        step_w = max(1, int(pw * (1.0 - self.overlap)))

        # Patch coordinate ranges
        d_steps = list(range(0, cD - pd + 1, step_d))
        if len(d_steps) == 0 or d_steps[-1] != cD - pd:
            d_steps.append(max(0, cD - pd))

        h_steps = list(range(0, cH - ph + 1, step_h))
        if len(h_steps) == 0 or h_steps[-1] != cH - ph:
            h_steps.append(max(0, cH - ph))

        w_steps = list(range(0, cW - pw + 1, step_w))
        if len(w_steps) == 0 or w_steps[-1] != cW - pw:
            w_steps.append(max(0, cW - pw))

        if not tta:
            # Baseline single-pass inference (bit-for-bit exact original behavior)
            prob_accum = self._sliding_window_pass(
                cropped_vol, d_steps, h_steps, w_steps, pd, ph, pw, cD, cH, cW
            )
        else:
            # Test-Time Augmentation across 3D spatial flip transformations
            if tta_flip_axes is None:
                # Standard 4-pass 3D spatial TTA: Identity, Axial(D=0), Coronal(H=1), Sagittal(W=2)
                tta_flip_axes = [(), (0,), (1,), (2,)]

            total_probs = torch.zeros((self.out_channels, cD, cH, cW), dtype=torch.float32, device=self.device)
            total_passes_count = len(tta_flip_axes)

            # If base_probs was supplied, reuse the identity pass
            if base_probs is not None:
                base_t = torch.from_numpy(base_probs[:, s_d, s_h, s_w]).to(self.device).float()
                if pad_d > 0 or pad_h > 0 or pad_w > 0:
                    base_t = F.pad(base_t, (0, pad_w, 0, pad_h, 0, pad_d))
                total_probs += base_t
                exec_axes = [ax for ax in tta_flip_axes if len(ax) > 0]
            else:
                exec_axes = tta_flip_axes

            for s_axes in exec_axes:
                if len(s_axes) > 0:
                    arr_axes = tuple(ax + 1 for ax in s_axes)
                    vol_flipped = np.ascontiguousarray(np.flip(cropped_vol, axis=arr_axes))
                else:
                    vol_flipped = cropped_vol

                pass_prob = self._sliding_window_pass(
                    vol_flipped, d_steps, h_steps, w_steps, pd, ph, pw, cD, cH, cW
                )

                if len(s_axes) > 0:
                    pass_prob = torch.flip(pass_prob, dims=tuple(ax + 1 for ax in s_axes))

                total_probs += pass_prob

            prob_accum = total_probs / max(1, total_passes_count)

        # Remove padding if added
        if pad_d > 0 or pad_h > 0 or pad_w > 0:
            prob_accum = prob_accum[:, :cD - pad_d, :cH - pad_h, :cW - pad_w]

        # Put back into full volume shape preserving original MRI coordinates
        full_probs = torch.zeros((self.out_channels, D, H, W), dtype=torch.float32, device=self.device)
        full_probs[:, s_d, s_h, s_w] = prob_accum

        # Convert probabilities to official BraTS raw labels (0, 1, 2, 4)
        if self.out_channels == 3:
            raw_pred_mask = region_to_multiclass_mask(full_probs, threshold=self.threshold)
        else:
            pred_classes = torch.argmax(full_probs, dim=0).cpu().numpy().astype(np.uint8)
            raw_pred_mask = model_to_raw_labels(pred_classes)

        # Optional 3D connected-component postprocessing & ET relabelling
        if postprocess:
            pp_args = dict(postprocess_kwargs or {})
            raw_pred_mask = postprocess_segmentation(
                raw_pred_mask,
                voxel_spacing=voxel_spacing,
                **pp_args
            )

        pred_probs_np = full_probs.cpu().numpy()
        return raw_pred_mask, pred_probs_np

    @torch.no_grad()
    def predict_volume_tta(
        self,
        volume_4ch: np.ndarray,
        crop_to_brain: bool = True,
        flip_axes: Optional[List[Tuple[int, ...]]] = None,
        postprocess: bool = False,
        postprocess_kwargs: Optional[Dict] = None,
        voxel_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Run Test-Time Augmentation (TTA) inference across spatial flip transformations.

        Returns:
            pred_mask: Shape (D, H, W) uint8 array with BraTS raw labels (0, 1, 2, 4)
            pred_probs: Shape (C, D, H, W) float32 probability map (averaged across TTA passes)
            tta_duration_sec: Execution duration in seconds for all TTA passes
        """
        t0 = time.perf_counter()
        pred_mask, pred_probs = self.predict_volume(
            volume_4ch,
            crop_to_brain=crop_to_brain,
            tta=True,
            tta_flip_axes=flip_axes,
            postprocess=postprocess,
            postprocess_kwargs=postprocess_kwargs,
            voxel_spacing=voxel_spacing
        )
        if "cuda" in str(self.device):
            torch.cuda.synchronize()
        duration = time.perf_counter() - t0
        return pred_mask, pred_probs, duration


def load_inferer(
    checkpoint_path: Optional[str] = None,
    patch_size: Tuple[int, int, int] = (64, 64, 64),
    overlap: float = 0.5,
    threshold: float = 0.5,
    device: Optional[str] = None
) -> SlidingWindowInferer:
    """
    Construct SlidingWindowInferer strictly loaded with genuine trained model weights.
    Prioritizes real_brats_run_001/best_model.pth or BRAINVISION_CHECKPOINT_PATH.
    Never silently falls back to untrained weights or fake predictions.
    """
    target_device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    candidate_paths: List[str] = []
    if checkpoint_path:
        candidate_paths.append(checkpoint_path)
    env_ckpt = os.getenv("BRAINVISION_CHECKPOINT_PATH")
    if env_ckpt:
        candidate_paths.append(env_ckpt)

    candidate_paths.extend([
        os.path.join(ROOT_DIR, "backend", "checkpoints", "real_brats_run_001", "best_model.pth"),
        os.path.join(ROOT_DIR, "backend", "checkpoints", "best_model.pth"),
        os.path.join(SCRIPT_DIR, "checkpoints", "real_brats_run_001", "best_model.pth"),
        os.path.join(SCRIPT_DIR, "checkpoints", "best_model.pth"),
    ])

    resolved_path: Optional[str] = None
    for cp in candidate_paths:
        if cp and os.path.isfile(cp):
            resolved_path = os.path.abspath(cp)
            break

    if not resolved_path:
        raise FileNotFoundError(
            f"No genuine trained checkpoint found. Checked candidate paths: {candidate_paths}. "
            "Untrained weight fallback and synthetic fallback are strictly prohibited."
        )

    ckpt = torch.load(resolved_path, map_location=target_device, weights_only=False)
    state_dict = ckpt.get("model_state_dict", ckpt)

    if not isinstance(state_dict, dict) or len(state_dict) == 0:
        raise ValueError(f"Checkpoint at '{resolved_path}' contains empty or invalid state_dict.")

    # Detect out_channels from weights
    if "out_conv.weight" in state_dict:
        out_channels = state_dict["out_conv.weight"].shape[0]
    else:
        out_channels = 3

    base_filters = ckpt.get("base_filters", 16)
    ckpt_patch_size = tuple(ckpt.get("patch_size", patch_size))

    model = ResidualUNet3D(
        in_channels=4,
        out_channels=out_channels,
        base_filters=base_filters
    )
    # Strict loading to guarantee weight compatibility
    load_result = model.load_state_dict(state_dict, strict=True)
    if load_result.missing_keys:
        raise RuntimeError(f"Missing keys in checkpoint '{resolved_path}': {load_result.missing_keys}")
    if load_result.unexpected_keys:
        raise RuntimeError(f"Unexpected keys in checkpoint '{resolved_path}': {load_result.unexpected_keys}")

    model.eval()

    inferer = SlidingWindowInferer(
        model=model,
        patch_size=ckpt_patch_size,
        overlap=overlap,
        threshold=threshold,
        device=target_device,
        use_amp=("cuda" in str(target_device))
    )
    inferer.has_trained_weights = True
    inferer.checkpoint_path = resolved_path
    print(f"[BrainVision Inference] Loaded genuine trained checkpoint from '{resolved_path}' (out_channels={out_channels}, patch_size={ckpt_patch_size}) on {target_device}.")
    return inferer


def compute_volumetrics(
    mask: np.ndarray,
    voxel_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    affine: Optional[np.ndarray] = None
) -> Dict:
    """
    Compute comprehensive volumetric and geometric metrics from segmentation mask.

    BraTS labels:
      1: Necrotic & Non-Enhancing Core (NCR)
      2: Peritumoral Edema (ED)
      4: Enhancing Tumor (ET)
    """
    dx, dy, dz = voxel_spacing
    voxel_vol_cm3 = (dx * dy * dz) / 1000.0  # mm³ to cm³ (mL)

    ncr_count = int(np.sum(mask == 1))
    ed_count = int(np.sum(mask == 2))
    et_count = int(np.sum(mask == 4))
    wt_count = ncr_count + ed_count + et_count
    tc_count = ncr_count + et_count

    vol_ncr = round(float(ncr_count * voxel_vol_cm3), 2)
    vol_ed = round(float(ed_count * voxel_vol_cm3), 2)
    vol_et = round(float(et_count * voxel_vol_cm3), 2)
    vol_wt = round(float(wt_count * voxel_vol_cm3), 2)
    vol_tc = round(float(tc_count * voxel_vol_cm3), 2)

    pct_ncr = round(float(ncr_count / wt_count * 100.0), 1) if wt_count > 0 else 0.0
    pct_ed = round(float(ed_count / wt_count * 100.0), 1) if wt_count > 0 else 0.0
    pct_et = round(float(et_count / wt_count * 100.0), 1) if wt_count > 0 else 0.0

    # Centroid computation in RAS physical world space (mm)
    centroid_ras = {"x": 0.0, "y": 0.0, "z": 0.0}
    if wt_count > 0:
        tumor_coords = np.argwhere(mask > 0)
        cx, cy, cz = np.mean(tumor_coords, axis=0)

        if affine is not None:
            voxel_homo = np.array([cx, cy, cz, 1.0])
            ras_point = affine @ voxel_homo
            centroid_ras = {
                "x": round(float(ras_point[0]), 1),
                "y": round(float(ras_point[1]), 1),
                "z": round(float(ras_point[2]), 1)
            }
        else:
            centroid_ras = {
                "x": round(float(cx * dx), 1),
                "y": round(float(cy * dy), 1),
                "z": round(float(cz * dz), 1)
            }

    hemisphere = "Midline / Central"
    if centroid_ras["x"] > 5.0:
        hemisphere = "Right Hemisphere"
    elif centroid_ras["x"] < -5.0:
        hemisphere = "Left Hemisphere"

    return {
        "total_tumor_cm3": vol_wt,
        "tumor_core_cm3": vol_tc,
        "enhancing_tumor_cm3": vol_et,
        "edema_cm3": vol_ed,
        "necrotic_core_cm3": vol_ncr,
        "breakdown": {
            "enhancing_tumor": {"volume_cm3": vol_et, "percentage": pct_et, "label": 4},
            "peritumoral_edema": {"volume_cm3": vol_ed, "percentage": pct_ed, "label": 2},
            "necrotic_core": {"volume_cm3": vol_ncr, "percentage": pct_ncr, "label": 1}
        },
        "voxel_counts": {
            "et": et_count,
            "ed": ed_count,
            "ncr": ncr_count,
            "tc": tc_count,
            "wt": wt_count
        },
        "centroid_ras": centroid_ras,
        "affected_hemisphere": hemisphere,
        "has_tumor": wt_count > 0
    }


def save_segmentation_nifti(
    mask: np.ndarray,
    output_path: str,
    reference_nifti_path: Optional[str] = None,
    affine: Optional[np.ndarray] = None,
    header: Optional[nib.Nifti1Header] = None
) -> str:
    """
    Save predicted segmentation mask as a compressed NIfTI (.nii.gz) file,
    preserving exact original affine and header dimensions.
    """
    mask_uint8 = mask.astype(np.uint8)

    if reference_nifti_path and os.path.exists(reference_nifti_path):
        ref_img = nib.load(reference_nifti_path)
        out_img = nib.Nifti1Image(mask_uint8, ref_img.affine, ref_img.header)
    elif header is not None and affine is not None:
        out_img = nib.Nifti1Image(mask_uint8, affine, header)
    elif affine is not None:
        out_img = nib.Nifti1Image(mask_uint8, affine)
    else:
        out_img = nib.Nifti1Image(mask_uint8, np.diag([1.0, 1.0, 1.0, 1.0]))

    # Set integer datatype in NIfTI header
    out_img.header.set_data_dtype(np.uint8)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    nib.save(out_img, output_path)
    return output_path


def segment_modalities(
    modality_files: Dict[str, str],
    checkpoint_path: str = "backend/checkpoints/best_model.pth",
    output_nifti_path: Optional[str] = None,
    device: Optional[str] = None,
    postprocess: bool = False,
    tta: bool = False,
    postprocess_kwargs: Optional[Dict] = None,
    tta_flip_axes: Optional[List[Tuple[int, ...]]] = None
) -> Tuple[np.ndarray, Dict, nib.Nifti1Image]:
    """
    End-to-end multi-modal inference pipeline from NIfTI file paths with optional TTA and postprocessing.

    Args:
        modality_files: Dict mapping 'flair', 't1', 't1ce', 't2' to file paths.
        checkpoint_path: Path to best_model.pth checkpoint.
        output_nifti_path: Optional path to save resulting .nii.gz.
        device: 'cuda' or 'cpu'.
        postprocess: Whether to apply 3D connected component filtering & ET relabelling.
        tta: Whether to apply Test-Time Augmentation across 3D spatial flips.
        postprocess_kwargs: Optional dict of arguments for postprocess_segmentation.
        tta_flip_axes: Optional list of spatial axis tuples for TTA.

    Returns:
        Tuple of (pred_mask, volumetrics_dict, nifti_image)
    """
    required_mods = ["flair", "t1", "t1ce", "t2"]
    for m in required_mods:
        if m not in modality_files or not os.path.exists(modality_files[m]):
            raise FileNotFoundError(f"Missing required modality file '{m}': {modality_files.get(m)}")

    # Load reference image (FLAIR)
    ref_img = nib.load(modality_files["flair"])
    affine = ref_img.affine
    header = ref_img.header
    zooms = header.get_zooms()[:3]
    base_shape = ref_img.shape

    # Load and normalize all 4 modalities
    loaded = []
    for m in required_mods:
        img = nib.load(modality_files[m])
        arr = img.get_fdata(dtype=np.float32)
        if arr.shape != base_shape:
            raise ValueError(f"Modality '{m}' shape {arr.shape} does not match FLAIR shape {base_shape}")
        loaded.append(normalize_intensity(arr))

    volume_4ch = np.stack(loaded, axis=0)  # Shape: (4, D, H, W)

    inferer = load_inferer(checkpoint_path=checkpoint_path, device=device)
    pred_mask, _ = inferer.predict_volume(
        volume_4ch,
        crop_to_brain=True,
        tta=tta,
        tta_flip_axes=tta_flip_axes,
        postprocess=postprocess,
        postprocess_kwargs=postprocess_kwargs,
        voxel_spacing=zooms
    )

    volumetrics = compute_volumetrics(pred_mask, voxel_spacing=zooms, affine=affine)
    nifti_img = nib.Nifti1Image(pred_mask.astype(np.uint8), affine, header)
    nifti_img.header.set_data_dtype(np.uint8)

    if output_nifti_path:
        save_segmentation_nifti(pred_mask, output_nifti_path, affine=affine, header=header)

    return pred_mask, volumetrics, nifti_img


def main():
    parser = argparse.ArgumentParser(description="BraTS 2020 3D Volumetric Segmentation Inference")
    parser.add_argument("--flair", type=str, help="Path to FLAIR .nii/.nii.gz")
    parser.add_argument("--t1", type=str, help="Path to T1 .nii/.nii.gz")
    parser.add_argument("--t1ce", type=str, help="Path to T1ce .nii/.nii.gz")
    parser.add_argument("--t2", type=str, help="Path to T2 .nii/.nii.gz")
    parser.add_argument("--patient_dir", type=str, help="Path to BraTS patient directory containing the 4 files")
    parser.add_argument("--checkpoint", type=str, default="backend/checkpoints/best_model.pth",
                        help="Path to trained PyTorch checkpoint")
    parser.add_argument("--output", type=str, default="backend/data/output/prediction_seg.nii.gz",
                        help="Output path for segmentation .nii.gz")
    parser.add_argument("--device", type=str, default="auto", help="'cuda', 'cpu', or 'auto'")
    parser.add_argument("--postprocess", action="store_true", default=False,
                        help="Enable 3D connected-component postprocessing and ET relabelling")
    parser.add_argument("--tta", action="store_true", default=False,
                        help="Enable Test-Time Augmentation (TTA) with 3D spatial flips")
    parser.add_argument("--relabel_et", action="store_true", default=False,
                        help="Enable relabelling of sub-threshold ET components to NCR")
    parser.add_argument("--min_vol_wt", type=float, default=None,
                        help="Minimum volume threshold for WT in mm³")
    parser.add_argument("--min_vol_tc", type=float, default=None,
                        help="Minimum volume threshold for TC in mm³")
    parser.add_argument("--min_vol_et", type=float, default=None,
                        help="Minimum volume threshold for ET in mm³")
    args = parser.parse_args()

    files = {}
    if args.patient_dir:
        pdir = os.path.normpath(args.patient_dir)
        if os.path.exists(pdir):
            for f in os.listdir(pdir):
                fl = f.lower()
                fp = os.path.join(pdir, f)
                if "_flair.nii" in fl:
                    files["flair"] = fp
                elif "_t1ce.nii" in fl or "_t1-ce.nii" in fl or "_t1_ce.nii" in fl:
                    files["t1ce"] = fp
                elif "_t1.nii" in fl:
                    files["t1"] = fp
                elif "_t2.nii" in fl:
                    files["t2"] = fp
        else:
            print(f"Warning: Patient directory not found: '{pdir}'")

    if args.flair: files["flair"] = args.flair
    if args.t1: files["t1"] = args.t1
    if args.t1ce: files["t1ce"] = args.t1ce
    if args.t2: files["t2"] = args.t2

    if len(files) < 4:
        print("Error: Missing required modalities. Please provide all 4 (--flair, --t1, --t1ce, --t2) or --patient_dir.")
        sys.exit(1)

    print("=" * 68)
    print(" BrainVision 3D - Volumetric Multi-Modal Inference")
    print("=" * 68)
    for m in ["flair", "t1", "t1ce", "t2"]:
        print(f"  {m.upper():<6}: {files[m]}")
    print(f"  Checkpoint  : {args.checkpoint}")
    print(f"  Postprocess : {args.postprocess}")
    print(f"  TTA         : {args.tta}")
    print("-" * 68)

    pp_kwargs = {}
    if args.min_vol_wt is not None: pp_kwargs["min_vol_wt_mm3"] = args.min_vol_wt
    if args.min_vol_tc is not None: pp_kwargs["min_vol_tc_mm3"] = args.min_vol_tc
    if args.min_vol_et is not None: pp_kwargs["min_vol_et_mm3"] = args.min_vol_et
    if args.relabel_et: pp_kwargs["relabel_et"] = True

    t0 = time.time()
    mask, metrics, _ = segment_modalities(
        files,
        checkpoint_path=args.checkpoint,
        output_nifti_path=args.output,
        device=None if args.device == "auto" else args.device,
        postprocess=args.postprocess,
        tta=args.tta,
        postprocess_kwargs=pp_kwargs if pp_kwargs else None
    )
    t_elapsed = time.time() - t0

    print(f"Segmentation finished in {t_elapsed:.2f} seconds!")
    print(f"Saved mask to: {args.output}")
    print("-" * 68)
    print("Volumetric Quantitative Report:")
    print(f"  Whole Tumor (WT)       : {metrics['total_tumor_cm3']} mL ({metrics['voxel_counts']['wt']:,} voxels)")
    print(f"  Tumor Core  (TC)       : {metrics['tumor_core_cm3']} mL ({metrics['voxel_counts']['tc']:,} voxels)")
    print(f"  Enhancing Tumor (ET)   : {metrics['enhancing_tumor_cm3']} mL ({metrics['voxel_counts']['et']:,} voxels)")
    print(f"  Peritumoral Edema (ED) : {metrics['edema_cm3']} mL ({metrics['voxel_counts']['ed']:,} voxels)")
    print(f"  Necrotic Core (NCR)    : {metrics['necrotic_core_cm3']} mL ({metrics['voxel_counts']['ncr']:,} voxels)")
    print(f"  Tumor Centroid (RAS)   : X={metrics['centroid_ras']['x']}, Y={metrics['centroid_ras']['y']}, Z={metrics['centroid_ras']['z']} mm")
    print(f"  Affected Hemisphere    : {metrics['affected_hemisphere']}")
    print("=" * 68)


if __name__ == "__main__":
    main()
