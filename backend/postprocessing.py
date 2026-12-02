#!/usr/bin/env python3
"""
BrainVision 3D - Volumetric Post-Processing Engine for BraTS 2020
Part of Phase 4 & Evaluation Suite
Optimized for NVIDIA RTX 3050 (6 GB VRAM) on Windows

Key Features:
- 3D Connected-Component Analysis (CCA) with configurable connectivity (6, 18, 26).
- Physical volume conversion (mm³ -> voxels) using actual NIfTI voxel spacing.
- BraTS Region Hierarchy Preservation: ET ⊆ TC ⊆ WT.
- Configurable minimum-volume filtering per region (WT, TC, ET) and largest-component-only option.
- Disconnected lesion preservation (multifocal tumors) unless largest-component-only is explicit.
- Enhancing Tumor (ET) relabelling: isolated sub-threshold ET (label 4) remapped to NCR (label 1).
- Non-mutating operations: never alters input arrays in-place.
- Invariance: 100% bit-for-bit identical to baseline when post-processing is disabled.

Labels:
  0: Background
  1: Necrotic & Non-Enhancing Tumor Core (NCR)
  2: Peritumoral Edema (ED)
  4: Enhancing Tumor (ET)

Regions:
  WT (Whole Tumor)       : Labels 1, 2, 4
  TC (Tumor Core)        : Labels 1, 4
  ET (Enhancing Tumor)   : Label 4
"""

import math
from typing import Tuple, Optional, Dict, Union, List

import numpy as np
import scipy.ndimage as ndi


def get_structuring_element(connectivity: int = 26) -> np.ndarray:
    """
    Return a 3D binary structuring element for connected component analysis.

    Args:
        connectivity: 6 (orthogonal faces), 18 (faces + edges), or 26 (faces + edges + corners).
                      Also accepts rank integers 1, 2, or 3.

    Returns:
        3x3x3 boolean numpy array representing the neighborhood connectivity.
    """
    rank_map = {6: 1, 18: 2, 26: 3, 1: 1, 2: 2, 3: 3}
    if connectivity not in rank_map:
        raise ValueError(
            f"Invalid 3D connectivity: {connectivity}. Expected 6 (faces), 18 (edges), or 26 (corners)."
        )
    return ndi.generate_binary_structure(rank=3, connectivity=rank_map[connectivity])


def volume_mm3_to_voxels(
    volume_mm3: float,
    voxel_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
) -> int:
    """
    Convert physical volume in mm³ to minimum equivalent integer voxel count.

    Formula:
        V_voxel = dx * dy * dz
        min_voxels = ceil(volume_mm3 / V_voxel)

    Args:
        volume_mm3: Volume threshold in cubic millimeters.
        voxel_spacing: Voxel spacing (dx, dy, dz) in mm.

    Returns:
        Minimum integer voxel count (ceiling).
    """
    dx, dy, dz = voxel_spacing
    voxel_vol = dx * dy * dz
    if voxel_vol <= 0:
        raise ValueError(
            f"Voxel spacing {voxel_spacing} produces non-positive voxel volume ({voxel_vol:.4f})."
        )
    if volume_mm3 <= 0:
        return 0
    return int(math.ceil(volume_mm3 / voxel_vol))


def filter_binary_components_3d(
    binary_mask: np.ndarray,
    min_voxels: int = 0,
    largest_only: bool = False,
    connectivity: int = 26
) -> np.ndarray:
    """
    Perform 3D connected-component analysis on a binary volume.

    Args:
        binary_mask: 3D boolean or binary integer array (D, H, W).
        min_voxels: Minimum voxel count to retain a connected component.
        largest_only: If True, retains only the single largest connected component.
                      If False, retains all components >= min_voxels (multifocal tumors).
        connectivity: 6, 18, or 26 connectivity.

    Returns:
        Filtered boolean array of the same 3D shape.
    """
    if not np.any(binary_mask):
        return np.zeros_like(binary_mask, dtype=bool)

    struct = get_structuring_element(connectivity)
    labeled, num_features = ndi.label(binary_mask, structure=struct)
    if num_features == 0:
        return np.zeros_like(binary_mask, dtype=bool)

    component_sizes = np.bincount(labeled.ravel())
    # Note: component_sizes[0] is the background count

    if largest_only:
        # Find index with max count among foreground labels (1 to num_features)
        max_label = int(np.argmax(component_sizes[1:])) + 1
        if component_sizes[max_label] >= min_voxels:
            return (labeled == max_label)
        else:
            return np.zeros_like(binary_mask, dtype=bool)

    # Multi-component filtering (preserves multifocal tumor lesions >= min_voxels)
    if min_voxels <= 1:
        return binary_mask.astype(bool)

    keep_labels = np.where(component_sizes >= min_voxels)[0]
    keep_labels = keep_labels[keep_labels > 0]  # Exclude background label 0

    if len(keep_labels) == 0:
        return np.zeros_like(binary_mask, dtype=bool)

    # Vectorized O(1) lookup table
    keep_lookup = np.zeros(num_features + 1, dtype=bool)
    keep_lookup[keep_labels] = True
    return keep_lookup[labeled]


def relabel_small_et_components(
    mask: np.ndarray,
    min_voxels: Optional[int] = None,
    min_volume_mm3: Optional[float] = None,
    voxel_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    connectivity: int = 26
) -> np.ndarray:
    """
    Relabel small isolated Enhancing Tumor (ET, label 4) components to
    Necrotic & Non-Enhancing Core (NCR, label 1).

    Clinical rationale:
    Small isolated enhancing islands (< 200 voxels / mm³) in BraTS are frequently
    vessel or noise artifacts. Remapping them to NCR preserves the total Tumor Core
    (TC = {1, 4}) volume while removing spurious enhancing clusters.

    Preserves:
    - Raw BraTS label alphabet {0, 1, 2, 4}.
    - Tumor Core (TC = {1, 4}) volume is 100% conserved.
    - Input array is never modified in-place (returns a new copy).

    Args:
        mask: 3D numpy array with raw BraTS labels {0, 1, 2, 4}.
        min_voxels: Minimum voxel threshold. ET components smaller than this are relabelled.
        min_volume_mm3: Minimum volume threshold in mm³ (converted via voxel_spacing).
        voxel_spacing: (dx, dy, dz) voxel dimensions.
        connectivity: 6, 18, or 26 connectivity.

    Returns:
        Updated 3D numpy array with small ET components remapped to label 1.
    """
    out_mask = np.array(mask, copy=True)
    et_mask = (out_mask == 4)
    if not np.any(et_mask):
        return out_mask

    threshold_vox = 0
    if min_voxels is not None:
        threshold_vox = min_voxels
    elif min_volume_mm3 is not None:
        threshold_vox = volume_mm3_to_voxels(min_volume_mm3, voxel_spacing)

    if threshold_vox <= 1:
        return out_mask

    struct = get_structuring_element(connectivity)
    labeled, num_features = ndi.label(et_mask, structure=struct)
    if num_features == 0:
        return out_mask

    sizes = np.bincount(labeled.ravel())
    # Find ET components with size < threshold_vox
    small_labels = np.where((sizes < threshold_vox) & (sizes > 0))[0]
    small_labels = small_labels[small_labels > 0]  # Exclude background

    if len(small_labels) > 0:
        relabel_lookup = np.zeros(num_features + 1, dtype=bool)
        relabel_lookup[small_labels] = True
        relabel_voxels = relabel_lookup[labeled]
        out_mask[relabel_voxels] = 1  # Remap sub-threshold ET (4) to NCR (1)

    return out_mask


def postprocess_segmentation(
    mask: np.ndarray,
    voxel_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    min_vol_wt_mm3: Optional[float] = None,
    min_vol_tc_mm3: Optional[float] = None,
    min_vol_et_mm3: Optional[float] = None,
    min_voxels_wt: Optional[int] = None,
    min_voxels_tc: Optional[int] = None,
    min_voxels_et: Optional[int] = None,
    largest_component_only_wt: bool = False,
    largest_component_only_tc: bool = False,
    largest_component_only_et: bool = False,
    relabel_et: bool = False,
    relabel_et_threshold_voxels: Optional[int] = 200,
    relabel_et_threshold_mm3: Optional[float] = None,
    connectivity: int = 26
) -> np.ndarray:
    """
    Comprehensive 3D BraTS post-processing pipeline ensuring strict region hierarchy:
      ET ⊆ TC ⊆ WT

    Guarantees:
      1. ET voxels are strictly inside TC, and TC voxels are strictly inside WT.
      2. When WT component is filtered out, enclosed TC and ET voxels are eliminated to 0.
      3. When TC component is filtered out, voxels remaining in WT revert to Edema (label 2).
      4. When ET component is filtered out (or relabelled), voxels revert to NCR (label 1).
      5. Output contains strictly valid BraTS labels in {0, 1, 2, 4}.
      6. Multifocal tumors are preserved by default unless largest_component_only is requested.
      7. Input mask is never modified in-place.

    Args:
        mask: 3D numpy array with raw BraTS labels {0, 1, 2, 4}.
        voxel_spacing: (dx, dy, dz) physical voxel spacing in mm.
        min_vol_wt_mm3: Minimum physical volume for WT components (mm³).
        min_vol_tc_mm3: Minimum physical volume for TC components (mm³).
        min_vol_et_mm3: Minimum physical volume for ET components (mm³).
        min_voxels_wt: Direct minimum voxel threshold for WT (overrides mm³ if specified).
        min_voxels_tc: Direct minimum voxel threshold for TC.
        min_voxels_et: Direct minimum voxel threshold for ET.
        largest_component_only_wt: If True, keeps only largest WT connected component.
        largest_component_only_tc: If True, keeps only largest TC connected component.
        largest_component_only_et: If True, keeps only largest ET connected component.
        relabel_et: If True, remaps sub-threshold ET components to NCR (label 1).
        relabel_et_threshold_voxels: Voxel threshold for ET relabelling (default: 200).
        relabel_et_threshold_mm3: Volume threshold in mm³ for ET relabelling.
        connectivity: 6, 18, or 26 3D connectivity (default: 26).

    Returns:
        Post-processed 3D uint8 numpy array with valid labels in {0, 1, 2, 4}.
    """
    # Check if any post-processing operation is requested
    has_wt_filtering = (min_vol_wt_mm3 is not None and min_vol_wt_mm3 > 0) or \
                       (min_voxels_wt is not None and min_voxels_wt > 0) or \
                       largest_component_only_wt

    has_tc_filtering = (min_vol_tc_mm3 is not None and min_vol_tc_mm3 > 0) or \
                       (min_voxels_tc is not None and min_voxels_tc > 0) or \
                       largest_component_only_tc

    has_et_filtering = (min_vol_et_mm3 is not None and min_vol_et_mm3 > 0) or \
                       (min_voxels_et is not None and min_voxels_et > 0) or \
                       largest_component_only_et

    if not (has_wt_filtering or has_tc_filtering or has_et_filtering or relabel_et):
        # Strict Invariance: Return exact copy with zero alterations
        return np.array(mask, copy=True, dtype=np.uint8)

    # Extract initial nested BraTS regions
    wt = (mask == 1) | (mask == 2) | (mask == 4)
    tc = (mask == 1) | (mask == 4)
    et = (mask == 4)

    # --------------------------------------------------------------------------
    # Step 1: Filter Whole Tumor (WT = {1, 2, 4})
    # --------------------------------------------------------------------------
    th_wt = 0
    if min_voxels_wt is not None:
        th_wt = min_voxels_wt
    elif min_vol_wt_mm3 is not None:
        th_wt = volume_mm3_to_voxels(min_vol_wt_mm3, voxel_spacing)

    if th_wt > 0 or largest_component_only_wt:
        wt_filt = filter_binary_components_3d(
            wt,
            min_voxels=th_wt,
            largest_only=largest_component_only_wt,
            connectivity=connectivity
        )
    else:
        wt_filt = wt.copy()

    # Enforce BraTS Hierarchy: TC and ET must remain inside filtered WT
    tc = tc & wt_filt
    et = et & wt_filt

    # --------------------------------------------------------------------------
    # Step 2: Filter Tumor Core (TC = {1, 4})
    # --------------------------------------------------------------------------
    th_tc = 0
    if min_voxels_tc is not None:
        th_tc = min_voxels_tc
    elif min_vol_tc_mm3 is not None:
        th_tc = volume_mm3_to_voxels(min_vol_tc_mm3, voxel_spacing)

    if th_tc > 0 or largest_component_only_tc:
        tc_filt = filter_binary_components_3d(
            tc,
            min_voxels=th_tc,
            largest_only=largest_component_only_tc,
            connectivity=connectivity
        )
    else:
        tc_filt = tc.copy()

    # Enforce BraTS Hierarchy: ET must remain inside filtered TC
    et = et & tc_filt

    # --------------------------------------------------------------------------
    # Step 3: Filter Enhancing Tumor (ET = {4}) if complete filtering requested
    # --------------------------------------------------------------------------
    th_et = 0
    if min_voxels_et is not None:
        th_et = min_voxels_et
    elif min_vol_et_mm3 is not None:
        th_et = volume_mm3_to_voxels(min_vol_et_mm3, voxel_spacing)

    if th_et > 0 or largest_component_only_et:
        et_filt = filter_binary_components_3d(
            et,
            min_voxels=th_et,
            largest_only=largest_component_only_et,
            connectivity=connectivity
        )
    else:
        et_filt = et.copy()

    # --------------------------------------------------------------------------
    # Step 4: Reconstruct Multiclass Mask preserving Hierarchy:
    #   - Voxels in WT \ TC -> Edema (label 2)
    #   - Voxels in TC \ ET -> Necrotic Core (label 1)
    #   - Voxels in ET      -> Enhancing Tumor (label 4)
    #   - Outside WT        -> Background (label 0)
    # --------------------------------------------------------------------------
    out_mask = np.zeros(mask.shape, dtype=np.uint8)
    out_mask[wt_filt] = 2   # WT area defaults to Edema (2)
    out_mask[tc_filt] = 1   # TC overrides to Necrotic Core (1)
    out_mask[et_filt] = 4   # ET overrides to Enhancing Tumor (4)

    # --------------------------------------------------------------------------
    # Step 5: Optional Enhancing Tumor (ET) Relabelling
    # --------------------------------------------------------------------------
    if relabel_et:
        out_mask = relabel_small_et_components(
            out_mask,
            min_voxels=relabel_et_threshold_voxels,
            min_volume_mm3=relabel_et_threshold_mm3,
            voxel_spacing=voxel_spacing,
            connectivity=connectivity
        )

    return out_mask
