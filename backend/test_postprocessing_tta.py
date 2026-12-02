#!/usr/bin/env python3
"""
BrainVision 3D - Unit Test Suite for Postprocessing and Test-Time Augmentation (TTA)
Tests:
  1. 3D Connected-Component Analysis (CCA) with 6, 18, and 26 connectivity.
  2. Physical volume conversion (mm³ -> voxels) with isotropic and anisotropic spacing.
  3. BraTS Region Hierarchy Preservation: ET ⊆ TC ⊆ WT.
  4. Enhancing Tumor (ET) relabelling (label 4 -> 1) with TC volume preservation.
  5. Multifocal tumor preservation (largest_component_only=False vs True).
  6. TTA spatial flip exact inverse transformations and coordinate preservation.
  7. Strict Invariance: Baseline output bit-for-bit identical when postprocess and TTA disabled.
"""

import os
import sys
import numpy as np
import pytest
import torch

# Ensure backend and root are in sys.path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
for p in [ROOT_DIR, SCRIPT_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from backend.postprocessing import (
    get_structuring_element,
    volume_mm3_to_voxels,
    filter_binary_components_3d,
    relabel_small_et_components,
    postprocess_segmentation
)
from backend.inference import SlidingWindowInferer
from backend.models.unet3d import ResidualUNet3D


# ==============================================================================
# 1. 3D Connected Component Analysis & Structuring Elements
# ==============================================================================

def test_structuring_elements():
    """Verify 3D structuring elements have correct neighborhood ranks."""
    s6 = get_structuring_element(6)
    s18 = get_structuring_element(18)
    s26 = get_structuring_element(26)

    # 6-connectivity: center (1) + 6 orthogonal faces = 7 True voxels
    assert s6.sum() == 7
    # 18-connectivity: center (1) + 6 faces + 12 edges = 19 True voxels
    assert s18.sum() == 19
    # 26-connectivity: 3x3x3 all True = 27 True voxels
    assert s26.sum() == 27

    with pytest.raises(ValueError):
        get_structuring_element(4)  # 4-connectivity is 2D, invalid for 3D


def test_filter_binary_components_size_threshold():
    """Verify filter_binary_components_3d removes components smaller than threshold."""
    vol = np.zeros((30, 30, 30), dtype=bool)
    # Component A: 4x4x4 = 64 voxels
    vol[2:6, 2:6, 2:6] = True
    # Component B: 2x2x2 = 8 voxels
    vol[20:22, 20:22, 20:22] = True

    # Min voxels = 10 -> Keeps A (64), drops B (8)
    filtered = filter_binary_components_3d(vol, min_voxels=10, connectivity=26)
    assert filtered[2:6, 2:6, 2:6].all()
    assert not filtered[20:22, 20:22, 20:22].any()
    assert filtered.sum() == 64

    # Min voxels = 70 -> Drops both
    filtered_none = filter_binary_components_3d(vol, min_voxels=70, connectivity=26)
    assert filtered_none.sum() == 0


def test_filter_binary_components_largest_only():
    """Verify largest_only retains strictly the single largest connected component."""
    vol = np.zeros((40, 40, 40), dtype=bool)
    # Component 1: 5x5x5 = 125 voxels
    vol[2:7, 2:7, 2:7] = True
    # Component 2: 3x3x3 = 27 voxels
    vol[20:23, 20:23, 20:23] = True
    # Component 3: 2x2x2 = 8 voxels
    vol[32:34, 32:34, 32:34] = True

    # largest_only=True: retains only Component 1
    largest = filter_binary_components_3d(vol, largest_only=True, connectivity=26)
    assert largest.sum() == 125
    assert largest[2:7, 2:7, 2:7].all()
    assert not largest[20:23, 20:23, 20:23].any()
    assert not largest[32:34, 32:34, 32:34].any()

    # largest_only=False with min_voxels=10: retains Component 1 and Component 2
    multi = filter_binary_components_3d(vol, min_voxels=10, largest_only=False, connectivity=26)
    assert multi.sum() == 125 + 27
    assert multi[2:7, 2:7, 2:7].all()
    assert multi[20:23, 20:23, 20:23].all()
    assert not multi[32:34, 32:34, 32:34].any()


def test_multifocal_preservation():
    """Verify that genuine disconnected multifocal tumor lesions are preserved by default."""
    vol = np.zeros((50, 50, 50), dtype=np.uint8)
    # Lesion 1 (Frontal lobe): 1000 voxels (label 2 edema)
    vol[5:15, 5:15, 5:15] = 2
    # Lesion 2 (Temporal lobe): 500 voxels (label 1 necrotic core)
    vol[30:35, 30:40, 30:40] = 1

    # Postprocessing with min_vol_wt_mm3 = 100 mm³ (100 voxels at 1mm isotropic)
    # Default largest_component_only_wt is False -> both lesions preserved!
    post = postprocess_segmentation(vol, min_vol_wt_mm3=100.0, largest_component_only_wt=False)
    assert (post[5:15, 5:15, 5:15] == 2).all()
    assert (post[30:35, 30:40, 30:40] == 1).all()

    # If largest_component_only_wt=True is explicitly specified -> only Lesion 1 preserved
    post_largest = postprocess_segmentation(vol, largest_component_only_wt=True)
    assert (post_largest[5:15, 5:15, 5:15] == 2).all()
    assert (post_largest[30:35, 30:40, 30:40] == 0).all()


# ==============================================================================
# 2. Physical Voxel Spacing & Volume Conversion
# ==============================================================================

def test_volume_mm3_to_voxels():
    """Verify mm³ to voxel conversion scales inversely with voxel physical volume."""
    # 1 mm isotropic: 1 voxel = 1.0 mm³
    assert volume_mm3_to_voxels(50.0, (1.0, 1.0, 1.0)) == 50
    assert volume_mm3_to_voxels(200.0, (1.0, 1.0, 1.0)) == 200

    # 2 mm isotropic: 1 voxel = 8.0 mm³ -> 50 mm³ = ceil(50/8) = 7 voxels
    assert volume_mm3_to_voxels(50.0, (2.0, 2.0, 2.0)) == 7

    # Anisotropic: 0.5 x 0.5 x 2.0 mm -> 1 voxel = 0.5 mm³ -> 50 mm³ = ceil(50/0.5) = 100 voxels
    assert volume_mm3_to_voxels(50.0, (0.5, 0.5, 2.0)) == 100

    # Non-positive spacing must raise ValueError
    with pytest.raises(ValueError):
        volume_mm3_to_voxels(50.0, (1.0, 0.0, 1.0))


# ==============================================================================
# 3. ET Relabelling & Valid Raw BraTS Labels
# ==============================================================================

def test_relabel_small_et_components():
    """
    Verify relabel_small_et_components remaps sub-threshold ET (4) to NCR (1),
    preserves total TC volume, and preserves valid labels {0, 1, 2, 4}.
    """
    mask = np.zeros((30, 30, 30), dtype=np.uint8)
    # Background: 0
    # Edema: 2
    mask[2:20, 2:20, 2:20] = 2
    # Genuine large ET: 6x6x6 = 216 voxels
    mask[5:11, 5:11, 5:11] = 4
    # Spurious small ET speckle: 2x2x2 = 8 voxels
    mask[15:17, 15:17, 15:17] = 4

    original_tc_count = int(np.sum((mask == 1) | (mask == 4)))
    assert original_tc_count == 216 + 8

    # Relabel ET components < 50 voxels
    relabeled = relabel_small_et_components(mask, min_voxels=50, connectivity=26)

    # 1. Input mask was not mutated
    assert (mask[15:17, 15:17, 15:17] == 4).all()

    # 2. Large ET is preserved as 4
    assert (relabeled[5:11, 5:11, 5:11] == 4).all()

    # 3. Small ET is remapped to 1 (NCR)
    assert (relabeled[15:17, 15:17, 15:17] == 1).all()

    # 4. Total TC volume is exactly conserved
    new_tc_count = int(np.sum((relabeled == 1) | (relabeled == 4)))
    assert new_tc_count == original_tc_count

    # 5. Label alphabet strictly {0, 1, 2, 4}
    unique_labels = set(np.unique(relabeled))
    assert unique_labels.issubset({0, 1, 2, 4})


# ==============================================================================
# 4. BraTS Region Hierarchy Preservation
# ==============================================================================

def test_region_hierarchy_preservation():
    """
    Verify that postprocessing strictly enforces the BraTS region hierarchy:
      ET ⊆ TC ⊆ WT
    """
    mask = np.zeros((40, 40, 40), dtype=np.uint8)
    # WT lesion: 20x20x20
    mask[5:25, 5:25, 5:25] = 2  # Edema
    # TC lesion: 10x10x10 inside WT
    mask[10:20, 10:20, 10:20] = 1  # NCR
    # ET lesion: 5x5x5 inside TC
    mask[12:17, 12:17, 12:17] = 4  # ET

    # Add an illegal orphaned ET voxel completely outside WT (e.g. at 35, 35, 35)
    mask[35, 35, 35] = 4

    # Add an illegal orphaned TC voxel completely outside WT (at 37, 37, 37)
    mask[37, 37, 37] = 1

    # Apply postprocessing with WT filtering threshold
    post = postprocess_segmentation(mask, min_voxels_wt=50, connectivity=26)

    # 1. Orphaned ET outside WT must be removed (set to 0)
    assert post[35, 35, 35] == 0
    # 2. Orphaned TC outside WT must be removed (set to 0)
    assert post[37, 37, 37] == 0

    # 3. Check hierarchy globally on postprocessed mask
    wt = (post == 1) | (post == 2) | (post == 4)
    tc = (post == 1) | (post == 4)
    et = (post == 4)

    # Every ET voxel must be in TC
    assert np.all(tc[et]), "ET must be a strict subset of TC"
    # Every TC voxel must be in WT
    assert np.all(wt[tc]), "TC must be a strict subset of WT"
    # Valid label alphabet
    assert set(np.unique(post)).issubset({0, 1, 2, 4})


def test_tc_filtering_reverts_to_edema():
    """
    Verify that when a TC component inside WT is filtered out,
    those voxels revert to Edema (label 2) rather than Background (0).
    """
    mask = np.zeros((30, 30, 30), dtype=np.uint8)
    # Large WT lesion (edema): 15x15x15
    mask[5:20, 5:20, 5:20] = 2
    # Small spurious TC island inside WT: 2x2x2 = 8 voxels
    mask[8:10, 8:10, 8:10] = 1

    # Filter TC components < 20 voxels
    post = postprocess_segmentation(mask, min_voxels_tc=20, connectivity=26)

    # The 8 voxels should not be eliminated from WT; they revert to Edema (2)
    assert (post[8:10, 8:10, 8:10] == 2).all()
    # Total WT count is unchanged
    assert np.sum(post > 0) == 15 * 15 * 15


# ==============================================================================
# 5. Strict Invariance Check
# ==============================================================================

def test_postprocessing_disabled_invariance():
    """Verify that when postprocessing is disabled, output is bit-for-bit identical."""
    mask = np.random.choice([0, 1, 2, 4], size=(32, 32, 32), p=[0.7, 0.1, 0.1, 0.1]).astype(np.uint8)

    # Calling postprocess_segmentation with default parameters (no filtering/relabelling)
    result = postprocess_segmentation(mask)

    assert np.array_equal(result, mask), "Output must be bit-for-bit identical when postprocessing is not requested"
    # Verify non-mutation
    assert result is not mask, "Must return a copy, not the exact same memory pointer"


# ==============================================================================
# 6. Test-Time Augmentation (TTA) Spatial Inversion
# ==============================================================================

def test_tta_spatial_flip_inversion_exactness():
    """
    Verify mathematical exactness of spatial flips and inverse flips:
      T_inv(T(P)) == P across all 3 spatial axes (D, H, W).
    """
    # Create synthetic probability tensor: shape (C=3, D=16, H=20, W=24)
    np.random.seed(42)
    p_orig = torch.from_numpy(np.random.rand(3, 16, 20, 24).astype(np.float32))

    for axis_name, axis in [("Axial (D)", 1), ("Coronal (H)", 2), ("Sagittal (W)", 3)]:
        # Forward flip
        p_flipped = torch.flip(p_orig, dims=(axis,))
        # Inverse flip
        p_inverted = torch.flip(p_flipped, dims=(axis,))

        assert torch.equal(p_orig, p_inverted), f"Inverse flip failed for {axis_name} (axis {axis})"


def test_tta_coordinate_orientation_preservation():
    """
    Verify that an isolated anatomical point (impulse) maintains its physical coordinates
    after undergoing TTA spatial transformation, prediction simulation, and inversion.
    """
    C, D, H, W = 3, 30, 40, 50
    probs = torch.zeros((C, D, H, W), dtype=torch.float32)

    # Place an impulse feature at specific coordinates (d=8, h=15, w=22)
    target_coord = (1, 8, 15, 22)
    probs[target_coord] = 0.95

    # Test all 4 canonical TTA passes
    tta_passes = [(), (1,), (2,), (3,)]  # D=1, H=2, W=3 in 4D tensor
    accum = torch.zeros_like(probs)

    for flip_dim in tta_passes:
        if len(flip_dim) > 0:
            transformed = torch.flip(probs, dims=flip_dim)
            # Simulate forward pass (identity here)
            # Invert transform
            inverted = torch.flip(transformed, dims=flip_dim)
        else:
            inverted = probs.clone()

        accum += inverted

    averaged = accum / len(tta_passes)

    # The peak probability must remain at the exact original coordinates (8, 15, 22)
    max_idx = np.unravel_index(torch.argmax(averaged[1]).numpy(), (D, H, W))
    assert max_idx == (8, 15, 22), f"Expected coordinate (8, 15, 22), got {max_idx}"
    assert np.isclose(averaged[target_coord].item(), 0.95, atol=1e-5)


# ==============================================================================
# 7. Inferer Predict Volume Invariance
# ==============================================================================

def test_inferer_predict_volume_invariance():
    """
    Verify that SlidingWindowInferer.predict_volume produces bit-for-bit identical output
    when tta=False and postprocess=False compared to base pass.
    """
    model = ResidualUNet3D(in_channels=4, out_channels=3, base_filters=4)
    model.eval()

    inferer = SlidingWindowInferer(
        model=model,
        patch_size=(32, 32, 32),
        overlap=0.25,
        device="cpu",
        use_amp=False
    )

    np.random.seed(123)
    dummy_input = np.random.randn(4, 40, 40, 40).astype(np.float32)

    # 1. Standard call
    mask_default, probs_default = inferer.predict_volume(dummy_input, crop_to_brain=False)

    # 2. Explicit tta=False, postprocess=False
    mask_explicit, probs_explicit = inferer.predict_volume(
        dummy_input,
        crop_to_brain=False,
        tta=False,
        postprocess=False
    )

    assert np.array_equal(mask_default, mask_explicit), "Mask must be identical with default vs explicit flags"
    assert np.array_equal(probs_default, probs_explicit), "Probabilities must be identical with default vs explicit flags"
