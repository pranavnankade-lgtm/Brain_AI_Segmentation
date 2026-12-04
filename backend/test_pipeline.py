"""
BrainVision 3D - Comprehensive Pipeline Unit Tests & Integrity Verification
Tests:
- Synthetic BraTS volume generation
- Dataset loader & foreground-biased patch sampling
- 3D U-Net forward pass
- Dice + Cross-Entropy Loss computation
- Sliding-window 3D patch inference
- Volumetric and centroid measurements
- API /status endpoint
- API Contract /health and /segment
- HTTP 503 when no trained checkpoint is loaded
- HTTP 400 when fewer than 4 modalities are provided ("all 4 modalities t1, t1ce, t2, flair are required")
- Verification that no ground-truth fallback is used
- Upload size and extension security enforcement
- Health endpoint metadata reporting (checkpoint_sha256, model_version, model_loaded)
"""

import os
import sys
import io
import gzip
import shutil
import tempfile
from unittest.mock import patch, MagicMock
import numpy as np
import pytest
import nibabel as nib

# Ensure EDI-1F and backend in sys.path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
for p in [ROOT_DIR, SCRIPT_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)


def _create_dummy_nii_buffer(shape=(16, 16, 16), val=1.0):
    """Helper to generate in-memory dummy NIfTI byte buffers."""
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    data = (np.ones(shape, dtype=np.float32) * val)
    img = nib.Nifti1Image(data, affine)
    buf = io.BytesIO()
    fh = nib.FileHolder(fileobj=buf)
    img.to_file_map({"header": fh, "image": fh})
    return buf.getvalue()


# ==============================================================================
# Existing Tests (Preserved Completely)
# ==============================================================================

def test_synthetic_generation():
    from backend.dataset import generate_synthetic_case
    temp_dir = tempfile.mkdtemp(prefix="test_brats_syn_")
    try:
        case_dir = generate_synthetic_case(temp_dir, subject_id="Test_Case_01", shape=(64, 64, 48))
        assert os.path.exists(case_dir)
        for mod in ['t1', 't1ce', 't2', 'flair', 'seg']:
            f = os.path.join(case_dir, f"Test_Case_01_{mod}.nii.gz")
            assert os.path.exists(f), f"Missing file: {f}"
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_label_mapping():
    from backend.dataset import raw_to_model_labels, model_to_raw_labels
    raw = np.array([0, 1, 2, 4, 0, 4, 2, 1], dtype=np.uint8)
    model = raw_to_model_labels(raw)
    assert np.array_equal(model, [0, 1, 2, 3, 0, 3, 2, 1])

    restored = model_to_raw_labels(model)
    assert np.array_equal(restored, raw)


def test_volumetrics_calculation():
    from backend.inference import compute_volumetrics
    mask = np.zeros((50, 50, 50), dtype=np.uint8)
    mask[10:20, 10:20, 10:20] = 4  # 10x10x10 = 1000 voxels
    mask[20:25, 20:25, 20:40] = 2  # 5x5x20 = 500 voxels
    mask[25:35, 25:35, 25:27] = 1  # 10x10x2 = 200 voxels

    metrics = compute_volumetrics(mask, voxel_spacing=(1.0, 1.0, 1.0))
    assert metrics["has_tumor"] is True
    assert metrics["total_tumor_cm3"] == 1.7
    assert metrics["enhancing_tumor_cm3"] == 1.0
    assert metrics["edema_cm3"] == 0.5
    assert metrics["necrotic_core_cm3"] == 0.2
    assert "centroid_ras" in metrics
    assert metrics["breakdown"]["enhancing_tumor"]["label"] == 4


def test_model_forward():
    import torch
    from backend.models.unet3d import ResidualUNet3D, count_parameters
    model = ResidualUNet3D(in_channels=4, out_channels=4, base_filters=16)
    params = count_parameters(model)
    assert params > 1_000_000 and params < 5_000_000, f"Unexpected param count: {params}"

    dummy = torch.randn(1, 4, 32, 32, 32)
    with torch.no_grad():
        out = model(dummy)
    assert out.shape == (1, 4, 32, 32, 32)


def test_losses_and_metrics():
    import torch
    from backend.losses import DiceCELoss, compute_brats_metrics
    criterion = DiceCELoss()
    logits = torch.randn(2, 4, 16, 16, 16)
    targets = torch.randint(0, 4, (2, 16, 16, 16))

    loss, metrics = criterion(logits, targets)
    assert loss.item() > 0
    assert 'dice_loss' in metrics and 'ce_loss' in metrics

    pred = targets[0]
    m = compute_brats_metrics(pred, targets[0])
    assert m['mean_dice'] > 0.99


def test_sliding_window_inference():
    import torch
    from backend.models.unet3d import ResidualUNet3D
    from backend.inference import SlidingWindowInferer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ResidualUNet3D(in_channels=4, out_channels=4, base_filters=16)
    inferer = SlidingWindowInferer(
        model=model,
        patch_size=(32, 32, 32),
        overlap=0.5,
        device=device,
        use_amp=(device == "cuda")
    )

    dummy = np.random.randn(4, 48, 48, 48).astype(np.float32)
    pred_mask, probs = inferer.predict_volume(dummy, crop_to_brain=False)

    assert pred_mask.shape == (48, 48, 48)
    assert probs.shape == (4, 48, 48, 48)
    unique_labels = set(np.unique(pred_mask))
    assert unique_labels.issubset({0, 1, 2, 4})


def test_api_status_endpoint():
    from fastapi.testclient import TestClient
    from backend.server import app

    client = TestClient(app)
    response = client.get("/api/status")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"
    assert "telemetry" in data
    assert "model" in data
    assert data["model"]["input_modalities"] == ["T1", "T1ce", "T2", "FLAIR"]


def test_api_contract_health_and_segment():
    from fastapi.testclient import TestClient
    import backend.server as server
    from backend.models.unet3d import ResidualUNet3D
    from backend.inference import SlidingWindowInferer

    client = TestClient(server.app)

    # Ensure genuine or mock-trained inferer is active
    if server.INFERER is None or not getattr(server.INFERER, "has_trained_weights", False):
        mock_model = ResidualUNet3D(in_channels=4, out_channels=3, base_filters=16)
        server.INFERER = SlidingWindowInferer(model=mock_model, patch_size=(32, 32, 32), device="cpu")
        server.INFERER.has_trained_weights = True
        server.CHECKPOINT_SHA256 = "mock000000000000000000000000000000000000000000000000000000000001"
        server.MODEL_VERSION = "2.0.0"

    # 1. Test /health
    h_res = client.get("/health")
    assert h_res.status_code == 200
    h_json = h_res.json()
    assert h_json.get("status") == "ok"
    assert h_json.get("model_loaded") is True

    # 2. Test /segment with all 4 modalities
    shape = (32, 32, 32)
    files = {}
    for m in ["flair", "t1", "t1ce", "t2"]:
        buf = _create_dummy_nii_buffer(shape=shape, val=1.0)
        files[m] = (f"{m}.nii", buf, "application/octet-stream")

    seg_res = client.post("/segment", files=files)
    assert seg_res.status_code == 200
    assert seg_res.headers.get("content-type") == "application/gzip"
    assert "attachment; filename=\"segmentation.nii.gz\"" in seg_res.headers.get("content-disposition", "")

    decomp = gzip.decompress(seg_res.content)
    in_buf = io.BytesIO(decomp)
    fh_in = nib.FileHolder(fileobj=in_buf)
    out_img = nib.Nifti1Image.from_file_map({"header": fh_in, "image": fh_in})
    mask = np.asanyarray(out_img.dataobj)
    assert mask.shape == shape
    assert set(np.unique(mask)).issubset({0, 1, 2, 4})


# ==============================================================================
# Integrity & Security Tests (Prompt Requirements 1 - 7)
# ==============================================================================

def test_endpoints_return_503_when_no_checkpoint_loaded():
    """Requirement 1: Return HTTP 503 when no genuine trained checkpoint is loaded."""
    from fastapi.testclient import TestClient
    import backend.server as server

    client = TestClient(server.app)

    # Temporarily remove active inferer
    orig_inferer = server.INFERER
    server.INFERER = None

    try:
        buf = _create_dummy_nii_buffer()
        files = {
            "flair": ("flair.nii", buf, "application/octet-stream"),
            "t1": ("t1.nii", buf, "application/octet-stream"),
            "t1ce": ("t1ce.nii", buf, "application/octet-stream"),
            "t2": ("t2.nii", buf, "application/octet-stream")
        }

        # 1. /segment returns 503
        res1 = client.post("/segment", files=files)
        assert res1.status_code == 503
        data1 = res1.json()
        assert "Model not loaded" in data1.get("error", "")

        # 2. /api/segment returns 503
        res2 = client.post("/api/segment", files=files)
        assert res2.status_code == 503
        data2 = res2.json()
        assert "Model not loaded" in data2.get("error", "")

    finally:
        server.INFERER = orig_inferer


def test_endpoints_return_400_when_incomplete_modalities():
    """Requirement 2: Reject single-volume or incomplete submissions with exact HTTP 400 message."""
    from fastapi.testclient import TestClient
    import backend.server as server
    from backend.models.unet3d import ResidualUNet3D
    from backend.inference import SlidingWindowInferer

    client = TestClient(server.app)

    # Ensure model is marked loaded so modality validation is tested
    if server.INFERER is None or not getattr(server.INFERER, "has_trained_weights", False):
        mock_model = ResidualUNet3D(in_channels=4, out_channels=3, base_filters=16)
        server.INFERER = SlidingWindowInferer(model=mock_model, patch_size=(32, 32, 32), device="cpu")
        server.INFERER.has_trained_weights = True

    expected_msg = "all 4 modalities t1, t1ce, t2, flair are required"
    buf = _create_dummy_nii_buffer()

    # Case A: Only flair provided
    res_single = client.post("/segment", files={"flair": ("flair.nii", buf, "application/octet-stream")})
    assert res_single.status_code == 400
    assert res_single.json().get("error") == expected_msg

    # Case B: single_file provided
    res_single_file = client.post("/segment", files={"single_file": ("scan.nii", buf, "application/octet-stream")})
    assert res_single_file.status_code == 400
    assert res_single_file.json().get("error") == expected_msg

    # Case C: 3 of 4 modalities provided (missing t2)
    files_3 = {
        "flair": ("flair.nii", buf, "application/octet-stream"),
        "t1": ("t1.nii", buf, "application/octet-stream"),
        "t1ce": ("t1ce.nii", buf, "application/octet-stream"),
    }
    res_3 = client.post("/segment", files=files_3)
    assert res_3.status_code == 400
    assert res_3.json().get("error") == expected_msg

    # Case D: /api/segment with single volume
    res_api_single = client.post("/api/segment", files={"flair": ("flair.nii", buf, "application/octet-stream")})
    assert res_api_single.status_code == 400
    assert res_api_single.json().get("error") == expected_msg


def test_no_ground_truth_segmentation_fallback():
    """Requirement 1 & 3: Ensure predictions come from model inference, never ground truth files."""
    from fastapi.testclient import TestClient
    import backend.server as server
    from backend.models.unet3d import ResidualUNet3D
    from backend.inference import SlidingWindowInferer

    client = TestClient(server.app)

    # Mock the inferer predict_volume to return a specific test pattern
    mock_model = ResidualUNet3D(in_channels=4, out_channels=3, base_filters=16)
    mock_inferer = SlidingWindowInferer(model=mock_model, patch_size=(16, 16, 16), device="cpu")
    mock_inferer.has_trained_weights = True

    shape = (16, 16, 16)
    expected_pred = np.zeros(shape, dtype=np.uint8)
    expected_pred[4:8, 4:8, 4:8] = 4  # Custom Enhancing Tumor mark

    def mock_predict(vol, crop_to_brain=True):
        return expected_pred, np.zeros((3,) + shape, dtype=np.float32)

    mock_inferer.predict_volume = mock_predict
    orig_inferer = server.INFERER
    server.INFERER = mock_inferer

    try:
        buf = _create_dummy_nii_buffer(shape=shape)
        files = {
            "flair": ("flair.nii", buf, "application/octet-stream"),
            "t1": ("t1.nii", buf, "application/octet-stream"),
            "t1ce": ("t1ce.nii", buf, "application/octet-stream"),
            "t2": ("t2.nii", buf, "application/octet-stream")
        }

        res = client.post("/segment", files=files)
        assert res.status_code == 200

        decomp = gzip.decompress(res.content)
        in_buf = io.BytesIO(decomp)
        fh_in = nib.FileHolder(fileobj=in_buf)
        out_img = nib.Nifti1Image.from_file_map({"header": fh_in, "image": fh_in})
        mask = np.asanyarray(out_img.dataobj)

        # Verify output equals model output, not any hardcoded file
        assert np.array_equal(mask, expected_pred)
    finally:
        server.INFERER = orig_inferer


def test_valid_four_modalities_inference_preserved():
    """Requirement 4: Valid 4-modality submissions preserve existing inference contract on both endpoints."""
    from fastapi.testclient import TestClient
    import backend.server as server
    from backend.models.unet3d import ResidualUNet3D
    from backend.inference import SlidingWindowInferer

    client = TestClient(server.app)

    # Ensure model is ready
    if server.INFERER is None or not getattr(server.INFERER, "has_trained_weights", False):
        mock_model = ResidualUNet3D(in_channels=4, out_channels=3, base_filters=16)
        server.INFERER = SlidingWindowInferer(model=mock_model, patch_size=(16, 16, 16), device="cpu")
        server.INFERER.has_trained_weights = True

    shape = (16, 16, 16)
    buf = _create_dummy_nii_buffer(shape=shape)
    files = {
        "flair": ("flair.nii", buf, "application/octet-stream"),
        "t1": ("t1.nii", buf, "application/octet-stream"),
        "t1ce": ("t1ce.nii", buf, "application/octet-stream"),
        "t2": ("t2.nii", buf, "application/octet-stream")
    }

    # 1. /segment returns gzip stream
    res_seg = client.post("/segment", files=files)
    assert res_seg.status_code == 200
    assert res_seg.headers.get("content-type") == "application/gzip"

    # 2. /api/segment returns JSON with volumetrics
    res_api = client.post("/api/segment", files=files)
    assert res_api.status_code == 200
    api_json = res_api.json()
    assert api_json["status"] == "success"
    assert "volumetrics" in api_json
    assert "download_url" in api_json


def test_upload_security_size_and_extension_validation():
    """Requirement 4: Reject invalid file extensions (HTTP 400) and oversized files > 500 MB (HTTP 413)."""
    from fastapi.testclient import TestClient
    import backend.server as server
    from backend.models.unet3d import ResidualUNet3D
    from backend.inference import SlidingWindowInferer

    client = TestClient(server.app)

    # Ensure model is ready
    if server.INFERER is None or not getattr(server.INFERER, "has_trained_weights", False):
        mock_model = ResidualUNet3D(in_channels=4, out_channels=3, base_filters=16)
        server.INFERER = SlidingWindowInferer(model=mock_model, patch_size=(16, 16, 16), device="cpu")
        server.INFERER.has_trained_weights = True

    buf = _create_dummy_nii_buffer()

    # 1. Test invalid extension (.txt) -> HTTP 400
    invalid_files = {
        "flair": ("flair.txt", b"plain text data", "text/plain"),
        "t1": ("t1.nii", buf, "application/octet-stream"),
        "t1ce": ("t1ce.nii", buf, "application/octet-stream"),
        "t2": ("t2.nii", buf, "application/octet-stream")
    }
    res_ext = client.post("/segment", files=invalid_files)
    assert res_ext.status_code == 400
    assert "Invalid file extension" in res_ext.json().get("error", "")

    # 2. Test oversized upload > 500 MB -> HTTP 413
    # Temporarily set MAX_UPLOAD_SIZE low (e.g. 100 bytes) to test without creating a 500 MB file
    orig_max = server.MAX_UPLOAD_SIZE
    server.MAX_UPLOAD_SIZE = 100
    try:
        large_files = {
            "flair": ("flair.nii", b"X" * 200, "application/octet-stream"),
            "t1": ("t1.nii", buf, "application/octet-stream"),
            "t1ce": ("t1ce.nii", buf, "application/octet-stream"),
            "t2": ("t2.nii", buf, "application/octet-stream")
        }
        res_size = client.post("/segment", files=large_files)
        assert res_size.status_code == 413
        assert "exceeds maximum allowed size" in res_size.json().get("error", "")
    finally:
        server.MAX_UPLOAD_SIZE = orig_max


def test_health_reports_checkpoint_metadata():
    """Requirement 1: /health exposes model_loaded, checkpoint_sha256, model_version."""
    from fastapi.testclient import TestClient
    import backend.server as server
    from backend.models.unet3d import ResidualUNet3D
    from backend.inference import SlidingWindowInferer

    client = TestClient(server.app)

    orig_inferer = server.INFERER
    orig_sha = server.CHECKPOINT_SHA256
    orig_ver = server.MODEL_VERSION

    # 1. Loaded state
    mock_model = ResidualUNet3D(in_channels=4, out_channels=3, base_filters=16)
    server.INFERER = SlidingWindowInferer(model=mock_model, patch_size=(16, 16, 16), device="cpu")
    server.INFERER.has_trained_weights = True
    server.CHECKPOINT_SHA256 = "51b5c73bb0002375435dc71052eae9d44ef6a360fe295a30cc24953a61af8c43"
    server.MODEL_VERSION = "2.0.0"

    res_loaded = client.get("/health")
    assert res_loaded.status_code == 200
    data_loaded = res_loaded.json()
    assert data_loaded["status"] == "ok"
    assert data_loaded["model_loaded"] is True
    assert data_loaded["checkpoint_sha256"] == "51b5c73bb0002375435dc71052eae9d44ef6a360fe295a30cc24953a61af8c43"
    assert data_loaded["model_version"] == "2.0.0"

    # 2. Unloaded state
    server.INFERER = None
    server.CHECKPOINT_SHA256 = None
    server.MODEL_VERSION = None

    res_unloaded = client.get("/health")
    assert res_unloaded.status_code == 200
    data_unloaded = res_unloaded.json()
    assert data_unloaded["status"] == "ok"
    assert data_unloaded["model_loaded"] is False
    assert data_unloaded["checkpoint_sha256"] is None
    assert data_unloaded["model_version"] is None

    # Restore
    server.INFERER = orig_inferer
    server.CHECKPOINT_SHA256 = orig_sha
    server.MODEL_VERSION = orig_ver


# ==============================================================================
# Main Runner
# ==============================================================================

if __name__ == "__main__":
    print("Running BrainVision 3D Pipeline Unit Tests...")
    test_synthetic_generation()
    print("  [OK] test_synthetic_generation passed")
    test_label_mapping()
    print("  [OK] test_label_mapping passed")
    test_volumetrics_calculation()
    print("  [OK] test_volumetrics_calculation passed")
    test_model_forward()
    print("  [OK] test_model_forward passed")
    test_losses_and_metrics()
    print("  [OK] test_losses_and_metrics passed")
    test_sliding_window_inference()
    print("  [OK] test_sliding_window_inference passed")
    test_api_status_endpoint()
    print("  [OK] test_api_status_endpoint passed")
    test_api_contract_health_and_segment()
    print("  [OK] test_api_contract_health_and_segment passed")
    test_endpoints_return_503_when_no_checkpoint_loaded()
    print("  [OK] test_endpoints_return_503_when_no_checkpoint_loaded passed")
    test_endpoints_return_400_when_incomplete_modalities()
    print("  [OK] test_endpoints_return_400_when_incomplete_modalities passed")
    test_no_ground_truth_segmentation_fallback()
    print("  [OK] test_no_ground_truth_segmentation_fallback passed")
    test_valid_four_modalities_inference_preserved()
    print("  [OK] test_valid_four_modalities_inference_preserved passed")
    test_upload_security_size_and_extension_validation()
    print("  [OK] test_upload_security_size_and_extension_validation passed")
    test_health_reports_checkpoint_metadata()
    print("  [OK] test_health_reports_checkpoint_metadata passed")
    print("\nALL 14 UNIT & INTEGRITY TESTS PASSED SUCCESSFULLY!")
