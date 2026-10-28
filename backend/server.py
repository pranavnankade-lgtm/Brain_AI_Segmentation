"""
BrainVision 3D - FastAPI Inference & Analysis Server for BraTS 2020 Tumor Segmentation
Hardware Optimized: NVIDIA RTX 3050 (6 GB VRAM)

Endpoints:
- GET  /api/status: System & GPU telemetry (VRAM, CUDA, active model)
- POST /api/segment: Multi-modal NIfTI segmentation with sliding-window inference
- POST /api/segment_synthetic: Immediate benchmark inference on synthetic BraTS anatomy
- GET  /api/download_seg/{task_id}: Download generated NIfTI segmentation mask (.nii.gz)
"""

import os
import io
import uuid
import tempfile
from typing import Optional, Dict, Tuple

import numpy as np
import nibabel as nib
import torch
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware

from .models.unet3d import ResidualUNet3D
from .dataset import normalize_intensity, generate_synthetic_case
from .inference import SlidingWindowInferer, compute_volumetrics, save_segmentation_nifti

app = FastAPI(
    title="BrainVision 3D - BraTS Tumor Segmentation API",
    version="2.0.0",
    description="Clinical multi-modal brain tumor segmentation workstation backend"
)

# Enable CORS for browser client
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model & inferer cache
MODEL = None
INFERER = None
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TEMP_DIR = tempfile.mkdtemp(prefix="brainvision_seg_")


def get_gpu_telemetry() -> Dict:
    """Retrieve GPU memory and hardware telemetry."""
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        total_gb = props.total_memory / (1024 ** 3)
        allocated_gb = torch.cuda.memory_allocated(0) / (1024 ** 3)
        reserved_gb = torch.cuda.memory_reserved(0) / (1024 ** 3)
        free_gb = total_gb - reserved_gb
        return {
            "cuda_available": True,
            "device_name": torch.cuda.get_device_name(0),
            "vram_total_gb": round(total_gb, 2),
            "vram_allocated_gb": round(allocated_gb, 2),
            "vram_free_gb": round(free_gb, 2)
        }
    return {
        "cuda_available": False,
        "device_name": "CPU Host",
        "vram_total_gb": 0.0,
        "vram_allocated_gb": 0.0,
        "vram_free_gb": 0.0
    }


def load_model(checkpoint_path: Optional[str] = None):
    """Initialize or load 3D U-Net model and sliding window inferer."""
    global MODEL, INFERER, DEVICE
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    base_filters = 16  # Optimal for 6 GB VRAM
    model = ResidualUNet3D(in_channels=4, out_channels=4, base_filters=base_filters)

    if checkpoint_path and os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=DEVICE)
        state_dict = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
        model.load_state_dict(state_dict)
        print(f"Loaded checkpoint from: {checkpoint_path}")
    else:
        # Default checkpoints lookup
        default_ckpts = [
            "checkpoints/best_model.pth",
            "checkpoints/latest_model.pth",
            os.path.join(os.path.dirname(__file__), "checkpoints", "best_model.pth")
        ]
        loaded = False
        for path in default_ckpts:
            if os.path.exists(path):
                ckpt = torch.load(path, map_location=DEVICE)
                state_dict = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
                model.load_state_dict(state_dict)
                print(f"Loaded default model weights from: {path}")
                loaded = True
                break
        if not loaded:
            print("Notice: Initialized ResidualUNet3D with initial weights (trained weights not found yet).")

    model.to(DEVICE).eval()
    MODEL = model
    INFERER = SlidingWindowInferer(
        model=model,
        patch_size=(96, 96, 96),
        overlap=0.5,
        device=DEVICE,
        use_amp=(DEVICE == "cuda")
    )
    return INFERER


@app.on_event("startup")
async def startup_event():
    load_model()


@app.get("/api/status")
async def get_status():
    """System health check and GPU hardware status."""
    telemetry = get_gpu_telemetry()
    return {
        "status": "online",
        "service": "BrainVision 3D BraTS Segmentation Engine",
        "version": "2.0.0",
        "telemetry": telemetry,
        "model": {
            "name": "Residual 3D U-Net (BraTS 2020)",
            "base_filters": 16,
            "patch_size": [96, 96, 96],
            "input_modalities": ["T1", "T1ce", "T2", "FLAIR"],
            "labels": {
                "1": "Necrotic & Non-Enhancing Core (NCR)",
                "2": "Peritumoral Edema (ED)",
                "4": "Enhancing Tumor (ET)"
            }
        }
    }


def _read_nifti_bytes(file_bytes: bytes, filename: str) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float]]:
    """Parse NIfTI bytes into normalized numpy array, affine, and zooms."""
    import gzip
    if filename.endswith(".gz"):
        try:
            decompressed = gzip.decompress(file_bytes)
            fh = nib.FileHolder(fileobj=io.BytesIO(decompressed))
            nii = nib.Nifti1Image.from_file_map({'header': fh, 'image': fh})
        except Exception:
            fh = nib.FileHolder(fileobj=io.BytesIO(file_bytes))
            nii = nib.Nifti1Image.from_file_map({'header': fh, 'image': fh})
    else:
        fh = nib.FileHolder(fileobj=io.BytesIO(file_bytes))
        nii = nib.Nifti1Image.from_file_map({'header': fh, 'image': fh})

    data = nii.get_fdata(dtype=np.float32)
    # Convert BraTS (240, 240, 155) -> (155, 240, 240) = (D, H, W)
    if data.ndim == 3 and data.shape == (240, 240, 155):
        data = np.transpose(data, (2, 0, 1))

    zooms = nii.header.get_zooms()[:3]
    return normalize_intensity(data), nii.affine, zooms


@app.post("/api/segment")
async def run_segmentation(
    t1: Optional[UploadFile] = File(None),
    t1ce: Optional[UploadFile] = File(None),
    t2: Optional[UploadFile] = File(None),
    flair: Optional[UploadFile] = File(None),
    single_file: Optional[UploadFile] = File(None)
):
    """
    Execute 3D patch-based segmentation on uploaded MRI modalities.
    Accepts all 4 BraTS modalities or a single volume with pseudo-multimodal expansion.
    """
    global INFERER
    if INFERER is None:
        INFERER = load_model()

    try:
        modality_arrays = []
        affine = None
        zooms = (1.0, 1.0, 1.0)

        # Case 1: Separate 4 modalities provided
        if t1 and t1ce and t2 and flair:
            for upload_f in [t1, t1ce, t2, flair]:
                b = await upload_f.read()
                arr, aff, z = _read_nifti_bytes(b, upload_f.filename)
                modality_arrays.append(arr)
                if affine is None:
                    affine = aff
                    zooms = z
            volume_4ch = np.stack(modality_arrays, axis=0)

        # Case 2: Single multi-channel or single modality provided
        elif single_file is not None or t1 is not None or flair is not None:
            f = single_file or t1 or flair
            b = await f.read()
            arr, aff, z = _read_nifti_bytes(b, f.filename)
            affine = aff
            zooms = z

            if arr.ndim == 4 and arr.shape[0] == 4:
                volume_4ch = arr
            else:
                # Replicate single scan into 4 channels
                volume_4ch = np.stack([arr, arr, arr, arr], axis=0)
        else:
            raise HTTPException(status_code=400, detail="Please upload either all 4 BraTS modalities (t1, t1ce, t2, flair) or a single_file.")

        # Run sliding-window inference strictly within RTX 3050 6GB VRAM
        pred_mask, _ = INFERER.predict_volume(volume_4ch, crop_to_brain=True)

        # Volumetrics calculation
        volumetrics = compute_volumetrics(pred_mask, voxel_spacing=zooms, affine=affine)

        # Save output NIfTI to temporary storage for download
        task_id = str(uuid.uuid4())
        out_nii_path = os.path.join(TEMP_DIR, f"{task_id}_seg.nii.gz")
        save_segmentation_nifti(pred_mask, out_nii_path, affine=affine)

        D, H, W = pred_mask.shape

        return {
            "status": "success",
            "task_id": task_id,
            "dimensions": {"depth": D, "height": H, "width": W},
            "voxel_spacing": {"dx": zooms[0], "dy": zooms[1], "dz": zooms[2]},
            "volumetrics": volumetrics,
            "download_url": f"/api/download_seg/{task_id}"
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Segmentation failed: {str(e)}")


@app.post("/api/segment_synthetic")
async def run_synthetic_benchmark():
    """
    Execute instant sliding-window benchmark on realistic synthetic BraTS volume.
    Useful for demonstration and automated testing.
    """
    global INFERER
    if INFERER is None:
        INFERER = load_model()

    temp_case_dir = os.path.join(TEMP_DIR, "synthetic_case")
    case_path = generate_synthetic_case(temp_case_dir, subject_id="BraTS20_Demo")

    # Load the 4 modalities
    mods = []
    affine = None
    for m in ['t1', 't1ce', 't2', 'flair']:
        p = os.path.join(case_path, f"BraTS20_Demo_{m}.nii.gz")
        nii = nib.load(p)
        arr = nii.get_fdata(dtype=np.float32)
        if arr.shape == (240, 240, 155):
            arr = np.transpose(arr, (2, 0, 1))
        if affine is None:
            affine = nii.affine
        mods.append(normalize_intensity(arr))

    volume_4ch = np.stack(mods, axis=0)

    # Perform sliding window inference
    pred_mask, _ = INFERER.predict_volume(volume_4ch, crop_to_brain=True)
    volumetrics = compute_volumetrics(pred_mask, voxel_spacing=(1.0, 1.0, 1.0), affine=affine)

    task_id = str(uuid.uuid4())
    out_path = os.path.join(TEMP_DIR, f"{task_id}_seg.nii.gz")
    save_segmentation_nifti(pred_mask, out_path, affine=affine)

    return {
        "status": "success",
        "benchmark": "Synthetic BraTS 2020 Case (240x240x155)",
        "task_id": task_id,
        "volumetrics": volumetrics,
        "download_url": f"/api/download_seg/{task_id}"
    }


@app.get("/api/download_seg/{task_id}")
async def download_segmentation(task_id: str):
    """Download segmentation mask file (.nii.gz)."""
    file_path = os.path.join(TEMP_DIR, f"{task_id}_seg.nii.gz")
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Segmentation file not found or expired.")
    return FileResponse(
        file_path,
        media_type="application/gzip",
        filename=f"brats_segmentation_{task_id[:8]}.nii.gz"
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
