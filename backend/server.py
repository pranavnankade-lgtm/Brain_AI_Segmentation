#!/usr/bin/env python3
"""
BrainVision 3D - Production FastAPI Inference Server for BraTS 2020 Tumor Segmentation
Part of Phase 5: Production Server Integration
Hardware Optimized: NVIDIA RTX 3050 (6 GB VRAM) on Windows

Endpoints:
- GET  /health          : Health and model readiness check (model_loaded, checkpoint_sha256, model_version)
- POST /segment         : Binary segmentation stream conforming to API_CONTRACT.md (.nii.gz)
- GET  /                : Serves BrainVision 3D browser workstation (index.html)
- GET  /api/status      : System & GPU telemetry (VRAM, CUDA, active model)
- POST /api/segment     : JSON-based segmentation with volumetrics metadata
- GET  /api/download_seg/{task_id} : Download segmentation mask file (.nii.gz)
- GET  /server-status   : Live GPU telemetry and control dashboard
"""

import os
import io
import sys
import gzip
import uuid
import hashlib
import tempfile
from contextlib import asynccontextmanager
from typing import Optional, Dict, Tuple, List

import numpy as np
import nibabel as nib
import torch
from fastapi import FastAPI, File, UploadFile, Request, HTTPException
from fastapi.responses import JSONResponse, Response, FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

# Ensure root and backend in sys.path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
for p in [ROOT_DIR, SCRIPT_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from backend.models.unet3d import ResidualUNet3D
    from backend.dataset import normalize_intensity
    from backend.inference import (
        SlidingWindowInferer,
        compute_volumetrics,
        save_segmentation_nifti
    )
except ImportError:
    from models.unet3d import ResidualUNet3D
    from dataset import normalize_intensity
    from inference import (
        SlidingWindowInferer,
        compute_volumetrics,
        save_segmentation_nifti
    )


# ==============================================================================
# Global State & Model Cache
# ==============================================================================

INFERER: Optional[SlidingWindowInferer] = None
LOADED_CHECKPOINT_PATH: Optional[str] = None
CHECKPOINT_SHA256: Optional[str] = None
MODEL_VERSION: Optional[str] = None
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
TEMP_DIR = tempfile.mkdtemp(prefix="brainvision_seg_")

MAX_UPLOAD_SIZE = 500 * 1024 * 1024  # 500 MB limit
ALLOWED_EXTENSIONS = (".nii", ".nii.gz")


def calculate_sha256(filepath: str) -> str:
    """Compute SHA-256 hash of a file on disk."""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def initialize_inferer():
    """
    Load genuine trained model checkpoint on startup.
    Sets INFERER.has_trained_weights = True only upon successful weight initialization.
    Does NOT use uninitialized random weights or ground-truth prediction fallbacks.
    """
    global INFERER, LOADED_CHECKPOINT_PATH, CHECKPOINT_SHA256, MODEL_VERSION, DEVICE
    DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
    INFERER = None
    LOADED_CHECKPOINT_PATH = None
    CHECKPOINT_SHA256 = None
    MODEL_VERSION = None

    custom_ckpt = os.getenv("BRAINVISION_CHECKPOINT_PATH")
    candidate_checkpoints = []
    if custom_ckpt:
        candidate_checkpoints.append(custom_ckpt)

    candidate_checkpoints.extend([
        os.path.join(ROOT_DIR, "backend", "checkpoints", "real_brats_run_001", "best_model.pth"),
        os.path.join(ROOT_DIR, "backend", "checkpoints", "best_model.pth"),
        os.path.join(ROOT_DIR, "backend", "checkpoints", "run_brats2020_64p", "best_model.pth"),
        os.path.join(ROOT_DIR, "backend", "checkpoints", "latest_model.pth"),
        os.path.join(ROOT_DIR, "backend", "checkpoints", "run_brats2020_64p", "latest_model.pth"),
        os.path.join(ROOT_DIR, "checkpoints", "best_model.pth"),
        os.path.join(SCRIPT_DIR, "checkpoints", "best_model.pth")
    ])

    for p in candidate_checkpoints:
        if p and os.path.isfile(p):
            try:
                ckpt = torch.load(p, map_location="cpu", weights_only=False)
                state_dict = ckpt.get("model_state_dict", ckpt)
                if not isinstance(state_dict, dict) or len(state_dict) == 0:
                    continue

                # Verify presence of expected layer weights
                has_valid_weights = any(
                    "stem" in k or "conv" in k or "out_conv" in k
                    for k in state_dict.keys()
                )
                if not has_valid_weights:
                    continue

                out_channels = (
                    state_dict["out_conv.weight"].shape[0]
                    if "out_conv.weight" in state_dict
                    else 3
                )
                base_filters = ckpt.get("base_filters", 16)
                patch_size = tuple(ckpt.get("patch_size", [64, 64, 64]))

                model = ResidualUNet3D(
                    in_channels=4,
                    out_channels=out_channels,
                    base_filters=base_filters
                )
                load_res = model.load_state_dict(state_dict, strict=True)
                if load_res.missing_keys:
                    raise RuntimeError(f"Missing keys in checkpoint '{p}': {load_res.missing_keys}")
                if load_res.unexpected_keys:
                    raise RuntimeError(f"Unexpected keys in checkpoint '{p}': {load_res.unexpected_keys}")
                model.eval()

                inferer = SlidingWindowInferer(
                    model=model,
                    patch_size=patch_size,
                    overlap=0.25,
                    device=DEVICE,
                    use_amp=("cuda" in str(DEVICE))
                )
                inferer.has_trained_weights = True
                inferer.checkpoint_path = os.path.abspath(p)

                INFERER = inferer
                LOADED_CHECKPOINT_PATH = os.path.abspath(p)
                CHECKPOINT_SHA256 = calculate_sha256(p)
                MODEL_VERSION = "2.0.0"
                print(f"[BrainVision Server] Successfully loaded trained 3D U-Net checkpoint from '{LOADED_CHECKPOINT_PATH}' (SHA-256: {CHECKPOINT_SHA256[:16]}...) on {DEVICE}.")
                break
            except Exception as e:
                print(f"[BrainVision Server] Failed loading candidate checkpoint '{p}': {e}")
                continue

    if INFERER is None:
        print("[BrainVision Server] Notice: No genuine trained checkpoint loaded. Inference endpoints will return HTTP 503 until a trained checkpoint is provided.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_inferer()
    yield


app = FastAPI(
    title="BrainVision 3D - BraTS Tumor Segmentation API",
    version="2.0.0",
    description="Production 3D MRI tumor segmentation server optimized for RTX 3050 (6 GB VRAM)",
    lifespan=lifespan
)

# ==============================================================================
# Restrict CORS: Environment-driven allowed origins, no wildcard, credentials=False
# ==============================================================================

raw_origins = os.getenv(
    "BRAINVISION_ALLOWED_ORIGINS",
    "http://localhost:8000,http://127.0.0.1:8000"
)
allowed_origins = [
    origin.strip()
    for origin in raw_origins.split(",")
    if origin.strip() and origin.strip() != "*"
]
if not allowed_origins:
    allowed_origins = ["http://localhost:8000", "http://127.0.0.1:8000"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# Mount static frontend directories
for folder in ["css", "js", "assets"]:
    f_path = os.path.join(ROOT_DIR, folder)
    if os.path.exists(f_path):
        app.mount(f"/{folder}", StaticFiles(directory=f_path), name=folder)

# Integrate BrainVision MRI Assistant (Gemini API Router)
try:
    from backend.mri_assistant import assistant_router
    app.include_router(assistant_router)
except ImportError:
    pass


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


async def _stream_and_validate_upload(upload_file: UploadFile, temp_files_list: List[str]) -> str:
    """
    Safely stream an UploadFile to a temporary file while enforcing:
    - Allowed extensions (.nii, .nii.gz)
    - 500 MB maximum size limit during streaming (avoids memory exhaustion)
    - Registers temp file in temp_files_list for guaranteed cleanup
    """
    filename = upload_file.filename or ""
    fn_lower = filename.lower()
    if not any(fn_lower.endswith(ext) for ext in ALLOWED_EXTENSIONS):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file extension for '{filename}'. Only .nii and .nii.gz files are accepted."
        )

    suffix = ".nii.gz" if fn_lower.endswith(".nii.gz") else ".nii"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir=TEMP_DIR)
    temp_files_list.append(tmp.name)

    total_bytes = 0
    chunk_size = 1024 * 1024  # 1 MB chunk

    while True:
        chunk = await upload_file.read(chunk_size)
        if not chunk:
            break
        total_bytes += len(chunk)
        if total_bytes > MAX_UPLOAD_SIZE:
            tmp.close()
            raise HTTPException(
                status_code=413,
                detail=f"File '{filename}' exceeds maximum allowed size of 500 MB."
            )
        tmp.write(chunk)

    tmp.close()
    if total_bytes == 0:
        raise HTTPException(
            status_code=400,
            detail=f"Uploaded file '{filename}' is empty."
        )
    return tmp.name


# ==============================================================================
# API Contract Endpoints (docs/API_CONTRACT.md)
# ==============================================================================

@app.get("/")
async def serve_workstation():
    """Serve the main BrainVision 3D browser workstation."""
    index_path = os.path.join(ROOT_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(
            index_path,
            headers={
                "Cache-Control": "no-cache, no-store, must-revalidate",
                "Pragma": "no-cache",
                "Expires": "0"
            }
        )
    return JSONResponse(content={"status": "ok", "service": "BrainVision 3D Inference Engine"})


@app.get("/health")
async def health_check():
    """
    Health and model readiness check according to docs/API_CONTRACT.md and Phase 3 requirements.
    Returns:
    - status: "ok"
    - model_loaded: bool (True only after successfully loading genuine trained weights)
    - checkpoint_path: str | null
    - checkpoint_sha256: str | null
    - model_architecture: str | null
    - model_version: str | null
    - device: str | null
    """
    global INFERER, CHECKPOINT_SHA256, MODEL_VERSION, LOADED_CHECKPOINT_PATH, DEVICE
    is_loaded = bool(INFERER is not None and getattr(INFERER, "has_trained_weights", False))
    return {
        "status": "ok",
        "model_loaded": is_loaded,
        "checkpoint_path": LOADED_CHECKPOINT_PATH if is_loaded else None,
        "checkpoint_sha256": CHECKPOINT_SHA256 if is_loaded else None,
        "model_architecture": "ResidualUNet3D" if is_loaded else None,
        "model_version": MODEL_VERSION if is_loaded else None,
        "device": str(DEVICE) if is_loaded else None
    }


@app.get("/api/local-files/{filename}")
async def serve_local_workspace_file(filename: str):
    """Serve a local NIfTI or slice file from the root workspace directory."""
    clean_name = os.path.basename(filename)
    allowed_exts = (".nii", ".nii.gz", ".dcm", ".png", ".jpg", ".jpeg")
    if not any(clean_name.lower().endswith(ext) for ext in allowed_exts):
        raise HTTPException(status_code=400, detail="Invalid file type requested.")
    
    file_path = os.path.join(ROOT_DIR, clean_name)
    if os.path.exists(file_path):
        return FileResponse(file_path, filename=clean_name, media_type="application/octet-stream")
    raise HTTPException(status_code=404, detail=f"File '{clean_name}' not found in workspace.")


@app.get("/api/local-cases")
async def list_local_cases():
    """List available local NIfTI cases in the workspace root."""
    files = [f for f in os.listdir(ROOT_DIR) if f.lower().endswith((".nii", ".nii.gz"))]
    return {"files": files}


@app.post("/segment")
async def segment_mri_stream(
    t1: Optional[UploadFile] = File(None),
    t1ce: Optional[UploadFile] = File(None),
    t2: Optional[UploadFile] = File(None),
    flair: Optional[UploadFile] = File(None),
    single_file: Optional[UploadFile] = File(None),
    file: Optional[UploadFile] = File(None),
):
    """
    Volumetric multi-modal brain tumor segmentation endpoint according to docs/API_CONTRACT.md.
    Strict Requirements:
    - All 4 modalities (t1, t1ce, t2, flair) are strictly required. Single volume input is rejected (HTTP 400).
    - If no genuine trained checkpoint is loaded, returns HTTP 503.
    - Ground truth files (*_seg.nii) are NEVER used as inference predictions.
    - Upload size is capped at 500 MB via streaming check (HTTP 413).
    - Only .nii and .nii.gz files are accepted (HTTP 400).
    - Returns compressed .nii.gz binary stream matching input shape and affine.
    """
    global INFERER

    # 1. Check genuine model checkpoint readiness
    if INFERER is None or not getattr(INFERER, "has_trained_weights", False):
        return JSONResponse(
            status_code=503,
            content={
                "error": "Model not loaded: No genuine trained checkpoint is available.",
                "detail": "Model not loaded: No genuine trained checkpoint is available."
            }
        )

    # 2. Reject single volume or incomplete modality submissions
    if not (t1 is not None and t1ce is not None and t2 is not None and flair is not None):
        return JSONResponse(
            status_code=400,
            content={
                "error": "all 4 modalities t1, t1ce, t2, flair are required",
                "detail": "all 4 modalities t1, t1ce, t2, flair are required"
            }
        )

    # Reject if single_file or file is provided instead of the 4 individual modalities
    if single_file is not None or file is not None:
        if not (t1 and t1ce and t2 and flair):
            return JSONResponse(
                status_code=400,
                content={
                    "error": "all 4 modalities t1, t1ce, t2, flair are required",
                    "detail": "all 4 modalities t1, t1ce, t2, flair are required"
                }
            )

    temp_files = []
    try:
        # 3. Stream and validate all 4 uploads (extension & 500 MB limit)
        mod_files = {"flair": flair, "t1": t1, "t1ce": t1ce, "t2": t2}
        tmp_paths = {}
        for mod_name, upload_item in mod_files.items():
            tmp_path = await _stream_and_validate_upload(upload_item, temp_files)
            tmp_paths[mod_name] = tmp_path

        # 4. Load NIfTI volumes and verify matching spatial dimensions
        loaded_mods = {}
        affine = None
        header = None
        ref_shape = None

        for mod_name in ["flair", "t1", "t1ce", "t2"]:
            img = nib.load(tmp_paths[mod_name])
            arr = img.get_fdata(dtype=np.float32)
            if ref_shape is None:
                ref_shape = arr.shape
                affine = img.affine
                header = img.header
            elif arr.shape != ref_shape:
                return JSONResponse(
                    status_code=400,
                    content={
                        "error": f"Dimension mismatch: '{mod_name}' shape {arr.shape} does not match reference shape {ref_shape}",
                        "detail": f"Dimension mismatch: '{mod_name}' shape {arr.shape} does not match reference shape {ref_shape}"
                    }
                )
            loaded_mods[mod_name] = normalize_intensity(arr)

        # 5. Build 4-channel multi-modal volume [FLAIR, T1, T1ce, T2]
        volume_4ch = np.stack([
            loaded_mods["flair"],
            loaded_mods["t1"],
            loaded_mods["t1ce"],
            loaded_mods["t2"]
        ], axis=0)

        # 6. Execute genuine 3D U-Net inference (never use ground-truth segmentation fallbacks)
        pred_mask, _ = INFERER.predict_volume(volume_4ch, crop_to_brain=True)

        # 7. Build NIfTI image preserving original affine and header dimensions
        mask_uint8 = pred_mask.astype(np.uint8)
        out_img = nib.Nifti1Image(mask_uint8, affine, header)
        out_img.header.set_data_dtype(np.uint8)

        # 8. Stream compressed .nii.gz bytes
        buf = io.BytesIO()
        fh = nib.FileHolder(fileobj=buf)
        out_img.to_file_map({"header": fh, "image": fh})

        gz_buf = io.BytesIO()
        with gzip.GzipFile(fileobj=gz_buf, mode="wb") as gz:
            gz.write(buf.getvalue())
        compressed_bytes = gz_buf.getvalue()

        return Response(
            content=compressed_bytes,
            media_type="application/gzip",
            headers={
                "Content-Disposition": 'attachment; filename="segmentation.nii.gz"',
                "Cache-Control": "no-cache"
            }
        )

    except HTTPException as http_exc:
        return JSONResponse(
            status_code=http_exc.status_code,
            content={"error": http_exc.detail, "detail": http_exc.detail}
        )
    except Exception as err:
        return JSONResponse(
            status_code=500,
            content={"error": f"Segmentation pipeline execution failed: {str(err)}", "detail": str(err)}
        )
    finally:
        # Guarantee cleanup of all temporary upload files
        for fpath in temp_files:
            try:
                if os.path.exists(fpath):
                    os.remove(fpath)
            except Exception:
                pass


# ==============================================================================
# Additional Endpoints & Diagnostics
# ==============================================================================

@app.get("/api/status")
async def get_status():
    """System health check and GPU hardware status for test suites."""
    global INFERER, CHECKPOINT_SHA256, MODEL_VERSION
    telemetry = get_gpu_telemetry()
    is_loaded = bool(INFERER is not None and getattr(INFERER, "has_trained_weights", False))
    return {
        "status": "online",
        "service": "BrainVision 3D BraTS Segmentation Engine",
        "version": "2.0.0",
        "model_loaded": is_loaded,
        "checkpoint_sha256": CHECKPOINT_SHA256 if is_loaded else None,
        "telemetry": telemetry,
        "model": {
            "name": "Residual 3D U-Net (BraTS 2020)",
            "base_filters": 16,
            "patch_size": [64, 64, 64],
            "input_modalities": ["T1", "T1ce", "T2", "FLAIR"],
            "labels": {
                "1": "Necrotic & Non-Enhancing Core (NCR)",
                "2": "Peritumoral Edema (ED)",
                "4": "Enhancing Tumor (ET)"
            }
        }
    }


@app.post("/api/segment")
async def run_segmentation_api(
    t1: Optional[UploadFile] = File(None),
    t1ce: Optional[UploadFile] = File(None),
    t2: Optional[UploadFile] = File(None),
    flair: Optional[UploadFile] = File(None),
    single_file: Optional[UploadFile] = File(None),
    file: Optional[UploadFile] = File(None)
):
    """
    JSON-based segmentation endpoint returning volumetrics metrics and download link.
    Strictly requires all 4 modalities and a genuine trained checkpoint.
    """
    global INFERER

    # 1. Check genuine model checkpoint readiness
    if INFERER is None or not getattr(INFERER, "has_trained_weights", False):
        return JSONResponse(
            status_code=503,
            content={
                "error": "Model not loaded: No genuine trained checkpoint is available.",
                "detail": "Model not loaded: No genuine trained checkpoint is available."
            }
        )

    # 2. Reject incomplete modalities or single file
    if not (t1 is not None and t1ce is not None and t2 is not None and flair is not None):
        return JSONResponse(
            status_code=400,
            content={
                "error": "all 4 modalities t1, t1ce, t2, flair are required",
                "detail": "all 4 modalities t1, t1ce, t2, flair are required"
            }
        )

    temp_files = []
    try:
        # 3. Stream and validate all 4 uploads
        mod_files = {"flair": flair, "t1": t1, "t1ce": t1ce, "t2": t2}
        tmp_paths = {}
        for mod_name, upload_item in mod_files.items():
            tmp_path = await _stream_and_validate_upload(upload_item, temp_files)
            tmp_paths[mod_name] = tmp_path

        # 4. Load NIfTI volumes
        loaded_mods = {}
        affine = None
        zooms = (1.0, 1.0, 1.0)
        ref_hdr = None
        ref_shape = None

        for mod_name in ["flair", "t1", "t1ce", "t2"]:
            img = nib.load(tmp_paths[mod_name])
            arr = img.get_fdata(dtype=np.float32)
            if ref_shape is None:
                ref_shape = arr.shape
                affine = img.affine
                ref_hdr = img.header
                zooms = img.header.get_zooms()[:3]
            elif arr.shape != ref_shape:
                return JSONResponse(
                    status_code=400,
                    content={
                        "error": f"Dimension mismatch: '{mod_name}' shape {arr.shape} does not match reference shape {ref_shape}",
                        "detail": f"Dimension mismatch: '{mod_name}' shape {arr.shape} does not match reference shape {ref_shape}"
                    }
                )
            loaded_mods[mod_name] = normalize_intensity(arr)

        volume_4ch = np.stack([
            loaded_mods["flair"],
            loaded_mods["t1"],
            loaded_mods["t1ce"],
            loaded_mods["t2"]
        ], axis=0)

        # 5. Genuine 3D U-Net inference
        pred_mask, _ = INFERER.predict_volume(volume_4ch, crop_to_brain=True)
        volumetrics = compute_volumetrics(pred_mask, voxel_spacing=zooms, affine=affine)

        task_id = str(uuid.uuid4())
        out_nii_path = os.path.join(TEMP_DIR, f"{task_id}_seg.nii.gz")
        save_segmentation_nifti(pred_mask, out_nii_path, affine=affine, header=ref_hdr)

        D, H, W = pred_mask.shape
        return {
            "status": "success",
            "task_id": task_id,
            "dimensions": {"depth": int(D), "height": int(H), "width": int(W)},
            "voxel_spacing": {"dx": float(zooms[0]), "dy": float(zooms[1]), "dz": float(zooms[2])},
            "volumetrics": volumetrics,
            "download_url": f"/api/download_seg/{task_id}"
        }

    except HTTPException as http_exc:
        return JSONResponse(
            status_code=http_exc.status_code,
            content={"error": http_exc.detail, "detail": http_exc.detail}
        )
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": f"Segmentation failed: {str(e)}", "detail": str(e)}
        )
    finally:
        for fpath in temp_files:
            try:
                if os.path.exists(fpath):
                    os.remove(fpath)
            except Exception:
                pass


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


@app.get("/server-status", response_class=HTMLResponse)
@app.get("/dashboard", response_class=HTMLResponse)
async def serve_dashboard():
    """Interactive server status and GPU hardware telemetry dashboard."""
    t = get_gpu_telemetry()
    vram_pct = round((t["vram_allocated_gb"] / max(0.1, t["vram_total_gb"])) * 100, 1) if t["cuda_available"] else 0.0
    global INFERER, CHECKPOINT_SHA256
    model_loaded = bool(INFERER is not None and getattr(INFERER, "has_trained_weights", False))
    sha_display = CHECKPOINT_SHA256[:16] + "..." if CHECKPOINT_SHA256 else "None"

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>BrainVision 3D - Server Telemetry & Status</title>
  <style>
    body {{ background: #090C10; color: #E2E8F0; font-family: sans-serif; padding: 32px; }}
    .card {{ background: #111622; border: 1px solid #1E293B; border-radius: 8px; padding: 24px; max-width: 600px; margin: 0 auto; }}
    h2 {{ color: #00F0FF; margin-bottom: 16px; }}
    .row {{ display: flex; justify-content: space-between; padding: 8px 0; border-bottom: 1px solid #1E293B; }}
    .val {{ font-family: monospace; font-weight: bold; }}
  </style>
</head>
<body>
  <div class="card">
    <h2>BrainVision 3D Server Telemetry</h2>
    <div class="row"><span>Device</span><span class="val">{t['device_name']}</span></div>
    <div class="row"><span>CUDA Active</span><span class="val">{t['cuda_available']}</span></div>
    <div class="row"><span>Total VRAM</span><span class="val">{t['vram_total_gb']} GB</span></div>
    <div class="row"><span>Allocated VRAM</span><span class="val">{t['vram_allocated_gb']} GB</span></div>
    <div class="row"><span>Free VRAM</span><span class="val">{t['vram_free_gb']} GB ({100-vram_pct:.1f}%)</span></div>
    <div class="row"><span>Model Loaded</span><span class="val" style="color:{'#10B981' if model_loaded else '#EF4444'};">{'Yes (' + sha_display + ')' if model_loaded else 'No (Weights uninitialized)'}</span></div>
    <div class="row"><span>API Status</span><span class="val" style="color:#10B981;">Online</span></div>
    <div style="margin-top:20px; text-align:center;">
      <a href="/" style="color:#00F0FF; text-decoration:none;">&larr; Return to BrainVision 3D Workstation</a>
    </div>
  </div>
</body>
</html>"""
    return HTMLResponse(content=html_content)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.server:app", host="127.0.0.1", port=8000, reload=False)
