"""
BrainVision 3D - Mock Inference Server
Lightweight Python FastAPI mock server implementing /health and /segment (No ML libraries required).
Returns synthetic nested-ellipsoid tumor segmentation masks preserving shape and affine from input NIfTI scans.
"""

import os
import io
import gzip
import shutil
import asyncio
import tempfile
from typing import Optional

import numpy as np
import nibabel as nib
from fastapi import FastAPI, File, UploadFile, HTTPException, Response
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="BrainVision 3D Mock Inference Server",
    description="Mock BraTS 2020 segmentation server for testing and frontend verification",
    version="1.0.0"
)

# Enable CORS for browser-based MRI workstation
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Workspace Root Directory (contains index.html, js, css, assets)
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Mount static frontend assets
for folder in ["css", "js", "assets"]:
    f_path = os.path.join(ROOT_DIR, folder)
    if os.path.exists(f_path):
        app.mount(f"/{folder}", StaticFiles(directory=f_path), name=folder)


@app.get("/")
async def serve_workstation():
    """Serves the main BrainVision 3D workstation interface."""
    index_path = os.path.join(ROOT_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"status": "ok", "message": "BrainVision 3D Workstation API active at /health and /segment"}


@app.get("/health")
async def health_check():
    """
    Health and model readiness check.
    Returns status: ok and model_loaded: true.
    """
    return {
        "status": "ok",
        "model_loaded": True
    }


def generate_nested_ellipsoid_mask(shape: tuple) -> np.ndarray:
    """
    Generate synthetic BraTS tumor labels using concentric ellipsoids:
    - Label 2: Peritumoral Edema (ED, outer)
    - Label 1: Necrotic Core (NCR, middle)
    - Label 4: Enhancing Tumor (ET, inner)
    """
    mask = np.zeros(shape, dtype=np.uint8)
    nx, ny, nz = shape[0], shape[1], shape[2]

    # Center of volume
    cx, cy, cz = nx // 2, ny // 2, nz // 2

    # Coordinate grids
    x, y, z = np.ogrid[:nx, :ny, :nz]

    # Radii for ellipsoids
    # Outer: Edema (Label 2)
    rx_ed, ry_ed, rz_ed = min(35, nx // 6), min(30, ny // 6), min(25, nz // 5)
    dist_ed = ((x - cx) / max(1, rx_ed)) ** 2 + ((y - cy) / max(1, ry_ed)) ** 2 + ((z - cz) / max(1, rz_ed)) ** 2
    mask[dist_ed <= 1.0] = 2

    # Middle: Necrotic Core (Label 1)
    rx_ncr, ry_ncr, rz_ncr = min(22, nx // 9), min(18, ny // 9), min(15, nz // 8)
    dist_ncr = ((x - cx) / max(1, rx_ncr)) ** 2 + ((y - cy) / max(1, ry_ncr)) ** 2 + ((z - cz) / max(1, rz_ncr)) ** 2
    mask[dist_ncr <= 1.0] = 1

    # Inner: Enhancing Tumor (Label 4)
    rx_et, ry_et, rz_et = min(12, nx // 16), min(10, ny // 16), min(8, nz // 14)
    dist_et = ((x - cx) / max(1, rx_et)) ** 2 + ((y - cy) / max(1, ry_et)) ** 2 + ((z - cz) / max(1, rz_et)) ** 2
    mask[dist_et <= 1.0] = 4

    return mask


@app.post("/segment")
async def segment_mri(
    t1: Optional[UploadFile] = File(None),
    t1ce: Optional[UploadFile] = File(None),
    t2: Optional[UploadFile] = File(None),
    flair: Optional[UploadFile] = File(None),
):
    """
    Volumetric multi-modal segmentation mock endpoint.
    Accepts t1, t1ce, t2, flair multipart uploads, pauses for 2 seconds to simulate
    sliding-window patch inference, and returns a .nii.gz mask matching the input shape/affine.
    """
    # 1. Validate all 4 modalities are present
    missing = []
    if not t1: missing.append("t1")
    if not t1ce: missing.append("t1ce")
    if not t2: missing.append("t2")
    if not flair: missing.append("flair")

    if missing:
        return JSONResponse(
            status_code=400,
            content={"error": f"Missing required modality files: {', '.join(missing)}"}
        )

    # 2. Simulate 2.0-second inference execution
    await asyncio.sleep(2.0)

    # 3. Read input volume to determine geometry and affine transform
    temp_dir = tempfile.mkdtemp(prefix="mock_brats_")
    try:
        primary_file = flair or t1ce or t1 or t2
        filename = primary_file.filename or "input.nii"
        if not (filename.endswith(".nii") or filename.endswith(".nii.gz")):
            filename += ".nii"
        primary_path = os.path.join(temp_dir, filename)

        with open(primary_path, "wb") as f_out:
            shutil.copyfileobj(primary_file.file, f_out)

        try:
            input_nii = nib.load(primary_path)
            shape = input_nii.shape[:3]
            affine = input_nii.affine
        except Exception as e:
            return JSONResponse(
                status_code=400,
                content={"error": f"Failed to parse NIfTI header from input volume: {str(e)}"}
            )

        # 4. Generate synthetic nested ellipsoid segmentation mask
        mask = generate_nested_ellipsoid_mask(shape)

        # 5. Export to compressed NIfTI (.nii.gz)
        out_nii = nib.Nifti1Image(mask, affine)
        out_path = os.path.join(temp_dir, "segmentation.nii.gz")
        nib.save(out_nii, out_path)

        with open(out_path, "rb") as f_seg:
            seg_bytes = f_seg.read()

        return Response(
            content=seg_bytes,
            media_type="application/gzip",
            headers={
                "Content-Disposition": 'attachment; filename="segmentation.nii.gz"',
                "Cache-Control": "no-cache"
            }
        )

    except Exception as err:
        return JSONResponse(
            status_code=500,
            content={"error": f"Mock inference error: {str(err)}"}
        )
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
