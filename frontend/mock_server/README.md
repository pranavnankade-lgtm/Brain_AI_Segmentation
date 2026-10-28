# BrainVision 3D - Mock Inference Server

A lightweight FastAPI server designed for UI testing and frontend validation without requiring deep learning frameworks (PyTorch, MONAI, CUDA).

## Features
- Implements `GET /health` (`{"status": "ok", "model_loaded": true}`)
- Implements `POST /segment` accepting multi-modal NIfTI files (`t1`, `t1ce`, `t2`, `flair`)
- Simulates realistic 2-second inference latency
- Returns standard BraTS 2020 `.nii.gz` masks preserving input voxel shape and 4×4 affine coordinates
- Generates concentric anatomical lesion labels:
  - **Label 2**: Peritumoral Edema (ED, outer)
  - **Label 1**: Necrotic Core (NCR, middle)
  - **Label 4**: Enhancing Tumor (ET, inner)

## Requirements
- Python 3.9+
- `fastapi`
- `uvicorn`
- `python-multipart`
- `nibabel`
- `numpy`

## Setup & Running

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Start the server on port 8000**:
   ```bash
   uvicorn main:app --host 0.0.0.0 --port 8000
   ```
   Or from the workspace root:
   ```bash
   python -m uvicorn frontend.mock_server.main:app --host 0.0.0.0 --port 8000
   ```

3. **Verify Health**:
   ```bash
   curl http://localhost:8000/health
   # Expected response: {"status":"ok","model_loaded":true}
   ```
