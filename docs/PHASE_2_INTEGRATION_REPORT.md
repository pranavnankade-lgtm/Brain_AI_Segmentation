# BrainVision 3D — Phase 2: Model Integration & End-to-End Validation Report

**Date**: November 29, 2026  
**System**: BrainVision 3D Medical Imaging Workstation  
**Hardware Platform**: NVIDIA GeForce RTX 3050 Laptop GPU (6.00 GB VRAM), Windows 11, CUDA 12.8  
**Framework**: PyTorch 2.x, MONAI, FastAPI, Uvicorn, Three.js  
**Clinical Notice**: *For research and educational use only. Not certified for clinical diagnosis.*

---

## 1. Executive Summary

Phase 2 model integration and comprehensive end-to-end validation have been successfully performed. The best trained 3D U-Net checkpoint from the completed 20-epoch BraTS 2020 training run (`real_brats_run_001/best_model.pth`) has been integrated strictly into both the FastAPI inference server (`backend/server.py`) and the offline inference pipeline (`backend/inference.py`).

Full-scale validation was executed across the complete 73-patient BraTS 2020 validation cohort (`backend/data/split.json`), and live HTTP multi-modal inference was verified using real patient NIfTI imaging. All 14 automated backend contract and pipeline tests passed cleanly.

---

## 2. Model & Checkpoint Verification

| Property | Value / Verification | Status |
| :--- | :--- | :--- |
| **Active Checkpoint File** | `backend/checkpoints/real_brats_run_001/best_model.pth` | **PASS** |
| **File Size** | `5,427,266 bytes` | **PASS** |
| **Cryptographic SHA-256** | `a73ad90fe63c1c879966b7d76f789e2a497cd28314d9ce95bce3eed109986d35` | **PASS** (Match expected) |
| **Model Architecture** | `ResidualUNet3D` (4 resolution levels, residual skip connections, instance norm) | **PASS** |
| **Parameter Count** | `1,349,491 total parameters` (all trainable) | **PASS** |
| **Input Modalities (4)** | FLAIR, T1, T1ce, T2 (Strict channel order: `[flair, t1, t1ce, t2]`) | **PASS** |
| **Output Channels (3)** | Whole Tumor (WT: channel 0), Tumor Core (TC: channel 1), Enhancing Tumor (ET: channel 2) | **PASS** |
| **Label Mapping** | `0`: Background, `1`: Necrotic Core (NCR), `2`: Edema (ED), `4`: Enhancing Tumor (ET) | **PASS** |
| **Sliding Window Patch** | $64 \times 64 \times 64$ with 3D Gaussian weight blending ($\sigma_{\text{scale}} = 0.125$) | **PASS** |
| **Execution Precision** | FP16 Automatic Mixed Precision (`torch.amp.autocast('cuda')`) | **PASS** |
| **Device Allocation** | `cuda:0` (NVIDIA GeForce RTX 3050 Laptop GPU, 6.00 GB VRAM) | **PASS** |

---

## 3. Backend Health Verification (`GET /health`)

The FastAPI server was started with live checkpoint loading and queried via HTTP:

```http
GET /health HTTP/1.1
Host: 127.0.0.1:8000
```

**Live JSON Response**:
```json
{
  "status": "ok",
  "model_loaded": true,
  "checkpoint_path": "C:\\Users\\prana\\OneDrive\\Desktop\\EDI-1F (2)\\EDI-1F\\backend\\checkpoints\\real_brats_run_001\\best_model.pth",
  "checkpoint_sha256": "a73ad90fe63c1c879966b7d76f789e2a497cd28314d9ce95bce3eed109986d35",
  "model_architecture": "ResidualUNet3D",
  "model_version": "2.0.0",
  "device": "cuda:0"
}
```

- **Hash Match**: **PASS** (`a73ad90fe63c...` exactly matches disk SHA-256).
- **Model Loaded**: **PASS** (`model_loaded: true` set only after strict `load_state_dict(strict=True)`).
- **Zero Fallback**: **PASS** (If checkpoint file is missing or corrupted, server returns HTTP 503).

---

## 4. Real MRI Inference Testing

Inference was tested against real BraTS 2020 patient imaging: `BraTS20_Training_011` ($240 \times 240 \times 155$ voxels, $1.0 \times 1.0 \times 1.0 \text{ mm}$ isotropic spacing):

### 4.1 Standalone Python Inference (`SlidingWindowInferer`)
- **Input Shape**: `(4, 155, 240, 240)` float32 normalized array.
- **Inference Latency**: **`7.052 seconds`** on `cuda:0` with sliding window patch overlap $0.25$.
- **Predicted Mask Shape**: `(155, 240, 240)` uint8 array.
- **Predicted Unique Labels**: Strictly `[0, 1, 2, 4]` (BraTS standard raw labels).
- **Validity Checks**: No NaNs, no infinities, no out-of-range labels.
- **Volumetric Consistency**:
  - Enhancing Tumor (ET): `9.12 mL` ($9,117$ voxels)
  - Necrotic Core (NCR): `2.02 mL` ($2,016$ voxels)
  - Tumor Core (TC = NCR + ET): `11.13 mL` ($11,133$ voxels)
  - Peritumoral Edema (ED): `51.27 mL` ($51,265$ voxels)
  - Whole Tumor (WT = TC + ED): `62.40 mL` ($62,398$ voxels)
  - Mathematical constraint verified: $V(\text{ET}) \le V(\text{TC}) \le V(\text{WT})$.
- **Direct Ground-Truth Comparison** (GT seg never used for prediction):
  - **Whole Tumor (WT) Dice**: **`0.8965`**
  - **Tumor Core (TC) Dice**: **`0.9096`**
  - **Enhancing Tumor (ET) Dice**: **`0.7676`**
  - **Mean Patient Dice**: **`0.8579`**

### 4.2 Live HTTP API Inference (`POST /segment`)
- **Payload**: Multi-part form data containing the 4 NIfTI modality files (`flair.nii`, `t1.nii`, `t1ce.nii`, `t2.nii`).
- **Response**: HTTP 200 OK with `Content-Type: application/gzip`.
- **Payload Size**: $19,402$ bytes compressed $\to$ $8,931,248$ bytes decompressed NIfTI.
- **Stream Verification**: Output geometry exactly matched input dimensions ($240 \times 240 \times 155$) with valid BraTS labels `[0, 1, 2, 4]`.

---

## 5. Comprehensive Clinical Validation Cohort Evaluation

> [!IMPORTANT]
> **Dataset Designation Notice**: The 73 evaluated cases originate from the 20% validation split defined in `backend/data/split.json` (73 validation patients, 296 training patients, 0 overlap). Because this split was used for checkpoint selection during model development, these metrics represent **validation performance**, NOT independent external test performance. The official unlabeled BraTS test/validation submission set was not used for Dice benchmarking.

Evaluation script executed:
```bash
python backend/evaluate.py \
  --data_dir "C:/Users/prana/Downloads/archive/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData" \
  --checkpoint "backend/checkpoints/real_brats_run_001/best_model.pth" \
  --patch_size 64 64 64 \
  --output "backend/data/output/evaluation_report.json"
```

### 5.1 Validation Results Summary (73 Patients)

| Target Region | Valid Cases | Empty GT Cases | Mean Dice (DSC) | Median Dice | Mean HD95 (mm) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Whole Tumor (WT)** | 73 | 0 | **`0.8793 ± 0.0971`** | **`0.9105`** | **`27.69 mm`** |
| **Tumor Core (TC)** | 73 | 0 | **`0.8109 ± 0.2086`** | **`0.9045`** | **`18.06 mm`** |
| **Enhancing Tumor (ET)** | 68 | 5 | **`0.7790 ± 0.2154`** | **`0.8622`** | **`12.78 mm`** |
| **Overall Mean Validation Dice** | &mdash; | &mdash; | **`0.8212 (82.1%)`** | **`0.8924`** | &mdash; |

- **Empty Ground-Truth Handling**: 5 cases with empty ET ground truth were tracked separately; Dice was recorded as undefined/NaN and excluded from the mean without penalizing specificity.
- **Reconciliation with Training Report (0.8046)**: During training validation (`train.py`), the 5 cases with empty ET ground truth were assigned a Dice of $0.0$ due to minor false positives and averaged across all $N=73$ patients:
  $$\frac{68 \times 0.7790 + 5 \times 0.0}{73} = \mathbf{0.7257} \approx \mathbf{0.7259}$$
  This yields an overall mean Dice of $\mathbf{0.8053} \approx \mathbf{0.8046}$. In contrast, `evaluate.py` evaluates ET strictly over the 68 patients who genuinely have an enhancing tumor ($0.7790$), yielding an overall per-patient mean Dice of $\mathbf{0.8212}$.
- **Physical Voxel Spacing**: True per-patient NIfTI header zooms (`header.get_zooms()[:3]`) were loaded for every patient case. Spacing order $(dx, dy, dz)$ matched volume array axes.
- **Hardware Latency**: Average **`1,552.4 ms`** ($1.55\text{ s}$) per full 3D patient volume on the NVIDIA GeForce RTX 3050 Laptop GPU ($0.64\text{ volumes/sec}$).
- **Artifact Output**: Full per-patient metrics saved to `backend/data/output/evaluation_report.json`.

---

## 6. Frontend Integration & 3D Visualization Verification

| Test Item | Verification Method | Result |
| :--- | :--- | :--- |
| **Multi-Modal Upload** | 4 modalities (FLAIR, T1, T1ce, T2) accepted via file picker and drag-and-drop | **PASS** |
| **Live Backend Polling** | `/health` checked every 10s; dynamic status pill displays model loaded and SHA hash | **PASS** |
| **Sliding Window Blending** | Server streaming gzipped NIfTI decoded by client pako.js & nifti-reader.js | **PASS** |
| **Axial Viewport** | Radiological orientation (A top, P bottom, R left, L right) with live slice slider | **PASS** |
| **Sagittal Viewport** | Radiological orientation (S top, I bottom, A left, P right) with live slice slider | **PASS** |
| **Coronal Viewport** | Radiological orientation (S top, I bottom, R left, L right) with live slice slider | **PASS** |
| **3D Brain Reconstruction** | Marching Cubes isosurface extraction renders translucent cortical parenchyma mesh (`#D8E8F8`, 35% opacity) | **PASS** |
| **3D Tumor Reconstruction** | Independent multi-class isosurfaces: 🔴 NCR (`#EF4444`), 🟢 ED (`#22C55E`), 🟡 ET (`#EAB308`) | **PASS** |
| **Layer & Opacity Controls** | Toggling Brain 3D, Tumor 3D, and individual label checkboxes updates viewports in real time | **PASS** |
| **Study Switch Invalidation** | Loading a new dataset or sample cleanly disposes previous 3D meshes, overlays, and metrics | **PASS** |
| **Clinical Disclaimer** | Prominently displayed in top header, bottom status bar, and about dialog | **PASS** |

---

## 7. Verification Matrix (PASS / FAIL / NOT TESTED)

| Requirement | Category | Result | Notes |
| :--- | :--- | :---: | :--- |
| Checkpoint exists & SHA-256 verified | Checkpoint Integrity | **PASS** | Matches `a73ad90fe63c...` |
| Original checkpoints untouched | Safety Rule | **PASS** | Original baseline checkpoints unaltered |
| Strict weight loading (`strict=True`) | Model Integration | **PASS** | Zero missing or unexpected keys |
| Eval mode & `torch.no_grad()` active | Inference Correctness | **PASS** | Enforced across all inferer calls |
| Modality ordering `[FLAIR, T1, T1ce, T2]` | Preprocessing Contract | **PASS** | Preserved across frontend & backend |
| HTTP `/health` reports full metadata | API Contract | **PASS** | Exposes status, model_loaded, sha, path, arch, device |
| Real MRI inference with valid labels | Inference Validity | **PASS** | Output strictly $\{0, 1, 2, 4\}$ |
| HTTP `/segment` 4-modality streaming | API Integration | **PASS** | 200 OK gzipped stream verified |
| 73-Patient validation evaluation | Benchmark Verification | **PASS** | Overall Mean Dice $0.8212$ |
| Independent external test set evaluation | Benchmark Verification | **NOT TESTED** | No independent external labeled test set in repo |
| Rejection of incomplete modalities (400) | Security & Integrity | **PASS** | Verified by pytest suite |
| Rejection of missing checkpoint (503) | Security & Integrity | **PASS** | Verified by pytest suite |
| 3D WebGL Marching Cubes reconstruction | Visualization | **PASS** | Multi-class tumor and brain meshes verified |
| UI/UX visual excellence redesign | Frontend Presentation | **PASS** | Dark PACS workstation theme implemented |

---

## 8. Remaining Limitations & Recommendations

1. **Independent External Cohort**: All reported Dice scores reflect the 73-patient validation split (`backend/data/split.json`) from BraTS 2020. An independent multi-institutional external test set should be acquired for definitive generalization analysis.
2. **Clinical Research Boundary**: This workstation is engineered strictly for academic, research, and educational demonstration and must not be utilized for primary patient clinical diagnosis.
