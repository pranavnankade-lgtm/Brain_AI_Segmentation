# BrainVision 3D API Contract

This document defines the formal API contract between the BrainVision 3D browser MRI workstation frontend and inference backends. This contract is frozen; any changes must be explicitly documented and versioned.

---

## 1. Network Configuration

- **Frontend Base URL Constant**: `const API_BASE_URL = 'http://localhost:8000';`
- **Transport**: HTTP/1.1 or HTTP/2
- **CORS**: Must allow frontend origins (`http://localhost:*`, `http://127.0.0.1:*`, `null` for local file access).

---

## 2. Endpoints

### 2.1 Health & Model Readiness Check
**`GET /health`**

Performs system health check and verifies whether the 3D U-Net segmentation weights are loaded in memory and ready for inference.

#### Request
- **Method**: `GET`
- **Path**: `/health`
- **Headers**: None required (`Cache-Control: no-cache` recommended)

#### Response
- **Status Code**: `200 OK`
- **Content-Type**: `application/json`
- **Body**:
  ```json
  {
    "status": "ok",
    "model_loaded": true
  }
  ```
  - `status`: `"ok"` when the server is operational.
  - `model_loaded`: `true` if AI weights are loaded and ready; `false` if the server is running without an active model checkpoint.

---

### 2.2 3D Multi-Modal Tumor Segmentation
**`POST /segment`**

Performs volumetric multi-modal brain tumor segmentation using the BraTS 2020 protocol.

#### Request
- **Method**: `POST`
- **Path**: `/segment`
- **Content-Type**: `multipart/form-data`
- **Form Fields**:
  - `t1`: T1-weighted anatomical MRI file (`.nii` or `.nii.gz`) [Required]
  - `t1ce`: T1-contrast-enhanced MRI file (`.nii` or `.nii.gz`) [Required]
  - `t2`: T2-weighted MRI file (`.nii` or `.nii.gz`) [Required]
  - `flair`: T2-FLAIR MRI file (`.nii` or `.nii.gz`) [Required]

#### Response (Success)
- **Status Code**: `200 OK`
- **Content-Type**: `application/gzip`
- **Headers**:
  - `Content-Disposition: attachment; filename="segmentation.nii.gz"`
- **Body**:
  - Gzipped NIfTI-1 binary stream (`.nii.gz`).
  - **Shape**: Must match the exact dimensions `(nx, ny, nz)` of the input modalities (e.g. `240 x 240 x 155`).
  - **Affine**: Must preserve the exact 4x4 coordinate transform matrix and sform/qform codes of the input volumes.
  - **Voxel Values (BraTS 2020 Standard)**:
    - `0`: Normal Brain Tissue / Background
    - `1`: Necrotic Core & Non-Enhancing Tumor (NCR)
    - `2`: Peritumoral Edema (ED)
    - `4`: Enhancing Tumor (ET)

#### Error Responses
In the event of an error, the backend must return a JSON body:
```json
{
  "error": "Descriptive human-readable error message explaining the failure."
}
```
- **`400 Bad Request`**: Missing required modality fields, corrupted NIfTI header, or dimension mismatch between input modalities.
- **`413 Payload Too Large`**: Uploaded file(s) exceed maximum supported server limit.
- **`500 Internal Server Error`**: Inference execution failure (e.g., CUDA OOM or runtime exception).

---

## 3. Client Requirements

1. **Timeout**: Frontend requests to `/segment` must use an `AbortController` configured with a 5-minute timeout.
2. **Cancellation**: Users must have the option to cancel an ongoing inference request, aborting the in-flight fetch.
3. **No Fake Progress**: Elapsed time must be tracked via `performance.now()` wall clock, displaying true elapsed minutes and seconds.
4. **Retry Support**: On any HTTP or network failure, the frontend UI must restore the action button to allow immediate retry without refreshing the page.
