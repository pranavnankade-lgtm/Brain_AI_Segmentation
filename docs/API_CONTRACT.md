# BrainVision 3D API Contract

This document defines the formal API contract between the BrainVision 3D browser MRI workstation frontend and inference backends. This contract is frozen; any changes must be explicitly documented and versioned.

---

## 1. Network & Security Configuration

- **Frontend Base URL Constant**: `const API_BASE_URL = 'http://localhost:8000';`
- **Transport**: HTTP/1.1 or HTTP/2
- **CORS Policy**:
  - Allowed origins are restricted and configured via the environment variable `BRAINVISION_ALLOWED_ORIGINS`.
  - Default allowed origins: `http://localhost:8000,http://127.0.0.1:8000`.
  - Wildcard origins (`*`) are strictly prohibited in production.
  - `allow_credentials` is set to `false`.
- **Upload Security**:
  - Maximum upload size: **500 MB** per file. Size limits are enforced during streaming/upload reading to prevent memory exhaustion.
  - Accepted file extensions: Only `.nii` and `.nii.gz` files are permitted. All other formats are rejected with HTTP 400.
  - Temporary files created during upload streaming are guaranteed to be cleaned up after request processing.

---

## 2. Endpoints

### 2.1 Health & Model Readiness Check
**`GET /health`**

Performs system health check and verifies whether genuine trained 3D U-Net segmentation weights are loaded in memory and ready for inference.

#### Request
- **Method**: `GET`
- **Path**: `/health`
- **Headers**: None required (`Cache-Control: no-cache` recommended)

#### Response
- **Status Code**: `200 OK`
- **Content-Type**: `application/json`
- **Body Schema**:
  ```json
  {
    "status": "ok",
    "model_loaded": true,
    "checkpoint_sha256": "51b5c73bb0002375435dc71052eae9d44ef6a360fe295a30cc24953a61af8c43",
    "model_version": "2.0.0"
  }
  ```
  - `status`: `"ok"` when the HTTP server is operational.
  - `model_loaded`: `true` ONLY after successfully loading and initializing a genuine trained checkpoint into the network; `false` if uninitialized or if no checkpoint is available.
  - `checkpoint_sha256`: SHA-256 cryptographic hash of the active checkpoint file on disk (`null` if `model_loaded` is `false`).
  - `model_version`: Active model architecture version string (`null` if `model_loaded` is `false`).

---

### 2.2 3D Multi-Modal Tumor Segmentation Stream
**`POST /segment`**

Performs volumetric multi-modal brain tumor segmentation using the BraTS 2020 protocol.

#### Request Requirements
- **Method**: `POST`
- **Path**: `/segment`
- **Content-Type**: `multipart/form-data`
- **Required Modalities (All 4 Strictly Required)**:
  - `t1`: T1-weighted anatomical MRI file (`.nii` or `.nii.gz`) [Required]
  - `t1ce`: T1-contrast-enhanced MRI file (`.nii` or `.nii.gz`) [Required]
  - `t2`: T2-weighted MRI file (`.nii` or `.nii.gz`) [Required]
  - `flair`: T2-FLAIR MRI file (`.nii` or `.nii.gz`) [Required]
- **Strict Modality Constraint**: Single-volume submissions and partial modality submissions are rejected. MRI volumes are never duplicated across missing channels.

#### Response (Success)
- **Status Code**: `200 OK`
- **Content-Type**: `application/gzip`
- **Headers**:
  - `Content-Disposition: attachment; filename="segmentation.nii.gz"`
- **Body**:
  - Gzipped NIfTI-1 binary stream (`.nii.gz`).
  - **Shape**: Matches the exact dimensions `(nx, ny, nz)` of the input modalities.
  - **Affine**: Preserves the exact 4x4 coordinate transform matrix and orientation codes of the input volumes.
  - **Voxel Values (BraTS 2020 Standard)**:
    - `0`: Normal Brain Tissue / Background
    - `1`: Necrotic Core & Non-Enhancing Tumor (NCR)
    - `2`: Peritumoral Edema (ED)
    - `4`: Enhancing Tumor (ET)
  - **Prediction Integrity**: Predictions are strictly computed from model inference. Ground-truth segmentation files (`*_seg.nii`) are never used as fallback predictions.

#### Error Responses
In the event of an error, the backend returns a JSON error body:
```json
{
  "error": "Descriptive human-readable error message explaining the failure."
}
```
- **`400 Bad Request`**:
  - Returned when fewer than 4 modalities are supplied: `"all 4 modalities t1, t1ce, t2, flair are required"`.
  - Returned when invalid file extensions are uploaded (only `.nii` and `.nii.gz` allowed).
  - Returned when spatial dimensions between input modalities do not match.
- **`413 Payload Too Large`**: Uploaded file exceeds the 500 MB maximum size limit.
- **`503 Service Unavailable`**: Returned when no genuine trained model checkpoint is loaded in memory: `"Model not loaded: No genuine trained checkpoint is available."`.
- **`500 Internal Server Error`**: Runtime inference failure.

---

### 2.3 JSON-Based Volumetric Segmentation
**`POST /api/segment`**

JSON-oriented segmentation endpoint returning volumetric measurements (mL) and a mask download URL. Subject to the exact same modality requirements, 500 MB size limits, and 503 check as `/segment`.

---

## 3. Client Requirements

1. **Timeout**: Frontend requests to `/segment` must use an `AbortController` configured with a 5-minute timeout.
2. **Cancellation**: Users must have the option to cancel an ongoing inference request, aborting the in-flight fetch.
3. **No Fake Progress**: Elapsed time must be tracked via `performance.now()` wall clock, displaying true elapsed minutes and seconds.
4. **Error Handling & State Invalidation**:
   - On HTTP 400 or 503 errors, frontend must display backend error messages clearly.
   - Any prior segmentation masks, metrics, 2D overlays, and 3D surface meshes must be immediately cleared/invalidated upon request failure.
   - Stale overlays or previous results must never be displayed following a failed request.
5. **Retry Support**: On any HTTP or network failure, the frontend UI must restore the action button to allow immediate retry without refreshing the page.
