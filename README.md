# EDI 1 - BrainVision 3D Medical Imaging Workstation & BraTS 2020 AI Segmentation

A web-based neuro-imaging workstation (Vanilla JavaScript, HTML5 Canvas, Three.js WebGL) and PyTorch deep learning pipeline for **3D Brain Tumor Volumetric Segmentation using the BraTS 2020 dataset**.

Targeted and hardware-optimized for an **NVIDIA GeForce RTX 3050 Laptop GPU (6 GB VRAM)** using Automatic Mixed Precision (AMP), patch-based sliding window inference, and efficient memory management.

---

## 🌟 Key Workstation Features

### 1. Multi-Planar 2D Viewport & 3D Holographic Rendering
- **4-Panel Orthogonal Reconstruction**: Synchronized Axial ($Z$), Sagittal ($X$), and Coronal ($Y$) views.
- **Physical Aspect Ratio Preservation**: Voxel spacing ($d_x, d_y, d_z$) is dynamically factored into rendering to prevent forced square distortion.
- **Real-Time 3D Mesh Surface Extraction**: High-performance client-side Marching Cubes algorithm reconstructing brain parenchyma and color-coded tumor sub-compartments in Three.js WebGL.

### 2. Multi-Format Clinical Ingestion
- **2D Patient MRI Slice Stacks**: Automatically ingests and stacks series of 2D MRI slice images (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.webp`) into a 3D volume.
- **DICOM Series**: Supports multi-slice and single-slice DICOM series (`.dcm`, `.ima`).
- **NIfTI Formats**: Supports single-volume `.nii` and `.nii.gz` scans as well as multi-modal BraTS 2020 cohorts (`t1`, `t1ce`, `t2`, `flair`, `_seg`).
- **In-Memory NIfTI Serialization**: Dynamically converts loaded client volumes into standard NIfTI-1 binary payloads for zero-latency inference.

### 3. PACS Radiologist Interaction Tools
- **Interactive Measurement Calipers / Ruler**: Click-and-drag 2D calipers measuring lesion dimensions in millimeters ($mm$) with real-time HUD length badges.
- **Direct Canvas Contrast / Windowing**: Right-click drag on any slice canvas to adjust Window Width (horizontal) and Window Level (vertical) in real time.
- **Smooth Slice Pan & Mouse Wheel Scrubbing**: Left-click drag to pan; mouse wheel to scroll through slice stacks.
- **Clinical Diagnostic Window Presets**:
  - **Brain Window**: WW 400 / WL 120 (General neuro-parenchyma)
  - **Stroke / Ischemia**: WW 180 / WL 90 (High-contrast acute infarction)
  - **Subdural / Blood**: WW 600 / WL 250 (Extra-axial hematoma & blood products)
  - **Tumor Contrast**: WW 300 / WL 150 (Highlights gadolinium enhancement)
  - **Bone / Skull**: WW 2500 / WL 500 (Calvarium / skull base)
  - **Auto Dynamic**: Auto-computed from the volume's true intensity distribution.

### 4. Diagnostic Structured Reporting & PDF Export
- **Automated PACS DICOM SR**: Generates comprehensive diagnostic reports with patient demographics, voxel telemetry, and quantitative volumetrics in mL.
- **Multi-Planar Snapshot Gallery**: Automatically captures and embeds composite snapshots of Axial, Sagittal, Coronal views and 3D surface meshes into the report.
- **Turnkey PDF Export**: One-click **"Export Structured PDF"** and **"Print Report"** with clean print styling (`@media print`) excluding workstation chrome.
- **Regulatory Notice**: Displays mandatory disclaimer: *"For research and educational use only. Not for clinical diagnosis."*

---

## 🧠 BraTS 2020 Multi-Modal Benchmark Protocol

The 3D U-Net is trained and evaluated on the **BraTS 2020 Challenge** standard ($240 \times 240 \times 155$ at $1.0\,\text{mm}^3$ isotropic resolution):

| Modality | Full Name | Clinical Relevance |
|---|---|---|
| **FLAIR** | Fluid-Attenuated Inversion Recovery | Visualizes peritumoral vasogenic edema (ED) |
| **T1ce** | T1-weighted with Gadolinium Contrast | Delineates active hyperintense enhancing tumor rim (ET) |
| **T1** | T1-weighted Native | Structural baseline; hypointense necrotic/cystic core |
| **T2** | T2-weighted | Hyperintense CSF fluid, ventricles, and edema boundaries |

### BraTS Ground Truth Sub-Compartments
- **Label 1 (NCR)**: Necrotic Core & Non-Enhancing Tumor &rarr; <span style="color:#EF4444">**Red**</span>
- **Label 2 (ED)**: Peritumoral Vasogenic Edema &rarr; <span style="color:#22C55E">**Green**</span>
- **Label 4 (ET)**: Active Enhancing Tumor &rarr; <span style="color:#FACC15">**Yellow**</span>
- **Label 0**: Background / Normal Brain Parenchyma

### Clinical Composite Evaluation Regions
- **Whole Tumor (WT)**: $\text{Labels } 1 + 2 + 4$
- **Tumor Core (TC)**: $\text{Labels } 1 + 4$
- **Enhancing Tumor (ET)**: $\text{Label } 4$

---

## ⚡ NVIDIA RTX 3050 (6 GB VRAM) Architecture & Optimization

| Architectural Strategy | Implementation Details | Hardware Advantage |
|---|---|---|
| **3D Residual U-Net** | Encoder-decoder with residual skip connections & 1.35M parameters | High representational capacity with low memory footprint |
| **Automatic Mixed Precision (AMP)** | `torch.amp.autocast('cuda')` + `GradScaler` | Reduces VRAM by >50% and accelerates Tensor Core compute |
| **Instance Normalization** | `nn.InstanceNorm3d(affine=True)` | Superior training stability for small batch sizes ($B=1$) |
| **Sliding Window 3D Patching** | $(96, 96, 96)$ patches with 3D Gaussian weight blending | Eliminates boundary tile artifacts during full-scan inference |
| **Brain Bounding-Box Cropping** | Auto-crops background air before inference | Accelerates full-volume inference to **~688 ms / scan** |
| **Peak GPU Memory Footprint** | Measured at **786 MB VRAM** | Leaves >5 GB VRAM headroom for the OS and display |

---

## 🚀 Quick Start Guide

### 1-Click Automated Launch (Windows)
Double-click:
```bat
start_workstation.bat
```
*This checks GPU drivers, starts the FastAPI server at `http://localhost:8000/`, and automatically opens your browser.*

### Manual Startup

1. **Install Dependencies**:
   ```powershell
   pip install -r backend/requirements.txt
   ```
   *(Ensure the CUDA build of PyTorch is installed from [pytorch.org](https://pytorch.org/get-started/locally/)).*

2. **Verify GPU Hardware**:
   ```powershell
   python backend/check_env.py
   ```

3. **Start the Production FastAPI Server**:
   ```powershell
   python -m uvicorn backend.server:app --host 127.0.0.1 --port 8000
   ```

4. **Access the Workstation**:
   Open **[http://localhost:8000/](http://localhost:8000/)** in any modern web browser.

---

## 🔬 Model Training & Validation Commands

### Train the 3D U-Net Model (Phase 1)
```powershell
# Quick 2-epoch verification run:
python backend/train.py --epochs 2 --max_train_batches 15 --max_val_batches 5

# Full training with automatic checkpoint resume:
python backend/train.py --epochs 20 --resume auto
```
*Checkpoints and history are saved to `backend/checkpoints/` (`best_model.pth`, `latest_model.pth`, `train_history.json`).*

### Run Clinical Benchmark & Validation Metrics (Phase 2)
```powershell
# Evaluate on 5 validation cases:
python backend/evaluate.py --num_cases 5

# Full evaluation across all 73 reserved validation cases:
python backend/evaluate.py
```
*Computes Dice Similarity Coefficients (WT, TC, ET, Mean), 95% Hausdorff Distance (HD95 in mm), Sensitivity, Specificity, and GPU latency. Exports results to `backend/checkpoints/eval_results.json`.*

### Run Automated Unit Test Suite
```powershell
python -m pytest backend/test_pipeline.py -v
```
*Runs all 8 unit tests covering synthetic generation, label mappings, losses, sliding-window inference, and API contract compliance.*

---

## 🌐 API Contract Specification

Conforms strictly to [`docs/API_CONTRACT.md`](docs/API_CONTRACT.md):

- **`GET /health`**: Returns system health and AI model readiness:
  ```json
  {"status": "ok", "model_loaded": true}
  ```
- **`POST /segment`**: Accepts multipart form fields (`t1`, `t1ce`, `t2`, `flair`, or `single_file` with pseudo-multimodal expansion) and returns compressed `.nii.gz` segmentation masks matching input dimensions and affine geometry.

---

## 📁 Repository Structure

```
EDI-1F/
├── index.html                   # Medical imaging workstation entry point & HUD UI
├── css/
│   └── style.css                # Clinical workstation styles, HUD brackets, and print CSS
├── js/
│   ├── app.js                   # Application router, UI bindings, and telemetry engine
│   ├── viewer.js                # Multi-planar 2D slice viewer, calipers & crosshairs
│   ├── overlay.js               # Multi-class tumor contour overlay renderer
│   ├── three-viewer.js          # Three.js WebGL 3D brain & tumor hologram renderer
│   ├── marching-cubes.js        # Fast client-side 3D isosurface extraction
│   ├── upload.js                # Slice stack & medical dataset drag-and-drop ingestion
│   ├── state.js                 # Central application state manager
│   ├── nifti.js                 # Multi-modal NIfTI parser & binary blob serializer
│   ├── dicom.js                 # DICOM series parser
│   └── lib/                     # Dependencies (three.min.js, pako.min.js, nifti-reader.js)
├── backend/                     # PyTorch RTX 3050 BraTS 2020 AI Pipeline
│   ├── requirements.txt         # Python dependencies
│   ├── config.yaml              # Hyperparameters and hardware configuration
│   ├── check_env.py             # CUDA and hardware verification
│   ├── prepare_data.py          # Data ingestion, brain cropping, and split generation
│   ├── dataset.py               # MONAI 3D patch dataloaders & data augmentation
│   ├── losses.py                # RegionDiceBCELoss and metric functions
│   ├── models/unet3d.py         # 3D Residual U-Net architecture
│   ├── train.py                 # Training loop with AMP, accumulation & resume
│   ├── inference.py             # 3D sliding-window patch inferer with Gaussian blending
│   ├── evaluate.py              # Clinical benchmark evaluator (Dice, HD95, Latency)
│   ├── server.py                # Production FastAPI backend server
│   └── test_pipeline.py         # Comprehensive automated test suite
├── docs/
│   └── API_CONTRACT.md          # Frozen API contract specification
├── start_workstation.bat        # 1-Click Windows workstation launch script
├── run_eval.bat                 # 1-Click validation benchmark runner script
└── README.md                    # Project documentation & clinical overview
```

---

## 🔒 Security & Data Compliance Notice

- All processed files (`backend/data/processed/`), checkpoints (`backend/checkpoints/`), raw `.nii`/`.npz` files, and patient data are strictly ignored via `.gitignore` to prevent committing sensitive or large data files.
- **Regulatory Notice**: *For research and educational use only. Not for clinical diagnosis.*
