# EDI 1 - BrainVision 3D Medical Imaging Workstation

A client-side neuroimaging workstation and AI-assisted 3D MRI visualization platform. Supports high-resolution volumetric rendering, multi-planar reconstruction (Axial, Sagittal, Coronal), dynamic Window/Level adjustments, and direct ingestion of NIfTI (`.nii`, `.nii.gz`) and DICOM (`.dcm`) datasets.

---

## 🚀 Quick Start with Live Server

1. **Open in VS Code**:
   Open this folder in VS Code or your preferred editor.

2. **Start Live Server**:
   - Right-click `index.html` and select **"Open with Live Server"**.
   - Or run any local static file server:
     ```bash
     npx serve .
     # OR
     python -m http.server 5500
     ```

3. **Open in Browser**:
   Navigate to `http://127.0.0.1:5500/` or `http://localhost:5500/`.

---

## 🧠 Key Features

- **Multi-Planar Reconstruction (MPR)**: Synchronized Axial, Sagittal, and Coronal slice navigation with crosshair tracking.
- **Medical File Format Ingestion**:
  - NIfTI-1 (`.nii`, `.nii.gz`) with client-side Gzip decompression.
  - DICOM (`.dcm`) single and multi-slice series parsing.
- **Interactive Image Enhancement**:
  - Real-time Window Width (WW) and Window Level (WL) contrast sliders.
  - Preset modes: Soft Tissue, Bone Window, High Contrast, Brain Parenchyma.
  - Pan, Zoom, and Fullscreen viewport maximization.
- **Sample Dataset**:
  - One-click loading of the high-resolution MNI152 standard brain template.

---

## 📁 Repository Structure

```
EDI-1/
├── index.html               # Main application entry point (Live Server ready)
├── css/
│   └── style.css            # Medical workstation theme styling
├── js/
│   ├── lib/                 # Standalone decompression & parsing libraries
│   │   ├── pako.min.js      # Gzip decompression
│   │   ├── nifti-reader.js  # NIfTI file format reader
│   │   └── dicom-parser.min.js
│   ├── app.js               # Application coordinator & event bindings
│   ├── dicom.js             # DICOM series parser
│   ├── nifti.js             # NIfTI 3D voxel array extractor
│   ├── state.js             # Central UI state management
│   ├── upload.js            # Drag-and-drop & file ingestion
│   └── viewer.js            # 2D/3D slice render engine
├── assets/
│   └── mni152.nii.gz        # Standard high-resolution brain sample
├── backend/                 # Neuro-segmentation and model scripts
└── README.md
```

---

## 🔬 Technology Stack

- **Frontend**: HTML5, Vanilla JavaScript (ES6+), Canvas API, WebGL
- **Libraries**: `nifti-reader-js`, `pako`, `dicom-parser`
- **Styling**: Vanilla CSS3 (Custom Dark Medical Cyber Theme)
