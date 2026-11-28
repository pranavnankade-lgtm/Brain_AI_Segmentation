/**
 * BrainVision 3D - Central Application State Manager
 * Holds UI states, MRI dataset metadata, 3D voxel volume buffer,
 * multi-modality maps (T1, T1ce, T2, FLAIR), and segmentation masks.
 */

window.AppState = (function() {
  'use strict';

  // Application States
  const STATES = {
    NO_MRI: 'NO_MRI',
    SELECTED: 'SELECTED',
    LOADING: 'LOADING',
    LOADED: 'LOADED',
    ERROR: 'ERROR'
  };

  const state = {
    currentState: STATES.NO_MRI,
    errorMessage: '',
    dataset: {
      fileName: null,
      fileSize: null,
      fileType: null,
      nx: 0,
      ny: 0,
      nz: 0,
      dx: 1.0,
      dy: 1.0,
      dz: 1.0,
      datatype: 'Unknown',
      minVoxel: 0,
      maxVoxel: 255,
      affine: null,
      axcodes: ['R', 'A', 'S'],
      orientation: null
    },
    // Raw 3D volume voxel array: Float32Array of size (nx * ny * nz)
    volume: null,

    // BraTS 2020 Multi-Modal volumes: { t1: Float32Array, t1ce: ..., t2: ..., flair: ... }
    modalities: {
      t1: null,
      t1ce: null,
      t2: null,
      flair: null
    },
    // Raw File objects for AI inference upload: { t1: File, t1ce: File, t2: File, flair: File }
    modalityFiles: {
      t1: null,
      t1ce: null,
      t2: null,
      flair: null
    },
    // Selected / Loaded files list for full UI visibility: [{ name, size, formattedSize, modality, role, isMask, isActive }]
    loadedFiles: [],
    // Backend health and model readiness
    backend: {
      online: false,
      modelLoaded: false,
      statusMessage: 'Backend offline'
    },
    currentModality: 'flair',

    // Real 3D AI Segmentation Mask: Uint8Array of size (nx * ny * nz)
    // BraTS 2020 Labels: 0: background, 1: NCR (Red), 2: ED (Green), 4: ET (Yellow)
    segmentationMask: null,
    segmentationMetrics: null,
    segmentationLabels: {
      1: 'Necrotic Core (NCR)',
      2: 'Peritumoral Edema (ED)',
      4: 'Enhancing Tumor (ET)'
    },
    
    // Viewport control states
    viewport: {
      slice: { axial: 0, sagittal: 0, coronal: 0 },
      maxSlice: { axial: 0, sagittal: 0, coronal: 0 },
      zoom: { axial: 1.0, sagittal: 1.0, coronal: 1.0, '3d': 1.0 },
      pan: {
        axial: { x: 0, y: 0 },
        sagittal: { x: 0, y: 0 },
        coronal: { x: 0, y: 0 }
      },
      windowWidth: 400,
      windowLevel: 40,
      mriOpacity: 1.0,
      brainVisible: true,
      tumorVisible: false,
      brain3DVisible: true,
      tumor3DVisible: true,
      brainOpacity: 0.35,
      tumorOpacity: 0.95,
      maximizedPanel: null
    }
  };

  const listeners = [];

  function subscribe(fn) {
    listeners.push(fn);
  }

  function notify() {
    listeners.forEach(fn => fn(state));
  }

  function setState(newState, payload = {}) {
    state.currentState = newState;
    if (payload.errorMessage) state.errorMessage = payload.errorMessage;
    notify();
  }

  function setDatasetMetadata(meta) {
    Object.assign(state.dataset, meta);
    
    // Set default slice indices to middle slice
    state.viewport.maxSlice.axial = Math.max(0, meta.nz - 1);
    state.viewport.maxSlice.sagittal = Math.max(0, meta.nx - 1);
    state.viewport.maxSlice.coronal = Math.max(0, meta.ny - 1);

    state.viewport.slice.axial = Math.floor(meta.nz / 2);
    state.viewport.slice.sagittal = Math.floor(meta.nx / 2);
    state.viewport.slice.coronal = Math.floor(meta.ny / 2);

    // Auto-compute Window Width (WW) and Window Level (WL) from voxel intensity distribution
    const range = Math.max(1, meta.maxVoxel - meta.minVoxel);
    if (meta.maxVoxel <= 255) {
      state.viewport.windowWidth = Math.max(20, Math.round(range * 1.0));
      state.viewport.windowLevel = Math.round(meta.minVoxel + range * 0.45);
    } else {
      state.viewport.windowWidth = Math.round(range * 0.75);
      state.viewport.windowLevel = Math.round(meta.minVoxel + range * 0.35);
    }

    notify();
  }

  function setVolumeData(voxels) {
    state.volume = voxels;
    if (!state.modalities.flair) {
      state.modalities.flair = voxels;
      state.currentModality = 'flair';
    }
    notify();
  }

  function addModality(modKey, voxels, meta = null, file = null) {
    const key = modKey.toLowerCase();
    const isSample = !state.dataset.fileName || 
                     state.dataset.fileName.toLowerCase().includes('mni152') ||
                     state.dataset.fileName.toLowerCase().includes('sample') ||
                     state.dataset.fileName.toLowerCase().includes('demo');

    if (meta) {
      const isDimensionChange = state.dataset.nx > 0 && (
        state.dataset.nx !== meta.nx || 
        state.dataset.ny !== meta.ny || 
        state.dataset.nz !== meta.nz
      );

      // If previous was a sample OR dimensions don't match, this is a new patient/volume: adopt new scan
      if (isSample || !state.dataset.nx || state.dataset.nx === 0 || isDimensionChange) {
        state.modalities = { t1: null, t1ce: null, t2: null, flair: null };
        state.modalityFiles = { t1: null, t1ce: null, t2: null, flair: null };
        state.segmentationMask = null;
        state.segmentationMetrics = null;
        setDatasetMetadata(meta);
      }
    }

    state.modalities[key] = voxels;
    if (file) {
      state.modalityFiles[key] = file;
    }
    state.currentModality = key;
    state.volume = voxels;
    notify();
  }

  function setModalityFile(modKey, file) {
    const key = modKey.toLowerCase();
    if (state.modalityFiles.hasOwnProperty(key)) {
      state.modalityFiles[key] = file;
      notify();
    }
  }

  function getModalityFiles() {
    return state.modalityFiles;
  }

  function hasAllModalities() {
    const has4 = !!(state.modalities.t1 && state.modalities.t1ce && state.modalities.t2 && state.modalities.flair);
    return has4 || (state.volume !== null);
  }

  function getMissingModalities() {
    // If all 4 modalities exist with files, ready
    if (state.modalities.t1 && state.modalityFiles.t1 &&
        state.modalities.t1ce && state.modalityFiles.t1ce &&
        state.modalities.t2 && state.modalityFiles.t2 &&
        state.modalities.flair && state.modalityFiles.flair) {
      return [];
    }
    // If a 3D volume (patient slices, DICOM series, NIfTI) is active, pseudo-multimodal segmentation is supported
    if (state.volume !== null) {
      return [];
    }
    const missing = [];
    if (!state.modalities.t1) missing.push('T1');
    if (!state.modalities.t1ce) missing.push('T1ce');
    if (!state.modalities.t2) missing.push('T2');
    if (!state.modalities.flair) missing.push('FLAIR');
    return missing.length === 4 ? ['No MRI volume loaded'] : missing;
  }

  function setBackendStatus(online, modelLoaded, statusMessage) {
    state.backend.online = online;
    state.backend.modelLoaded = modelLoaded;
    state.backend.statusMessage = statusMessage;
    notify();
  }

  function setModalities(modalitiesMap, active = 'flair', meta = null, filesMap = null) {
    if (meta) {
      state.modalities = { t1: null, t1ce: null, t2: null, flair: null };
      state.modalityFiles = { t1: null, t1ce: null, t2: null, flair: null };
      state.segmentationMask = null;
      state.segmentationMetrics = null;
      setDatasetMetadata(meta);
    }
    state.modalities = Object.assign({}, state.modalities, modalitiesMap);
    if (filesMap) {
      state.modalityFiles = Object.assign({}, state.modalityFiles, filesMap);
    }
    const chosen = state.modalities[active] ? active : Object.keys(modalitiesMap)[0];
    if (chosen && state.modalities[chosen]) {
      state.currentModality = chosen;
      state.volume = state.modalities[chosen];
    }
    // Sync active state in loadedFiles
    if (state.loadedFiles && state.loadedFiles.length > 0) {
      state.loadedFiles.forEach(f => {
        if (!f.isMask && f.modality) {
          f.isActive = (f.modality === state.currentModality);
        }
      });
    }
    notify();
  }

  function formatBytes(bytes) {
    if (!bytes || bytes <= 0) return '0 B';
    const k = 1024;
    const sizes = ['B', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(1)) + ' ' + sizes[i];
  }

  function setLoadedFiles(filesList) {
    state.loadedFiles = (filesList || []).map(f => {
      const mod = f.modality ? f.modality.toLowerCase() : 'other';
      const isMask = !!f.isMask || mod === 'seg';
      return {
        name: f.name || 'MRI File',
        size: f.size || 0,
        formattedSize: f.formattedSize || formatBytes(f.size || 0),
        modality: mod,
        role: f.role || (isMask ? 'Segmentation Mask' : mod.toUpperCase()),
        isMask: isMask,
        isActive: isMask ? false : (mod === state.currentModality)
      };
    });
    notify();
  }

  function getLoadedFiles() {
    return state.loadedFiles;
  }

  function clearLoadedFiles() {
    state.loadedFiles = [];
    notify();
  }

  function setModality(modName) {
    const key = modName.toLowerCase();
    if (state.modalities[key]) {
      state.currentModality = key;
      state.volume = state.modalities[key];
      if (state.loadedFiles && state.loadedFiles.length > 0) {
        state.loadedFiles.forEach(f => {
          if (!f.isMask && f.modality) {
            f.isActive = (f.modality === key);
          }
        });
      }
      notify();
      return true;
    }
    return false;
  }

  function setSegmentationMask(mask, labels = null, metrics = null) {
    if (mask && state.dataset.nx > 0) {
      const expectedLen = state.dataset.nx * state.dataset.ny * state.dataset.nz;
      if (mask.length !== expectedLen) {
        throw new Error(`Segmentation mask voxel count mismatch: Expected ${expectedLen} voxels (${state.dataset.nx}x${state.dataset.ny}x${state.dataset.nz}), but got ${mask.length} voxels.`);
      }
    }

    state.segmentationMask = mask;
    if (labels) state.segmentationLabels = labels;

    // Compute volumetrics in mL if not supplied
    if (!metrics && window.OverlayManager) {
      metrics = window.OverlayManager.computeVolumetrics(mask, state.dataset);
    }
    state.segmentationMetrics = metrics;
    state.viewport.tumorVisible = true;
    state.viewport.tumor3DVisible = true;

    if (metrics && window.OverlayManager) {
      window.OverlayManager.updateVolumePanel(metrics);
    }

    notify();
  }

  function clearSegmentation() {
    state.segmentationMask = null;
    state.segmentationMetrics = null;
    state.viewport.tumorVisible = false;
    notify();
  }

  function resetViewport() {
    if (state.dataset.nz > 0) {
      state.viewport.slice.axial = Math.floor(state.dataset.nz / 2);
      state.viewport.slice.sagittal = Math.floor(state.dataset.nx / 2);
      state.viewport.slice.coronal = Math.floor(state.dataset.ny / 2);
    }
    state.viewport.zoom = { axial: 1.0, sagittal: 1.0, coronal: 1.0, '3d': 1.0 };
    state.viewport.pan = {
      axial: { x: 0, y: 0 },
      sagittal: { x: 0, y: 0 },
      coronal: { x: 0, y: 0 }
    };
    notify();
  }

  return {
    STATES,
    state,
    subscribe,
    setState,
    setDatasetMetadata,
    setVolumeData,
    addModality,
    setModalities,
    setModality,
    setModalityFile,
    getModalityFiles,
    hasAllModalities,
    getMissingModalities,
    setBackendStatus,
    setSegmentationMask,
    clearSegmentation,
    resetViewport,
    setLoadedFiles,
    getLoadedFiles,
    clearLoadedFiles,
    formatBytes
  };
})();
