/**
 * BrainVision 3D - Central Application State Manager
 * Holds UI states, MRI dataset metadata, and 3D voxel volume buffer.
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
      maxVoxel: 255
    },
    // Raw 3D volume voxel array: Float32Array of size (nx * ny * nz)
    volume: null,
    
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
    state.viewport.windowWidth = Math.round(range * 0.8);
    state.viewport.windowLevel = Math.round(meta.minVoxel + range * 0.4);

    notify();
  }

  function setVolumeData(voxels) {
    state.volume = voxels;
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
    resetViewport
  };
})();
