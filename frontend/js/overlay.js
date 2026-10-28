/**
 * BrainVision 3D - Segmentation Overlay & Volumetric Analysis Module
 * 
 * Features:
 * 1. Multi-planar 2D overlay rendering (Axial, Sagittal, Coronal)
 * 2. Exact BraTS color coding:
 *    - Label 1: Red (#EF4444) -> Necrotic & Non-Enhancing Core (NCR)
 *    - Label 2: Green (#22C55E) -> Peritumoral Vasogenic Edema (ED)
 *    - Label 4: Yellow (#EAB308) -> Active Enhancing Tumor (ET)
 * 3. Opacity slider control (0.0 to 1.0)
 * 4. Independent checkbox toggling per label
 * 5. Tumor volumetrics in mL computed from voxel count * voxel size from NIfTI header:
 *    - Volume (mL) = Count * (dx * dy * dz) / 1000.0
 * 6. Orientation preservation matching viewer.js affine coordinates
 */

window.OverlayManager = (function() {
  'use strict';

  // Label configuration & exact requested colors
  const LABELS = {
    1: { name: 'Necrotic Core (NCR)', colorHex: '#EF4444', rgb: [239, 68, 68] },
    2: { name: 'Peritumoral Edema (ED)', colorHex: '#22C55E', rgb: [34, 197, 94] },
    4: { name: 'Enhancing Tumor (ET)', colorHex: '#EAB308', rgb: [234, 179, 8] }
  };

  // State
  let opacity = 0.70; // Default 70% opacity
  const visibility = {
    1: true, // NCR (Red)
    2: true, // ED (Green)
    4: true  // ET (Yellow)
  };

  // Offscreen canvases for overlay rasterization
  const offscreen = {
    axial: document.createElement('canvas'),
    sagittal: document.createElement('canvas'),
    coronal: document.createElement('canvas')
  };

  function setOpacity(val) {
    opacity = Math.max(0.0, Math.min(1.0, parseFloat(val)));
  }

  function getOpacity() {
    return opacity;
  }

  function setLabelVisibility(labelId, isVisible) {
    const id = parseInt(labelId, 10);
    visibility[id] = !!isVisible;
    // Map model class 3 to BraTS label 4
    if (id === 4) visibility[3] = !!isVisible;
  }

  function isLabelVisible(labelId) {
    if (labelId === 3) return visibility[4] !== false;
    return visibility[labelId] !== false;
  }

  /**
   * Compute tumor volumetrics in mL using voxel counts and NIfTI header spacing.
   * Volume (mL) = Voxel Count * (dx * dy * dz mm³) / 1000 mm³/mL
   */
  function computeVolumetrics(mask, meta) {
    if (!mask || !meta) {
      return {
        wt_ml: 0,
        ncr_ml: 0,
        ed_ml: 0,
        et_ml: 0,
        counts: { wt: 0, ncr: 0, ed: 0, et: 0 },
        percentages: { ncr: 0, ed: 0, et: 0 },
        voxel_size: { dx: 1.0, dy: 1.0, dz: 1.0 },
        voxel_volume_mm3: 1.0
      };
    }

    const dx = meta.dx || 1.0;
    const dy = meta.dy || 1.0;
    const dz = meta.dz || 1.0;
    const voxelMm3 = dx * dy * dz;
    const voxelMl = voxelMm3 / 1000.0;

    let count1 = 0; // NCR
    let count2 = 0; // ED
    let count4 = 0; // ET

    const len = mask.length;
    for (let i = 0; i < len; i++) {
      const val = mask[i];
      if (val === 1) {
        count1++;
      } else if (val === 2) {
        count2++;
      } else if (val === 4 || val === 3) {
        count4++;
      }
    }

    const countWT = count1 + count2 + count4;

    const volWT = parseFloat((countWT * voxelMl).toFixed(2));
    const volNCR = parseFloat((count1 * voxelMl).toFixed(2));
    const volED = parseFloat((count2 * voxelMl).toFixed(2));
    const volET = parseFloat((count4 * voxelMl).toFixed(2));

    const pctNCR = countWT > 0 ? parseFloat((count1 / countWT * 100).toFixed(1)) : 0;
    const pctED = countWT > 0 ? parseFloat((count2 / countWT * 100).toFixed(1)) : 0;
    const pctET = countWT > 0 ? parseFloat((count4 / countWT * 100).toFixed(1)) : 0;

    return {
      wt_ml: volWT,
      ncr_ml: volNCR,
      ed_ml: volED,
      et_ml: volET,
      counts: {
        wt: countWT,
        ncr: count1,
        ed: count2,
        et: count4
      },
      percentages: {
        ncr: pctNCR,
        ed: pctED,
        et: pctET
      },
      voxel_size: { dx, dy, dz },
      voxel_volume_mm3: voxelMm3
    };
  }

  /**
   * Render real segmentation mask overlay on target canvas with affine orientation.
   */
  function renderOverlaySlice(overlayCanvas, planeType) {
    if (!overlayCanvas) return;
    const ctx = overlayCanvas.getContext('2d');
    const w = overlayCanvas.width;
    const h = overlayCanvas.height;
    if (w === 0 || h === 0) return;

    ctx.clearRect(0, 0, w, h);

    const state = window.AppState.state;
    if (!state.viewport.tumorVisible) return;

    const mask = state.segmentationMask;
    const meta = state.dataset;
    if (!mask || meta.nx === 0) return;

    const nx = meta.nx;
    const ny = meta.ny;
    const nz = meta.nz;

    let sliceW = 0, sliceH = 0;
    if (planeType === 'axial') { sliceW = nx; sliceH = ny; }
    else if (planeType === 'sagittal') { sliceW = ny; sliceH = nz; }
    else if (planeType === 'coronal') { sliceW = nx; sliceH = nz; }

    if (sliceW === 0 || sliceH === 0) return;

    const off = offscreen[planeType];
    if (off.width !== sliceW || off.height !== sliceH) {
      off.width = sliceW;
      off.height = sliceH;
    }

    const offCtx = off.getContext('2d');
    const imgData = offCtx.createImageData(sliceW, sliceH);
    const data = imgData.data;

    const sliceIdx = state.viewport.slice[planeType] !== undefined
      ? state.viewport.slice[planeType]
      : Math.floor((planeType === 'axial' ? nz : (planeType === 'sagittal' ? nx : ny)) / 2);

    const alphaByte = Math.round(opacity * 255);
    let hasVoxels = false;
    let ptr = 0;

    // Use unified affine-based coordinate lookup matching viewer.js
    for (let v = 0; v < sliceH; v++) {
      for (let u = 0; u < sliceW; u++) {
        const voxelIdx = window.MriViewer.getVoxelIndex(planeType, u, v, sliceIdx, meta);
        const label = mask[voxelIdx];

        if (label > 0 && isLabelVisible(label)) {
          hasVoxels = true;
          if (label === 1) { // NCR: Red
            data[ptr] = 239;     // R
            data[ptr + 1] = 68;  // G
            data[ptr + 2] = 68;  // B
          } else if (label === 2) { // ED: Green
            data[ptr] = 34;      // R
            data[ptr + 1] = 197; // G
            data[ptr + 2] = 94;  // B
          } else if (label === 4 || label === 3) { // ET: Yellow
            data[ptr] = 234;     // R
            data[ptr + 1] = 179; // G
            data[ptr + 2] = 8;   // B
          }
          data[ptr + 3] = alphaByte;
        } else {
          data[ptr + 3] = 0;
        }
        ptr += 4;
      }
    }

    if (!hasVoxels) return;

    offCtx.putImageData(imgData, 0, 0);

    // Composite transformed overlay onto destination canvas
    ctx.save();
    const zoom = state.viewport.zoom[planeType] || 1.0;
    const pan = state.viewport.pan[planeType] || { x: 0, y: 0 };

    ctx.translate(w / 2 + pan.x, h / 2 + pan.y);
    ctx.scale(zoom, zoom);

    const dx = meta.dx || 1.0;
    const dy = meta.dy || 1.0;
    const dz = meta.dz || 1.0;
    let su = 1.0, sv = 1.0;
    if (planeType === 'axial') { su = dx; sv = dy; }
    else if (planeType === 'sagittal') { su = dy; sv = dz; }
    else if (planeType === 'coronal') { su = dx; sv = dz; }

    const mmW = sliceW * su;
    const mmH = sliceH * sv;
    const scale = Math.min((w * 0.88) / mmW, (h * 0.88) / mmH);
    const drawW = mmW * scale;
    const drawH = mmH * scale;

    ctx.drawImage(off, -drawW / 2, -drawH / 2, drawW, drawH);
    ctx.restore();
  }

  /**
   * Update the UI Tumor Volume Panel with values in mL
   */
  function updateVolumePanel(metrics) {
    if (!metrics) return;

    // Primary Volume Panel elements
    const elWt = document.getElementById('vol-panel-wt');
    const elWtVoxels = document.getElementById('vol-panel-wt-voxels');
    const elNcr = document.getElementById('vol-panel-ncr');
    const elNcrPct = document.getElementById('vol-panel-ncr-pct');
    const elEd = document.getElementById('vol-panel-ed');
    const elEdPct = document.getElementById('vol-panel-ed-pct');
    const elEt = document.getElementById('vol-panel-et');
    const elEtPct = document.getElementById('vol-panel-et-pct');
    const elVoxelSize = document.getElementById('vol-panel-voxel-size');
    const badgeSegStatus = document.getElementById('badge-seg-status');

    if (elWt) elWt.innerHTML = `${metrics.wt_ml} <span class="unit">mL</span>`;
    if (elWtVoxels) {
      elWtVoxels.textContent = `Whole Tumor: ${metrics.counts.wt.toLocaleString()} voxels`;
    }

    if (elNcr) elNcr.textContent = `${metrics.ncr_ml} mL`;
    if (elNcrPct) elNcrPct.textContent = `(${metrics.percentages.ncr}%)`;

    if (elEd) elEd.textContent = `${metrics.ed_ml} mL`;
    if (elEdPct) elEdPct.textContent = `(${metrics.percentages.ed}%)`;

    if (elEt) elEt.textContent = `${metrics.et_ml} mL`;
    if (elEtPct) elEtPct.textContent = `(${metrics.percentages.et}%)`;

    if (elVoxelSize && metrics.voxel_size) {
      const s = metrics.voxel_size;
      elVoxelSize.textContent = `${s.dx.toFixed(2)} × ${s.dy.toFixed(2)} × ${s.dz.toFixed(2)} mm`;
    }

    if (badgeSegStatus) {
      badgeSegStatus.textContent = metrics.counts.wt > 0 ? 'Mask Active ✓' : 'Empty Mask';
      badgeSegStatus.className = metrics.counts.wt > 0 ? 'dataset-status-pill loaded' : 'dataset-status-pill';
    }

    // Synchronize Analysis Suite Tab elements
    const gtvNum = document.getElementById('stat-gtv-num');
    const gtvSub = document.getElementById('stat-gtv-sub');
    const etVal = document.getElementById('stat-et-val');
    const etBar = document.getElementById('stat-et-bar');
    const edVal = document.getElementById('stat-ed-val');
    const edBar = document.getElementById('stat-ed-bar');
    const ncrVal = document.getElementById('stat-ncr-val');
    const ncrBar = document.getElementById('stat-ncr-bar');

    if (gtvNum) gtvNum.innerHTML = `${metrics.wt_ml} <span class="unit">mL</span>`;
    if (gtvSub) {
      gtvSub.textContent = `Total Gross Tumor Volume (GTV): ${metrics.wt_ml} mL (${metrics.counts.wt.toLocaleString()} voxels).`;
    }

    if (etVal) etVal.textContent = `${metrics.et_ml} mL (${metrics.percentages.et}%)`;
    if (etBar) etBar.style.width = `${metrics.percentages.et}%`;

    if (edVal) edVal.textContent = `${metrics.ed_ml} mL (${metrics.percentages.ed}%)`;
    if (edBar) edBar.style.width = `${metrics.percentages.ed}%`;

    if (ncrVal) ncrVal.textContent = `${metrics.ncr_ml} mL (${metrics.percentages.ncr}%)`;
    if (ncrBar) ncrBar.style.width = `${metrics.percentages.ncr}%`;
  }

  return {
    LABELS,
    setOpacity,
    getOpacity,
    setLabelVisibility,
    isLabelVisible,
    computeVolumetrics,
    renderOverlaySlice,
    updateVolumePanel
  };
})();
