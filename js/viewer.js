/**
 * BrainVision 3D - Multi-Planar 2D Slice Viewer & Real-Time Mask Overlay Renderer
 * High-performance clinical voxel extraction and authentic anatomical visualization
 *
 * Affine Orientation Standard:
 * - Axial: Superior slice plane, Anterior at Top, Posterior at Bottom, Patient Right on screen Left
 * - Sagittal: Lateral slice plane, Superior at Top, Inferior at Bottom, Anterior on screen Left
 * - Coronal: Frontal slice plane, Superior at Top, Inferior at Bottom, Patient Right on screen Left
 */

window.MriViewer = (function() {
  'use strict';

  // Offscreen helper canvases for slice rasterization
  const offscreen = {
    axial: document.createElement('canvas'),
    sagittal: document.createElement('canvas'),
    coronal: document.createElement('canvas')
  };

  // Crosshair visibility state
  const hudCrosshairs = {
    axial: true,
    sagittal: true,
    coronal: true
  };

  // Interactive Caliper / Measurement Tool State per plane
  const calipers = {
    axial: null,     // { p1: { u, v }, p2: { u, v }, lengthMm: float }
    sagittal: null,
    coronal: null
  };
  const activeTool = {
    axial: 'default', // 'default', 'ruler'
    sagittal: 'default',
    coronal: 'default'
  };

  // High-fidelity synthetic brain cache
  let syntheticVolume = null;

  function initSyntheticBrain(nx = 215, ny = 256, nz = 215) {
    if (syntheticVolume) return syntheticVolume;
    const voxels = new Float32Array(nx * ny * nz);
    const cx = nx / 2, cy = ny / 2, cz = nz / 2;

    for (let z = 0; z < nz; z++) {
      const zOffset = z * nx * ny;
      const nzNorm = (z - cz) / (nz * 0.44);

      for (let y = 0; y < ny; y++) {
        const rowOffset = zOffset + y * nx;
        const nyNorm = (y - cy) / (ny * 0.46);

        for (let x = 0; x < nx; x++) {
          const nxNorm = (x - cx) / (nx * 0.38);
          const rSq = nxNorm * nxNorm + nyNorm * nyNorm + nzNorm * nzNorm;
          let val = 0;

          // Scalp, Skull Bone & Extracranial Tissue
          if (rSq >= 0.88 && rSq <= 0.98) {
            val = 220 + 35 * Math.sin(x * 0.4 + y * 0.4);
          } else if (rSq > 0.82 && rSq < 0.88) {
            val = 20; // CSF
          } else if (rSq <= 0.82) {
            const isCerebellum = (nyNorm < -0.15 && nzNorm < -0.15 && rSq < 0.75);
            const isBrainstem = (Math.abs(nxNorm) < 0.18 && nyNorm > -0.15 && nyNorm < 0.25 && nzNorm < -0.10);

            const sulciNoise = Math.sin(x * 0.18 + Math.cos(y * 0.15) * 1.5) *
                               Math.cos(y * 0.18 + Math.sin(z * 0.15) * 1.5) *
                               Math.sin(z * 0.16 + Math.cos(x * 0.15));
            
            const fissure = Math.exp(-Math.pow(nxNorm * 28.0, 2));

            const vX = Math.abs(nxNorm) * 3.2;
            const vY = (nyNorm + 0.05) * 2.2;
            const vZ = (nzNorm - 0.05) * 2.6;
            const isVentricle = (vX > 0.10 && vX < 0.60) && (vY * vY + vZ * vZ < 0.42);

            const isCorpusCallosum = (Math.abs(nxNorm) < 0.35) && 
                                     (nyNorm * nyNorm + Math.pow(nzNorm - 0.18, 2) < 0.35) &&
                                     (nyNorm * nyNorm + Math.pow(nzNorm - 0.18, 2) > 0.20);

            if (isVentricle) {
              val = 15;
            } else if (isCorpusCallosum) {
              val = 225 + sulciNoise * 15;
            } else if (isCerebellum) {
              const folia = Math.sin(z * 0.8) * 40;
              val = 150 + folia;
            } else if (isBrainstem) {
              val = 180 + Math.sin(y * 0.3) * 20;
            } else {
              const isDeepWhite = rSq < 0.45;
              const baseIntensity = isDeepWhite ? 200 : 135;
              const convoluted = baseIntensity + sulciNoise * 45;
              val = Math.max(25, Math.min(255, convoluted * (1.0 - fissure * 0.85)));
            }
          }

          voxels[rowOffset + x] = val;
        }
      }
    }
    syntheticVolume = { nx, ny, nz, voxels };
    return syntheticVolume;
  }

  /**
   * Unified NIfTI Affine-aware Coordinate Translation
   * Maps 2D slice pixel (u, v) on offscreen canvas to 1D voxel buffer index.
   * Ensures anatomical views are never flipped or inverted:
   * - Axial: Anterior at top (v=0), Patient Right at left (u=0)
   * - Coronal: Superior at top (v=0), Patient Right at left (u=0)
   * - Sagittal: Superior at top (v=0), Anterior at left (u=0)
   */
  function getVoxelCoords(planeType, u, v, sliceIdx, meta) {
    const nx = meta.nx, ny = meta.ny, nz = meta.nz;
    const axcodes = meta.axcodes || ['R', 'A', 'S'];

    const xSign = (axcodes[0] === 'L') ? -1 : 1;
    const ySign = (axcodes[1] === 'P') ? -1 : 1;
    const zSign = (axcodes[2] === 'I') ? -1 : 1;

    let x = 0, y = 0, z = 0;

    if (planeType === 'axial') {
      z = Math.min(Math.max(0, sliceIdx), nz - 1);
      if (zSign < 0) z = nz - 1 - z;

      // Vertical: Anterior at top (v=0)
      y = (ySign > 0) ? (ny - 1 - v) : v;

      // Horizontal: Patient Right at left (u=0) (Radiological)
      x = (xSign > 0) ? (nx - 1 - u) : u;

    } else if (planeType === 'coronal') {
      y = Math.min(Math.max(0, sliceIdx), ny - 1);
      if (ySign < 0) y = ny - 1 - y;

      // Vertical: Superior at top (v=0)
      z = (zSign > 0) ? (nz - 1 - v) : v;

      // Horizontal: Patient Right at left (u=0)
      x = (xSign > 0) ? (nx - 1 - u) : u;

    } else if (planeType === 'sagittal') {
      x = Math.min(Math.max(0, sliceIdx), nx - 1);
      if (xSign < 0) x = nx - 1 - x;

      // Vertical: Superior at top (v=0)
      z = (zSign > 0) ? (nz - 1 - v) : v;

      // Horizontal: Anterior at left (u=0)
      y = (ySign > 0) ? (ny - 1 - u) : u;
    }

    x = Math.min(Math.max(0, Math.floor(x)), nx - 1);
    y = Math.min(Math.max(0, Math.floor(y)), ny - 1);
    z = Math.min(Math.max(0, Math.floor(z)), nz - 1);

    return { x, y, z };
  }

  function getVoxelIndex(planeType, u, v, sliceIdx, meta) {
    const c = getVoxelCoords(planeType, u, v, sliceIdx, meta);
    return c.z * meta.nx * meta.ny + c.y * meta.nx + c.x;
  }

  function renderSlice(canvas, planeType) {
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const w = canvas.width;
    const h = canvas.height;
    if (w === 0 || h === 0) return;

    const state = window.AppState.state;
    let meta = state.dataset;
    let voxels = state.volume;

    // If no custom dataset loaded, use synthetic volume
    if (!voxels || meta.nz === 0) {
      const syn = initSyntheticBrain();
      meta = {
        nx: syn.nx,
        ny: syn.ny,
        nz: syn.nz,
        maxVoxel: 255,
        minVoxel: 0,
        axcodes: ['R', 'A', 'S']
      };
      voxels = syn.voxels;
    }

    ctx.clearRect(0, 0, w, h);

    if (!state.viewport.brainVisible) {
      return;
    }

    const nx = meta.nx;
    const ny = meta.ny;
    const nz = meta.nz;
    const dx = meta.dx || 1.0;
    const dy = meta.dy || 1.0;
    const dz = meta.dz || 1.0;
    let ww = state.viewport.windowWidth;
    let wl = state.viewport.windowLevel;
    if (!ww || !wl || (meta.maxVoxel <= 255 && wl > 255)) {
      const range = Math.max(1, meta.maxVoxel - meta.minVoxel);
      ww = meta.maxVoxel <= 255 ? Math.max(20, Math.round(range * 1.0)) : Math.round(range * 0.75);
      wl = meta.maxVoxel <= 255 ? Math.round(meta.minVoxel + range * 0.45) : Math.round(meta.minVoxel + range * 0.35);
    }
    const minVis = wl - ww / 2;

    let sliceW = 0, sliceH = 0, su = 1.0, sv = 1.0;
    if (planeType === 'axial') {
      sliceW = nx; sliceH = ny;
      su = dx; sv = dy;
    } else if (planeType === 'sagittal') {
      sliceW = ny; sliceH = nz;
      su = dy; sv = dz;
    } else if (planeType === 'coronal') {
      sliceW = nx; sliceH = nz;
      su = dx; sv = dz;
    }

    if (sliceW === 0 || sliceH === 0) return;

    // Prepare offscreen canvas
    const offCanvas = offscreen[planeType];
    if (offCanvas.width !== sliceW || offCanvas.height !== sliceH) {
      offCanvas.width = sliceW;
      offCanvas.height = sliceH;
    }

    const offCtx = offCanvas.getContext('2d');
    const imgData = offCtx.createImageData(sliceW, sliceH);
    const data = imgData.data;

    const sliceIdx = state.viewport.slice[planeType] !== undefined 
      ? state.viewport.slice[planeType] 
      : Math.floor((planeType === 'axial' ? nz : (planeType === 'sagittal' ? nx : ny)) / 2);

    let ptr = 0;

    // Render using affine-aware coordinates to guarantee correct orientation
    for (let v = 0; v < sliceH; v++) {
      for (let u = 0; u < sliceW; u++) {
        const voxelIdx = getVoxelIndex(planeType, u, v, sliceIdx, meta);
        const val = voxels[voxelIdx];
        let gray = 0;
        if (val > minVis) {
          gray = Math.min(255, Math.max(0, Math.round(((val - minVis) / ww) * 255)));
        }
        data[ptr] = gray;
        data[ptr + 1] = gray;
        data[ptr + 2] = gray;
        data[ptr + 3] = 255;
        ptr += 4;
      }
    }

    offCtx.putImageData(imgData, 0, 0);

    // Draw transformed slice on target canvas
    ctx.save();
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';

    const zoom = state.viewport.zoom[planeType] || 1.0;
    const pan = state.viewport.pan[planeType] || { x: 0, y: 0 };

    ctx.translate(w / 2 + pan.x, h / 2 + pan.y);
    ctx.scale(zoom, zoom);

    // Preserve true anatomical aspect ratios using physical voxel spacing (no forced squares)
    const mmW = sliceW * su;
    const mmH = sliceH * sv;
    const scale = Math.min((w * 0.88) / mmW, (h * 0.88) / mmH);
    const drawW = mmW * scale;
    const drawH = mmH * scale;

    ctx.drawImage(offCanvas, -drawW / 2, -drawH / 2, drawW, drawH);
    ctx.restore();

    // Render Crosshairs if active
    if (hudCrosshairs[planeType]) {
      drawHudCrosshairs(ctx, w, h);
    }

    // Render Caliper Measurement if active
    if (calipers[planeType]) {
      drawCaliper(ctx, w, h, planeType, meta, state.viewport);
    }
  }

  function sliceToScreenCoords(u, v, planeType, w, h, meta, viewport) {
    let sliceW = 0, sliceH = 0, su = 1.0, sv = 1.0;
    if (planeType === 'axial') { sliceW = meta.nx; sliceH = meta.ny; su = meta.dx || 1.0; sv = meta.dy || 1.0; }
    else if (planeType === 'sagittal') { sliceW = meta.ny; sliceH = meta.nz; su = meta.dy || 1.0; sv = meta.dz || 1.0; }
    else if (planeType === 'coronal') { sliceW = meta.nx; sliceH = meta.nz; su = meta.dx || 1.0; sv = meta.dz || 1.0; }

    const mmW = sliceW * su;
    const mmH = sliceH * sv;
    const scale = Math.min((w * 0.88) / mmW, (h * 0.88) / mmH);
    const zoom = viewport.zoom[planeType] || 1.0;
    const pan = viewport.pan[planeType] || { x: 0, y: 0 };

    const drawW = mmW * scale * zoom;
    const drawH = mmH * scale * zoom;
    const originX = w / 2 + pan.x - drawW / 2;
    const originY = h / 2 + pan.y - drawH / 2;

    const screenX = originX + (u / sliceW) * drawW;
    const screenY = originY + (v / sliceH) * drawH;
    return { x: screenX, y: screenY };
  }

  function screenToSliceCoords(screenX, screenY, planeType, w, h, meta, viewport) {
    let sliceW = 0, sliceH = 0, su = 1.0, sv = 1.0;
    if (planeType === 'axial') { sliceW = meta.nx; sliceH = meta.ny; su = meta.dx || 1.0; sv = meta.dy || 1.0; }
    else if (planeType === 'sagittal') { sliceW = meta.ny; sliceH = meta.nz; su = meta.dy || 1.0; sv = meta.dz || 1.0; }
    else if (planeType === 'coronal') { sliceW = meta.nx; sliceH = meta.nz; su = meta.dx || 1.0; sv = meta.dz || 1.0; }

    const mmW = sliceW * su;
    const mmH = sliceH * sv;
    const scale = Math.min((w * 0.88) / mmW, (h * 0.88) / mmH);
    const zoom = viewport.zoom[planeType] || 1.0;
    const pan = viewport.pan[planeType] || { x: 0, y: 0 };

    const drawW = mmW * scale * zoom;
    const drawH = mmH * scale * zoom;
    const originX = w / 2 + pan.x - drawW / 2;
    const originY = h / 2 + pan.y - drawH / 2;

    const u = ((screenX - originX) / drawW) * sliceW;
    const v = ((screenY - originY) / drawH) * sliceH;
    return { u, v };
  }

  function computePhysicalDistanceMm(p1, p2, planeType, meta) {
    let su = 1.0, sv = 1.0;
    if (planeType === 'axial') { su = meta.dx || 1.0; sv = meta.dy || 1.0; }
    else if (planeType === 'sagittal') { su = meta.dy || 1.0; sv = meta.dz || 1.0; }
    else if (planeType === 'coronal') { su = meta.dx || 1.0; sv = meta.dz || 1.0; }

    const du = (p2.u - p1.u) * su;
    const dv = (p2.v - p1.v) * sv;
    return Math.sqrt(du * du + dv * dv);
  }

  function drawCaliper(ctx, w, h, planeType, meta, viewport) {
    const c = calipers[planeType];
    if (!c || !c.p1 || !c.p2) return;

    const pt1 = sliceToScreenCoords(c.p1.u, c.p1.v, planeType, w, h, meta, viewport);
    const pt2 = sliceToScreenCoords(c.p2.u, c.p2.v, planeType, w, h, meta, viewport);
    const distMm = computePhysicalDistanceMm(c.p1, c.p2, planeType, meta);

    ctx.save();
    ctx.strokeStyle = '#00F0FF';
    ctx.fillStyle = '#00F0FF';
    ctx.lineWidth = 1.5;

    // Measurement line
    ctx.beginPath();
    ctx.moveTo(pt1.x, pt1.y);
    ctx.lineTo(pt2.x, pt2.y);
    ctx.stroke();

    // Cross endpoint ticks
    const angle = Math.atan2(pt2.y - pt1.y, pt2.x - pt1.x);
    const perp = angle + Math.PI / 2;
    const tickLen = 6;

    [pt1, pt2].forEach(pt => {
      ctx.beginPath();
      ctx.moveTo(pt.x + Math.cos(perp) * tickLen, pt.y + Math.sin(perp) * tickLen);
      ctx.lineTo(pt.x - Math.cos(perp) * tickLen, pt.y - Math.sin(perp) * tickLen);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, 2.5, 0, Math.PI * 2);
      ctx.fill();
    });

    // Length Pill Badge
    const midX = (pt1.x + pt2.x) / 2;
    const midY = (pt1.y + pt2.y) / 2;
    const text = `${distMm.toFixed(1)} mm`;

    ctx.font = 'bold 11px Inter, monospace';
    const textW = ctx.measureText(text).width;
    const pillW = textW + 12;
    const pillH = 18;

    ctx.fillStyle = 'rgba(15, 23, 42, 0.90)';
    ctx.strokeStyle = '#00F0FF';
    ctx.lineWidth = 1;
    ctx.beginPath();
    if (ctx.roundRect) {
      ctx.roundRect(midX - pillW / 2, midY - pillH / 2 - 12, pillW, pillH, 4);
    } else {
      ctx.rect(midX - pillW / 2, midY - pillH / 2 - 12, pillW, pillH);
    }
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = '#00F0FF';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, midX, midY - 12);

    ctx.restore();
  }

  /**
   * Render segmentation overlay via OverlayManager
   */
  function renderRealSegmentationOverlay(overlayCanvas, planeType) {
    if (window.OverlayManager) {
      window.OverlayManager.renderOverlaySlice(overlayCanvas, planeType);
    }
  }

  function drawHudCrosshairs(ctx, w, h) {
    ctx.save();
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.35)';
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);

    ctx.beginPath();
    ctx.moveTo(w / 2, 0); ctx.lineTo(w / 2, h);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(0, h / 2); ctx.lineTo(w, h / 2);
    ctx.stroke();

    // Center target reticle
    ctx.setLineDash([]);
    ctx.strokeStyle = 'rgba(0, 240, 255, 0.6)';
    ctx.beginPath();
    ctx.arc(w / 2, h / 2, 3.5, 0, Math.PI * 2);
    ctx.stroke();

    ctx.restore();
  }

  function toggleCrosshair(planeType) {
    if (hudCrosshairs[planeType] !== undefined) {
      hudCrosshairs[planeType] = !hudCrosshairs[planeType];
    }
  }

  /**
   * Compute Voxel coordinates and intensity under mouse cursor for HUD telemetry
   */
  function inspectVoxelAtCanvas(canvas, planeType, clientX, clientY) {
    const rect = canvas.getBoundingClientRect();
    const x = clientX - rect.left;
    const y = clientY - rect.top;
    const w = canvas.width;
    const h = canvas.height;
    if (w === 0 || h === 0) return null;

    const state = window.AppState.state;
    const meta = state.dataset;
    const voxels = state.volume;
    const mask = state.segmentationMask;

    if (!voxels || meta.nx === 0) return null;

    const nx = meta.nx;
    const ny = meta.ny;
    const nz = meta.nz;
    const dx = meta.dx || 1.0;
    const dy = meta.dy || 1.0;
    const dz = meta.dz || 1.0;

    let sliceW = 0, sliceH = 0, su = 1.0, sv = 1.0;
    if (planeType === 'axial') { sliceW = nx; sliceH = ny; su = dx; sv = dy; }
    else if (planeType === 'sagittal') { sliceW = ny; sliceH = nz; su = dy; sv = dz; }
    else if (planeType === 'coronal') { sliceW = nx; sliceH = nz; su = dx; sv = dz; }

    const mmW = sliceW * su;
    const mmH = sliceH * sv;

    const zoom = state.viewport.zoom[planeType] || 1.0;
    const pan = state.viewport.pan[planeType] || { x: 0, y: 0 };
    const scale = Math.min((w * 0.88) / mmW, (h * 0.88) / mmH);

    // Map screen mouse pos to slice image coordinates
    const centerX = w / 2 + pan.x;
    const centerY = h / 2 + pan.y;

    const drawW = mmW * scale * zoom;
    const drawH = mmH * scale * zoom;

    const imgX = (x - (centerX - drawW / 2)) / (drawW / sliceW);
    const imgY = (y - (centerY - drawH / 2)) / (drawH / sliceH);

    if (imgX < 0 || imgX >= sliceW || imgY < 0 || imgY >= sliceH) return null;

    const u = Math.floor(imgX);
    const v = Math.floor(imgY);
    const sliceIdx = state.viewport.slice[planeType] || 0;

    const coords = getVoxelCoords(planeType, u, v, sliceIdx, meta);
    const index = coords.z * nx * ny + coords.y * nx + coords.x;
    const intensity = Math.round(voxels[index]);
    const label = mask ? mask[index] : 0;

    let regionName = 'Brain Tissue';
    if (intensity < (meta.minVoxel + 10)) regionName = 'Background / Air';
    else if (label === 1) regionName = 'Necrotic Core (NCR) [Red]';
    else if (label === 2) regionName = 'Peritumoral Edema (ED) [Green]';
    else if (label === 3 || label === 4) regionName = 'Enhancing Tumor (ET) [Yellow]';

    return {
      voxel: coords,
      physical: {
        x: (coords.x * dx).toFixed(1),
        y: (coords.y * dy).toFixed(1),
        z: (coords.z * dz).toFixed(1)
      },
      intensity: intensity,
      region: regionName,
      label: label
    };
  }

  return {
    renderSlice,
    renderRealSegmentationOverlay,
    toggleCrosshair,
    inspectVoxelAtCanvas,
    getVoxelCoords,
    getVoxelIndex,
    setCaliper: (plane, c) => { calipers[plane] = c; },
    getCaliper: (plane) => calipers[plane],
    clearCaliper: (plane) => { calipers[plane] = null; },
    setTool: (plane, tool) => { activeTool[plane] = tool; },
    getTool: (plane) => activeTool[plane],
    screenToSliceCoords,
    sliceToScreenCoords,
    computePhysicalDistanceMm
  };
})();
