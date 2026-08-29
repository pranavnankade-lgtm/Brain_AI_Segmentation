/**
 * BrainVision 3D - Multi-Planar 2D Slice Viewer & 3D Holographic Renderer
 * High-performance clinical voxel extraction and authentic anatomical brain generation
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

  // High-fidelity synthetic brain cache
  let syntheticVolume = null;

  function initSyntheticBrain(nx = 215, ny = 256, nz = 215) {
    if (syntheticVolume) return syntheticVolume;
    const voxels = new Float32Array(nx * ny * nz);
    const cx = nx / 2, cy = ny / 2, cz = nz / 2;

    for (let z = 0; z < nz; z++) {
      const zOffset = z * nx * ny;
      // Z normalized: inferior (-1) to superior (+1)
      const nzNorm = (z - cz) / (nz * 0.44);

      for (let y = 0; y < ny; y++) {
        const rowOffset = zOffset + y * nx;
        // Y normalized: posterior (-1) to anterior (+1)
        const nyNorm = (y - cy) / (ny * 0.46);

        for (let x = 0; x < nx; x++) {
          // X normalized: right (-1) to left (+1)
          const nxNorm = (x - cx) / (nx * 0.38);

          // Distance from head center
          const rSq = nxNorm * nxNorm + nyNorm * nyNorm + nzNorm * nzNorm;
          let val = 0;

          // 1. Scalp, Skull Bone & Extracranial Tissue
          if (rSq >= 0.88 && rSq <= 0.98) {
            val = 220 + 35 * Math.sin(x * 0.4 + y * 0.4); // Bright skull bone
          } else if (rSq > 0.82 && rSq < 0.88) {
            val = 20; // CSF space (subarachnoid)
          } else if (rSq <= 0.82) {
            // 2. Cerebellar & Brainstem Structure (Inferior / Posterior)
            const isCerebellum = (nyNorm < -0.15 && nzNorm < -0.15 && rSq < 0.75);
            const isBrainstem = (Math.abs(nxNorm) < 0.18 && nyNorm > -0.15 && nyNorm < 0.25 && nzNorm < -0.10);

            // 3. Gyri & Sulci Fractal Convolutions
            const sulciNoise = Math.sin(x * 0.18 + Math.cos(y * 0.15) * 1.5) *
                               Math.cos(y * 0.18 + Math.sin(z * 0.15) * 1.5) *
                               Math.sin(z * 0.16 + Math.cos(x * 0.15));
            
            // Interhemispheric fissure (vertical dividing line down the middle)
            const fissure = Math.exp(-Math.pow(nxNorm * 28.0, 2));

            // 4. Lateral Ventricles (Butterfly shape in central deep white matter)
            const vX = Math.abs(nxNorm) * 3.2;
            const vY = (nyNorm + 0.05) * 2.2;
            const vZ = (nzNorm - 0.05) * 2.6;
            const isVentricle = (vX > 0.10 && vX < 0.60) && (vY * vY + vZ * vZ < 0.42);

            // 5. Corpus Callosum (C-shaped bright bridge above ventricles)
            const isCorpusCallosum = (Math.abs(nxNorm) < 0.35) && 
                                     (nyNorm * nyNorm + Math.pow(nzNorm - 0.18, 2) < 0.35) &&
                                     (nyNorm * nyNorm + Math.pow(nzNorm - 0.18, 2) > 0.20);

            if (isVentricle) {
              val = 15; // Dark CSF in ventricles
            } else if (isCorpusCallosum) {
              val = 225 + sulciNoise * 15; // Dense white matter tract
            } else if (isCerebellum) {
              // Fine folia bands of cerebellum
              const folia = Math.sin(z * 0.8) * 40;
              val = 150 + folia;
            } else if (isBrainstem) {
              val = 180 + Math.sin(y * 0.3) * 20;
            } else {
              // Cerebral Cortex (Outer Gray Matter) vs Deep White Matter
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

  function renderSlice(canvas, planeType) {
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const w = canvas.width;
    const h = canvas.height;
    if (w === 0 || h === 0) return;

    const state = window.AppState.state;
    let meta = state.dataset;
    let voxels = state.volume;

    // If no custom dataset loaded, use realistic high-res synthetic volume
    if (!voxels || meta.nz === 0) {
      const syn = initSyntheticBrain();
      meta = { nx: syn.nx, ny: syn.ny, nz: syn.nz, maxVoxel: 255, minVoxel: 0 };
      voxels = syn.voxels;
    }

    ctx.clearRect(0, 0, w, h);

    if (!state.viewport.brainVisible) {
      return;
    }

    const nx = meta.nx;
    const ny = meta.ny;
    const nz = meta.nz;
    const ww = state.viewport.windowWidth || 1500;
    const wl = state.viewport.windowLevel || 750;
    const minVis = wl - ww / 2;

    let sliceW = 0;
    let sliceH = 0;

    if (planeType === 'axial') {
      sliceW = nx; sliceH = ny;
    } else if (planeType === 'sagittal') {
      sliceW = ny; sliceH = nz;
    } else if (planeType === 'coronal') {
      sliceW = nx; sliceH = nz;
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
      : Math.floor(sliceH / 2);

    const sliceVoxelCount = nx * ny;
    let ptr = 0;

    if (planeType === 'axial') {
      const z = Math.min(Math.max(0, sliceIdx), nz - 1);
      const zOffset = z * sliceVoxelCount;

      for (let y = 0; y < ny; y++) {
        const rowOffset = zOffset + y * nx;
        for (let x = 0; x < nx; x++) {
          const val = voxels[rowOffset + x];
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

    } else if (planeType === 'sagittal') {
      const x = Math.min(Math.max(0, sliceIdx), nx - 1);

      for (let pz = 0; pz < nz; pz++) {
        const z = nz - 1 - pz;
        const zOffset = z * sliceVoxelCount;

        for (let y = 0; y < ny; y++) {
          const val = voxels[zOffset + y * nx + x];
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

    } else if (planeType === 'coronal') {
      const y = Math.min(Math.max(0, sliceIdx), ny - 1);

      for (let pz = 0; pz < nz; pz++) {
        const z = nz - 1 - pz;
        const zOffset = z * sliceVoxelCount + y * nx;

        for (let x = 0; x < nx; x++) {
          const val = voxels[zOffset + x];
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

    // Scale to fit viewport screen
    const scale = Math.min((w * 0.88) / sliceW, (h * 0.88) / sliceH);
    const drawW = sliceW * scale;
    const drawH = sliceH * scale;

    ctx.drawImage(offCanvas, -drawW / 2, -drawH / 2, drawW, drawH);
    ctx.restore();

    // Render Crosshairs if active
    if (hudCrosshairs[planeType]) {
      drawHudCrosshairs(ctx, w, h);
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

  // -------------------------------------------------------------
  // 3D Holographic Wireframe Brain Canvas Renderer
  // -------------------------------------------------------------
  let angle3D = 0;
  let isRotating3D = true;

  function render3DHologram(canvas) {
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const w = canvas.width;
    const h = canvas.height;
    if (w === 0 || h === 0) return;

    ctx.clearRect(0, 0, w, h);

    const cx = w / 2;
    const cy = h / 2 - 12;
    const size = Math.min(w, h) * 0.34;

    if (isRotating3D) {
      angle3D += 0.012;
    }

    ctx.save();

    // Isometric Projection Matrix
    const cosA = Math.cos(angle3D);
    const sinA = Math.sin(angle3D);

    function project3D(x, y, z) {
      const rx = x * cosA - z * sinA;
      const rz = x * sinA + z * cosA;
      const ry = y;
      
      const px = cx + rx;
      const py = cy + ry * 0.85 + rz * 0.35;
      return { x: px, y: py, z: rz };
    }

    // 1. Draw Bounding Cube Wireframe
    const b = size * 1.15;
    const cubeVertices = [
      project3D(-b, -b, -b), project3D(b, -b, -b),
      project3D(b, b, -b), project3D(-b, b, -b),
      project3D(-b, -b, b), project3D(b, -b, b),
      project3D(b, b, b), project3D(-b, b, b)
    ];

    ctx.strokeStyle = 'rgba(56, 189, 248, 0.18)';
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 4]);

    const edges = [
      [0,1],[1,2],[2,3],[3,0],
      [4,5],[5,6],[6,7],[7,4],
      [0,4],[1,5],[2,6],[3,7]
    ];

    edges.forEach(([i, j]) => {
      ctx.beginPath();
      ctx.moveTo(cubeVertices[i].x, cubeVertices[i].y);
      ctx.lineTo(cubeVertices[j].x, cubeVertices[j].y);
      ctx.stroke();
    });

    ctx.setLineDash([]);

    // 2. Draw 3D Brain Mesh Wireframe (Ellipsoid with gyri/sulci deformation)
    const latSteps = 14;
    const lonSteps = 20;
    const brainPoints = [];

    for (let i = 0; i <= latSteps; i++) {
      const theta = (i * Math.PI) / latSteps;
      const row = [];
      for (let j = 0; j <= lonSteps; j++) {
        const phi = (j * 2 * Math.PI) / lonSteps;
        
        // Brain shape lobes modulation
        const lobeMod = 1.0 + 0.12 * Math.sin(phi * 2) * Math.sin(theta * 3);
        const rx = size * 0.85 * Math.sin(theta) * Math.cos(phi) * lobeMod;
        const ry = size * 0.70 * Math.cos(theta) * lobeMod;
        const rz = size * 1.05 * Math.sin(theta) * Math.sin(phi) * lobeMod;

        row.push(project3D(rx, ry, rz));
      }
      brainPoints.push(row);
    }

    // Draw Brain Longitudes & Latitudes
    for (let i = 0; i < latSteps; i++) {
      for (let j = 0; j < lonSteps; j++) {
        const p1 = brainPoints[i][j];
        const p2 = brainPoints[i][j + 1];
        const p3 = brainPoints[i + 1][j];

        // Depth-based brightness
        const depth = (p1.z / size + 1.2) / 2.4;
        const alpha = Math.max(0.12, Math.min(0.85, depth * 0.75));

        ctx.strokeStyle = `rgba(0, 240, 255, ${alpha})`;
        ctx.lineWidth = 1;

        ctx.beginPath();
        ctx.moveTo(p1.x, p1.y);
        ctx.lineTo(p2.x, p2.y);
        ctx.stroke();

        ctx.beginPath();
        ctx.moveTo(p1.x, p1.y);
        ctx.lineTo(p3.x, p3.y);
        ctx.stroke();

        // Holographic Glowing Nodes
        if ((i + j) % 3 === 0 && alpha > 0.4) {
          ctx.fillStyle = `rgba(56, 189, 248, ${alpha})`;
          ctx.beginPath();
          ctx.arc(p1.x, p1.y, 1.8, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }

    ctx.restore();
  }

  function toggle3DRotation() {
    isRotating3D = !isRotating3D;
    return isRotating3D;
  }

  return {
    renderSlice,
    render3DHologram,
    toggleCrosshair,
    toggle3DRotation
  };
})();
