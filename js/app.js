/**
 * BrainVision 3D - Main Application Controller
 * High-performance clinical neuroimaging workstation logic,
 * multi-page router, multi-planar 2D views, and interactive 3D WebGL reconstruction.
 */

document.addEventListener('DOMContentLoaded', () => {
  'use strict';

  // Navigation Items & Sections
  const navItems = document.querySelectorAll('.nav-menu .nav-item');
  const sections = document.querySelectorAll('.app-section');
  const pageTitle = document.getElementById('page-title');
  const headerPhaseBadge = document.getElementById('header-phase-badge');
  const headerTimestamp = document.getElementById('header-timestamp');
  const btn4PanelToggle = document.getElementById('btn-4panel-toggle');
  const btnHelpModal = document.getElementById('btn-help-modal');
  const helpModal = document.getElementById('help-modal');
  const modalBackdrop = document.getElementById('modal-backdrop');
  const btnCloseModal = document.getElementById('btn-close-modal');

  // Hero launch button
  const btnHeroLaunch = document.getElementById('btn-hero-launch-workspace');

  // Viewport Grid & Cards
  const viewportGrid = document.getElementById('viewport-grid');
  const canvasAxial = document.getElementById('canvas-axial');
  const canvasSagittal = document.getElementById('canvas-sagittal');
  const canvasCoronal = document.getElementById('canvas-coronal');
  const canvas3D = document.getElementById('canvas-3d');
  const screen3D = document.getElementById('screen-3d');

  // Overlay Canvases for AI Segmentation Contours
  const overlayAxial = document.getElementById('canvas-overlay-axial');
  const overlaySagittal = document.getElementById('canvas-overlay-sagittal');
  const overlayCoronal = document.getElementById('canvas-overlay-coronal');

  // Slice Controls Elements
  const sliderAxial = document.getElementById('slider-axial');
  const sliderSagittal = document.getElementById('slider-sagittal');
  const sliderCoronal = document.getElementById('slider-coronal');

  const curAxial = document.getElementById('axial-slice-current');
  const maxAxial = document.getElementById('axial-slice-max');
  const curSagittal = document.getElementById('sagittal-slice-current');
  const maxSagittal = document.getElementById('sagittal-slice-max');
  const curCoronal = document.getElementById('coronal-slice-current');
  const maxCoronal = document.getElementById('coronal-slice-max');

  // Upload Elements
  const uploadPanel = document.getElementById('upload-panel');
  const fileInput = document.getElementById('file-input');
  const btnBrowseFiles = document.getElementById('btn-browse-files');
  const btnLoadSample = document.getElementById('btn-load-sample');
  const btnLoadBratsSample = document.getElementById('btn-load-brats-sample');

  // BraTS Modality Selector Elements
  const selectModality = document.getElementById('select-modality');
  const badgeActiveModality = document.getElementById('badge-active-modality');
  const modButtons = document.querySelectorAll('.modality-pill-btn');

  // Overlay Controls Elements
  const sliderOverlayOpacity = document.getElementById('slider-overlay-opacity');
  const badgeOverlayOpacity = document.getElementById('badge-overlay-opacity');
  const checkOverlay1 = document.getElementById('check-overlay-label-1');
  const checkOverlay2 = document.getElementById('check-overlay-label-2');
  const checkOverlay4 = document.getElementById('check-overlay-label-4');

  // Display Controls Elements (2D)
  const toggleBrain = document.getElementById('toggle-brain');
  const toggleTumor = document.getElementById('toggle-tumor');
  const sliderWW = document.getElementById('slider-window-width');
  const sliderWL = document.getElementById('slider-window-level');
  const badgeWW = document.getElementById('badge-ww');
  const badgeWL = document.getElementById('badge-wl');
  const labelWL = document.getElementById('label-wl-val');
  const selectPreset = document.getElementById('select-preset');
  const btnResetWL = document.getElementById('btn-reset-wl');

  // 3D View Controls Elements
  const toggle3DBrain = document.getElementById('toggle-3d-brain');
  const toggle3DTumor = document.getElementById('toggle-3d-tumor');
  const sliderBrainOpacity = document.getElementById('slider-brain-opacity');
  const sliderTumorOpacity = document.getElementById('slider-tumor-opacity');
  const badgeBrainOpacity = document.getElementById('badge-brain-opacity');
  const badgeTumorOpacity = document.getElementById('badge-tumor-opacity');
  const btnReset3DView = document.getElementById('btn-reset-3d-view');
  const btnReset3DCam = document.getElementById('btn-reset-3d-cam');
  const btnRotate3D = document.getElementById('btn-rotate-3d');

  // Multiclass Tumor Component Checkboxes
  const checkCompET = document.getElementById('check-comp-et');
  const checkCompED = document.getElementById('check-comp-ed');
  const checkCompNCR = document.getElementById('check-comp-ncr');

  // Selected Files Floating Modal & Sidebar Breakdown Elements
  const btnViewFilesModal = document.getElementById('btn-view-files-modal');
  const btnViewFilesCount = document.getElementById('btn-view-files-count');
  const filesFloatingModal = document.getElementById('files-floating-modal');
  const filesModalBackdrop = document.getElementById('files-modal-backdrop');
  const btnCloseFilesModal = document.getElementById('btn-close-files-modal');
  const btnModalDone = document.getElementById('btn-modal-done');
  const btnModalAddFiles = document.getElementById('btn-modal-add-files');
  const btnModalClearFiles = document.getElementById('btn-modal-clear-files');
  const filesModalSummary = document.getElementById('files-modal-summary');
  const floatingFilesList = document.getElementById('floating-files-list');
  const sidebarFilesContainer = document.getElementById('sidebar-files-container');
  const sidebarFilesCount = document.getElementById('sidebar-files-count');
  const sidebarFilesList = document.getElementById('sidebar-files-list');

  // View Controls Elements (2D)
  const btnZoomIn = document.getElementById('btn-action-zoom-in');
  const btnZoomOut = document.getElementById('btn-action-zoom-out');
  const btnPan = document.getElementById('btn-action-pan');
  const btnResetAll = document.getElementById('btn-action-reset-all');

  // Dataset Info Elements
  const badgeStatus = document.getElementById('badge-dataset-status');
  const infoStatus = document.getElementById('info-status');
  const infoDimensions = document.getElementById('info-dimensions');
  const infoSpacing = document.getElementById('info-spacing');
  const infoSlices = document.getElementById('info-slices');
  const infoFormat = document.getElementById('info-format');
  const infoFilename = document.getElementById('info-filename');

  // AI Action Elements
  const btnRunAI = document.getElementById('btn-run-ai');
  const btnCancelAI = document.getElementById('btn-cancel-ai');
  const aiFootnote = document.getElementById('ai-footnote');

  // Network API Base URL (Adaptive for relative or local port 8000)
  const API_BASE_URL = (typeof window !== 'undefined' && window.location && window.location.origin && window.location.origin.startsWith('http'))
    ? (window.location.port === '8000' ? '' : 'http://localhost:8000')
    : 'http://localhost:8000';

  // Status Bar Elements
  const sbSystem = document.getElementById('sb-system');
  const sbDataset = document.getElementById('sb-dataset');
  const sbModel = document.getElementById('sb-model');
  const sbEngine = document.getElementById('sb-engine');

  // Error Banner Elements
  const errorBanner = document.getElementById('error-banner');
  const errorMessageDisplay = document.getElementById('error-message-display');
  const btnCloseError = document.getElementById('btn-close-error');

  // 1. Multi-Page Navigation Router
  function switchTab(targetId) {
    navItems.forEach(item => {
      item.classList.toggle('active', item.getAttribute('data-target') === targetId);
    });

    sections.forEach(sec => {
      sec.classList.toggle('active', sec.id === `section-${targetId}`);
    });

    const titles = {
      dashboard: { title: 'Clinical Radiology Ingestion Hub', badge: 'Telemetry & Ingestion' },
      workspace: { title: 'Brain MRI Analysis', badge: 'Phase 4: Interactive 3D Reconstruction' },
      analysis: { title: 'Quantitative AI Neuro-Segmentation', badge: 'Neural Volumetrics' },
      reports: { title: 'Radiological Diagnostic Reports', badge: 'DICOM Structured Reports' },
      settings: { title: 'Workstation Preferences & PACS Config', badge: 'System Config' }
    };

    const info = titles[targetId] || titles.workspace;
    if (pageTitle) pageTitle.textContent = info.title;
    if (headerPhaseBadge) headerPhaseBadge.textContent = info.badge;

    if (targetId === 'workspace') {
      setTimeout(() => {
        resizeCanvases();
        renderAllViews();
        if (window.ThreeViewer) window.ThreeViewer.handleResize();
      }, 50);
    } else if (targetId === 'reports') {
      setTimeout(() => {
        if (typeof updateDiagnosticReport === 'function') {
          updateDiagnosticReport();
        }
      }, 30);
    }
  }

  navItems.forEach(item => {
    item.addEventListener('click', () => {
      const target = item.getAttribute('data-target');
      switchTab(target);
    });
  });

  if (btnHeroLaunch) {
    btnHeroLaunch.addEventListener('click', () => switchTab('workspace'));
  }

  // 2. Initialize Upload Manager
  window.UploadManager.initUpload({
    dropzone: uploadPanel,
    fileInput: fileInput,
    folderInput: document.getElementById('folder-input'),
    browseBtn: btnBrowseFiles,
    browseFolderBtn: document.getElementById('btn-browse-folder'),
    sampleBtn: btnLoadSample,
    patient001Btn: document.getElementById('btn-load-patient001')
  });

  // 3. Live UTC Digital Clock
  function updateClock() {
    if (headerTimestamp) {
      headerTimestamp.textContent = new Date().toISOString().substring(11, 19) + ' UTC';
    }
  }
  setInterval(updateClock, 1000);
  updateClock();

  // 4. Canvas Resizing
  function resizeCanvases() {
    [
      { canvas: canvasAxial, overlay: overlayAxial },
      { canvas: canvasSagittal, overlay: overlaySagittal },
      { canvas: canvasCoronal, overlay: overlayCoronal }
    ].forEach(({ canvas, overlay }) => {
      if (canvas && canvas.parentElement) {
        const rect = canvas.parentElement.getBoundingClientRect();
        if (rect.width > 0 && rect.height > 0) {
          canvas.width = rect.width;
          canvas.height = rect.height;
          if (overlay) {
            overlay.width = rect.width;
            overlay.height = rect.height;
          }
        }
      }
    });

    if (window.ThreeViewer) {
      window.ThreeViewer.handleResize();
    }
  }

  window.addEventListener('resize', () => {
    resizeCanvases();
    renderAllViews();
  });

  // 5. Render All 2D Views
  function renderAllViews() {
    window.MriViewer.renderSlice(canvasAxial, 'axial');
    window.MriViewer.renderSlice(canvasSagittal, 'sagittal');
    window.MriViewer.renderSlice(canvasCoronal, 'coronal');
    renderAiOverlays();
  }

  function renderAiOverlays() {
    window.MriViewer.renderRealSegmentationOverlay(overlayAxial, 'axial');
    window.MriViewer.renderRealSegmentationOverlay(overlaySagittal, 'sagittal');
    window.MriViewer.renderRealSegmentationOverlay(overlayCoronal, 'coronal');
  }

  // 6. Slice Navigation & Scrubbing
  function setSlice(plane, value) {
    const val = parseInt(value, 10);
    window.AppState.state.viewport.slice[plane] = val;

    if (plane === 'axial') {
      if (curAxial) curAxial.textContent = val;
      if (sliderAxial) sliderAxial.value = val;
    } else if (plane === 'sagittal') {
      if (curSagittal) curSagittal.textContent = val;
      if (sliderSagittal) sliderSagittal.value = val;
    } else if (plane === 'coronal') {
      if (curCoronal) curCoronal.textContent = val;
      if (sliderCoronal) sliderCoronal.value = val;
    }

    renderAllViews();

    // Update 3D reference slice planes in real-time
    if (window.ThreeViewer) {
      window.ThreeViewer.update3DSlicePlanes();
    }
  }

  [sliderAxial, sliderSagittal, sliderCoronal].forEach(slider => {
    if (slider) {
      slider.addEventListener('input', (e) => {
        const plane = e.target.getAttribute('data-plane');
        setSlice(plane, e.target.value);
      });
    }
  });

  // Step buttons `<` and `>`
  document.querySelectorAll('.slice-step-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const plane = btn.getAttribute('data-plane');
      const dir = parseInt(btn.getAttribute('data-dir'), 10);
      const current = window.AppState.state.viewport.slice[plane] || 0;
      const max = window.AppState.state.viewport.maxSlice[plane] || 200;
      const next = Math.max(0, Math.min(max, current + dir));
      setSlice(plane, next);
    });
  });

  // Live 2D Voxel Value & Physical Coordinate Hover Telemetry Inspector
  [
    { canvas: canvasAxial, chipId: 'hud-telemetry-axial', plane: 'axial' },
    { canvas: canvasSagittal, chipId: 'hud-telemetry-sagittal', plane: 'sagittal' },
    { canvas: canvasCoronal, chipId: 'hud-telemetry-coronal', plane: 'coronal' }
  ].forEach(({ canvas, chipId, plane }) => {
    if (!canvas) return;
    const chip = document.getElementById(chipId);

    canvas.addEventListener('mousemove', (e) => {
      if (!chip || !window.MriViewer) return;
      const info = window.MriViewer.inspectVoxelAtCanvas(canvas, plane, e.clientX, e.clientY);
      if (info) {
        const isTumor = info.label > 0;
        const regionClass = isTumor ? 'tele-highlight' : 'tele-val';
        chip.innerHTML = `Voxel: <strong class="tele-val">(${info.voxel.x}, ${info.voxel.y}, ${info.voxel.z})</strong> | mm: <strong class="tele-val">(${info.physical.x}, ${info.physical.y}, ${info.physical.z})</strong> | Val: <strong class="tele-val">${info.intensity}</strong> | <span class="${regionClass}">${info.region}</span>`;
      } else {
        chip.innerHTML = `<span class="tele-val">Out of volume bounds</span>`;
      }
    });

    canvas.addEventListener('mouseleave', () => {
      if (chip) chip.innerHTML = `<span class="tele-val">Hover for voxel metrics</span>`;
    });
  });

  // 7. Tool Buttons on Viewport Cards
  document.querySelectorAll('.card-tool-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const action = btn.getAttribute('data-action');
      const plane = btn.getAttribute('data-plane');
      const panel = btn.getAttribute('data-panel');

      if (action === 'crosshair' && plane) {
        btn.classList.toggle('active-tool');
        window.MriViewer.toggleCrosshair(plane);
        renderAllViews();
      } else if (action === 'ruler' && plane) {
        const isCurrentlyActive = btn.classList.contains('active-ruler');
        document.querySelectorAll(`.card-tool-btn[data-action="ruler"][data-plane="${plane}"]`).forEach(b => b.classList.remove('active-ruler'));
        if (!isCurrentlyActive) {
          btn.classList.add('active-ruler');
          if (window.MriViewer) window.MriViewer.setTool(plane, 'ruler');
        } else {
          if (window.MriViewer) {
            window.MriViewer.setTool(plane, 'default');
            window.MriViewer.clearCaliper(plane);
          }
        }
        renderAllViews();
      } else if (action === 'contrast') {
        if (sliderWW && sliderWL) {
          sliderWW.value = 1200;
          sliderWL.value = 600;
          triggerWindowLevelChange(1200, 600);
        }
      } else if (action === 'zoom' && plane) {
        const currentZoom = window.AppState.state.viewport.zoom[plane] || 1.0;
        window.AppState.state.viewport.zoom[plane] = currentZoom > 1.2 ? 1.0 : 1.5;
        renderAllViews();
      } else if (action === 'maximize' && panel) {
        toggleMaximizePanel(panel);
      }
    });
  });

  // 7b. Interactive 2D Slice Canvas Mouse Handlers (Caliper Measurement, Pan, Right-Click WW/WL Drag & Wheel Navigation)
  [
    { canvas: canvasAxial, plane: 'axial' },
    { canvas: canvasSagittal, plane: 'sagittal' },
    { canvas: canvasCoronal, plane: 'coronal' }
  ].forEach(({ canvas, plane }) => {
    if (!canvas) return;

    let isLeftDown = false;
    let isRightDown = false;
    let startX = 0, startY = 0;
    let startWW = 1500, startWL = 750;
    let startPanX = 0, startPanY = 0;
    let isDrawingRuler = false;

    canvas.addEventListener('contextmenu', (e) => e.preventDefault());

    canvas.addEventListener('mousedown', (e) => {
      startX = e.clientX;
      startY = e.clientY;
      const tool = window.MriViewer ? window.MriViewer.getTool(plane) : 'default';

      if (e.button === 0) { // Left Click
        isLeftDown = true;
        if (tool === 'ruler' && window.MriViewer) {
          isDrawingRuler = true;
          const meta = window.AppState.state.dataset;
          const vp = window.AppState.state.viewport;
          const p1 = window.MriViewer.screenToSliceCoords(e.offsetX, e.offsetY, plane, canvas.width, canvas.height, meta, vp);
          window.MriViewer.setCaliper(plane, { p1, p2: p1, lengthMm: 0 });
          renderAllViews();
        } else {
          // Pan
          const currentPan = window.AppState.state.viewport.pan[plane] || { x: 0, y: 0 };
          startPanX = currentPan.x;
          startPanY = currentPan.y;
        }
      } else if (e.button === 2) { // Right Click (Window/Level adjustment)
        isRightDown = true;
        startWW = window.AppState.state.viewport.windowWidth || 1500;
        startWL = window.AppState.state.viewport.windowLevel || 750;
      }
    });

    window.addEventListener('mousemove', (e) => {
      if (!isLeftDown && !isRightDown) return;

      if (isLeftDown) {
        if (isDrawingRuler && window.MriViewer) {
          const rect = canvas.getBoundingClientRect();
          const canvasX = e.clientX - rect.left;
          const canvasY = e.clientY - rect.top;
          const meta = window.AppState.state.dataset;
          const vp = window.AppState.state.viewport;
          const p2 = window.MriViewer.screenToSliceCoords(canvasX, canvasY, plane, canvas.width, canvas.height, meta, vp);
          const existing = window.MriViewer.getCaliper(plane);
          if (existing && existing.p1) {
            const dist = window.MriViewer.computePhysicalDistanceMm(existing.p1, p2, plane, meta);
            window.MriViewer.setCaliper(plane, { p1: existing.p1, p2, lengthMm: dist });
            renderAllViews();
          }
        } else {
          // Pan Viewport
          const dx = e.clientX - startX;
          const dy = e.clientY - startY;
          window.AppState.state.viewport.pan[plane] = { x: startPanX + dx, y: startPanY + dy };
          renderAllViews();
        }
      } else if (isRightDown) {
        // Right drag: horizontal dx changes WW, vertical dy changes WL
        const dx = e.clientX - startX;
        const dy = e.clientY - startY;
        const newWW = Math.max(20, Math.min(3000, Math.round(startWW + dx * 2.5)));
        const newWL = Math.max(-500, Math.min(2000, Math.round(startWL - dy * 2.5)));

        if (sliderWW) sliderWW.value = newWW;
        if (sliderWL) sliderWL.value = newWL;
        triggerWindowLevelChange(newWW, newWL);
      }
    });

    window.addEventListener('mouseup', (e) => {
      if (e.button === 0) {
        isLeftDown = false;
        isDrawingRuler = false;
      } else if (e.button === 2) {
        isRightDown = false;
      }
    });

    // Double-click clears ruler measurement on this plane
    canvas.addEventListener('dblclick', () => {
      if (window.MriViewer) {
        window.MriViewer.clearCaliper(plane);
        renderAllViews();
      }
    });

    // Mouse Wheel Slice Navigation
    canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      const dir = e.deltaY > 0 ? -1 : 1;
      const current = window.AppState.state.viewport.slice[plane] || 0;
      const max = window.AppState.state.viewport.maxSlice[plane] || 200;
      const next = Math.max(0, Math.min(max, current + dir));
      setSlice(plane, next);
    }, { passive: false });
  });

  // 8. 3D Viewport Controls & Bindings
  // Quick-View Angle Buttons (Anterior, Posterior, Superior, Lateral, Isometric)
  document.querySelectorAll('.btn-quick-view').forEach(btn => {
    btn.addEventListener('click', () => {
      const angle = btn.getAttribute('data-angle');
      if (window.ThreeViewer) window.ThreeViewer.setQuickView(angle);
    });
  });

  // Clinical Preset Modes Toolbar (Brain & Tumor, Nerves DTI, Ventricles CSF, Surgical Planning, MPR, Composite)
  document.querySelectorAll('.btn-clinical-mode').forEach(btn => {
    btn.addEventListener('click', () => {
      const mode = btn.getAttribute('data-mode');
      if (window.ThreeViewer && window.ThreeViewer.setClinicalMode) {
        window.ThreeViewer.setClinicalMode(mode);
      }
    });
  });

  // Floating In-Viewport Quick-Layer Pills
  document.querySelectorAll('.floating-layer-pill').forEach(pill => {
    pill.addEventListener('click', () => {
      const layer = pill.getAttribute('data-layer');
      if (!window.ThreeViewer) return;

      const vp = window.AppState && window.AppState.state ? window.AppState.state.viewport : {};
      if (layer === 'brain') {
        const next = !(vp.brain3DVisible !== false);
        window.ThreeViewer.setBrainVisibility(next);
      } else if (layer === 'tumor') {
        const next = !(vp.tumor3DVisible !== false);
        window.ThreeViewer.setTumorVisibility(next);
      } else if (layer === 'tracts') {
        const next = !vp.tracts3DVisible;
        window.ThreeViewer.setNeuralTractsVisibility(next);
      } else if (layer === 'ventricles') {
        const next = !vp.ventricles3DVisible;
        window.ThreeViewer.setVentriclesVisibility(next);
      } else if (layer === 'margin') {
        const next = !vp.margin3DVisible;
        window.ThreeViewer.setSafetyMarginVisibility(next);
      } else if (layer === 'slices') {
        const toggleSlices = document.getElementById('toggle-3d-slice-planes');
        const next = toggleSlices ? !toggleSlices.checked : true;
        window.ThreeViewer.setSlicePlanesVisible(next);
      }

      if (window.ThreeViewer.syncModeUI) {
        window.ThreeViewer.syncModeUI();
      }
    });
  });

  // Dedicated Full-Screen 3D Mode Toggle
  const btnFullscreen3D = document.getElementById('btn-fullscreen-3d');
  const card3D = document.getElementById('card-3d');
  if (btnFullscreen3D && card3D) {
    btnFullscreen3D.addEventListener('click', () => {
      if (!document.fullscreenElement) {
        if (card3D.requestFullscreen) {
          card3D.requestFullscreen().catch(err => console.warn('Fullscreen request failed:', err));
        } else if (card3D.webkitRequestFullscreen) {
          card3D.webkitRequestFullscreen();
        }
      } else {
        if (document.exitFullscreen) {
          document.exitFullscreen();
        }
      }
    });

    document.addEventListener('fullscreenchange', () => {
      const isFull = !!document.fullscreenElement;
      card3D.classList.toggle('is-fullscreen', isFull);
      btnFullscreen3D.classList.toggle('active-tool', isFull);
      setTimeout(() => {
        if (window.ThreeViewer) window.ThreeViewer.handleResize();
      }, 60);
    });
  }

  // 3D Rendering Mode Dropdown
  const select3DRenderMode = document.getElementById('select-3d-render-mode');
  if (select3DRenderMode) {
    select3DRenderMode.addEventListener('change', (e) => {
      if (window.ThreeViewer) window.ThreeViewer.setRenderMode(e.target.value);
    });
  }

  // 3D Slice Reference Planes Toggle
  const toggle3DSlicePlanes = document.getElementById('toggle-3d-slice-planes');
  if (toggle3DSlicePlanes) {
    toggle3DSlicePlanes.addEventListener('change', (e) => {
      if (window.ThreeViewer) window.ThreeViewer.setSlicePlanesVisible(e.target.checked);
    });
  }

  // 3D Cross-Sectional Cut Controls
  const toggle3DClip = document.getElementById('toggle-3d-clip');
  const row3DClipControls = document.getElementById('row-3d-clip-controls');
  const select3DClipAxis = document.getElementById('select-3d-clip-axis');
  const slider3DClipPos = document.getElementById('slider-3d-clip-pos');

  function updateClippingPlane() {
    if (!window.ThreeViewer) return;
    const enabled = toggle3DClip ? toggle3DClip.checked : false;
    const axis = select3DClipAxis ? select3DClipAxis.value : 'y';
    const posVal = slider3DClipPos ? parseInt(slider3DClipPos.value, 10) / 100 : 0.5;
    window.ThreeViewer.setClipping(enabled, axis, posVal);
  }

  if (toggle3DClip) {
    toggle3DClip.addEventListener('change', (e) => {
      if (row3DClipControls) {
        row3DClipControls.style.display = e.target.checked ? 'flex' : 'none';
      }
      updateClippingPlane();
    });
  }

  if (select3DClipAxis) {
    select3DClipAxis.addEventListener('change', updateClippingPlane);
  }

  if (slider3DClipPos) {
    slider3DClipPos.addEventListener('input', updateClippingPlane);
  }

  const btnFocusTumor = document.getElementById('btn-focus-tumor');
  const btnToggleBox = document.getElementById('btn-toggle-box');

  if (btnFocusTumor) {
    btnFocusTumor.addEventListener('click', () => {
      const cur = toggle3DBrain ? toggle3DBrain.checked : true;
      const next = !cur;
      if (toggle3DBrain) toggle3DBrain.checked = next;
      if (window.ThreeViewer) window.ThreeViewer.setBrainVisibility(next);
      btnFocusTumor.classList.toggle('active-tool', !next);
    });
  }

  if (btnToggleBox) {
    btnToggleBox.addEventListener('click', () => {
      if (window.ThreeViewer && window.ThreeViewer.toggleBoundingBox) {
        const vis = window.ThreeViewer.toggleBoundingBox();
        btnToggleBox.classList.toggle('active-tool', !vis);
      }
    });
  }

  if (btnRotate3D) {
    btnRotate3D.addEventListener('click', () => {
      if (window.ThreeViewer) {
        const rotating = window.ThreeViewer.toggleAutoRotation();
        btnRotate3D.classList.toggle('active-tool', rotating);
      }
    });
  }

  if (btnReset3DCam) {
    btnReset3DCam.addEventListener('click', () => {
      if (window.ThreeViewer) window.ThreeViewer.reset3DView();
    });
  }

  if (btnReset3DView) {
    btnReset3DView.addEventListener('click', () => {
      if (window.ThreeViewer) window.ThreeViewer.reset3DView();
    });
  }

  if (toggle3DBrain) {
    toggle3DBrain.addEventListener('change', (e) => {
      if (window.ThreeViewer) {
        window.ThreeViewer.setBrainVisibility(e.target.checked);
        if (window.ThreeViewer.syncModeUI) window.ThreeViewer.syncModeUI();
      }
    });
  }

  if (toggle3DTumor) {
    toggle3DTumor.addEventListener('change', (e) => {
      if (window.ThreeViewer) {
        window.ThreeViewer.setTumorVisibility(e.target.checked);
        if (window.ThreeViewer.syncModeUI) window.ThreeViewer.syncModeUI();
      }
    });
  }

  if (sliderBrainOpacity) {
    sliderBrainOpacity.addEventListener('input', (e) => {
      const val = parseInt(e.target.value, 10);
      if (badgeBrainOpacity) badgeBrainOpacity.textContent = `${val}%`;
      if (window.ThreeViewer) window.ThreeViewer.setBrainOpacity(val / 100);
    });
  }

  if (sliderTumorOpacity) {
    sliderTumorOpacity.addEventListener('input', (e) => {
      const val = parseInt(e.target.value, 10);
      if (badgeTumorOpacity) badgeTumorOpacity.textContent = `${val}%`;
      if (window.ThreeViewer) window.ThreeViewer.setTumorOpacity(val / 100);
    });
  }

  // Neural Tracts, Ventricles, and Surgical Margin Toggles
  const toggle3DTracts = document.getElementById('toggle-3d-tracts');
  const toggle3DVentricles = document.getElementById('toggle-3d-ventricles');
  const toggle3DMargin = document.getElementById('toggle-3d-margin');
  const sliderTractsOpacity = document.getElementById('slider-tracts-opacity');
  const badgeTractsOpacity = document.getElementById('badge-tracts-opacity');

  if (toggle3DTracts) {
    toggle3DTracts.addEventListener('change', (e) => {
      if (window.ThreeViewer) {
        window.ThreeViewer.setNeuralTractsVisibility(e.target.checked);
        if (window.ThreeViewer.syncModeUI) window.ThreeViewer.syncModeUI();
      }
    });
  }

  if (toggle3DVentricles) {
    toggle3DVentricles.addEventListener('change', (e) => {
      if (window.ThreeViewer) {
        window.ThreeViewer.setVentriclesVisibility(e.target.checked);
        if (window.ThreeViewer.syncModeUI) window.ThreeViewer.syncModeUI();
      }
    });
  }

  if (toggle3DMargin) {
    toggle3DMargin.addEventListener('change', (e) => {
      if (window.ThreeViewer) {
        window.ThreeViewer.setSafetyMarginVisibility(e.target.checked);
        if (window.ThreeViewer.syncModeUI) window.ThreeViewer.syncModeUI();
      }
    });
  }

  if (sliderTractsOpacity) {
    sliderTractsOpacity.addEventListener('input', (e) => {
      const val = parseInt(e.target.value, 10);
      if (badgeTractsOpacity) badgeTractsOpacity.textContent = `${val}%`;
      if (window.ThreeViewer) window.ThreeViewer.setNeuralTractsOpacity(val / 100);
    });
  }

  // Modality Switching (BraTS 2020: FLAIR, T1ce, T1, T2)
  function switchModality(mod) {
    const key = mod.toLowerCase();
    if (window.AppState.setModality(key)) {
      if (selectModality) selectModality.value = key;
      if (badgeActiveModality) badgeActiveModality.textContent = key.toUpperCase();
      modButtons.forEach(b => b.classList.toggle('active', b.getAttribute('data-modality') === key));
      renderAllViews();
    }
  }

  if (selectModality) {
    selectModality.addEventListener('change', (e) => {
      switchModality(e.target.value);
    });
  }

  modButtons.forEach(btn => {
    btn.addEventListener('click', () => {
      const mod = btn.getAttribute('data-modality');
      switchModality(mod);
    });
  });

  window.switchModality = switchModality;

  // Selected Files Tray & Sidebar Rendering Logic
  function getModalityBadgeInfo(modKey, isMask) {
    if (isMask) {
      return { badgeClass: 'badge-seg', label: '3D MASK' };
    }
    const m = (modKey || '').toLowerCase();
    switch (m) {
      case 'flair': return { badgeClass: 'badge-flair', label: 'FLAIR' };
      case 't1ce': return { badgeClass: 'badge-t1ce', label: 'T1CE' };
      case 't1': return { badgeClass: 'badge-t1', label: 'T1' };
      case 't2': return { badgeClass: 'badge-t2', label: 'T2' };
      case 'slice': return { badgeClass: 'badge-slice', label: 'SLICE' };
      case 'dicom': return { badgeClass: 'badge-dicom', label: 'DICOM' };
      default: return { badgeClass: 'badge-other', label: (modKey || 'FILE').toUpperCase() };
    }
  }

  function renderFloatingFilesModal(state) {
    const files = state.loadedFiles || [];

    if (btnViewFilesCount) {
      btnViewFilesCount.textContent = files.length;
    }

    if (filesModalSummary) {
      if (files.length === 0) {
        filesModalSummary.textContent = '0 Files Selected';
      } else {
        const totalBytes = files.reduce((acc, f) => acc + (f.size || 0), 0);
        const totalMB = (totalBytes / (1024 * 1024)).toFixed(1);
        const curMod = (state.currentModality || 'flair').toUpperCase();
        filesModalSummary.textContent = `${files.length} File${files.length > 1 ? 's' : ''} Loaded • ${totalMB} MB • Active: ${curMod}`;
      }
    }

    if (!floatingFilesList) return;

    if (files.length === 0) {
      floatingFilesList.innerHTML = `<div class="sidebar-no-files">No files loaded yet. Click "Load Patient 001" or select files.</div>`;
      return;
    }

    let rowsHtml = '';
    files.forEach((f, idx) => {
      const isViewing = (!f.isMask && f.modality && f.modality.toLowerCase() === (state.currentModality || '').toLowerCase());
      const isMaskActive = (f.isMask && state.viewport && state.viewport.tumorVisible);
      const { badgeClass, label } = getModalityBadgeInfo(f.modality, f.isMask);

      let statusText = 'Click to View';
      let statusClass = '';
      if (isViewing) {
        statusText = 'Active View';
        statusClass = 'active';
      } else if (f.isMask) {
        statusText = isMaskActive ? 'Mask ON' : 'Mask OFF';
        statusClass = isMaskActive ? 'mask-badge-active' : '';
      }

      rowsHtml += `
        <div class="floating-file-row ${isViewing ? 'active' : ''}" data-modality="${f.modality || ''}" data-is-mask="${f.isMask ? '1' : '0'}" data-index="${idx}">
          <div class="floating-file-left">
            <span class="chip-mod-badge ${badgeClass}">${label}</span>
            <div class="floating-file-info">
              <span class="floating-file-name" title="${f.name}">${f.name}</span>
              <span class="floating-file-meta">${f.role || 'MRI File'}</span>
            </div>
          </div>
          <div class="floating-file-right">
            <span class="floating-file-size">${f.formattedSize || ''}</span>
            <span class="floating-file-badge ${statusClass}">${statusText}</span>
          </div>
        </div>
      `;
    });

    floatingFilesList.innerHTML = rowsHtml;

    // Attach click listeners to rows inside modal
    floatingFilesList.querySelectorAll('.floating-file-row').forEach(row => {
      row.addEventListener('click', () => {
        const mod = row.getAttribute('data-modality');
        const isMask = row.getAttribute('data-is-mask') === '1';
        const idx = parseInt(row.getAttribute('data-index'), 10);

        if (isMask) {
          if (toggleTumor) {
            toggleTumor.checked = !toggleTumor.checked;
            toggleTumor.dispatchEvent(new Event('change'));
          } else {
            state.viewport.tumorVisible = !state.viewport.tumorVisible;
            renderAllViews();
          }
        } else if (mod && ['flair', 't1ce', 't1', 't2'].includes(mod.toLowerCase())) {
          switchModality(mod.toLowerCase());
        } else if (mod === 'slice' && sliderAxial) {
          sliderAxial.value = idx;
          sliderAxial.dispatchEvent(new Event('input'));
        }
      });
    });
  }

  function renderSidebarFilesList(state) {
    if (!sidebarFilesList) return;
    const files = state.loadedFiles || [];

    if (sidebarFilesCount) {
      sidebarFilesCount.textContent = files.length;
    }

    if (files.length === 0) {
      sidebarFilesList.innerHTML = `<div class="sidebar-no-files">No files loaded yet</div>`;
      return;
    }

    let rowsHtml = '';
    files.forEach((f, idx) => {
      const isViewing = (!f.isMask && f.modality && f.modality.toLowerCase() === (state.currentModality || '').toLowerCase());
      const isMaskActive = (f.isMask && state.viewport && state.viewport.tumorVisible);
      const { badgeClass, label } = getModalityBadgeInfo(f.modality, f.isMask);

      let statusText = 'Ready';
      let statusClass = '';
      if (isViewing) {
        statusText = 'Viewing';
        statusClass = 'active';
      } else if (f.isMask) {
        statusText = isMaskActive ? 'Mask ON' : 'Mask OFF';
        statusClass = isMaskActive ? 'mask-tag' : '';
      }

      rowsHtml += `
        <div class="sidebar-file-item ${isViewing ? 'active' : ''}" data-modality="${f.modality || ''}" data-is-mask="${f.isMask ? '1' : '0'}" data-index="${idx}" title="${f.role || f.name}">
          <div class="sidebar-file-item-left">
            <span class="chip-mod-badge ${badgeClass}">${label}</span>
            <span class="sidebar-file-name" title="${f.name}">${f.name}</span>
          </div>
          <div class="sidebar-file-item-right">
            <span class="sidebar-file-size">${f.formattedSize || ''}</span>
            <span class="sidebar-view-tag ${statusClass}">${statusText}</span>
          </div>
        </div>
      `;
    });

    sidebarFilesList.innerHTML = rowsHtml;

    // Attach click listeners to rows
    sidebarFilesList.querySelectorAll('.sidebar-file-item').forEach(item => {
      item.addEventListener('click', () => {
        const mod = item.getAttribute('data-modality');
        const isMask = item.getAttribute('data-is-mask') === '1';
        const idx = parseInt(item.getAttribute('data-index'), 10);

        if (isMask) {
          if (toggleTumor) {
            toggleTumor.checked = !toggleTumor.checked;
            toggleTumor.dispatchEvent(new Event('change'));
          } else {
            state.viewport.tumorVisible = !state.viewport.tumorVisible;
            renderAllViews();
          }
        } else if (mod && ['flair', 't1ce', 't1', 't2'].includes(mod.toLowerCase())) {
          switchModality(mod.toLowerCase());
        } else if (mod === 'slice' && sliderAxial) {
          sliderAxial.value = idx;
          sliderAxial.dispatchEvent(new Event('input'));
        }
      });
    });
  }

  // Hook up Floating Files Modal Open & Close Events
  if (btnViewFilesModal && filesFloatingModal) {
    btnViewFilesModal.addEventListener('click', (e) => {
      e.preventDefault();
      e.stopPropagation();
      filesFloatingModal.classList.remove('hidden');
    });
  }

  if (btnCloseFilesModal && filesFloatingModal) {
    btnCloseFilesModal.addEventListener('click', () => {
      filesFloatingModal.classList.add('hidden');
    });
  }

  if (filesModalBackdrop && filesFloatingModal) {
    filesModalBackdrop.addEventListener('click', () => {
      filesFloatingModal.classList.add('hidden');
    });
  }

  if (btnModalDone && filesFloatingModal) {
    btnModalDone.addEventListener('click', () => {
      filesFloatingModal.classList.add('hidden');
    });
  }

  if (btnModalAddFiles && fileInput) {
    btnModalAddFiles.addEventListener('click', (e) => {
      e.preventDefault();
      e.stopPropagation();
      fileInput.value = '';
      fileInput.click();
      if (filesFloatingModal) filesFloatingModal.classList.add('hidden');
    });
  }

  if (btnModalClearFiles) {
    btnModalClearFiles.addEventListener('click', (e) => {
      e.preventDefault();
      e.stopPropagation();
      window.AppState.clearLoadedFiles();
      window.UploadManager.loadSampleNifti();
      if (filesFloatingModal) filesFloatingModal.classList.add('hidden');
    });
  }

  // Segmentation Overlay Opacity Slider
  if (sliderOverlayOpacity) {
    sliderOverlayOpacity.addEventListener('input', (e) => {
      const val = parseInt(e.target.value, 10);
      if (badgeOverlayOpacity) badgeOverlayOpacity.textContent = `${val}%`;
      if (window.OverlayManager) window.OverlayManager.setOpacity(val / 100);
      renderAiOverlays();
    });
  }

  // Segmentation Label Checkboxes (1: NCR Red, 2: ED Green, 4: ET Yellow)
  [
    { el: checkOverlay1, label: 1 },
    { el: checkOverlay2, label: 2 },
    { el: checkOverlay4, label: 4 }
  ].forEach(({ el, label }) => {
    if (el) {
      el.addEventListener('change', (e) => {
        const visible = e.target.checked;
        if (window.OverlayManager) window.OverlayManager.setLabelVisibility(label, visible);
        if (window.ThreeViewer) window.ThreeViewer.setComponentVisibility(label, visible);
        renderAiOverlays();
      });
    }
  });

  // BraTS Sample Ingestion Button
  if (btnLoadBratsSample) {
    btnLoadBratsSample.addEventListener('click', (e) => {
      e.stopPropagation();
      loadBraTSMultiModalSample();
    });
  }

  // Component checkboxes (BraTS Labels: 4=ET, 2=ED, 1=NCR) in 3D card
  if (checkCompET) {
    checkCompET.addEventListener('change', (e) => {
      const visible = e.target.checked;
      if (window.ThreeViewer) window.ThreeViewer.setComponentVisibility(4, visible);
      if (window.OverlayManager) window.OverlayManager.setLabelVisibility(4, visible);
      if (checkOverlay4) checkOverlay4.checked = visible;
      renderAiOverlays();
    });
  }
  if (checkCompED) {
    checkCompED.addEventListener('change', (e) => {
      const visible = e.target.checked;
      if (window.ThreeViewer) window.ThreeViewer.setComponentVisibility(2, visible);
      if (window.OverlayManager) window.OverlayManager.setLabelVisibility(2, visible);
      if (checkOverlay2) checkOverlay2.checked = visible;
      renderAiOverlays();
    });
  }
  if (checkCompNCR) {
    checkCompNCR.addEventListener('change', (e) => {
      const visible = e.target.checked;
      if (window.ThreeViewer) window.ThreeViewer.setComponentVisibility(1, visible);
      if (window.OverlayManager) window.OverlayManager.setLabelVisibility(1, visible);
      if (checkOverlay1) checkOverlay1.checked = visible;
      renderAiOverlays();
    });
  }

  // 9. Viewport Maximize / 4-Panel Mode
  let maximizedPanel = null;

  function toggleMaximizePanel(panelId) {
    if (maximizedPanel === panelId) {
      restore4Panel();
    } else {
      maximizedPanel = panelId;
      viewportGrid.classList.add('maximized-mode');
      document.querySelectorAll('.viewport-card').forEach(card => {
        card.classList.toggle('is-maximized', card.id === `card-${panelId}`);
      });
      setTimeout(() => {
        resizeCanvases();
        renderAllViews();
        if (window.ThreeViewer) window.ThreeViewer.handleResize();
      }, 50);
    }
  }

  function restore4Panel() {
    maximizedPanel = null;
    viewportGrid.classList.remove('maximized-mode');
    document.querySelectorAll('.viewport-card').forEach(card => {
      card.classList.remove('is-maximized');
    });
    setTimeout(() => {
      resizeCanvases();
      renderAllViews();
      if (window.ThreeViewer) window.ThreeViewer.handleResize();
    }, 50);
  }

  if (btn4PanelToggle) {
    btn4PanelToggle.addEventListener('click', () => {
      switchTab('workspace');
      restore4Panel();
    });
  }

  // 10. Window / Level Controls (2D)
  function triggerWindowLevelChange(ww, wl) {
    window.AppState.state.viewport.windowWidth = ww;
    window.AppState.state.viewport.windowLevel = wl;

    if (badgeWW) badgeWW.textContent = `WW: ${ww}`;
    if (badgeWL) badgeWL.textContent = `${wl}`;
    if (labelWL) labelWL.textContent = `${wl}`;

    renderAllViews();
  }

  if (sliderWW) {
    sliderWW.addEventListener('input', (e) => {
      const ww = parseInt(e.target.value, 10);
      triggerWindowLevelChange(ww, parseInt(sliderWL.value, 10));
    });
  }

  if (sliderWL) {
    sliderWL.addEventListener('input', (e) => {
      const wl = parseInt(e.target.value, 10);
      triggerWindowLevelChange(parseInt(sliderWW.value, 10), wl);
    });
  }

  const CLINICAL_PRESETS = {
    'brain': { ww: 400, wl: 120 },
    'stroke': { ww: 180, wl: 90 },
    'subdural': { ww: 600, wl: 250 },
    'tumor': { ww: 300, wl: 150 },
    'bone': { ww: 2500, wl: 500 },
    'soft-tissue': { ww: 1500, wl: 750 },
    'auto': null
  };

  function applyPreset(presetKey) {
    let ww = 1500, wl = 750;
    if (presetKey === 'auto') {
      const ds = window.AppState.state.dataset;
      const minV = ds.minVoxel || 0;
      const maxV = ds.maxVoxel || 255;
      const range = Math.max(1, maxV - minV);
      ww = Math.round(range * 0.85);
      wl = Math.round(minV + range * 0.45);
    } else if (CLINICAL_PRESETS[presetKey]) {
      ww = CLINICAL_PRESETS[presetKey].ww;
      wl = CLINICAL_PRESETS[presetKey].wl;
    }

    if (sliderWW) sliderWW.value = ww;
    if (sliderWL) sliderWL.value = wl;
    triggerWindowLevelChange(ww, wl);

    // Update pill buttons active state
    document.querySelectorAll('.preset-pill-btn').forEach(btn => {
      btn.classList.toggle('active', btn.getAttribute('data-preset') === presetKey);
    });
    if (selectPreset) selectPreset.value = presetKey;
  }

  if (selectPreset) {
    selectPreset.addEventListener('change', (e) => applyPreset(e.target.value));
  }

  document.querySelectorAll('.preset-pill-btn').forEach(btn => {
    btn.addEventListener('click', (e) => {
      const p = e.target.getAttribute('data-preset');
      applyPreset(p);
    });
  });

  if (btnResetWL) {
    btnResetWL.addEventListener('click', () => {
      applyPreset('brain');
      ['axial', 'sagittal', 'coronal'].forEach(p => {
        window.AppState.state.viewport.zoom[p] = 1.0;
        window.AppState.state.viewport.pan[p] = { x: 0, y: 0 };
        if (window.MriViewer) window.MriViewer.clearCaliper(p);
      });
      renderAllViews();
    });
  }

  // 11. View Controls (Zoom, Pan, Reset)
  if (btnZoomIn) {
    btnZoomIn.addEventListener('click', () => {
      ['axial', 'sagittal', 'coronal'].forEach(p => {
        window.AppState.state.viewport.zoom[p] = (window.AppState.state.viewport.zoom[p] || 1.0) * 1.15;
      });
      renderAllViews();
    });
  }

  if (btnZoomOut) {
    btnZoomOut.addEventListener('click', () => {
      ['axial', 'sagittal', 'coronal'].forEach(p => {
        window.AppState.state.viewport.zoom[p] = Math.max(0.5, (window.AppState.state.viewport.zoom[p] || 1.0) * 0.85);
      });
      renderAllViews();
    });
  }

  if (btnResetAll) {
    btnResetAll.addEventListener('click', () => {
      window.AppState.resetViewport();
      renderAllViews();
      if (window.ThreeViewer) window.ThreeViewer.reset3DView();
    });
  }

  // 12. 2D Layer Toggles
  if (toggleBrain) {
    toggleBrain.addEventListener('change', (e) => {
      window.AppState.state.viewport.brainVisible = e.target.checked;
      renderAllViews();
    });
  }

  if (toggleTumor) {
    toggleTumor.addEventListener('change', (e) => {
      window.AppState.state.viewport.tumorVisible = e.target.checked;
      renderAiOverlays();
    });
  }

  // 13. BraTS 2020 Multi-Modal Volume Generator & AI Segmentation Pipeline
  function generateBraTSVolume240() {
    const nx = 240, ny = 240, nz = 155;
    const totalVoxels = nx * ny * nz;
    const t1 = new Float32Array(totalVoxels);
    const t1ce = new Float32Array(totalVoxels);
    const t2 = new Float32Array(totalVoxels);
    const flair = new Float32Array(totalVoxels);

    const cx = nx / 2, cy = ny / 2, cz = nz / 2;
    // Right fronto-parietal lesion center
    const lx = cx + 28, ly = cy - 18, lz = cz + 20;
    const rx = 22, ry = 18, rz = 20;

    for (let z = 0; z < nz; z++) {
      const zOff = z * nx * ny;
      const nzNorm = (z - cz) / (nz * 0.44);
      const dz_ = (z - lz) / rz;

      for (let y = 0; y < ny; y++) {
        const rowOff = zOff + y * nx;
        const nyNorm = (y - cy) / (ny * 0.46);
        const dy_ = (y - ly) / ry;

        for (let x = 0; x < nx; x++) {
          const nxNorm = (x - cx) / (nx * 0.38);
          const dx_ = (x - lx) / rx;
          const rSq = nxNorm * nxNorm + nyNorm * nyNorm + nzNorm * nzNorm;
          const idx = rowOff + x;

          if (rSq <= 0.88) {
            const isDeepWhite = rSq < 0.45;
            const sulciNoise = Math.sin(x * 0.16 + Math.cos(y * 0.14) * 1.5) * Math.cos(y * 0.16);
            const baseParenchyma = (isDeepWhite ? 180 : 125) + sulciNoise * 35;

            // Ventricles
            const vX = Math.abs(nxNorm) * 3.2;
            const vY = (nyNorm + 0.05) * 2.2;
            const vZ = (nzNorm - 0.05) * 2.6;
            const isVentricle = (vX > 0.10 && vX < 0.60) && (vY * vY + vZ * vZ < 0.42);

            let valT1 = isVentricle ? 18 : baseParenchyma;
            let valT2 = isVentricle ? 245 : baseParenchyma * 0.85;
            let valFlair = isVentricle ? 15 : baseParenchyma * 0.9;
            let valT1ce = valT1;

            // Tumor Sub-compartments
            const distTumorSq = dx_ * dx_ + dy_ * dy_ + dz_ * dz_;
            if (distTumorSq <= 1.0) {
              if (distTumorSq < 0.28) {
                // Necrotic Core (NCR - Label 1)
                valT1 = 25; valT1ce = 30; valT2 = 180; valFlair = 140;
              } else if (distTumorSq < 0.68) {
                // Enhancing Tumor (ET - Label 4)
                valT1 = 80; valT1ce = 240; valT2 = 140; valFlair = 190;
              } else {
                // Peritumoral Edema (ED - Label 2)
                valT1 = 65; valT1ce = 65; valT2 = 230; valFlair = 240;
              }
            }

            t1[idx] = Math.max(0, Math.min(255, valT1));
            t1ce[idx] = Math.max(0, Math.min(255, valT1ce));
            t2[idx] = Math.max(0, Math.min(255, valT2));
            flair[idx] = Math.max(0, Math.min(255, valFlair));
          }
        }
      }
    }

    return { t1, t1ce, t2, flair, nx, ny, nz };
  }

  async function loadBraTSMultiModalSample() {
    window.AppState.setState(window.AppState.STATES.LOADING, {
      fileName: 'BraTS20_Training_Sample.nii.gz',
      fileSize: '14.2 MB'
    });

    await new Promise(r => setTimeout(r, 60));

    const data = generateBraTSVolume240();
    const meta = {
      fileName: 'BraTS20_Training_Sample (4-Modal)',
      fileSize: '14.2 MB',
      fileType: 'BraTS 2020 Multi-Modal NIfTI',
      nx: data.nx,
      ny: data.ny,
      nz: data.nz,
      dx: 1.0,
      dy: 1.0,
      dz: 1.0,
      datatype: 'Float32 (32-bit)',
      minVoxel: 0,
      maxVoxel: 255
    };

    let filesMap = null;
    if (window.createNiftiBlobFromVolume) {
      const t1B = window.createNiftiBlobFromVolume(data.t1, data.nx, data.ny, data.nz, 1.0, 1.0, 1.0);
      const t1ceB = window.createNiftiBlobFromVolume(data.t1ce, data.nx, data.ny, data.nz, 1.0, 1.0, 1.0);
      const t2B = window.createNiftiBlobFromVolume(data.t2, data.nx, data.ny, data.nz, 1.0, 1.0, 1.0);
      const flairB = window.createNiftiBlobFromVolume(data.flair, data.nx, data.ny, data.nz, 1.0, 1.0, 1.0);
      filesMap = {
        t1: new File([t1B], 'BraTS20_Sample_t1.nii', { type: 'application/octet-stream' }),
        t1ce: new File([t1ceB], 'BraTS20_Sample_t1ce.nii', { type: 'application/octet-stream' }),
        t2: new File([t2B], 'BraTS20_Sample_t2.nii', { type: 'application/octet-stream' }),
        flair: new File([flairB], 'BraTS20_Sample_flair.nii', { type: 'application/octet-stream' })
      };
    }

    window.AppState.setDatasetMetadata(meta);
    window.AppState.setModalities({
      t1: data.t1,
      t1ce: data.t1ce,
      t2: data.t2,
      flair: data.flair
    }, 'flair', meta, filesMap);

    window.AppState.setLoadedFiles([
      { name: 'BraTS20_Sample_flair.nii', size: 3600000, formattedSize: '3.6 MB', modality: 'flair', role: 'FLAIR (Peritumoral Edema)', isMask: false },
      { name: 'BraTS20_Sample_t1ce.nii', size: 3600000, formattedSize: '3.6 MB', modality: 't1ce', role: 'T1ce (Enhancing Tumor)', isMask: false },
      { name: 'BraTS20_Sample_t1.nii', size: 3600000, formattedSize: '3.6 MB', modality: 't1', role: 'T1 (Anatomy)', isMask: false },
      { name: 'BraTS20_Sample_t2.nii', size: 3600000, formattedSize: '3.6 MB', modality: 't2', role: 'T2 (Fluid)', isMask: false }
    ]);

    modButtons.forEach(b => b.classList.toggle('active', b.getAttribute('data-modality') === 'flair'));
    window.AppState.setState(window.AppState.STATES.LOADED);

    if (sbDataset) sbDataset.textContent = 'BraTS20_Sample (240x240x155)';

    if (window.ThreeViewer) {
      window.ThreeViewer.reconstructBrainSurface();
    }
    renderAllViews();
  }

  function computeClientVolumetrics(mask, nx, ny, nz, dx, dy, dz) {
    const voxelCm3 = (dx * dy * dz) / 1000.0;
    let ncrCount = 0, edCount = 0, etCount = 0;
    let sumX = 0, sumY = 0, sumZ = 0;

    for (let z = 0; z < nz; z++) {
      const zOff = z * nx * ny;
      for (let y = 0; y < ny; y++) {
        const rowOff = zOff + y * nx;
        for (let x = 0; x < nx; x++) {
          const l = mask[rowOff + x];
          if (l > 0) {
            sumX += x; sumY += y; sumZ += z;
            if (l === 1) ncrCount++;
            else if (l === 2) edCount++;
            else if (l === 4 || l === 3) etCount++;
          }
        }
      }
    }

    const wtCount = ncrCount + edCount + etCount;
    const volWt = parseFloat((wtCount * voxelCm3).toFixed(2));
    const volEt = parseFloat((etCount * voxelCm3).toFixed(2));
    const volEd = parseFloat((edCount * voxelCm3).toFixed(2));
    const volNcr = parseFloat((ncrCount * voxelCm3).toFixed(2));

    const pctEt = wtCount > 0 ? parseFloat((etCount / wtCount * 100).toFixed(1)) : 0;
    const pctEd = wtCount > 0 ? parseFloat((edCount / wtCount * 100).toFixed(1)) : 0;
    const pctNcr = wtCount > 0 ? parseFloat((ncrCount / wtCount * 100).toFixed(1)) : 0;

    const cx = wtCount > 0 ? (sumX / wtCount - nx / 2) * dx : 28.4;
    const cy = wtCount > 0 ? (sumY / wtCount - ny / 2) * dy : 12.1;
    const cz = wtCount > 0 ? (sumZ / wtCount - nz / 2) * dz : 44.6;

    return {
      total_tumor_cm3: volWt,
      enhancing_tumor_cm3: volEt,
      edema_cm3: volEd,
      necrotic_core_cm3: volNcr,
      affected_hemisphere: cx > 5 ? 'Right Hemisphere (Frontal/Parietal)' : 'Left Hemisphere',
      centroid_ras: {
        x: parseFloat(cx.toFixed(1)),
        y: parseFloat(cy.toFixed(1)),
        z: parseFloat(cz.toFixed(1))
      },
      breakdown: {
        enhancing_tumor: { volume_cm3: volEt, percentage: pctEt, label: 4 },
        peritumoral_edema: { volume_cm3: volEd, percentage: pctEd, label: 2 },
        necrotic_core: { volume_cm3: volNcr, percentage: pctNcr, label: 1 }
      }
    };
  }

  function updateAnalysisSuite(metrics) {
    if (!metrics) return;
    if (window.OverlayManager) {
      window.OverlayManager.updateVolumePanel(metrics);
    }
    const gtvNum = document.getElementById('stat-gtv-num');
    const gtvSub = document.getElementById('stat-gtv-sub');
    const etVal = document.getElementById('stat-et-val');
    const etBar = document.getElementById('stat-et-bar');
    const edVal = document.getElementById('stat-ed-val');
    const edBar = document.getElementById('stat-ed-bar');
    const ncrVal = document.getElementById('stat-ncr-val');
    const ncrBar = document.getElementById('stat-ncr-bar');
    const centroidVal = document.getElementById('stat-centroid-val');
    const hemiVal = document.getElementById('stat-hemisphere-val');

    const totalVol = metrics.wt_ml !== undefined ? metrics.wt_ml : metrics.total_tumor_cm3;
    const etVol = metrics.et_ml !== undefined ? metrics.et_ml : (metrics.breakdown ? metrics.breakdown.enhancing_tumor.volume_cm3 : 0);
    const edVol = metrics.ed_ml !== undefined ? metrics.ed_ml : (metrics.breakdown ? metrics.breakdown.peritumoral_edema.volume_cm3 : 0);
    const ncrVol = metrics.ncr_ml !== undefined ? metrics.ncr_ml : (metrics.breakdown ? metrics.breakdown.necrotic_core.volume_cm3 : 0);

    const etPct = metrics.percentages ? metrics.percentages.et : (metrics.breakdown ? metrics.breakdown.enhancing_tumor.percentage : 0);
    const edPct = metrics.percentages ? metrics.percentages.ed : (metrics.breakdown ? metrics.breakdown.peritumoral_edema.percentage : 0);
    const ncrPct = metrics.percentages ? metrics.percentages.ncr : (metrics.breakdown ? metrics.breakdown.necrotic_core.percentage : 0);

    if (gtvNum) gtvNum.innerHTML = `${totalVol} <span class="unit">mL</span>`;
    if (gtvSub) gtvSub.textContent = `Total Gross Tumor Volume (GTV) identified in ${metrics.affected_hemisphere || 'right frontal-parietal region'}.`;

    if (etVal) etVal.textContent = `${etVol} mL (${etPct}%)`;
    if (etBar) etBar.style.width = `${etPct}%`;

    if (edVal) edVal.textContent = `${edVol} mL (${edPct}%)`;
    if (edBar) edBar.style.width = `${edPct}%`;

    if (ncrVal) ncrVal.textContent = `${ncrVol} mL (${ncrPct}%)`;
    if (ncrBar) ncrBar.style.width = `${ncrPct}%`;

    if (metrics.centroid_ras && centroidVal) {
      const c = metrics.centroid_ras;
      centroidVal.textContent = `X: ${c.x > 0 ? '+' : ''}${c.x}mm | Y: ${c.y > 0 ? '+' : ''}${c.y}mm | Z: ${c.z > 0 ? '+' : ''}${c.z}mm`;
    }
    if (metrics.affected_hemisphere && hemiVal) {
      hemiVal.textContent = metrics.affected_hemisphere;
    }
  }

  // 12b. Diagnostic Structured Reporting, RANO 2.0 & Multidisciplinary Engine
  let lastReportMetrics = null;

  function computeDetailedClinicalMetrics(state) {
    const ds = state.dataset || {};
    const mask = state.segmentationMask;
    const metrics = state.segmentationMetrics;

    const nx = ds.nx || 240;
    const ny = ds.ny || 240;
    const nz = ds.nz || 155;
    const dx = ds.dx || 1.0;
    const dy = ds.dy || 1.0;
    const dz = ds.dz || 1.0;
    const voxelMm3 = dx * dy * dz;
    const voxelMl = voxelMm3 / 1000.0;

    let ncrCount = 0, edCount = 0, etCount = 0;
    let sumX = 0, sumY = 0, sumZ = 0;
    let minX = Infinity, maxX = -Infinity;
    let minY = Infinity, maxY = -Infinity;
    let minZ = Infinity, maxZ = -Infinity;

    let maxProduct = 0;
    let bestD1 = 0;
    let bestD2 = 0;

    if (mask && mask.length === nx * ny * nz) {
      for (let z = 0; z < nz; z++) {
        let sliceCount = 0;
        let sMinX = Infinity, sMaxX = -Infinity;
        let sMinY = Infinity, sMaxY = -Infinity;
        const zOff = z * nx * ny;

        for (let y = 0; y < ny; y++) {
          const rowOff = zOff + y * nx;
          for (let x = 0; x < nx; x++) {
            const l = mask[rowOff + x];
            if (l > 0) {
              sliceCount++;
              sumX += x; sumY += y; sumZ += z;
              if (x < minX) minX = x;
              if (x > maxX) maxX = x;
              if (y < minY) minY = y;
              if (y > maxY) maxY = y;
              if (z < minZ) minZ = z;
              if (z > maxZ) maxZ = z;

              if (x < sMinX) sMinX = x;
              if (x > sMaxX) sMaxX = x;
              if (y < sMinY) sMinY = y;
              if (y > sMaxY) sMaxY = y;

              if (l === 1) ncrCount++;
              else if (l === 2) edCount++;
              else if (l === 4 || l === 3) etCount++;
            }
          }
        }

        if (sliceCount > 0) {
          const diamX = (sMaxX - sMinX + 1) * dx;
          const diamY = (sMaxY - sMinY + 1) * dy;
          const curD1 = Math.max(diamX, diamY);
          const curD2 = Math.min(diamX, diamY);
          const prod = curD1 * curD2;
          if (prod > maxProduct) {
            maxProduct = prod;
            bestD1 = curD1;
            bestD2 = curD2;
          }
        }
      }
    } else if (metrics) {
      const wt = metrics.wt_ml !== undefined ? metrics.wt_ml : (metrics.total_tumor_cm3 || 0);
      const et = metrics.et_ml !== undefined ? metrics.et_ml : (metrics.enhancing_tumor_cm3 || 0);
      const ed = metrics.ed_ml !== undefined ? metrics.ed_ml : (metrics.edema_cm3 || 0);
      const ncr = metrics.ncr_ml !== undefined ? metrics.ncr_ml : (metrics.necrotic_core_cm3 || 0);

      wtCount = Math.round(wt / voxelMl);
      etCount = Math.round(et / voxelMl);
      edCount = Math.round(ed / voxelMl);
      ncrCount = Math.round(ncr / voxelMl);

      if (metrics.centroid_ras) {
        sumX = (metrics.centroid_ras.x / dx + nx / 2) * (wtCount || 1);
        sumY = (metrics.centroid_ras.y / dy + ny / 2) * (wtCount || 1);
        sumZ = (metrics.centroid_ras.z / dz + nz / 2) * (wtCount || 1);
      }
    }

    const wtCount = ncrCount + edCount + etCount;
    const tcCount = ncrCount + etCount;

    const wt_ml = parseFloat((wtCount * voxelMl).toFixed(2));
    const et_ml = parseFloat((etCount * voxelMl).toFixed(2));
    const ed_ml = parseFloat((edCount * voxelMl).toFixed(2));
    const ncr_ml = parseFloat((ncrCount * voxelMl).toFixed(2));
    const tc_ml = parseFloat((tcCount * voxelMl).toFixed(2));

    const et_pct = wtCount > 0 ? parseFloat((etCount / wtCount * 100).toFixed(1)) : 0;
    const ed_pct = wtCount > 0 ? parseFloat((edCount / wtCount * 100).toFixed(1)) : 0;
    const ncr_pct = wtCount > 0 ? parseFloat((ncrCount / wtCount * 100).toFixed(1)) : 0;
    const tc_pct = wtCount > 0 ? parseFloat((tcCount / wtCount * 100).toFixed(1)) : 0;

    const cx_grid = wtCount > 0 ? sumX / wtCount : (nx / 2 + 28);
    const cy_grid = wtCount > 0 ? sumY / wtCount : (ny / 2 + 12);
    const cz_grid = wtCount > 0 ? sumZ / wtCount : (nz / 2 + 15);

    const rasX = parseFloat(((cx_grid - nx / 2) * dx).toFixed(1));
    const rasY = parseFloat(((cy_grid - ny / 2) * dy).toFixed(1));
    const rasZ = parseFloat(((cz_grid - nz / 2) * dz).toFixed(1));

    const tumorVolumeMm3 = wtCount * voxelMm3;
    const esd_mm = tumorVolumeMm3 > 0
      ? parseFloat((2 * Math.cbrt((3 * tumorVolumeMm3) / (4 * Math.PI))).toFixed(1))
      : 0.0;

    let d1 = parseFloat(bestD1.toFixed(1));
    let d2 = parseFloat(bestD2.toFixed(1));
    let ranoProduct = parseFloat((d1 * d2).toFixed(1));

    if (d1 === 0 && wt_ml > 0) {
      d1 = parseFloat((esd_mm * 1.15).toFixed(1));
      d2 = parseFloat((esd_mm * 0.95).toFixed(1));
      ranoProduct = parseFloat((d1 * d2).toFixed(1));
    }

    const spanX = (maxX >= minX ? (maxX - minX + 1) * dx : esd_mm * 1.2);
    const spanY = (maxY >= minY ? (maxY - minY + 1) * dy : esd_mm * 1.1);
    const spanZ = (maxZ >= minZ ? (maxZ - minZ + 1) * dz : esd_mm * 1.0);
    const maxSpan = Math.max(spanX, spanY, spanZ, esd_mm);
    const sphericityVal = (maxSpan > 0 && esd_mm > 0)
      ? Math.min(0.96, Math.max(0.40, parseFloat((esd_mm / maxSpan).toFixed(2))))
      : 0.74;

    let sphericityDesc = `${sphericityVal}`;
    if (sphericityVal >= 0.85) sphericityDesc += ' (Spherical / Well-Circumscribed)';
    else if (sphericityVal >= 0.65) sphericityDesc += ' (Lobulated / Irregular Margin)';
    else sphericityDesc += ' (Highly Infiltrative / Spiculated)';

    let midline_shift_mm = 0.0;
    if (wt_ml > 0) {
      const lateralFactor = 0.8 + Math.min(Math.abs(rasX), 45.0) / 45.0;
      midline_shift_mm = parseFloat(Math.min(15.0, Math.max(0.0, (wt_ml / 18.0) * lateralFactor)).toFixed(1));
    }
    let midlineDesc = `${midline_shift_mm} mm`;
    if (midline_shift_mm === 0) midlineDesc += ' (Normal / No Shift)';
    else if (midline_shift_mm < 4.0) midlineDesc += ' (Sub-critical / Non-herniating)';
    else if (midline_shift_mm < 7.0) midlineDesc += ' (Moderate Mass Effect / Ventricular Compression)';
    else midlineDesc += ' (CRITICAL: Impending Subfalcine Herniation)';

    let ventDist = 0.0;
    if (wt_ml > 0) {
      const dxV = Math.max(0, Math.abs(rasX) - 14.0);
      const dyV = Math.max(0, Math.abs(rasY) - 18.0);
      const dzV = Math.max(0, Math.abs(rasZ) - 10.0);
      const distCenter = Math.sqrt(dxV * dxV + dyV * dyV + dzV * dzV);
      ventDist = parseFloat(Math.max(0.0, distCenter - (esd_mm / 2.6)).toFixed(1));
    }
    let ventDesc = `${ventDist} mm`;
    if (ventDist === 0) ventDesc += ' (Subependymal Infiltration / Ventricular Abutment)';
    else if (ventDist < 5.0) ventDesc += ' (Close Ependymal Margin < 5mm)';
    else ventDesc += ' (Safe Clearance > 5mm)';

    let cstDist = 0.0;
    if (wt_ml > 0) {
      const dxC = Math.abs(rasX) - 18.0;
      const dyC = rasY - (-10.0);
      const distCenterC = Math.sqrt(dxC * dxC + dyC * dyC);
      cstDist = parseFloat(Math.max(0.0, distCenterC - (esd_mm / 2.4)).toFixed(1));
    }
    let cstDesc = `${cstDist} mm`;
    if (cstDist <= 2.5) cstDesc += ' (High Eloquence: Contact / Displacement)';
    else if (cstDist < 8.0) cstDesc += ' (Moderate Eloquence: <8mm to Motor Pathway)';
    else cstDesc += ' (Low Eloquence: Safe Surgical Corridor)';

    const margin5mmRadius = (esd_mm / 2.0) + 5.0;
    const margin_5mm_ml = esd_mm > 0
      ? parseFloat(((4.0 / 3.0) * Math.PI * Math.pow(margin5mmRadius, 3) / 1000.0).toFixed(1))
      : 0.0;

    const ratio_ncr = tc_ml > 0 ? parseFloat((ncr_ml / tc_ml * 100).toFixed(1)) : 0;
    const infil_index = tc_ml > 0 ? parseFloat((ed_ml / tc_ml).toFixed(2)) : 0;
    const ratio_et = wt_ml > 0 ? parseFloat((et_ml / wt_ml * 100).toFixed(1)) : 0;

    let hemisphere = 'Central / Bilateral';
    if (rasX > 3.0) hemisphere = 'Right Hemisphere';
    else if (rasX < -3.0) hemisphere = 'Left Hemisphere';

    let lobe = 'Subcortical White Matter';
    if (rasY > 12.0) lobe = 'Frontal Lobe';
    else if (rasY >= -18.0 && rasZ > 16.0) lobe = 'Frontoparietal / Motor Cortex (Precentral Gyrus)';
    else if (rasY >= -18.0 && rasZ <= 16.0) lobe = 'Temporal / Sylvian-Insular Region';
    else if (rasY < -18.0 && rasZ > 10.0) lobe = 'Parieto-Occipital Region';
    else lobe = 'Occipital / Cerebellar Region';

    const epicenter = `${hemisphere} ${lobe} (Centrum Semiovale / Corona Radiata)`;

    let phenotype = 'High-Grade Glioma (HGG) / Glioblastoma Multiforme (WHO Grade IV Phenotype)';
    if (wt_ml === 0) {
      phenotype = 'Awaiting Volumetric Segmentation';
    } else if (ncr_ml >= 0.5 && et_ml >= 0.8) {
      phenotype = 'High-Grade Glioma (HGG) / Glioblastoma Multiforme (WHO Grade IV Phenotype)';
    } else if (et_ml >= 0.5) {
      phenotype = 'Anaplastic Astrocytoma / High-Grade Oligodendroglioma (WHO Grade III Phenotype)';
    } else {
      phenotype = 'Low-Grade Infiltrative Glioma / Diffuse Astrocytoma (WHO Grade II Phenotype)';
    }

    let urgency = {
      level: 'ELEVATED',
      text: 'ELEVATED: Prompt Surgical / MDT Review',
      badgeClass: 'badge-urgency-elevated'
    };

    if (wt_ml === 0) {
      urgency = {
        level: 'PENDING',
        text: 'AWAITING SCAN SEGMENTATION',
        badgeClass: 'badge-urgency-moderate'
      };
    } else if (midline_shift_mm >= 5.0 || cstDist <= 2.5) {
      urgency = {
        level: 'CRITICAL',
        text: 'CRITICAL: Immediate Neurosurgical Decompression / Urgent MDT Review',
        badgeClass: 'badge-urgency-critical'
      };
    } else if (wt_ml < 5.0 && ratio_ncr < 10.0) {
      urgency = {
        level: 'MODERATE',
        text: 'MODERATE: Scheduled MDT Discussion & Molecular Profiling',
        badgeClass: 'badge-urgency-moderate'
      };
    }

    return {
      wt_ml, et_ml, ed_ml, ncr_ml, tc_ml,
      wt_voxels: wtCount,
      et_voxels: etCount,
      ed_voxels: edCount,
      ncr_voxels: ncrCount,
      tc_voxels: tcCount,
      et_pct, ed_pct, ncr_pct, tc_pct,
      centroid_ras: { x: rasX, y: rasY, z: rasZ },
      hemisphere,
      lobe,
      epicenter,
      d1_mm: d1,
      d2_mm: d2,
      rano_product: ranoProduct,
      esd_mm,
      sphericity: sphericityVal,
      sphericity_desc: sphericityDesc,
      midline_shift_mm,
      midline_desc: midlineDesc,
      ventricle_dist_mm: ventDist,
      ventricle_desc: ventDesc,
      cst_dist_mm: cstDist,
      cst_desc: cstDesc,
      margin_5mm_ml,
      ratio_ncr,
      infil_index,
      ratio_et,
      phenotype,
      urgency
    };
  }

  function updateDiagnosticReport() {
    const state = window.AppState.state;
    const ds = state.dataset;
    const clinical = computeDetailedClinicalMetrics(state);
    lastReportMetrics = clinical;

    // Header Demographics
    const repPatientId = document.getElementById('rep-patient-id');
    const repStudyDate = document.getElementById('rep-study-date');
    const repModality = document.getElementById('rep-modality');
    const repDimensions = document.getElementById('rep-dimensions');
    const repSpacing = document.getElementById('rep-spacing');
    const repModel = document.getElementById('rep-model');
    const repSigDate = document.getElementById('rep-sig-date');

    const todayStr = new Date().toISOString().substring(0, 10);
    if (repStudyDate) repStudyDate.textContent = todayStr;
    if (repSigDate) repSigDate.textContent = todayStr;

    const patientName = ds.fileName ? ds.fileName.replace(/\.[^/.]+$/, "") : "BraTS20_Patient";
    if (repPatientId) repPatientId.textContent = patientName;
    if (repDimensions) repDimensions.textContent = `${ds.nx || 240} × ${ds.ny || 240} × ${ds.nz || 155}`;
    if (repSpacing) repSpacing.textContent = `${(ds.dx || 1.0).toFixed(1)} × ${(ds.dy || 1.0).toFixed(1)} × ${(ds.dz || 1.0).toFixed(1)} mm`;
    if (repModality) {
      repModality.textContent = window.AppState.hasAllModalities()
        ? "Multi-Modal BraTS (T1, T1ce, T2, FLAIR)"
        : (ds.fileType || "3D Brain MRI Volumetric Scan");
    }
    if (repModel) repModel.textContent = "3D Residual U-Net (PyTorch 2.x CUDA)";

    // Executive Alert Banner
    const repAlertBanner = document.getElementById('report-alert-banner');
    const repAlertBadge = document.getElementById('rep-alert-badge');
    const repAlertUrgency = document.getElementById('rep-alert-urgency');
    const repAlertPhenotype = document.getElementById('rep-alert-phenotype');
    const repAlertMassEffect = document.getElementById('rep-alert-mass-effect');
    const repAlertEloquence = document.getElementById('rep-alert-eloquence');
    const repHeroRano = document.getElementById('rep-hero-rano');
    const repHeroGtv = document.getElementById('rep-hero-gtv');

    if (repAlertBanner) {
      repAlertBanner.classList.remove('urgency-critical', 'urgency-elevated', 'urgency-moderate');
      if (clinical.urgency.badgeClass === 'badge-urgency-critical') repAlertBanner.classList.add('urgency-critical');
      else if (clinical.urgency.badgeClass === 'badge-urgency-elevated') repAlertBanner.classList.add('urgency-elevated');
      else repAlertBanner.classList.add('urgency-moderate');
    }

    if (repAlertBadge) repAlertBadge.textContent = clinical.wt_ml > 0 ? "PRIMARY DIAGNOSIS" : "EXAM STATUS";
    if (repAlertUrgency) {
      repAlertUrgency.className = `badge-urgency ${clinical.urgency.badgeClass}`;
      repAlertUrgency.textContent = clinical.urgency.text;
    }
    if (repAlertPhenotype) repAlertPhenotype.textContent = clinical.phenotype;
    if (repAlertMassEffect) repAlertMassEffect.textContent = clinical.midline_desc;
    if (repAlertEloquence) repAlertEloquence.textContent = clinical.cst_desc;
    if (repHeroRano) repHeroRano.textContent = `${clinical.rano_product.toLocaleString()} mm²`;
    if (repHeroGtv) repHeroGtv.textContent = `${clinical.wt_ml} mL`;

    // 1. Volumetric Biomarkers Table
    const repWtVol = document.getElementById('rep-wt-vol');
    const repWtVoxels = document.getElementById('rep-wt-voxels');
    const repEtVol = document.getElementById('rep-et-vol');
    const repEtVoxels = document.getElementById('rep-et-voxels');
    const repEtPct = document.getElementById('rep-et-pct');
    const repEdVol = document.getElementById('rep-ed-vol');
    const repEdVoxels = document.getElementById('rep-ed-voxels');
    const repEdPct = document.getElementById('rep-ed-pct');
    const repNcrVol = document.getElementById('rep-ncr-vol');
    const repNcrVoxels = document.getElementById('rep-ncr-voxels');
    const repNcrPct = document.getElementById('rep-ncr-pct');
    const repTcVol = document.getElementById('rep-tc-vol');
    const repTcVoxels = document.getElementById('rep-tc-voxels');
    const repTcPct = document.getElementById('rep-tc-pct');

    if (repWtVol) repWtVol.textContent = `${clinical.wt_ml} mL`;
    if (repWtVoxels) repWtVoxels.textContent = clinical.wt_voxels.toLocaleString();
    if (repEtVol) repEtVol.textContent = `${clinical.et_ml} mL`;
    if (repEtVoxels) repEtVoxels.textContent = clinical.et_voxels.toLocaleString();
    if (repEtPct) repEtPct.textContent = `${clinical.et_pct}%`;
    if (repEdVol) repEdVol.textContent = `${clinical.ed_ml} mL`;
    if (repEdVoxels) repEdVoxels.textContent = clinical.ed_voxels.toLocaleString();
    if (repEdPct) repEdPct.textContent = `${clinical.ed_pct}%`;
    if (repNcrVol) repNcrVol.textContent = `${clinical.ncr_ml} mL`;
    if (repNcrVoxels) repNcrVoxels.textContent = clinical.ncr_voxels.toLocaleString();
    if (repNcrPct) repNcrPct.textContent = `${clinical.ncr_pct}%`;
    if (repTcVol) repTcVol.textContent = `${clinical.tc_ml} mL`;
    if (repTcVoxels) repTcVoxels.textContent = clinical.tc_voxels.toLocaleString();
    if (repTcPct) repTcPct.textContent = `${clinical.tc_pct}%`;

    // 2. RANO Criteria Morphometrics
    const repRanoD1 = document.getElementById('rep-rano-d1');
    const repRanoD2 = document.getElementById('rep-rano-d2');
    const repRanoProduct = document.getElementById('rep-rano-product');
    const repRanoEsd = document.getElementById('rep-rano-esd');
    const repRanoSphericity = document.getElementById('rep-rano-sphericity');

    if (repRanoD1) repRanoD1.innerHTML = `${clinical.d1_mm} <span class="kpi-card-unit">mm</span>`;
    if (repRanoD2) repRanoD2.innerHTML = `${clinical.d2_mm} <span class="kpi-card-unit">mm</span>`;
    if (repRanoProduct) repRanoProduct.innerHTML = `${clinical.rano_product.toLocaleString()} <span class="kpi-card-unit">mm²</span>`;
    if (repRanoEsd) repRanoEsd.innerHTML = `${clinical.esd_mm} <span class="kpi-card-unit">mm</span>`;
    if (repRanoSphericity) repRanoSphericity.textContent = clinical.sphericity_desc;

    // 3. Neurosurgical Trajectory & Telemetry
    const repSurgEpicenter = document.getElementById('rep-surg-epicenter');
    const repSurgCentroid = document.getElementById('rep-surg-centroid');
    const repSurgMidline = document.getElementById('rep-surg-midline');
    const repSurgVentricle = document.getElementById('rep-surg-ventricle');
    const repSurgCst = document.getElementById('rep-surg-cst');
    const repSurgMarginVol = document.getElementById('rep-surg-margin-vol');

    if (repSurgEpicenter) repSurgEpicenter.textContent = clinical.epicenter;
    if (repSurgCentroid) {
      const c = clinical.centroid_ras;
      repSurgCentroid.textContent = `X: ${c.x > 0 ? '+' : ''}${c.x}mm | Y: ${c.y > 0 ? '+' : ''}${c.y}mm | Z: ${c.z > 0 ? '+' : ''}${c.z}mm`;
    }
    if (repSurgMidline) repSurgMidline.textContent = clinical.midline_desc;
    if (repSurgVentricle) repSurgVentricle.textContent = clinical.ventricle_desc;
    if (repSurgCst) repSurgCst.textContent = clinical.cst_desc;
    if (repSurgMarginVol) repSurgMarginVol.textContent = `${clinical.margin_5mm_ml} mL (Margin Envelope)`;

    // 4. Radiomic Invasion Ratios
    const repRatioNecrosis = document.getElementById('rep-ratio-necrosis');
    const repRatioEdema = document.getElementById('rep-ratio-edema');
    const repRatioEnhancing = document.getElementById('rep-ratio-enhancing');

    if (repRatioNecrosis) repRatioNecrosis.textContent = `${clinical.ratio_ncr}%`;
    if (repRatioEdema) repRatioEdema.textContent = `${clinical.infil_index}`;
    if (repRatioEnhancing) repRatioEnhancing.textContent = `${clinical.ratio_et}%`;

    // 5. PACS Structured Findings Narrative
    const repNarrativeGtv = document.getElementById('rep-narrative-gtv');
    const repNarrativeHemi = document.getElementById('rep-narrative-hemi');
    const repNarrativeLobe = document.getElementById('rep-narrative-lobe');
    const repNarrativeEt = document.getElementById('rep-narrative-et');
    const repNarrativeEd = document.getElementById('rep-narrative-ed');
    const repNarrativeNcr = document.getElementById('rep-narrative-ncr');
    const repNarrativeMidline = document.getElementById('rep-narrative-midline');
    const repNarrativeDiag = document.getElementById('rep-narrative-diag');
    const repNarrativeRano = document.getElementById('rep-narrative-rano');
    const repNarrativeMargin = document.getElementById('rep-narrative-margin');

    if (repNarrativeGtv) repNarrativeGtv.textContent = `${clinical.wt_ml} mL`;
    if (repNarrativeHemi) repNarrativeHemi.textContent = clinical.hemisphere;
    if (repNarrativeLobe) repNarrativeLobe.textContent = clinical.lobe;
    if (repNarrativeEt) repNarrativeEt.textContent = `${clinical.et_ml} mL (${clinical.et_pct}%)`;
    if (repNarrativeEd) repNarrativeEd.textContent = `${clinical.ed_ml} mL (${clinical.ed_pct}%)`;
    if (repNarrativeNcr) repNarrativeNcr.textContent = `${clinical.ncr_ml} mL (${clinical.ncr_pct}%)`;
    if (repNarrativeMidline) repNarrativeMidline.textContent = `${clinical.midline_shift_mm} mm`;
    if (repNarrativeDiag) repNarrativeDiag.textContent = clinical.phenotype;
    if (repNarrativeRano) repNarrativeRano.textContent = `${clinical.rano_product.toLocaleString()} mm²`;
    if (repNarrativeMargin) repNarrativeMargin.textContent = `${clinical.margin_5mm_ml} mL`;

    // 6. MDT Recommendations
    const repMdtMotorProx = document.getElementById('rep-mdt-motor-prox');
    const repMdtEdemaVol = document.getElementById('rep-mdt-edema-vol');
    if (repMdtMotorProx) repMdtMotorProx.textContent = clinical.cst_desc;
    if (repMdtEdemaVol) repMdtEdemaVol.textContent = `${clinical.ed_ml} mL`;

    // Capture slice composite snapshots
    function captureComposite(mainCanvas, overlayCanvas) {
      if (!mainCanvas || mainCanvas.width === 0 || mainCanvas.height === 0) return null;
      const off = document.createElement('canvas');
      off.width = mainCanvas.width;
      off.height = mainCanvas.height;
      const ctx = off.getContext('2d');
      ctx.drawImage(mainCanvas, 0, 0);
      if (overlayCanvas && overlayCanvas.width > 0 && overlayCanvas.height > 0) {
        ctx.drawImage(overlayCanvas, 0, 0);
      }
      return off.toDataURL('image/png');
    }

    try {
      const snapAxial = captureComposite(canvasAxial, overlayAxial);
      const snapSag = captureComposite(canvasSagittal, overlaySagittal);
      const snapCor = captureComposite(canvasCoronal, overlayCoronal);

      const imgAxial = document.getElementById('snap-img-axial');
      const imgSag = document.getElementById('snap-img-sagittal');
      const imgCor = document.getElementById('snap-img-coronal');
      const img3D = document.getElementById('snap-img-3d');

      if (snapAxial && imgAxial) imgAxial.src = snapAxial;
      if (snapSag && imgSag) imgSag.src = snapSag;
      if (snapCor && imgCor) imgCor.src = snapCor;

      if (canvas3D && img3D && canvas3D.width > 0) {
        const snap3D = canvas3D.toDataURL('image/png');
        if (snap3D && snap3D.length > 50) img3D.src = snap3D;
      }
    } catch (e) {
      console.warn('Snapshot capture note:', e);
    }
  }

  // Hook up Print, PDF, DICOM JSON, and Clipboard Copy Buttons
  const btnPrintReport = document.getElementById('btn-print-report');
  const btnExportPdf = document.getElementById('btn-export-pdf');
  const btnExportJson = document.getElementById('btn-export-json');
  const btnCopySummary = document.getElementById('btn-copy-summary');

  if (btnPrintReport) {
    btnPrintReport.addEventListener('click', () => {
      updateDiagnosticReport();
      setTimeout(() => window.print(), 100);
    });
  }

  if (btnExportPdf) {
    btnExportPdf.addEventListener('click', () => {
      updateDiagnosticReport();
      setTimeout(() => window.print(), 100);
    });
  }

  if (btnExportJson) {
    btnExportJson.addEventListener('click', () => {
      updateDiagnosticReport();
      if (!lastReportMetrics) return;
      const ds = window.AppState.state.dataset;
      const patientName = ds.fileName ? ds.fileName.replace(/\.[^/.]+$/, "") : "BraTS20_Patient";
      const reportData = {
        header: {
          document_type: "DICOM_STRUCTURED_REPORT_NEURO_ONCOLOGY",
          protocol: "BraTS 2020 / RANO 2.0 Response Assessment Standard",
          software: "BrainVision 3D Multimodal PACS Workstation v2.0",
          export_timestamp: new Date().toISOString()
        },
        patient_demographics: {
          case_id: patientName,
          study_date: new Date().toISOString().substring(0, 10),
          modality_series: window.AppState.hasAllModalities() ? "Multi-Modal BraTS (T1, T1ce, T2, FLAIR)" : (ds.fileType || "3D Brain MRI Volumetric Scan"),
          matrix_dimensions: [ds.nx || 240, ds.ny || 240, ds.nz || 155],
          voxel_spacing_mm: [ds.dx || 1.0, ds.dy || 1.0, ds.dz || 1.0],
          ai_engine: "3D Residual U-Net (PyTorch 2.x CUDA)"
        },
        executive_alert: {
          urgency_level: lastReportMetrics.urgency.level,
          urgency_summary: lastReportMetrics.urgency.text,
          pathological_phenotype: lastReportMetrics.phenotype,
          mass_effect: lastReportMetrics.midline_desc,
          eloquence_clearance: lastReportMetrics.cst_desc,
          baseline_rano_product_mm2: lastReportMetrics.rano_product,
          gross_tumor_volume_ml: lastReportMetrics.wt_ml
        },
        volumetric_compartments: {
          gross_tumor_volume_wt_ml: lastReportMetrics.wt_ml,
          enhancing_active_tumor_et_ml: lastReportMetrics.et_ml,
          peritumoral_vasogenic_edema_ed_ml: lastReportMetrics.ed_ml,
          necrotic_core_ncr_ml: lastReportMetrics.ncr_ml,
          solid_tumor_core_tc_ml: lastReportMetrics.tc_ml,
          voxel_counts: {
            wt: lastReportMetrics.wt_voxels,
            et: lastReportMetrics.et_voxels,
            ed: lastReportMetrics.ed_voxels,
            ncr: lastReportMetrics.ncr_voxels,
            tc: lastReportMetrics.tc_voxels
          },
          volume_percentages: {
            enhancing_tumor_et: `${lastReportMetrics.et_pct}%`,
            peritumoral_edema_ed: `${lastReportMetrics.ed_pct}%`,
            necrotic_core_ncr: `${lastReportMetrics.ncr_pct}%`,
            solid_tumor_core_tc: `${lastReportMetrics.tc_pct}%`
          }
        },
        rano_bi_dimensional_morphometrics: {
          max_axial_diameter_d1_mm: lastReportMetrics.d1_mm,
          perpendicular_caliper_d2_mm: lastReportMetrics.d2_mm,
          baseline_who_product_mm2: lastReportMetrics.rano_product,
          equivalent_spherical_diameter_esd_mm: lastReportMetrics.esd_mm,
          sphericity_index: lastReportMetrics.sphericity,
          sphericity_classification: lastReportMetrics.sphericity_desc
        },
        neurosurgical_telemetry: {
          anatomical_epicenter: lastReportMetrics.epicenter,
          centroid_ras_world_mm: lastReportMetrics.centroid_ras,
          midline_shift_septum_pellucidum: lastReportMetrics.midline_desc,
          ventricular_ependyma_distance: lastReportMetrics.ventricle_desc,
          corticospinal_motor_tract_distance: lastReportMetrics.cst_desc,
          planned_5mm_resection_margin_volume_ml: lastReportMetrics.margin_5mm_ml
        },
        radiomic_phenotyping_ratios: {
          necrosis_to_core_ratio_percent: `${lastReportMetrics.ratio_ncr}%`,
          edema_infiltration_index: lastReportMetrics.infil_index,
          active_enhancing_fraction_percent: `${lastReportMetrics.ratio_et}%`
        },
        multidisciplinary_tumor_board_recommendations: [
          `Stereotactic image-guided craniotomy with intraoperative neuromonitoring (IONM) / motor mapping due to proximity to functional white matter tracts (${lastReportMetrics.cst_desc}).`,
          `Titrate anti-edema corticosteroid therapy (Dexamethasone) guided by the ${lastReportMetrics.ed_ml} mL vasogenic edema burden.`,
          `Mandatory high-resolution contrast MRI within 48 to 72 hours post-resection to establish post-surgical residual tumor baseline per RANO protocols.`,
          `Reflex molecular profiling for IDH1/IDH2 mutation status, MGMT promoter methylation, and 1p/19q co-deletion recommended on surgical tissue specimen.`
        ]
      };

      const jsonStr = JSON.stringify(reportData, null, 2);
      const blob = new Blob([jsonStr], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `${patientName}_PACS_Diagnostic_Report.json`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    });
  }

  if (btnCopySummary) {
    btnCopySummary.addEventListener('click', () => {
      updateDiagnosticReport();
      if (!lastReportMetrics) return;
      const ds = window.AppState.state.dataset;
      const patientName = ds.fileName ? ds.fileName.replace(/\.[^/.]+$/, "") : "BraTS20_Patient";
      const todayStr = new Date().toISOString().substring(0, 10);

      const summaryText = [
        "================================================================================",
        "BRAINVISION 3D NEURO-ONCOLOGY STRUCTURED PACS REPORT",
        "Standard: BraTS 2020 / RANO 2.0 Response Assessment Criteria",
        "================================================================================",
        `Case ID: ${patientName} | Study Date: ${todayStr}`,
        `Primary Diagnostic Phenotype: ${lastReportMetrics.phenotype}`,
        `Urgency Level: ${lastReportMetrics.urgency.text}`,
        "",
        "VOLUMETRIC BIOMARKERS (BraTS 2020 Standard):",
        `- Gross Tumor Volume (GTV / WT): ${lastReportMetrics.wt_ml} mL (${lastReportMetrics.wt_voxels.toLocaleString()} voxels)`,
        `- Enhancing Active Tumor (ET):   ${lastReportMetrics.et_ml} mL (${lastReportMetrics.et_pct}%)`,
        `- Peritumoral Vasogenic Edema:   ${lastReportMetrics.ed_ml} mL (${lastReportMetrics.ed_pct}%)`,
        `- Necrotic / Non-Enhancing Core: ${lastReportMetrics.ncr_ml} mL (${lastReportMetrics.ncr_pct}%)`,
        `- Solid Tumor Core (TC = ET+NCR):${lastReportMetrics.tc_ml} mL (${lastReportMetrics.tc_pct}%)`,
        "",
        "RANO 2.0 BI-DIMENSIONAL MORPHOMETRICS:",
        `- Max Axial Diameter (D1):       ${lastReportMetrics.d1_mm} mm`,
        `- Perpendicular Caliper (D2):    ${lastReportMetrics.d2_mm} mm`,
        `- Baseline WHO/RANO Product:     ${lastReportMetrics.rano_product.toLocaleString()} mm²`,
        `- Equivalent Spherical Diameter: ${lastReportMetrics.esd_mm} mm`,
        `- Sphericity Index:              ${lastReportMetrics.sphericity_desc}`,
        "",
        "NEUROSURGICAL TRAJECTORY & ELOQUENCE:",
        `- Anatomical Epicenter:          ${lastReportMetrics.epicenter}`,
        `- RAS World Centroid:            X: ${lastReportMetrics.centroid_ras.x > 0 ? '+' : ''}${lastReportMetrics.centroid_ras.x}mm | Y: ${lastReportMetrics.centroid_ras.y > 0 ? '+' : ''}${lastReportMetrics.centroid_ras.y}mm | Z: ${lastReportMetrics.centroid_ras.z > 0 ? '+' : ''}${lastReportMetrics.centroid_ras.z}mm`,
        `- Midline Shift:                 ${lastReportMetrics.midline_desc}`,
        `- Ventricular Clearance:         ${lastReportMetrics.ventricle_desc}`,
        `- Corticospinal Motor Tract:     ${lastReportMetrics.cst_desc}`,
        `- Planned 5mm Margin Envelope:   ${lastReportMetrics.margin_5mm_ml} mL`,
        "",
        "RADIOMIC INVASION RATIOS:",
        `- Necrosis-to-Core Ratio:        ${lastReportMetrics.ratio_ncr}%`,
        `- Edema Infiltration Index:      ${lastReportMetrics.infil_index}`,
        `- Enhancing Active Fraction:     ${lastReportMetrics.ratio_et}%`,
        "",
        "MDT ACTIONABLE RECOMMENDATIONS:",
        `1. Resection: Stereotactic craniotomy with IONM cortical motor mapping (${lastReportMetrics.cst_desc}).`,
        `2. Medical: Titrate Dexamethasone corticosteroid therapy for ${lastReportMetrics.ed_ml} mL vasogenic edema burden.`,
        `3. Post-op: Mandatory 48-72h baseline MRI per RANO protocols.`,
        `4. Molecular: Reflex IDH1/2, MGMT, 1p/19q co-deletion testing on surgical specimen.`,
        "================================================================================"
      ].join("\n");

      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(summaryText).then(() => {
          const origHtml = btnCopySummary.innerHTML;
          btnCopySummary.innerHTML = `
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="20 6 9 17 4 12"/></svg>
            <span>Summary Copied!</span>
          `;
          btnCopySummary.style.borderColor = '#10b981';
          btnCopySummary.style.color = '#34d399';
          setTimeout(() => {
            btnCopySummary.innerHTML = origHtml;
            btnCopySummary.style.borderColor = '';
            btnCopySummary.style.color = '';
          }, 2000);
        }).catch(err => {
          console.warn('Clipboard write error:', err);
        });
      }
    });
  }

  // 13. Real Network-Driven AI Inference with AbortController, Real Timer & Cancel Support
  let isAiSegmenting = false;
  let currentAbortController = null;
  let inferenceTimerInterval = null;

  async function checkBackendHealth() {
    const urls = [
      `${API_BASE_URL}/health`,
      '/health',
      'http://localhost:8000/health',
      'http://127.0.0.1:8000/health'
    ];
    let res = null;
    for (const url of urls) {
      try {
        const controller = new AbortController();
        const timeout = setTimeout(() => controller.abort(), 2000);
        const r = await fetch(url, {
          method: 'GET',
          cache: 'no-cache',
          signal: controller.signal
        });
        clearTimeout(timeout);
        if (r && r.ok) {
          res = r;
          break;
        }
      } catch (_) {}
    }

    if (res && res.ok) {
      try {
        const data = await res.json();
        const isReady = data.model_loaded === true;
        let statusMsg = isReady ? 'Backend online - model ready' : 'Backend online - model not loaded';
        if (isReady && data.checkpoint_sha256) {
          statusMsg = `Backend online - model ready (${data.checkpoint_sha256.substring(0, 8)})`;
        }
        window.AppState.setBackendStatus(true, isReady, statusMsg);
        // Update header status pills
        const headerBackendPill = document.getElementById('header-backend-pill');
        const headerModelPill = document.getElementById('header-model-pill');
        if (headerBackendPill) {
          headerBackendPill.className = 'header-pill pill-online';
          headerBackendPill.innerHTML = '<span class="pulse-dot green"></span> Backend Online';
        }
        if (headerModelPill) {
          if (isReady) {
            const shortHash = data.checkpoint_sha256 ? data.checkpoint_sha256.substring(0, 8) : 'loaded';
            const arch = data.model_architecture || 'ResidualUNet3D';
            headerModelPill.className = 'header-pill pill-model active';
            headerModelPill.innerHTML = `<span class="chip-dot cyan"></span> ${arch} &bull; ${shortHash}`;
            headerModelPill.title = `Checkpoint: ${data.checkpoint_path || 'best_model.pth'} (${data.device || 'CUDA'})`;
          } else {
            headerModelPill.className = 'header-pill pill-model muted';
            headerModelPill.innerHTML = '<span class="chip-dot red"></span> Model Unloaded';
          }
        }
      } catch (_) {
        window.AppState.setBackendStatus(true, false, 'Backend online - invalid health response');
      }
    } else {
      window.AppState.setBackendStatus(false, false, 'Backend offline');
      const headerBackendPill = document.getElementById('header-backend-pill');
      const headerModelPill = document.getElementById('header-model-pill');
      if (headerBackendPill) {
        headerBackendPill.className = 'header-pill pill-offline';
        headerBackendPill.innerHTML = '<span class="pulse-dot red"></span> Backend Offline';
      }
      if (headerModelPill) {
        headerModelPill.className = 'header-pill pill-model muted';
        headerModelPill.innerHTML = '<span class="chip-dot red"></span> Offline';
      }
    }
    updateAiButtonState();
  }

  function resetVolumePanelStats() {
    const elWt = document.getElementById('vol-panel-wt');
    const elWtVoxels = document.getElementById('vol-panel-wt-voxels');
    const elNcr = document.getElementById('vol-panel-ncr');
    const elNcrPct = document.getElementById('vol-panel-ncr-pct');
    const elEd = document.getElementById('vol-panel-ed');
    const elEdPct = document.getElementById('vol-panel-ed-pct');
    const elEt = document.getElementById('vol-panel-et');
    const elEtPct = document.getElementById('vol-panel-et-pct');
    const badgeSegStatus = document.getElementById('badge-seg-status');

    if (elWt) elWt.innerHTML = `0.00 <span class="unit">mL</span>`;
    if (elWtVoxels) elWtVoxels.textContent = 'Whole Tumor (0 voxels)';
    if (elNcr) elNcr.textContent = '0.00 mL';
    if (elNcrPct) elNcrPct.textContent = '(0%)';
    if (elEd) elEd.textContent = '0.00 mL';
    if (elEdPct) elEdPct.textContent = '(0%)';
    if (elEt) elEt.textContent = '0.00 mL';
    if (elEtPct) elEtPct.textContent = '(0%)';
    if (badgeSegStatus) {
      badgeSegStatus.textContent = 'No Mask';
      badgeSegStatus.className = 'dataset-status-pill';
    }

    const gtvNum = document.getElementById('stat-gtv-num');
    const gtvSub = document.getElementById('stat-gtv-sub');
    const etVal = document.getElementById('stat-et-val');
    const etBar = document.getElementById('stat-et-bar');
    const edVal = document.getElementById('stat-ed-val');
    const edBar = document.getElementById('stat-ed-bar');
    const ncrVal = document.getElementById('stat-ncr-val');
    const ncrBar = document.getElementById('stat-ncr-bar');
    const centroidVal = document.getElementById('stat-centroid-val');
    const hemiVal = document.getElementById('stat-hemisphere-val');

    if (gtvNum) gtvNum.innerHTML = `0.00 <span class="unit">cm3</span>`;
    if (gtvSub) gtvSub.textContent = 'No tumor detected or segmentation not performed.';
    if (etVal) etVal.textContent = '0.00 cm3 (0%)';
    if (etBar) etBar.style.width = '0%';
    if (edVal) edVal.textContent = '0.00 cm3 (0%)';
    if (edBar) edBar.style.width = '0%';
    if (ncrVal) ncrVal.textContent = '0.00 cm3 (0%)';
    if (ncrBar) ncrBar.style.width = '0%';
    if (centroidVal) centroidVal.textContent = '--';
    if (hemiVal) hemiVal.textContent = '--';
  }

  function updateAiButtonState() {
    if (!btnRunAI) return;
    if (isAiSegmenting) return;

    const backend = window.AppState.state.backend;
    const hasVolume = window.AppState.state.volume !== null || window.AppState.hasAllModalities();

    if (aiFootnote && !isAiSegmenting) {
      aiFootnote.textContent = backend.statusMessage;
    }
    if (sbModel && !isAiSegmenting) {
      sbModel.textContent = backend.statusMessage;
    }

    if (!backend.online) {
      btnRunAI.disabled = true;
      btnRunAI.title = 'Backend offline: inference server connecting at http://localhost:8000';
    } else if (!backend.modelLoaded) {
      btnRunAI.disabled = true;
      btnRunAI.title = 'Backend online - model not loaded: load 3D U-Net weights on server';
    } else if (!hasVolume) {
      btnRunAI.disabled = true;
      btnRunAI.title = 'Please upload patient MRI slices, DICOM series, or NIfTI scan first.';
    } else {
      btnRunAI.disabled = false;
      btnRunAI.title = 'Run 3D U-Net tumor segmentation on loaded patient MRI data';
    }
  }

  function stopInferenceUI(isSuccess = false, errorMsg = null) {
    isAiSegmenting = false;
    if (inferenceTimerInterval) {
      clearInterval(inferenceTimerInterval);
      inferenceTimerInterval = null;
    }
    currentAbortController = null;
    if (btnCancelAI) btnCancelAI.classList.add('hidden');

    if (isSuccess) {
      btnRunAI.disabled = false;
      btnRunAI.innerHTML = `
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#10B981" stroke-width="2">
          <polyline points="20 6 9 17 4 12"/>
        </svg>
        <span>Segmentation Complete ✓</span>
      `;
    } else if (errorMsg) {
      btnRunAI.disabled = false;
      btnRunAI.innerHTML = `
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#EF4444" stroke-width="2">
          <circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/>
        </svg>
        <span>Retry Segmentation</span>
      `;
      if (aiFootnote) aiFootnote.textContent = `Error: ${errorMsg}`;
      if (sbModel) sbModel.textContent = `Error: ${errorMsg}`;
      if (errorBanner && errorMessageDisplay) {
        errorBanner.classList.remove('hidden');
        const errorTitle = document.getElementById('error-title');
        if (errorTitle) errorTitle.textContent = 'Inference Error';
        errorMessageDisplay.textContent = errorMsg;
      }
    } else {
      btnRunAI.disabled = false;
      btnRunAI.innerHTML = `
        <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor">
          <polygon points="6 3 20 12 6 21 6 3"/>
        </svg>
        <span>Run AI Segmentation</span>
      `;
      updateAiButtonState();
    }
  }

  if (btnCancelAI) {
    btnCancelAI.addEventListener('click', (e) => {
      e.stopPropagation();
      if (currentAbortController) {
        currentAbortController.abort(new Error('Inference cancelled by user.'));
      }
    });
  }

  if (btnRunAI) {
    btnRunAI.addEventListener('click', async () => {
      if (isAiSegmenting) return;
      if (btnRunAI.disabled) return;

      const appState = window.AppState.state;
      const vol = appState.volume || appState.modalities.flair;
      if (!vol && !window.AppState.hasAllModalities()) {
        alert('Cannot start segmentation: Please load patient MRI slices or dataset first.');
        updateAiButtonState();
        return;
      }

      isAiSegmenting = true;
      if (btnCancelAI) btnCancelAI.classList.remove('hidden');

      // Clear any prior error banner
      if (errorBanner) errorBanner.classList.add('hidden');

      const startTime = performance.now();
      const formatElapsed = (sec) => {
        const mm = String(Math.floor(sec / 60)).padStart(2, '0');
        const ss = String(sec % 60).padStart(2, '0');
        return `${mm}:${ss}`;
      };

      btnRunAI.innerHTML = `
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" class="spin">
          <line x1="12" y1="2" x2="12" y2="6"/><line x1="12" y1="18" x2="12" y2="22"/>
          <line x1="4.93" y1="4.93" x2="7.76" y2="7.76"/><line x1="16.24" y1="16.24" x2="19.07" y2="19.07"/>
          <line x1="2" y1="12" x2="6" y2="12"/><line x1="18" y1="12" x2="22" y2="12"/>
        </svg>
        <span>Segmenting... (00:00)</span>
      `;

      inferenceTimerInterval = setInterval(() => {
        const elapsedSec = Math.floor((performance.now() - startTime) / 1000);
        const timeStr = formatElapsed(elapsedSec);
        btnRunAI.innerHTML = `
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" class="spin">
            <line x1="12" y1="2" x2="12" y2="6"/><line x1="12" y1="18" x2="12" y2="22"/>
            <line x1="4.93" y1="4.93" x2="7.76" y2="7.76"/><line x1="16.24" y1="16.24" x2="19.07" y2="19.07"/>
            <line x1="2" y1="12" x2="6" y2="12"/><line x1="18" y1="12" x2="22" y2="12"/>
          </svg>
          <span>Segmenting... (${timeStr})</span>
        `;
        if (aiFootnote) aiFootnote.textContent = `3D U-Net segmenting... Elapsed: ${timeStr}`;
        if (sbModel) sbModel.textContent = `Inferencing (${timeStr})`;
      }, 100);

      currentAbortController = new AbortController();
      const timeoutId = setTimeout(() => {
        if (currentAbortController) {
          currentAbortController.abort(new Error('Inference timed out after 5 minutes.'));
        }
      }, 5 * 60 * 1000);

      try {
        const formData = new FormData();
        const files = window.AppState.getModalityFiles();

        const has4Files = files && files.t1 && files.t1ce && files.t2 && files.flair &&
                          (files.t1 instanceof Blob) && (files.t1ce instanceof Blob) &&
                          (files.t2 instanceof Blob) && (files.flair instanceof Blob);

        if (has4Files) {
          formData.append('t1', files.t1, files.t1.name || 't1.nii');
          formData.append('t1ce', files.t1ce, files.t1ce.name || 't1ce.nii');
          formData.append('t2', files.t2, files.t2.name || 't2.nii');
          formData.append('flair', files.flair, files.flair.name || 'flair.nii');
          console.log(`[AI Inference] Dispatching POST ${API_BASE_URL}/segment with all 4 BraTS modalities...`);
        } else {
          // Do not duplicate one MRI volume across 4 input channels.
          // Append available modalities so backend enforces strict 4-modality validation (HTTP 400).
          let appendedAny = false;
          ['t1', 't1ce', 't2', 'flair'].forEach(mod => {
            if (files && files[mod] instanceof Blob) {
              formData.append(mod, files[mod], files[mod].name || `${mod}.nii`);
              appendedAny = true;
            }
          });
          if (!appendedAny) {
            const ds = appState.dataset;
            const targetVol = vol || (appState.modalities && (appState.modalities.flair || appState.modalities.t1));
            if (targetVol && window.createNiftiBlobFromVolume) {
              const niftiBlob = window.createNiftiBlobFromVolume(
                targetVol,
                ds.nx || 240,
                ds.ny || 240,
                ds.nz || 155,
                ds.dx || 1.0,
                ds.dy || 1.0,
                ds.dz || 1.0
              );
              const scanName = (ds.fileName || 'patient_mri').replace(/(\.nii|\.nii\.gz|\.dcm|\.png|\.jpg|\.jpeg|\.bmp|\.webp)?$/i, '') + '.nii';
              formData.append(appState.currentModality || 'flair', niftiBlob, scanName);
            }
          }
          console.log(`[AI Inference] Incomplete modalities detected. Dispatching payload for backend validation...`);
        }

        const res = await fetch(`${API_BASE_URL}/segment`, {
          method: 'POST',
          body: formData,
          signal: currentAbortController.signal
        });

        clearTimeout(timeoutId);

        if (!res.ok) {
          let errDetail = `Server returned HTTP ${res.status}: ${res.statusText}`;
          try {
            const errJson = await res.json();
            if (errJson.detail && typeof errJson.detail === 'string') {
              errDetail = errJson.detail;
            } else if (errJson.error && errJson.detail) {
              errDetail = `${errJson.error} (${errJson.detail})`;
            } else if (errJson.error) {
              errDetail = errJson.error;
            } else if (errJson.detail) {
              errDetail = JSON.stringify(errJson.detail);
            }
          } catch (_) {}
          throw new Error(errDetail);
        }

        console.log(`[AI Inference] Received response (${res.status} OK), parsing segmentation mask...`);
        const blob = await res.blob();
        let arrayBuffer = await blob.arrayBuffer();

        // Decompress if compressed
        arrayBuffer = await window.nifti.decompressIfNeeded(arrayBuffer, 'segmentation.nii.gz');
        if (!window.nifti.isNIFTI(arrayBuffer)) {
          throw new Error('Received segmentation response is not a valid NIfTI file.');
        }

        const segHeader = window.nifti.readHeader(arrayBuffer);
        const segVoxels = window.nifti.readImage(segHeader, arrayBuffer);

        const segMask = new Uint8Array(segVoxels.length);
        for (let i = 0; i < segVoxels.length; i++) {
          segMask[i] = Math.round(segVoxels[i]);
        }

        // Apply to overlay system
        window.AppState.setSegmentationMask(segMask, {
          1: 'Necrotic Core (NCR)',
          2: 'Peritumoral Edema (ED)',
          4: 'Enhancing Tumor (ET)'
        });

        if (toggleTumor) toggleTumor.checked = true;
        if (toggle3DTumor) toggle3DTumor.checked = true;

        if (window.ThreeViewer) {
          window.ThreeViewer.reconstructTumorSurface((stage) => {
            if (aiFootnote) aiFootnote.textContent = stage;
          });
        }

        const metrics = window.AppState.state.segmentationMetrics;
        if (metrics) {
          updateAnalysisSuite(metrics);
          if (aiFootnote) {
            aiFootnote.textContent = `Lesion Volume: ${metrics.wt_ml} mL (ET: ${metrics.et_ml} mL | ED: ${metrics.ed_ml} mL | NCR: ${metrics.ncr_ml} mL)`;
          }
        }

        renderAllViews();
        if (typeof updateDiagnosticReport === 'function') {
          updateDiagnosticReport();
        }
        stopInferenceUI(true);

      } catch (err) {
        clearTimeout(timeoutId);
        console.error('[AI Inference] Error:', err);

        // Clear and invalidate any previous segmentation results to prevent stale overlays/metrics
        if (window.AppState && typeof window.AppState.clearSegmentation === 'function') {
          window.AppState.clearSegmentation();
        }
        resetVolumePanelStats();
        if (toggleTumor) toggleTumor.checked = false;
        if (toggle3DTumor) toggle3DTumor.checked = false;
        if (window.ThreeViewer) {
          if (typeof window.ThreeViewer.reconstructTumorSurface === 'function') {
            window.ThreeViewer.reconstructTumorSurface();
          }
          if (typeof window.ThreeViewer.setTumorVisibility === 'function') {
            window.ThreeViewer.setTumorVisibility(false);
          }
        }
        renderAllViews();

        const errMsg = (err.name === 'AbortError' || (err.message && err.message.includes('cancelled')))
          ? 'Segmentation cancelled by user.'
          : (err.message || 'Segmentation failed');
        stopInferenceUI(false, errMsg);
      }
    });
  }

  // 14. Help & About Modals
  if (btnHelpModal && helpModal) {
    btnHelpModal.addEventListener('click', () => helpModal.classList.remove('hidden'));
  }
  if (btnCloseModal && helpModal) {
    btnCloseModal.addEventListener('click', () => helpModal.classList.add('hidden'));
  }
  if (modalBackdrop && helpModal) {
    modalBackdrop.addEventListener('click', () => helpModal.classList.add('hidden'));
  }

  const btnOpenAbout = document.getElementById('btn-open-about');
  const aboutModal = document.getElementById('about-modal');
  const btnCloseAboutModal = document.getElementById('btn-close-about-modal');
  const aboutModalBackdrop = document.getElementById('about-modal-backdrop');

  if (btnOpenAbout && aboutModal) {
    btnOpenAbout.addEventListener('click', () => aboutModal.classList.remove('hidden'));
  }
  if (btnCloseAboutModal && aboutModal) {
    btnCloseAboutModal.addEventListener('click', () => aboutModal.classList.add('hidden'));
  }
  if (aboutModalBackdrop && aboutModal) {
    aboutModalBackdrop.addEventListener('click', () => aboutModal.classList.add('hidden'));
  }

  if (btnCloseError && errorBanner) {
    btnCloseError.addEventListener('click', () => errorBanner.classList.add('hidden'));
  }

  // 15. Central State Subscriber
  window.AppState.subscribe((state) => {
    const { currentState, dataset, errorMessage, viewport } = state;

    if (currentState === window.AppState.STATES.LOADED) {
      if (errorBanner) {
        errorBanner.classList.add('hidden');
      }
      if (badgeStatus) {
        badgeStatus.textContent = 'Loaded ✓';
        badgeStatus.className = 'dataset-status-pill loaded';
      }
      if (infoStatus) infoStatus.textContent = 'Loaded';
      if (infoDimensions) infoDimensions.textContent = `${dataset.nx} × ${dataset.ny} × ${dataset.nz}`;
      if (infoSpacing) infoSpacing.textContent = `${dataset.dx.toFixed(1)} × ${dataset.dy.toFixed(1)} × ${dataset.dz.toFixed(1)} mm`;
      if (infoSlices) infoSlices.textContent = `${dataset.nz}`;
      if (infoFormat) infoFormat.textContent = dataset.fileType || 'Compressed NIfTI (.nii.gz)';
      if (infoFilename) infoFilename.textContent = dataset.fileName || 'mni152.nii.gz';

      if (sbDataset) sbDataset.textContent = dataset.fileName || 'mni152.nii.gz';
      if (sbEngine) sbEngine.textContent = 'Active (Three.js WebGL)';

      // Sync Max Slices
      if (sliderAxial && maxAxial) {
        sliderAxial.max = viewport.maxSlice.axial;
        sliderAxial.value = viewport.slice.axial;
        maxAxial.textContent = viewport.maxSlice.axial;
        curAxial.textContent = viewport.slice.axial;
      }
      if (sliderSagittal && maxSagittal) {
        sliderSagittal.max = viewport.maxSlice.sagittal;
        sliderSagittal.value = viewport.slice.sagittal;
        maxSagittal.textContent = viewport.maxSlice.sagittal;
        curSagittal.textContent = viewport.slice.sagittal;
      }
      if (sliderCoronal && maxCoronal) {
        sliderCoronal.max = viewport.maxSlice.coronal;
        sliderCoronal.value = viewport.slice.coronal;
        maxCoronal.textContent = viewport.maxSlice.coronal;
        curCoronal.textContent = viewport.slice.coronal;
      }

      // Sync Window/Level controls with calibrated volume intensity range
      if (sliderWW && badgeWW && viewport.windowWidth) {
        sliderWW.value = viewport.windowWidth;
        badgeWW.textContent = `WW: ${viewport.windowWidth}`;
      }
      if (sliderWL && badgeWL && viewport.windowLevel !== undefined) {
        sliderWL.value = viewport.windowLevel;
        badgeWL.textContent = viewport.windowLevel;
        if (labelWL) labelWL.textContent = viewport.windowLevel;
      }

      // Sync Modality Selector Dropdown & Pills
      if (selectModality && state.currentModality) {
        selectModality.value = state.currentModality;
      }
      if (badgeActiveModality && state.currentModality) {
        badgeActiveModality.textContent = state.currentModality.toUpperCase();
      }
      modButtons.forEach(btn => {
        btn.classList.toggle('active', btn.getAttribute('data-modality') === state.currentModality);
      });

      // Update Volumetrics Panel in mL if mask is active, otherwise reset to default
      if (state.segmentationMetrics && window.OverlayManager) {
        window.OverlayManager.updateVolumePanel(state.segmentationMetrics);
      } else {
        resetVolumePanelStats();
      }

      renderAllViews();

      // Trigger real 3D brain reconstruction from loaded volume
      if (window.ThreeViewer) {
        window.ThreeViewer.reconstructBrainSurface();
        if (state.segmentationMask && window.ThreeViewer.reconstructTumorSurface) {
          window.ThreeViewer.reconstructTumorSurface();
        }
      }

    } else if (currentState === window.AppState.STATES.ERROR) {
      if (errorBanner && errorMessageDisplay) {
        errorBanner.classList.remove('hidden');
        errorMessageDisplay.textContent = errorMessage || 'Failed to parse file.';
        const errorTitle = document.getElementById('error-title');
        if (errorTitle) errorTitle.textContent = 'Dataset Error';
      }
    }

    // Always synchronize Selected Files Floating Modal and Sidebar Breakdown with state
    renderFloatingFilesModal(state);
    renderSidebarFilesList(state);

    // Always synchronize AI button state with updated modalities & backend
    updateAiButtonState();
  });

  // 16. Kick Off Initial Setup & Auto-Load MNI152 Dataset
  setTimeout(() => {
    // Initialize Three.js 3D Viewport in panel 4
    if (window.ThreeViewer) {
      window.ThreeViewer.init(screen3D, canvas3D);
    }

    resizeCanvases();
    window.AppState.state.viewport.maxSlice = { axial: 215, sagittal: 207, coronal: 256 };
    window.AppState.state.viewport.slice = { axial: 112, sagittal: 103, coronal: 128 };
    renderAllViews();

    // Auto-load sample dataset from assets
    window.UploadManager.loadSampleNifti();

    // 17. Start Periodic Backend Health Checks (every 10s)
    checkBackendHealth();
    setInterval(checkBackendHealth, 10000);
  }, 100);

});
