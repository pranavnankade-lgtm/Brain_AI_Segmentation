/**
 * BrainVision 3D - Main Application Controller
 * Cyberpunk / AI Medical Imaging Workstation Core Logic & Multi-Page Router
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

  // Hero launch buttons
  const btnHeroLaunch = document.getElementById('btn-hero-launch-workspace');

  // Viewport Grid & Cards
  const viewportGrid = document.getElementById('viewport-grid');
  const canvasAxial = document.getElementById('canvas-axial');
  const canvasSagittal = document.getElementById('canvas-sagittal');
  const canvasCoronal = document.getElementById('canvas-coronal');
  const canvas3D = document.getElementById('canvas-3d');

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

  // Display Controls Elements
  const toggleBrain = document.getElementById('toggle-brain');
  const toggleTumor = document.getElementById('toggle-tumor');
  const sliderWW = document.getElementById('slider-window-width');
  const sliderWL = document.getElementById('slider-window-level');
  const badgeWW = document.getElementById('badge-ww');
  const badgeWL = document.getElementById('badge-wl');
  const labelWL = document.getElementById('label-wl-val');
  const selectPreset = document.getElementById('select-preset');
  const btnResetWL = document.getElementById('btn-reset-wl');

  // View Controls Elements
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
  const aiFootnote = document.getElementById('ai-footnote');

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
      workspace: { title: 'Brain MRI Analysis', badge: 'Phase 2: Medical Imaging Viewer' },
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
      }, 50);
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
    browseBtn: btnBrowseFiles,
    sampleBtn: btnLoadSample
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
      { canvas: canvasCoronal, overlay: overlayCoronal },
      { canvas: canvas3D, overlay: null }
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
  }

  window.addEventListener('resize', () => {
    resizeCanvases();
    renderAllViews();
  });

  // 5. Render All Views
  function renderAllViews() {
    window.MriViewer.renderSlice(canvasAxial, 'axial');
    window.MriViewer.renderSlice(canvasSagittal, 'sagittal');
    window.MriViewer.renderSlice(canvasCoronal, 'coronal');
    renderAiOverlays();
  }

  // 6. 3D Holographic Rendering Animation Loop
  function animationLoop3D() {
    window.MriViewer.render3DHologram(canvas3D);
    requestAnimationFrame(animationLoop3D);
  }

  // 7. Slice Navigation & Scrubbing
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

  // 8. Tool Buttons on Viewport Cards
  document.querySelectorAll('.card-tool-btn').forEach(btn => {
    btn.addEventListener('click', (e) => {
      const action = btn.getAttribute('data-action');
      const plane = btn.getAttribute('data-plane');
      const panel = btn.getAttribute('data-panel');

      if (action === 'crosshair' && plane) {
        btn.classList.toggle('active-tool');
        window.MriViewer.toggleCrosshair(plane);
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

  // 3D Auto-Rotation Toggle
  const btnRotate3D = document.getElementById('btn-rotate-3d');
  if (btnRotate3D) {
    btnRotate3D.addEventListener('click', () => {
      const rotating = window.MriViewer.toggle3DRotation();
      btnRotate3D.classList.toggle('active-tool', rotating);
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
    }, 50);
  }

  if (btn4PanelToggle) {
    btn4PanelToggle.addEventListener('click', () => {
      switchTab('workspace');
      restore4Panel();
    });
  }

  // 10. Window / Level Controls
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

  if (selectPreset) {
    selectPreset.addEventListener('change', (e) => {
      const val = e.target.value;
      let ww = 1500, wl = 750;
      if (val === 'bone') { ww = 2500; wl = 500; }
      else if (val === 'high-contrast') { ww = 800; wl = 400; }
      else if (val === 'brain-parenchyma') { ww = 1200; wl = 600; }

      if (sliderWW) sliderWW.value = ww;
      if (sliderWL) sliderWL.value = wl;
      triggerWindowLevelChange(ww, wl);
    });
  }

  if (btnResetWL) {
    btnResetWL.addEventListener('click', () => {
      if (sliderWW) sliderWW.value = 1500;
      if (sliderWL) sliderWL.value = 750;
      triggerWindowLevelChange(1500, 750);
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
    });
  }

  // 12. Layers Toggle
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

  // 13. AI Segmentation Simulation & Overlay Contours
  let isAiSegmenting = false;

  if (btnRunAI) {
    btnRunAI.addEventListener('click', () => {
      if (isAiSegmenting) return;
      isAiSegmenting = true;
      btnRunAI.innerHTML = `
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" class="spin">
          <line x1="12" y1="2" x2="12" y2="6"/><line x1="12" y1="18" x2="12" y2="22"/>
          <line x1="4.93" y1="4.93" x2="7.76" y2="7.76"/><line x1="16.24" y1="16.24" x2="19.07" y2="19.07"/>
          <line x1="2" y1="12" x2="6" y2="12"/><line x1="18" y1="12" x2="22" y2="12"/>
        </svg>
        <span>Running Neural Inference...</span>
      `;
      if (aiFootnote) aiFootnote.textContent = '3D U-Net Deep ResNet segmenting lesion...';
      if (sbModel) sbModel.textContent = 'Inferencing (3D U-Net)';

      setTimeout(() => {
        isAiSegmenting = false;
        btnRunAI.innerHTML = `
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#10B981" stroke-width="2">
            <polyline points="20 6 9 17 4 12"/>
          </svg>
          <span>Segmentation Complete ✓</span>
        `;
        if (toggleTumor) toggleTumor.checked = true;
        window.AppState.state.viewport.tumorVisible = true;
        if (aiFootnote) aiFootnote.textContent = 'Lesion Volume: 14.8 cm³ (Frontal-Parietal)';
        if (sbModel) sbModel.textContent = 'Ready (Model v2.4)';
        renderAiOverlays();
      }, 1400);
    });
  }

  function renderAiOverlays() {
    [
      { canvas: overlayAxial, type: 'axial' },
      { canvas: overlaySagittal, type: 'sagittal' },
      { canvas: overlayCoronal, type: 'coronal' }
    ].forEach(({ canvas, type }) => {
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      if (!window.AppState.state.viewport.tumorVisible) return;

      const cx = canvas.width / 2;
      const cy = canvas.height / 2;

      ctx.save();
      ctx.fillStyle = 'rgba(239, 68, 68, 0.35)';
      ctx.strokeStyle = 'rgba(255, 0, 85, 0.9)';
      ctx.lineWidth = 2;
      ctx.shadowColor = '#FF0055';
      ctx.shadowBlur = 8;

      ctx.beginPath();
      if (type === 'axial') {
        ctx.ellipse(cx + 25, cy - 20, 22, 16, Math.PI / 6, 0, Math.PI * 2);
      } else if (type === 'sagittal') {
        ctx.ellipse(cx + 15, cy - 25, 20, 18, 0, 0, Math.PI * 2);
      } else {
        ctx.ellipse(cx + 25, cy - 20, 18, 22, -Math.PI / 8, 0, Math.PI * 2);
      }
      ctx.fill();
      ctx.stroke();

      ctx.shadowBlur = 0;
      ctx.font = '600 10px JetBrains Mono, monospace';
      ctx.fillStyle = '#FF0055';
      ctx.fillText('ROI #1 [LESION]', cx + 32, cy - 35);

      ctx.restore();
    });
  }

  // 14. Help Modal Hotkeys
  if (btnHelpModal && helpModal) {
    btnHelpModal.addEventListener('click', () => helpModal.classList.remove('hidden'));
  }
  if (btnCloseModal && helpModal) {
    btnCloseModal.addEventListener('click', () => helpModal.classList.add('hidden'));
  }
  if (modalBackdrop && helpModal) {
    modalBackdrop.addEventListener('click', () => helpModal.classList.add('hidden'));
  }

  if (btnCloseError && errorBanner) {
    btnCloseError.addEventListener('click', () => errorBanner.classList.add('hidden'));
  }

  // 15. Central State Subscriber
  window.AppState.subscribe((state) => {
    const { currentState, dataset, errorMessage, viewport } = state;

    if (currentState === window.AppState.STATES.LOADED) {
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
      if (sbEngine) sbEngine.textContent = 'Active (WebGL)';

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

      renderAllViews();
    } else if (currentState === window.AppState.STATES.ERROR) {
      if (errorBanner && errorMessageDisplay) {
        errorBanner.classList.remove('hidden');
        errorMessageDisplay.textContent = errorMessage || 'Failed to parse file.';
      }
    }
  });

  // 16. Kick Off Initial Setup & Auto-Load MNI152 Dataset
  setTimeout(() => {
    resizeCanvases();
    window.AppState.state.viewport.maxSlice = { axial: 215, sagittal: 207, coronal: 256 };
    window.AppState.state.viewport.slice = { axial: 112, sagittal: 103, coronal: 128 };
    renderAllViews();
    animationLoop3D();

    // Auto-load sample dataset from assets
    window.UploadManager.loadSampleNifti();
  }, 100);

});
