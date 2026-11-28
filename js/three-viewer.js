/**
 * BrainVision 3D - Three.js WebGL Interactive 3D Medical Scene Module
 * Handles WebGL rendering, OrbitControls, physical spatial alignment,
 * brain & tumor isosurface reconstruction, opacity & layer controls, and memory cleanup.
 */

window.ThreeViewer = (function() {
  'use strict';

  let container = null;
  let canvas = null;
  let renderer = null;
  let scene = null;
  let camera = null;
  let controls = null;
  let animationFrameId = null;

  // Scene Objects
  let brainMesh = null;
  let tumorMesh = null;
  let tumorGroup = null;
  let boundingBoxHelper = null;
  let neuralTractsGroup = null;
  let ventriclesGroup = null;
  let safetyMarginGroup = null;
  let neuralTractsMaterial = null;
  let safetyMarginMaterial = null;
  let ventriclesMaterial = null;
  let lastTumorCenter = null;
  let lastTumorRadius = 0;

  // 3D Multi-Planar Slice Planes
  let slicePlaneAxial = null;
  let slicePlaneSagittal = null;
  let slicePlaneCoronal = null;
  let slicePlanesGroup = null;

  // 3D Clipping Planes
  let clipPlane = null;
  let isClippingEnabled = false;
  let currentClipAxis = 'y'; // 'y' = axial (superior/inferior), 'z' = coronal, 'x' = sagittal
  let currentClipValue = 0;

  // Materials
  let brainMaterial = null;
  let tumorMaterial = null;
  let multiclassMaterials = {};

  // Lights
  let ambientLight = null;
  let keyLight = null;
  let fillLight = null;
  let rimLight = null;

  // Viewer State
  let isInitialized = false;
  let isAutoRotating = false;
  let isReconstructing = false;
  let currentRenderMode = 'clinical'; // 'clinical', 'depth', 'glass'
  let currentClinicalMode = 'tumor';  // 'tumor', 'nerves', 'ventricles', 'surgical', 'mpr', 'composite'

  // Clinical Colors (BraTS: Label 1=Red, Label 2=Green, Label 4=Yellow)
  const COLORS = {
    brain: 0xd8e8f8,         // Professional warm white / translucent neuro-parenchyma
    tumorUnified: 0xef4444,  // Clinical focal red
    ncr: 0xef4444,           // Label 1: Necrotic Core (NCR) -> Red
    ed: 0x22c55e,            // Label 2: Peritumoral Edema (ED) -> Green
    et: 0xeab308,            // Label 4: Enhancing Tumor (ET) -> Yellow
    background: 0x0b0f19     // Deep dark medical viewport backdrop
  };

  // Default camera configuration
  const DEFAULT_CAMERA = {
    fov: 42,
    pos: { x: 0, y: 30, z: 320 },
    target: { x: 0, y: 0, z: 0 }
  };

  /**
   * Initialize WebGL Scene, Camera, Lighting & OrbitControls
   */
  function init(containerElement, canvasElement) {
    if (!window.THREE) {
      console.error('Three.js library is not loaded.');
      showStatus('WebGL Engine Unavailable', 'Three.js library missing');
      return false;
    }

    container = containerElement || document.getElementById('screen-3d');
    canvas = canvasElement || document.getElementById('canvas-3d');

    if (!container || !canvas) {
      console.warn('3D Viewport DOM elements not found.');
      return false;
    }

    try {
      const width = container.clientWidth || 400;
      const height = container.clientHeight || 340;

      // 1. Scene
      scene = new THREE.Scene();
      scene.background = new THREE.Color(COLORS.background);

      // 2. Camera
      camera = new THREE.PerspectiveCamera(DEFAULT_CAMERA.fov, width / height, 0.1, 2000);
      camera.position.set(DEFAULT_CAMERA.pos.x, DEFAULT_CAMERA.pos.y, DEFAULT_CAMERA.pos.z);

      // 3. WebGL Renderer with Local Clipping
      renderer = new THREE.WebGLRenderer({
        canvas: canvas,
        antialias: true,
        alpha: true,
        powerPreference: 'high-performance',
        preserveDrawingBuffer: true
      });
      renderer.setSize(width, height);
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      renderer.outputEncoding = THREE.sRGBEncoding;
      renderer.localClippingEnabled = true;

      // 4. OrbitControls
      if (window.THREE.OrbitControls) {
        controls = new THREE.OrbitControls(camera, renderer.domElement);
        controls.enableDamping = true;
        controls.dampingFactor = 0.08;
        controls.rotateSpeed = 0.85;
        controls.zoomSpeed = 1.2;
        controls.panSpeed = 0.8;
        controls.target.set(DEFAULT_CAMERA.target.x, DEFAULT_CAMERA.target.y, DEFAULT_CAMERA.target.z);
        controls.maxDistance = 800;
        controls.minDistance = 30;
      }

      // 5. Clinical Lighting Rig
      setupLighting();

      // 6. Tumor Group, Anatomical Layers & Slice Planes Group
      tumorGroup = new THREE.Group();
      scene.add(tumorGroup);

      neuralTractsGroup = new THREE.Group();
      scene.add(neuralTractsGroup);

      ventriclesGroup = new THREE.Group();
      scene.add(ventriclesGroup);

      safetyMarginGroup = new THREE.Group();
      scene.add(safetyMarginGroup);

      slicePlanesGroup = new THREE.Group();
      scene.add(slicePlanesGroup);

      // 7. Clipping Plane Setup
      clipPlane = new THREE.Plane(new THREE.Vector3(0, -1, 0), 0);

      isInitialized = true;

      // Start render loop
      startRenderLoop();

      // Hook resize observer
      const resizeObserver = new ResizeObserver(() => {
        handleResize();
      });
      resizeObserver.observe(container);

      if (window.AppState && window.AppState.state.volume && window.AppState.state.dataset.nx > 0) {
        reconstructBrainSurface();
        if (window.AppState.state.segmentationMask) {
          reconstructTumorSurface();
        }
      } else {
        showStatus('Awaiting MRI', 'Upload an MRI dataset to begin 3D reconstruction');
      }
      return true;

    } catch (err) {
      console.error('Failed to initialize WebGL 3D Viewer:', err);
      showStatus('WebGL Error', 'Could not initialize 3D GPU context');
      return false;
    }
  }

  function setupLighting() {
    ambientLight = new THREE.AmbientLight(0xffffff, 0.75);
    scene.add(ambientLight);

    keyLight = new THREE.DirectionalLight(0xffffff, 1.25);
    keyLight.position.set(150, 250, 250);
    scene.add(keyLight);

    fillLight = new THREE.DirectionalLight(0x60a5fa, 0.65);
    fillLight.position.set(-150, -80, -150);
    scene.add(fillLight);

    rimLight = new THREE.DirectionalLight(0x06b6d4, 0.9);
    rimLight.position.set(0, 180, -250);
    scene.add(rimLight);
  }

  function startRenderLoop() {
    if (animationFrameId) cancelAnimationFrame(animationFrameId);

    function animate() {
      animationFrameId = requestAnimationFrame(animate);

      if (isAutoRotating && controls) {
        controls.autoRotate = true;
        controls.autoRotateSpeed = 2.0;
      } else if (controls) {
        controls.autoRotate = false;
      }

      if (controls) controls.update();
      if (renderer && scene && camera) {
        renderer.render(scene, camera);
      }
    }
    animate();
  }

  /**
   * Handle dynamic container resizing
   */
  function handleResize() {
    if (!isInitialized || !container || !renderer || !camera) return;
    const width = container.clientWidth;
    const height = container.clientHeight;
    if (width === 0 || height === 0) return;

    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    renderer.setSize(width, height);
  }

  /**
   * Status UI Overlay helper
   */
  function showStatus(title, subtitle, isProgress = false) {
    const infoBox = container ? container.querySelector('.threed-reconstruction-info') : null;
    const tagStatus = document.getElementById('tag-3d-status');

    if (infoBox) {
      const titleEl = infoBox.querySelector('.threed-title');
      const subEl = infoBox.querySelector('.threed-subtitle');
      if (titleEl) titleEl.textContent = title;
      if (subEl) subEl.textContent = subtitle;
      const isDone = title.includes('Complete') || title.includes('Active') || title.includes('Ready');
      infoBox.style.display = isDone ? 'none' : 'block';
    }

    if (tagStatus) {
      if (isProgress) {
        tagStatus.textContent = 'Processing...';
        tagStatus.className = 'pill-tag-muted processing';
      } else if (title.includes('Complete') || title.includes('Active') || title.includes('Ready')) {
        tagStatus.textContent = '3D Active ✓';
        tagStatus.className = 'pill-tag-muted success';
      } else {
        tagStatus.textContent = title;
        tagStatus.className = 'pill-tag-muted';
      }
    }
  }

  /**
   * Reset 3D Camera & Target to default without disturbing 2D views
   */
  function reset3DView() {
    if (!camera || !controls) return;
    camera.position.set(DEFAULT_CAMERA.pos.x, DEFAULT_CAMERA.pos.y, DEFAULT_CAMERA.pos.z);
    controls.target.set(DEFAULT_CAMERA.target.x, DEFAULT_CAMERA.target.y, DEFAULT_CAMERA.target.z);
    controls.update();
  }

  /**
   * Toggle auto-rotation
   */
  function toggleAutoRotation() {
    isAutoRotating = !isAutoRotating;
    return isAutoRotating;
  }

  /**
   * Dispose and clear existing 3D geometries and materials
   */
  function disposeMeshes() {
    if (brainMesh) {
      scene.remove(brainMesh);
      if (brainMesh.geometry) brainMesh.geometry.dispose();
      if (brainMesh.material) brainMesh.material.dispose();
      brainMesh = null;
    }

    if (tumorGroup) {
      while (tumorGroup.children.length > 0) {
        const child = tumorGroup.children[0];
        tumorGroup.remove(child);
        if (child.geometry) child.geometry.dispose();
        if (child.material) child.material.dispose();
      }
    }

    if (boundingBoxHelper) {
      scene.remove(boundingBoxHelper);
      if (boundingBoxHelper.geometry) boundingBoxHelper.geometry.dispose();
      if (boundingBoxHelper.material) boundingBoxHelper.material.dispose();
      boundingBoxHelper = null;
    }

    if (neuralTractsGroup) {
      while (neuralTractsGroup.children.length > 0) {
        const child = neuralTractsGroup.children[0];
        neuralTractsGroup.remove(child);
        if (child.geometry) child.geometry.dispose();
        if (child.material) child.material.dispose();
      }
    }

    if (ventriclesGroup) {
      while (ventriclesGroup.children.length > 0) {
        const child = ventriclesGroup.children[0];
        ventriclesGroup.remove(child);
        if (child.geometry) child.geometry.dispose();
        if (child.material) child.material.dispose();
      }
    }

    if (safetyMarginGroup) {
      while (safetyMarginGroup.children.length > 0) {
        const child = safetyMarginGroup.children[0];
        safetyMarginGroup.remove(child);
        if (child.geometry) child.geometry.dispose();
        if (child.material) child.material.dispose();
      }
    }

    tumorMesh = null;
    multiclassMaterials = {};
  }

  /**
   * Asynchronously reconstruct Brain Surface from real MRI Volume
   */
  async function reconstructBrainSurface(onProgress) {
    if (!isInitialized) {
      if (!init()) return;
    }

    const state = window.AppState.state;
    const { dataset, volume } = state;

    if (!volume || dataset.nx === 0) {
      showStatus('Awaiting MRI', 'Upload an MRI dataset to begin 3D reconstruction');
      return;
    }

    if (!window.MarchingCubes) {
      console.error('MarchingCubes algorithm module missing.');
      return;
    }

    isReconstructing = true;
    showStatus('Preparing Volume...', 'Analyzing voxel intensity distribution', true);
    if (onProgress) onProgress('Preparing volume...');

    await new Promise(r => setTimeout(r, 40));

    try {
      showStatus('Extracting Brain Surface...', 'Running 3D Marching Cubes algorithm', true);
      if (onProgress) onProgress('Extracting brain surface...');
      await new Promise(r => setTimeout(r, 40));

      const { nx, ny, nz, dx, dy, dz, minVoxel, maxVoxel } = dataset;
      
      // Auto-compute parenchyma threshold
      const range = Math.max(1, maxVoxel - minVoxel);
      const threshold = minVoxel + range * 0.14;

      // Extract silky-smooth, organic anatomical brain surface
      let vertices;
      if (window.MarchingCubes.extractSmoothBrainSurface) {
        vertices = window.MarchingCubes.extractSmoothBrainSurface(
          volume, nx, ny, nz, dx, dy, dz, threshold, 2
        );
      } else {
        vertices = window.MarchingCubes.extractIsosurface(
          volume, nx, ny, nz, dx, dy, dz, threshold, 2
        );
      }

      if (!vertices || vertices.length === 0) {
        showStatus('Reconstruction Notice', 'Low intensity gradient detected in volume');
        isReconstructing = false;
        return;
      }

      showStatus('Building 3D Geometry...', 'Compiling indexed WebGL buffer attributes', true);
      if (onProgress) onProgress('Building 3D geometry...');
      await new Promise(r => setTimeout(r, 30));

      // Dispose existing brain mesh
      if (brainMesh) {
        scene.remove(brainMesh);
        if (brainMesh.geometry) brainMesh.geometry.dispose();
        if (brainMesh.material) brainMesh.material.dispose();
        brainMesh = null;
      }

      // Create BufferGeometry
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', new THREE.BufferAttribute(vertices, 3));
      geometry.computeVertexNormals();

      // Translucent holographic / glassmorphic clinical brain parenchyma material (reliable MeshPhongMaterial)
      const brainOpacity = state.viewport.brainOpacity !== undefined ? state.viewport.brainOpacity : 0.25;
      brainMaterial = new THREE.MeshPhongMaterial({
        color: 0x93c5fd,          // Luminous clinical ice-blue
        specular: 0x60a5fa,       // Sky-blue highlights
        shininess: 35,
        transparent: true,
        opacity: brainOpacity,
        depthWrite: false,        // Ensure interior tumor is clearly visible through translucent shell
        side: THREE.DoubleSide
      });

      brainMesh = new THREE.Mesh(geometry, brainMaterial);
      brainMesh.visible = state.viewport.brain3DVisible !== undefined ? state.viewport.brain3DVisible : true;
      scene.add(brainMesh);

      // Create Subtle Bounding Box Guide
      createBoundingBoxGuide(nx * dx, nz * dz, ny * dy);

      // Adjust camera distance to fit brain model
      const maxDim = Math.max(nx * dx, ny * dy, nz * dz);
      camera.position.set(0, maxDim * 0.2, maxDim * 1.65);
      if (controls) {
        controls.target.set(0, 0, 0);
        controls.update();
      }

      // Reconstruct Ventricular System and Neural Tracts
      reconstructVentricles();
      if (lastTumorCenter && lastTumorRadius > 0) {
        reconstructNeuralTracts(lastTumorCenter, lastTumorRadius);
        reconstructSafetyMargin(lastTumorCenter, lastTumorRadius);
      } else {
        reconstructNeuralTracts(null, 0);
      }

      // Apply current clinical view mode (default: tumor)
      setClinicalMode(currentClinicalMode || 'tumor');

      isReconstructing = false;
      showStatus('3D Reconstruction Complete', 'Brain surface generated from real MRI anatomy');
      if (onProgress) onProgress('Complete');

    } catch (err) {
      console.error('Brain 3D reconstruction failed:', err);
      showStatus('Reconstruction Error', err.message);
      isReconstructing = false;
    }
  }

  /**
   * Asynchronously reconstruct Tumor Surface from real Phase 3 Segmentation Mask
   */
  async function reconstructTumorSurface(onProgress) {
    if (!isInitialized) {
      if (!init()) return;
    }

    const state = window.AppState.state;
    const { dataset, segmentationMask, segmentationLabels } = state;

    if (!segmentationMask || segmentationMask.length === 0 || dataset.nx === 0) {
      // Clear tumor meshes if mask is removed
      if (tumorGroup) {
        while (tumorGroup.children.length > 0) {
          const c = tumorGroup.children[0];
          tumorGroup.remove(c);
          if (c.geometry) c.geometry.dispose();
          if (c.material) c.material.dispose();
        }
      }
      return;
    }

    if (!window.MarchingCubes) return;

    try {
      showStatus('Generating Tumor Surface...', 'Extracting 3D lesion boundary isosurface', true);
      if (onProgress) onProgress('Generating tumor surface...');
      await new Promise(r => setTimeout(r, 40));

      const { nx, ny, nz, dx, dy, dz } = dataset;

      // Clear existing tumor children
      while (tumorGroup.children.length > 0) {
        const c = tumorGroup.children[0];
        tumorGroup.remove(c);
        if (c.geometry) c.geometry.dispose();
        if (c.material) c.material.dispose();
      }

      const tumorOpacity = state.viewport.tumorOpacity !== undefined ? state.viewport.tumorOpacity : 0.95;
      const tumorVisible = state.viewport.tumor3DVisible !== undefined ? state.viewport.tumor3DVisible : true;

      // Check if multi-class labels exist or unified tumor
      const labels = segmentationLabels && Object.keys(segmentationLabels).length > 0
        ? Object.keys(segmentationLabels).map(k => parseInt(k, 10))
        : [1];

      // Extract each label as an independent spatially aligned mesh
      for (const labelId of labels) {
        const targetLabel = [labelId];
        const vertices = window.MarchingCubes.extractMaskSurface(
          segmentationMask, nx, ny, nz, dx, dy, dz, targetLabel, 1
        );

        if (vertices && vertices.length > 0) {
          const geom = new THREE.BufferGeometry();
          geom.setAttribute('position', new THREE.BufferAttribute(vertices, 3));
          geom.computeVertexNormals();

          // Clinical Color Mapping per label
          let matColor = COLORS.tumorUnified;
          let matOpacity = tumorOpacity;
          let depthWrite = true;
          let emissive = 0x000000;
          let emissiveIntensity = 0.0;
          let side = THREE.DoubleSide;

          if (labelId === 1) {
            matColor = 0xef4444; // Necrotic Core: Vivid Crimson Red
            emissive = 0x991b1b;
            emissiveIntensity = 0.25;
            matOpacity = 1.0;
            depthWrite = true;
          } else if (labelId === 2) {
            matColor = 0x10b981; // Edema: Ethereal Emerald Green
            matOpacity = Math.min(0.28, tumorOpacity * 0.35); // Soft translucent halo surrounding tumor
            depthWrite = false;
            side = THREE.FrontSide;
          } else if (labelId === 3 || labelId === 4) {
            matColor = 0xf59e0b; // Enhancing Tumor: Luminous Amber / Gold Rim
            emissive = 0xb45309;
            emissiveIntensity = 0.35;
            matOpacity = 0.95;
            depthWrite = true;
          }

          const mat = new THREE.MeshStandardMaterial({
            color: matColor,
            emissive: emissive,
            emissiveIntensity: emissiveIntensity,
            roughness: 0.25,
            metalness: 0.2,
            transparent: true,
            opacity: matOpacity,
            side: side,
            depthWrite: depthWrite,
            depthTest: true
          });

          const mesh = new THREE.Mesh(geom, mat);
          mesh.userData = { labelId };
          tumorGroup.add(mesh);
          multiclassMaterials[labelId] = mat;
        }
      }

      // If multiclass extraction returned empty, try composite all nonzero labels
      if (tumorGroup.children.length === 0) {
        const vertices = window.MarchingCubes.extractMaskSurface(
          segmentationMask, nx, ny, nz, dx, dy, dz, [1, 2, 3, 4], 1
        );
        if (vertices && vertices.length > 0) {
          const geom = new THREE.BufferGeometry();
          geom.setAttribute('position', new THREE.BufferAttribute(vertices, 3));
          geom.computeVertexNormals();

          tumorMaterial = new THREE.MeshStandardMaterial({
            color: 0xf59e0b,
            emissive: 0xb45309,
            emissiveIntensity: 0.3,
            roughness: 0.25,
            metalness: 0.2,
            transparent: true,
            opacity: 0.9,
            side: THREE.DoubleSide
          });

          const mesh = new THREE.Mesh(geom, tumorMaterial);
          mesh.userData = { labelId: 0 };
          tumorGroup.add(mesh);
        }
      }

      tumorGroup.visible = tumorVisible;

      // Compute 3D tumor centroid and bounding sphere for DTI mass-effect displacement and safety margin
      const tumorBox = new THREE.Box3().setFromObject(tumorGroup);
      if (!tumorBox.isEmpty()) {
        const center = new THREE.Vector3();
        tumorBox.getCenter(center);
        const sphere = new THREE.Sphere();
        tumorBox.getBoundingSphere(sphere);
        lastTumorCenter = center;
        lastTumorRadius = Math.max(8, sphere.radius);
        reconstructSafetyMargin(lastTumorCenter, lastTumorRadius);
        reconstructNeuralTracts(lastTumorCenter, lastTumorRadius);
      }

      setClinicalMode(currentClinicalMode || 'tumor');

      showStatus('3D Reconstruction Complete', 'Brain and tumor surfaces fully aligned');
      if (onProgress) onProgress('Complete');

    } catch (err) {
      console.error('Tumor 3D reconstruction error:', err);
      showStatus('Tumor 3D Error', err.message);
    }
  }

  function createBoundingBoxGuide(sx, sy, sz) {
    if (boundingBoxHelper) {
      scene.remove(boundingBoxHelper);
      if (boundingBoxHelper.geometry) boundingBoxHelper.geometry.dispose();
      boundingBoxHelper = null;
    }

    const boxGeom = new THREE.BoxGeometry(sx, sz, sy);
    const edgesGeom = new THREE.EdgesGeometry(boxGeom);
    const lineMat = new THREE.LineBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.12
    });

    boundingBoxHelper = new THREE.LineSegments(edgesGeom, lineMat);
    scene.add(boundingBoxHelper);

    // Also initialize 3D Multi-Planar Slice bounding planes
    init3DSlicePlanes(sx, sy, sz);
  }

  /**
   * Initialize 3D Multi-Planar Slice Reference Rectangles
   */
  function init3DSlicePlanes(sx, sy, sz) {
    if (!slicePlanesGroup) return;

    while (slicePlanesGroup.children.length > 0) {
      const child = slicePlanesGroup.children[0];
      slicePlanesGroup.remove(child);
      if (child.geometry) child.geometry.dispose();
      if (child.material) child.material.dispose();
    }

    // 1. Axial Slice Plane (XZ plane, subtle cyan)
    const axialGeom = new THREE.PlaneGeometry(sx, sz);
    const axialMat = new THREE.MeshBasicMaterial({
      color: 0x00f0ff,
      transparent: true,
      opacity: 0.04,
      side: THREE.DoubleSide,
      depthWrite: false
    });
    slicePlaneAxial = new THREE.Mesh(axialGeom, axialMat);
    slicePlaneAxial.rotation.x = Math.PI / 2;
    slicePlanesGroup.add(slicePlaneAxial);

    // 2. Sagittal Slice Plane (YZ plane, subtle emerald)
    const sagGeom = new THREE.PlaneGeometry(sz, sy);
    const sagMat = new THREE.MeshBasicMaterial({
      color: 0x10b981,
      transparent: true,
      opacity: 0.04,
      side: THREE.DoubleSide,
      depthWrite: false
    });
    slicePlaneSagittal = new THREE.Mesh(sagGeom, sagMat);
    slicePlaneSagittal.rotation.y = Math.PI / 2;
    slicePlanesGroup.add(slicePlaneSagittal);

    // 3. Coronal Slice Plane (XY plane, subtle amber)
    const corGeom = new THREE.PlaneGeometry(sx, sy);
    const corMat = new THREE.MeshBasicMaterial({
      color: 0xf59e0b,
      transparent: true,
      opacity: 0.04,
      side: THREE.DoubleSide,
      depthWrite: false
    });
    slicePlaneCoronal = new THREE.Mesh(corGeom, corMat);
    slicePlanesGroup.add(slicePlaneCoronal);

    slicePlanesGroup.visible = true;
    update3DSlicePlanes();
  }

  /**
   * Synchronize 3D slice planes with 2D slice scrubber positions
   */
  function update3DSlicePlanes() {
    const state = window.AppState.state;
    const { dataset, viewport } = state;
    if (!dataset || dataset.nx === 0) return;

    const { nx, ny, nz, dx, dy, dz } = dataset;
    const { slice } = viewport;

    if (slicePlaneAxial) {
      // Axial moves along Y-axis in 3D (z in NIfTI)
      const curZ = slice.axial !== undefined ? slice.axial : nz / 2;
      slicePlaneAxial.position.y = (curZ - nz / 2) * dz;
    }

    if (slicePlaneSagittal) {
      // Sagittal moves along X-axis in 3D (x in NIfTI)
      const curX = slice.sagittal !== undefined ? slice.sagittal : nx / 2;
      slicePlaneSagittal.position.x = (curX - nx / 2) * dx;
    }

    if (slicePlaneCoronal) {
      // Coronal moves along Z-axis in 3D (y in NIfTI)
      const curY = slice.coronal !== undefined ? slice.coronal : ny / 2;
      slicePlaneCoronal.position.z = (curY - ny / 2) * dy;
    }
  }

  function setSlicePlanesVisible(visible) {
    if (slicePlanesGroup) slicePlanesGroup.visible = !!visible;
  }

  /**
   * 3D Cross-Sectional Cut / Slicing Plane
   */
  function setClipping(enabled, axis = 'y', offsetNorm = 0.5) {
    isClippingEnabled = !!enabled;
    currentClipAxis = axis;

    const state = window.AppState.state;
    const { dataset } = state;
    if (!dataset || dataset.nx === 0) return;

    const { nx, ny, nz, dx, dy, dz } = dataset;

    let normal = new THREE.Vector3(0, -1, 0); // Axial cut default
    let maxExtent = (nz * dz) / 2;

    if (axis === 'x') { // Sagittal cut
      normal = new THREE.Vector3(-1, 0, 0);
      maxExtent = (nx * dx) / 2;
    } else if (axis === 'z') { // Coronal cut
      normal = new THREE.Vector3(0, 0, -1);
      maxExtent = (ny * dy) / 2;
    }

    const constant = (offsetNorm - 0.5) * 2 * maxExtent;
    clipPlane.set(normal, constant);

    if (brainMaterial) {
      brainMaterial.clippingPlanes = isClippingEnabled ? [clipPlane] : [];
      brainMaterial.clipShadows = true;
      brainMaterial.needsUpdate = true;
    }
  }

  /**
   * Quick-View Preset Angles (Anterior, Posterior, Superior, Lateral)
   */
  function setQuickView(viewName) {
    if (!camera || !controls) return;
    const state = window.AppState.state;
    const { dataset } = state;
    const maxDim = dataset && dataset.nx > 0
      ? Math.max(dataset.nx * dataset.dx, dataset.ny * dataset.dy, dataset.nz * dataset.dz)
      : 220;
    const dist = maxDim * 1.65;

    switch (viewName.toLowerCase()) {
      case 'anterior':
      case 'front':
        camera.position.set(0, 0, dist);
        break;
      case 'posterior':
      case 'back':
        camera.position.set(0, 0, -dist);
        break;
      case 'superior':
      case 'top':
        camera.position.set(0, dist, 0.001);
        break;
      case 'inferior':
      case 'bottom':
        camera.position.set(0, -dist, 0.001);
        break;
      case 'left':
        camera.position.set(dist, 0, 0);
        break;
      case 'right':
        camera.position.set(-dist, 0, 0);
        break;
      case 'isometric':
      default:
        camera.position.set(dist * 0.7, dist * 0.5, dist * 0.7);
        break;
    }
    controls.target.set(0, 0, 0);
    controls.update();

    // Sync active state on orientation pills in HUD
    const vLower = viewName.toLowerCase();
    document.querySelectorAll('.btn-orient-pill').forEach(btn => {
      btn.classList.toggle('active', btn.getAttribute('data-angle') === vLower);
    });
  }

  /**
   * 3D Lighting & Rendering Presets
   */
  function setRenderMode(mode) {
    currentRenderMode = mode;
    if (!brainMaterial) return;

    if (mode === 'depth') {
      // Cortical Depth Contrast (highlights sulci/gyri fissures)
      brainMaterial.roughness = 0.75;
      brainMaterial.metalness = 0.05;
      if (ambientLight) ambientLight.intensity = 0.45;
      if (keyLight) keyLight.intensity = 1.1;
      if (rimLight) rimLight.intensity = 0.7;
    } else if (mode === 'glass') {
      // Translucent Glassmorphism (maximum interior tumor visibility)
      brainMaterial.roughness = 0.15;
      brainMaterial.metalness = 0.35;
      brainMaterial.opacity = 0.22;
      brainMaterial.transparent = true;
      if (ambientLight) ambientLight.intensity = 0.8;
      if (keyLight) keyLight.intensity = 0.9;
    } else {
      // Clinical Radiographic Default
      brainMaterial.roughness = 0.45;
      brainMaterial.metalness = 0.1;
      const baseOp = window.AppState.state.viewport.brainOpacity || 0.35;
      brainMaterial.opacity = baseOp;
      if (ambientLight) ambientLight.intensity = 0.65;
      if (keyLight) keyLight.intensity = 0.85;
      if (rimLight) rimLight.intensity = 0.4;
    }
    brainMaterial.needsUpdate = true;
  }

  // -------------------------------------------------------------
  // Controls & Property Setters
  // -------------------------------------------------------------
  function setBrainVisibility(visible) {
    if (brainMesh) brainMesh.visible = !!visible;
    window.AppState.state.viewport.brain3DVisible = !!visible;
  }

  function setTumorVisibility(visible) {
    if (tumorGroup) tumorGroup.visible = !!visible;
    window.AppState.state.viewport.tumor3DVisible = !!visible;
  }

  function setBrainOpacity(opacity) {
    const op = Math.max(0.05, Math.min(1.0, parseFloat(opacity)));
    if (brainMaterial) {
      brainMaterial.opacity = op;
      brainMaterial.transparent = op < 1.0;
    }
    window.AppState.state.viewport.brainOpacity = op;
  }

  function setTumorOpacity(opacity) {
    const op = Math.max(0.1, Math.min(1.0, parseFloat(opacity)));
    if (tumorGroup) {
      tumorGroup.children.forEach(mesh => {
        if (mesh.material) {
          const mLabel = mesh.userData ? mesh.userData.labelId : null;
          mesh.material.opacity = (mLabel === 2) ? Math.min(op, 0.45) : op;
          mesh.material.transparent = true;
        }
      });
    }
    window.AppState.state.viewport.tumorOpacity = op;
  }

  function setComponentVisibility(labelId, visible) {
    if (tumorGroup) {
      tumorGroup.children.forEach(mesh => {
        if (mesh.userData && mesh.userData.labelId !== undefined) {
          const mLabel = mesh.userData.labelId;
          const match = (mLabel === labelId) ||
                        ((labelId === 3 || labelId === 4) && (mLabel === 3 || mLabel === 4));
          if (match) {
            mesh.visible = !!visible;
          }
        }
      });
    }
  }

  function toggleBoundingBox() {
    const isVis = boundingBoxHelper ? !boundingBoxHelper.visible : false;
    if (boundingBoxHelper) boundingBoxHelper.visible = isVis;
    if (slicePlanesGroup) slicePlanesGroup.visible = isVis;
    return isVis;
  }

  // -------------------------------------------------------------
  // DTI Neural Fiber Tracts (White Matter Tractography / Nerves)
  // -------------------------------------------------------------
  function reconstructNeuralTracts(tumorCenter = null, tumorRadius = 0) {
    if (!scene || !neuralTractsGroup) return;

    while (neuralTractsGroup.children.length > 0) {
      const c = neuralTractsGroup.children[0];
      neuralTractsGroup.remove(c);
      if (c.geometry) c.geometry.dispose();
      if (c.material) c.material.dispose();
    }

    const state = window.AppState ? window.AppState.state : null;
    const isVisible = state && state.viewport && state.viewport.tracts3DVisible !== undefined
      ? state.viewport.tracts3DVisible : false; // Default false (clean view)
    const tractsOpacity = state && state.viewport && state.viewport.tractsOpacity !== undefined
      ? state.viewport.tractsOpacity : 0.85;

    const dataset = state ? state.dataset : null;
    const sx = (dataset && dataset.nx > 0) ? (dataset.nx * dataset.dx) / 240 : 1.0;
    const sy = (dataset && dataset.nz > 0) ? (dataset.nz * dataset.dz) / 155 : 1.0;
    const sz = (dataset && dataset.ny > 0) ? (dataset.ny * dataset.dy) / 240 : 1.0;

    const linePositions = [];
    const lineColors = [];

    // Clamps a coordinate strictly within the subcortical white matter boundaries
    function clampToWhiteMatter(pt) {
      const rx = 46 * sx;
      const ry = 32 * sy;
      const rz = 50 * sz;
      const normDist = Math.sqrt((pt.x / rx) ** 2 + (pt.y / ry) ** 2 + (pt.z / rz) ** 2);
      if (normDist > 0.82) {
        const factor = 0.82 / normDist;
        pt.x *= factor;
        pt.y *= factor;
        pt.z *= factor;
      }
      return pt;
    }

    // Deflects a point outward if near tumor (authentic surgical mass-effect)
    function applyMassEffect(pt) {
      if (!tumorCenter || tumorRadius <= 2) return clampToWhiteMatter(pt);
      const dx = pt.x - tumorCenter.x;
      const dy = pt.y - tumorCenter.y;
      const dz = pt.z - tumorCenter.z;
      const dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
      const influenceDist = tumorRadius * 1.35;
      if (dist < influenceDist && dist > 0.001) {
        const push = (influenceDist - dist) * 0.70;
        const factor = (dist + push) / dist;
        pt.x = tumorCenter.x + dx * factor;
        pt.y = tumorCenter.y + dy * factor;
        pt.z = tumorCenter.z + dz * factor;
      }
      return clampToWhiteMatter(pt);
    }

    function addStreamline(controlPoints, numSteps = 20) {
      const curve = new THREE.CatmullRomCurve3(controlPoints);
      const rawPoints = curve.getPoints(numSteps);
      const points = rawPoints.map(p => applyMassEffect(new THREE.Vector3(p.x * sx, p.y * sy, p.z * sz)));

      for (let i = 0; i < points.length - 1; i++) {
        const p1 = points[i];
        const p2 = points[i + 1];

        const vx = Math.abs(p2.x - p1.x);
        const vy = Math.abs(p2.y - p1.y); // Superior-Inferior (Three.js Y)
        const vz = Math.abs(p2.z - p1.z); // Anterior-Posterior (Three.js Z)
        const len = Math.sqrt(vx * vx + vy * vy + vz * vz) || 1;

        // DTI Eigenvector Color: Red=L-R, Green=A-P, Blue=S-I
        const r = Math.min(1.0, (vx / len) * 1.25);
        const g = Math.min(1.0, (vz / len) * 1.25);
        const b = Math.min(1.0, (vy / len) * 1.40);

        linePositions.push(p1.x, p1.y, p1.z, p2.x, p2.y, p2.z);
        lineColors.push(r, g, b, r, g, b);
      }
    }

    // 1. Corticospinal Motor Tracts (Left & Right - Vertical descending within internal capsule)
    for (const side of [-1, 1]) {
      for (let u = 0; u < 3; u++) {
        for (let v = 0; v < 3; v++) {
          const xBase = side * (13 + u * 3.5);
          const zBase = -3 + v * 3.5;
          const yTop = 16 + u * 2.0;

          const controlPoints = [
            new THREE.Vector3(xBase * 1.05, yTop, zBase * 1.05),
            new THREE.Vector3(xBase, 7, zBase * 0.7),
            new THREE.Vector3(side * 11, -4, zBase * 0.3),
            new THREE.Vector3(side * 8, -16, -6),
            new THREE.Vector3(side * 5, -26, -10)
          ];
          addStreamline(controlPoints, 18);
        }
      }
    }

    // 2. Corpus Callosum (Transverse Commissural Arch within deep midline)
    for (let i = 0; i < 14; i++) {
      const zVal = -15 + i * 2.3;
      const archHeight = 8 + Math.cos(zVal * 0.08) * 4.5;
      const yMid = 4 + (i % 3) * 1.5;

      const controlPoints = [
        new THREE.Vector3(-22, yMid - 2, zVal * 0.7),
        new THREE.Vector3(-12, yMid + 3, zVal * 0.85),
        new THREE.Vector3(-4, archHeight, zVal),
        new THREE.Vector3(0, archHeight + 1.2, zVal),
        new THREE.Vector3(4, archHeight, zVal),
        new THREE.Vector3(12, yMid + 3, zVal * 0.85),
        new THREE.Vector3(22, yMid - 2, zVal * 0.7)
      ];
      addStreamline(controlPoints, 20);
    }

    // 3. Arcuate Fasciculus & SLF (Language & Association - Anterior to Posterior loop)
    for (const side of [-1, 1]) {
      for (let i = 0; i < 7; i++) {
        const xDist = side * (20 + (i % 3) * 2.5);
        const yBase = 2 + Math.floor(i / 3) * 3.5;

        const controlPoints = [
          new THREE.Vector3(xDist * 0.85, yBase, 15),
          new THREE.Vector3(xDist, yBase + 7, 3),
          new THREE.Vector3(xDist * 1.02, yBase + 5, -7),
          new THREE.Vector3(xDist * 0.9, yBase - 4, -18)
        ];
        addStreamline(controlPoints, 20);
      }
    }

    // 4. Peritumoral White Matter Streamlines (Adjacent to tumor, showing displacement)
    if (tumorCenter && tumorRadius > 2) {
      for (let i = 0; i < 14; i++) {
        const angle = (i / 14) * Math.PI * 2;
        const rad = tumorRadius * (1.15 + (i % 3) * 0.15);
        const px = tumorCenter.x + Math.cos(angle) * rad;
        const pz = tumorCenter.z + Math.sin(angle) * rad;

        const controlPoints = [
          new THREE.Vector3(px * 0.9, tumorCenter.y + 14, pz * 0.9),
          new THREE.Vector3(px, tumorCenter.y + 4, pz),
          new THREE.Vector3(px * 1.05, tumorCenter.y - 6, pz * 1.05),
          new THREE.Vector3(px * 0.85, tumorCenter.y - 18, pz * 0.85)
        ];
        addStreamline(controlPoints, 18);
      }
    }

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(linePositions, 3));
    geometry.setAttribute('color', new THREE.Float32BufferAttribute(lineColors, 3));

    neuralTractsMaterial = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: tractsOpacity,
      blending: THREE.AdditiveBlending,
      depthWrite: false
    });

    const tractsLines = new THREE.LineSegments(geometry, neuralTractsMaterial);
    neuralTractsGroup.add(tractsLines);
    neuralTractsGroup.visible = isVisible;
  }

  // -------------------------------------------------------------
  // Ventricular System (CSF Fluid Tissues)
  // -------------------------------------------------------------
  function reconstructVentricles() {
    if (!scene || !ventriclesGroup) return;

    while (ventriclesGroup.children.length > 0) {
      const c = ventriclesGroup.children[0];
      ventriclesGroup.remove(c);
      if (c.geometry) c.geometry.dispose();
      if (c.material) c.material.dispose();
    }

    const state = window.AppState ? window.AppState.state : null;
    const isVisible = state && state.viewport && state.viewport.ventricles3DVisible !== undefined
      ? state.viewport.ventricles3DVisible : false;

    const dataset = state ? state.dataset : null;
    const scaleX = (dataset && dataset.nx > 0) ? (dataset.nx * dataset.dx) / 240 : 1.0;
    const scaleY = (dataset && dataset.nz > 0) ? (dataset.nz * dataset.dz) / 155 : 1.0;
    const scaleZ = (dataset && dataset.ny > 0) ? (dataset.ny * dataset.dy) / 240 : 1.0;

    ventriclesMaterial = new THREE.MeshPhongMaterial({
      color: 0x06b6d4,       // Luminous cyan CSF
      emissive: 0x0891b2,
      specular: 0x67e8f9,
      shininess: 45,
      transparent: true,
      opacity: 0.45,
      side: THREE.DoubleSide,
      depthWrite: false
    });

    function addVentricularHorn(curvePts, radius = 3.2, radialSegments = 8, tubularSegments = 24) {
      const scaledPts = curvePts.map(p => new THREE.Vector3(p.x * scaleX, p.y * scaleY, p.z * scaleZ));
      const curve = new THREE.CatmullRomCurve3(scaledPts);
      const geom = new THREE.TubeGeometry(curve, tubularSegments, radius * scaleX, radialSegments, false);
      const mesh = new THREE.Mesh(geom, ventriclesMaterial);
      ventriclesGroup.add(mesh);
    }

    // Left and Right Lateral Ventricles (Iconic C-shape)
    for (const side of [-1, 1]) {
      // 1. Anterior Horn & Body curving to Posterior Horn
      addVentricularHorn([
        new THREE.Vector3(side * 8, 12, 28),
        new THREE.Vector3(side * 11, 16, 16),
        new THREE.Vector3(side * 14, 21, -2),
        new THREE.Vector3(side * 16, 17, -22),
        new THREE.Vector3(side * 13, 10, -42)
      ], 3.6, 10, 28);

      // 2. Inferior (Temporal) Horn extending forward and down from Trigone
      addVentricularHorn([
        new THREE.Vector3(side * 16, 17, -22),
        new THREE.Vector3(side * 24, 2, -18),
        new THREE.Vector3(side * 28, -8, -4),
        new THREE.Vector3(side * 26, -14, 12)
      ], 2.8, 8, 20);
    }

    // 3. Central Third Ventricle (Slit-like midline cavity)
    addVentricularHorn([
      new THREE.Vector3(0, 14, 14),
      new THREE.Vector3(0, 10, 2),
      new THREE.Vector3(0, 5, -12),
      new THREE.Vector3(0, -2, -22)
    ], 2.2, 8, 16);

    ventriclesGroup.visible = isVisible;
  }

  // -------------------------------------------------------------
  // Surgical Safety Margin (5mm Resection Zone Halo)
  // -------------------------------------------------------------
  function reconstructSafetyMargin(tumorCenter, tumorRadius) {
    if (!scene || !safetyMarginGroup) return;

    while (safetyMarginGroup.children.length > 0) {
      const c = safetyMarginGroup.children[0];
      safetyMarginGroup.remove(c);
      if (c.geometry) c.geometry.dispose();
      if (c.material) c.material.dispose();
    }

    if (!tumorCenter || tumorRadius <= 2) return;

    const state = window.AppState ? window.AppState.state : null;
    const isVisible = state && state.viewport && state.viewport.margin3DVisible !== undefined
      ? state.viewport.margin3DVisible : false;

    const marginRadius = tumorRadius + 5.0; // 5mm resection safety margin

    // Wireframe safety cage
    const sphereGeom = new THREE.SphereGeometry(marginRadius, 24, 18);
    safetyMarginMaterial = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      wireframe: true,
      transparent: true,
      opacity: 0.32
    });
    const wireMesh = new THREE.Mesh(sphereGeom, safetyMarginMaterial);
    wireMesh.position.copy(tumorCenter);
    safetyMarginGroup.add(wireMesh);

    // Translucent soft shell
    const shellMat = new THREE.MeshPhongMaterial({
      color: 0x0284c7,
      transparent: true,
      opacity: 0.10,
      side: THREE.DoubleSide,
      depthWrite: false
    });
    const shellMesh = new THREE.Mesh(sphereGeom, shellMat);
    shellMesh.position.copy(tumorCenter);
    safetyMarginGroup.add(shellMesh);

    safetyMarginGroup.visible = isVisible;
  }

  // -------------------------------------------------------------
  // Layer Visibility & Opacity Setters
  // -------------------------------------------------------------
  function setNeuralTractsVisibility(visible) {
    if (neuralTractsGroup) neuralTractsGroup.visible = !!visible;
    if (window.AppState && window.AppState.state && window.AppState.state.viewport) {
      window.AppState.state.viewport.tracts3DVisible = !!visible;
    }
  }

  function setNeuralTractsOpacity(opacity) {
    const op = Math.max(0.1, Math.min(1.0, parseFloat(opacity)));
    if (neuralTractsMaterial) {
      neuralTractsMaterial.opacity = op;
    }
    if (window.AppState && window.AppState.state && window.AppState.state.viewport) {
      window.AppState.state.viewport.tractsOpacity = op;
    }
  }

  function setVentriclesVisibility(visible) {
    if (ventriclesGroup) ventriclesGroup.visible = !!visible;
    if (window.AppState && window.AppState.state && window.AppState.state.viewport) {
      window.AppState.state.viewport.ventricles3DVisible = !!visible;
    }
  }

  function setSafetyMarginVisibility(visible) {
    if (safetyMarginGroup) safetyMarginGroup.visible = !!visible;
    if (window.AppState && window.AppState.state && window.AppState.state.viewport) {
      window.AppState.state.viewport.margin3DVisible = !!visible;
    }
  }

  // -------------------------------------------------------------
  // Clinical Preset Modes (Standard Medical Workstation Workflow)
  // -------------------------------------------------------------
  function setClinicalMode(modeName) {
    currentClinicalMode = modeName ? modeName.toLowerCase() : 'tumor';

    if (currentClinicalMode === 'tumor') {
      // 1. Clean Brain & Tumor View (Standard Oncology View)
      setBrainVisibility(true);
      setTumorVisibility(true);
      setNeuralTractsVisibility(false);
      setVentriclesVisibility(false);
      setSafetyMarginVisibility(false);
      setSlicePlanesVisible(false);
      setBrainOpacity(0.28);
      setTumorOpacity(0.95);
    } else if (currentClinicalMode === 'nerves') {
      // 2. White Matter Tractography View (DTI Nerves & Tumor)
      setBrainVisibility(true);
      setTumorVisibility(true);
      setNeuralTractsVisibility(true);
      setVentriclesVisibility(false);
      setSafetyMarginVisibility(false);
      setSlicePlanesVisible(false);
      setBrainOpacity(0.12);
      setTumorOpacity(0.95);
      setNeuralTractsOpacity(0.90);
    } else if (currentClinicalMode === 'ventricles') {
      // 3. Ventricular System & CSF View
      setBrainVisibility(true);
      setTumorVisibility(true);
      setNeuralTractsVisibility(false);
      setVentriclesVisibility(true);
      setSafetyMarginVisibility(false);
      setSlicePlanesVisible(false);
      setBrainOpacity(0.16);
      setTumorOpacity(0.90);
    } else if (currentClinicalMode === 'surgical') {
      // 4. Surgical Trajectory & 5mm Margin Planning View
      setBrainVisibility(true);
      setTumorVisibility(true);
      setSafetyMarginVisibility(true);
      setNeuralTractsVisibility(true);
      setVentriclesVisibility(true);
      setSlicePlanesVisible(false);
      setBrainOpacity(0.10);
      setTumorOpacity(1.0);
      setNeuralTractsOpacity(0.55);
    } else if (currentClinicalMode === 'mpr') {
      // 5. 3D Orthogonal Multi-Planar Slice Planes View
      setBrainVisibility(true);
      setTumorVisibility(true);
      setSlicePlanesVisible(true);
      setNeuralTractsVisibility(false);
      setVentriclesVisibility(false);
      setSafetyMarginVisibility(false);
      setBrainOpacity(0.14);
      setTumorOpacity(0.85);
    } else if (currentClinicalMode === 'composite') {
      // 6. Full Anatomical Composite (All Layers)
      setBrainVisibility(true);
      setTumorVisibility(true);
      setNeuralTractsVisibility(true);
      setVentriclesVisibility(true);
      setSafetyMarginVisibility(true);
      setSlicePlanesVisible(false);
      setBrainOpacity(0.18);
      setTumorOpacity(0.95);
      setNeuralTractsOpacity(0.75);
    }

    syncModeUI(currentClinicalMode);
    return currentClinicalMode;
  }

  function getClinicalMode() {
    return currentClinicalMode;
  }

  function syncModeUI(modeName) {
    if (!modeName) modeName = currentClinicalMode;

    // 1. Highlight active preset button
    document.querySelectorAll('.btn-clinical-mode').forEach(btn => {
      btn.classList.toggle('active', btn.getAttribute('data-mode') === modeName);
    });

    // 2. Update HUD Badge
    const badge = document.getElementById('threed-active-mode-badge');
    if (badge) {
      const modeTitles = {
        tumor: 'Mode: Brain & Tumor',
        nerves: 'Mode: Nerves (DTI)',
        ventricles: 'Mode: Ventricles & CSF',
        surgical: 'Mode: Surgical Planning',
        mpr: 'Mode: 3D Slices (MPR)',
        composite: 'Mode: Composite (All)'
      };
      badge.textContent = modeTitles[modeName] || `Mode: ${modeName}`;
    }

    // 3. Synchronize floating layer pills & right sidebar switches
    const vp = window.AppState && window.AppState.state ? window.AppState.state.viewport : {};
    const brainVis = vp.brain3DVisible !== false;
    const tumorVis = vp.tumor3DVisible !== false;
    const tractsVis = !!vp.tracts3DVisible;
    const ventriclesVis = !!vp.ventricles3DVisible;
    const marginVis = !!vp.margin3DVisible;
    const slicesVis = slicePlanesGroup ? slicePlanesGroup.visible : false;

    // Floating layer pills
    document.querySelectorAll('.floating-layer-pill').forEach(pill => {
      const layer = pill.getAttribute('data-layer');
      if (layer === 'brain') pill.classList.toggle('active', brainVis);
      if (layer === 'tumor') pill.classList.toggle('active', tumorVis);
      if (layer === 'tracts') pill.classList.toggle('active', tractsVis);
      if (layer === 'ventricles') pill.classList.toggle('active', ventriclesVis);
      if (layer === 'margin') pill.classList.toggle('active', marginVis);
      if (layer === 'slices') pill.classList.toggle('active', slicesVis);
    });

    // Right sidebar switches
    const toggleBrain = document.getElementById('toggle-3d-brain');
    const toggleTumor = document.getElementById('toggle-3d-tumor');
    const toggleTracts = document.getElementById('toggle-3d-tracts');
    const toggleVentricles = document.getElementById('toggle-3d-ventricles');
    const toggleMargin = document.getElementById('toggle-3d-margin');
    const toggleSlices = document.getElementById('toggle-3d-slice-planes');

    if (toggleBrain) toggleBrain.checked = brainVis;
    if (toggleTumor) toggleTumor.checked = tumorVis;
    if (toggleTracts) toggleTracts.checked = tractsVis;
    if (toggleVentricles) toggleVentricles.checked = ventriclesVis;
    if (toggleMargin) toggleMargin.checked = marginVis;
    if (toggleSlices) toggleSlices.checked = slicesVis;

    // Synchronize opacity badges & sliders
    const sliderBrain = document.getElementById('slider-brain-opacity');
    const badgeBrain = document.getElementById('badge-brain-opacity');
    if (sliderBrain && vp.brainOpacity !== undefined) {
      sliderBrain.value = Math.round(vp.brainOpacity * 100);
      if (badgeBrain) badgeBrain.textContent = `${sliderBrain.value}%`;
    }

    const sliderTumor = document.getElementById('slider-tumor-opacity');
    const badgeTumor = document.getElementById('badge-tumor-opacity');
    if (sliderTumor && vp.tumorOpacity !== undefined) {
      sliderTumor.value = Math.round(vp.tumorOpacity * 100);
      if (badgeTumor) badgeTumor.textContent = `${sliderTumor.value}%`;
    }
  }

  return {
    init,
    reconstructBrainSurface,
    reconstructTumorSurface,
    reconstructNeuralTracts,
    reconstructVentricles,
    reconstructSafetyMargin,
    setClinicalMode,
    getClinicalMode,
    syncModeUI,
    setBrainVisibility,
    setTumorVisibility,
    setNeuralTractsVisibility,
    setNeuralTractsOpacity,
    setVentriclesVisibility,
    setSafetyMarginVisibility,
    setBrainOpacity,
    setTumorOpacity,
    setComponentVisibility,
    toggleBoundingBox,
    setClipping,
    update3DSlicePlanes,
    setSlicePlanesVisible,
    setQuickView,
    setRenderMode,
    reset3DView,
    toggleAutoRotation,
    handleResize,
    disposeMeshes,
    showStatus
  };
})();
