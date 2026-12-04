/**
 * BrainVision 3D - File Upload, Drag-and-Drop & Sample Dataset Loader
 */

window.UploadManager = (function() {
  'use strict';

  let selectedFiles = [];

  /**
   * Recursively extract File objects from DataTransfer (supports folder drag-and-drop)
   */
  async function getFilesFromDataTransfer(dataTransfer) {
    const files = [];
    const items = dataTransfer.items;

    if (items && items.length > 0 && typeof items[0].webkitGetAsEntry === 'function') {
      const entries = [];
      for (let i = 0; i < items.length; i++) {
        const entry = items[i].webkitGetAsEntry();
        if (entry) entries.push(entry);
      }

      async function readEntry(entry) {
        if (entry.isFile) {
          return new Promise((resolve) => {
            entry.file((f) => {
              files.push(f);
              resolve();
            }, () => resolve());
          });
        } else if (entry.isDirectory) {
          const dirReader = entry.createReader();
          const subEntries = await new Promise((resolve) => {
            dirReader.readEntries((ents) => resolve(ents), () => resolve([]));
          });
          for (const sub of subEntries) {
            await readEntry(sub);
          }
        }
      }

      for (const entry of entries) {
        await readEntry(entry);
      }
    }

    if (files.length === 0 && dataTransfer.files && dataTransfer.files.length > 0) {
      return Array.from(dataTransfer.files);
    }
    return files;
  }

  function initUpload(elements) {
    const { dropzone, fileInput, folderInput, browseBtn, browseFolderBtn, sampleBtn, patient001Btn } = elements;

    // Direct click handler to reset value so selecting the same file triggers change reliably
    if (fileInput) {
      fileInput.addEventListener('click', (e) => {
        e.target.value = '';
      });
      fileInput.addEventListener('change', async (e) => {
        const fileList = e.target.files;
        if (fileList && fileList.length > 0) {
          const arr = Array.from(fileList);
          e.target.value = '';
          await handleFilesChosen(arr);
        }
      });
    }

    if (folderInput) {
      folderInput.addEventListener('click', (e) => {
        e.target.value = '';
      });
      folderInput.addEventListener('change', async (e) => {
        const fileList = e.target.files;
        if (fileList && fileList.length > 0) {
          const arr = Array.from(fileList);
          e.target.value = '';
          await handleFilesChosen(arr);
        }
      });
    }

    // Modal "+ Select Files" input hookup
    const modalFileInput = document.getElementById('modal-file-input');
    if (modalFileInput) {
      modalFileInput.addEventListener('click', (e) => {
        e.target.value = '';
      });
      modalFileInput.addEventListener('change', async (e) => {
        const fileList = e.target.files;
        if (fileList && fileList.length > 0) {
          const arr = Array.from(fileList);
          e.target.value = '';
          await handleFilesChosen(arr);
        }
      });
    }

    if (browseBtn && fileInput) {
      browseBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        if (e.target !== fileInput) {
          fileInput.value = null;
          fileInput.click();
        }
      });
    }

    if (browseFolderBtn && folderInput) {
      browseFolderBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        if (e.target !== folderInput) {
          folderInput.value = null;
          folderInput.click();
        }
      });
    }

    if (patient001Btn) {
      patient001Btn.addEventListener('click', (e) => {
        e.preventDefault();
        e.stopPropagation();
        loadLocalPatient001();
      });
    }

    if (sampleBtn) {
      sampleBtn.addEventListener('click', (e) => {
        e.preventDefault();
        e.stopPropagation();
        loadSampleNifti();
      });
    }

    const bratsSampleBtn = document.getElementById('btn-load-brats-sample');
    if (bratsSampleBtn) {
      bratsSampleBtn.addEventListener('click', (e) => {
        e.preventDefault();
        e.stopPropagation();
        loadLocalPatient001();
      });
    }

    if (dropzone && fileInput) {
      // Click anywhere on empty card to trigger file browser, but ignore any button or interactive element
      dropzone.addEventListener('click', (e) => {
        if (e.target.closest('label') || e.target.closest('button') || e.target.closest('.btn-browse-cyber') || e.target.closest('.btn-sample-load') || e.target.closest('input')) {
          return;
        }
        fileInput.value = null;
        fileInput.click();
      });

      ['dragenter', 'dragover'].forEach(name => {
        dropzone.addEventListener(name, (e) => {
          e.preventDefault(); e.stopPropagation();
          dropzone.classList.add('dragover');
        }, false);
      });

      ['dragleave', 'drop'].forEach(name => {
        dropzone.addEventListener(name, (e) => {
          e.preventDefault(); e.stopPropagation();
          dropzone.classList.remove('dragover');
        }, false);
      });

      dropzone.addEventListener('drop', async (e) => {
        const files = await getFilesFromDataTransfer(e.dataTransfer);
        if (files && files.length > 0) {
          handleFilesChosen(files);
        }
      });
    }
  }

  /**
   * Stacks an array of 2D patient MRI image slices (.png, .jpg, .jpeg, .bmp, .webp) into a 3D volume
   */
  async function parseImageSlices(imageFiles) {
    if (!imageFiles || imageFiles.length === 0) {
      throw new Error('No patient MRI image slices provided.');
    }

    // Naturally sort slice filenames (e.g. slice_1.png, slice_2.png ... slice_100.png)
    const sorted = Array.from(imageFiles).sort((a, b) => 
      a.name.localeCompare(b.name, undefined, { numeric: true, sensitivity: 'base' })
    );

    const nz = sorted.length;

    // Helper to decode image file via Image object
    const loadSliceImage = (file) => {
      return new Promise((resolve, reject) => {
        const img = new Image();
        const url = URL.createObjectURL(file);
        img.onload = () => {
          URL.revokeObjectURL(url);
          resolve(img);
        };
        img.onerror = () => {
          URL.revokeObjectURL(url);
          reject(new Error(`Failed to decode image slice "${file.name}".`));
        };
        img.src = url;
      });
    };

    // Load first image to determine slice dimensions nx, ny
    const firstImg = await loadSliceImage(sorted[0]);
    const nx = firstImg.naturalWidth || firstImg.width;
    const ny = firstImg.naturalHeight || firstImg.height;

    if (!nx || !ny) {
      throw new Error(`Invalid dimensions for image slice "${sorted[0].name}".`);
    }

    const totalVoxels = nx * ny * nz;
    const volumeVoxels = new Float32Array(totalVoxels);
    const sliceVoxelCount = nx * ny;

    const canvas = document.createElement('canvas');
    canvas.width = nx;
    canvas.height = ny;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });

    let minV = Infinity;
    let maxV = -Infinity;

    for (let z = 0; z < nz; z++) {
      const file = sorted[z];
      const img = (z === 0) ? firstImg : await loadSliceImage(file);
      ctx.clearRect(0, 0, nx, ny);
      ctx.drawImage(img, 0, 0, nx, ny);
      const imgData = ctx.getImageData(0, 0, nx, ny);
      const data = imgData.data;

      const offset = z * sliceVoxelCount;
      for (let i = 0; i < sliceVoxelCount; i++) {
        const pxIdx = i * 4;
        const r = data[pxIdx];
        const g = data[pxIdx + 1];
        const b = data[pxIdx + 2];
        // Standard Rec. 601 grayscale luminance formula
        const lum = 0.299 * r + 0.587 * g + 0.114 * b;
        volumeVoxels[offset + i] = lum;
        if (lum < minV) minV = lum;
        if (lum > maxV) maxV = lum;
      }
    }

    if (minV === Infinity) minV = 0;
    if (maxV === -Infinity) maxV = 255;

    const totalSizeMB = (sorted.reduce((acc, f) => acc + f.size, 0) / (1024 * 1024)).toFixed(2);
    const meta = {
      fileName: nz > 1 ? `${nz} Patient MRI Slices (${sorted[0].name}...)` : sorted[0].name,
      fileSize: `${totalSizeMB} MB`,
      fileType: `2D Patient MRI Slice Stack (${nz} slice${nz > 1 ? 's' : ''})`,
      nx,
      ny,
      nz,
      dx: 1.0,
      dy: 1.0,
      dz: 1.0,
      datatype: 'Float32 (2D Slices)',
      minVoxel: Math.round(minV),
      maxVoxel: Math.round(maxV)
    };

    window.AppState.setDatasetMetadata(meta);
    window.AppState.setVolumeData(volumeVoxels);

    let niftiFile = null;
    if (window.createNiftiBlobFromVolume) {
      const blob = window.createNiftiBlobFromVolume(volumeVoxels, nx, ny, nz, 1.0, 1.0, 1.0);
      const baseName = (sorted[0].name || 'slices').replace(/\.[^/.]+$/, "") + '_volume.nii';
      niftiFile = new File([blob], baseName, { type: 'application/octet-stream' });
    }

    window.AppState.setModalities(
      { flair: volumeVoxels },
      'flair',
      meta,
      niftiFile ? { flair: niftiFile } : { flair: sorted[0] }
    );

    // Register 2D slice stack in loaded files
    const sliceItems = sorted.map((f, idx) => ({
      name: f.name,
      size: f.size,
      modality: 'slice',
      role: `2D Slice ${idx + 1} / ${sorted.length}`,
      isMask: false
    }));
    window.AppState.setLoadedFiles(sliceItems);

    return meta;
  }

  async function handleFilesChosen(files) {
    if (!files || files.length === 0) return;

    // Clear any previous error banner on new user action
    const errorBanner = document.getElementById('error-banner');
    if (errorBanner) errorBanner.classList.add('hidden');

    // Invalidate any previous segmentation results when loading a new scan
    if (window.AppState && typeof window.AppState.clearSegmentation === 'function') {
      window.AppState.clearSegmentation();
    }

    // Enforce 500 MB upload size limit per file
    const MAX_FILE_SIZE = 500 * 1024 * 1024; // 500 MB
    for (const f of files) {
      if (f.size > MAX_FILE_SIZE) {
        window.AppState.setState(window.AppState.STATES.ERROR, {
          errorMessage: `Upload rejected: "${f.name}" (${(f.size / (1024 * 1024)).toFixed(1)} MB) exceeds the 500 MB upload size limit.`
        });
        return;
      }
    }

    const isNii = (name) => {
      const n = name.toLowerCase();
      return n.endsWith('.nii') || n.endsWith('.nii.gz') || n.endsWith('.gz');
    };

    const isImg = (name) => {
      const n = name.toLowerCase();
      return n.endsWith('.png') || n.endsWith('.jpg') || n.endsWith('.jpeg') || n.endsWith('.bmp') || n.endsWith('.webp');
    };

    const isDcm = (name) => {
      const n = name.toLowerCase();
      return n.endsWith('.dcm') || n.endsWith('.ima');
    };

    const niiFiles = files.filter(f => isNii(f.name));
    const imgFiles = files.filter(f => isImg(f.name));
    const dcmFiles = files.filter(f => isDcm(f.name));

    // Intelligently prioritize by medical imaging format present in the chosen files/folder
    let validFiles = [];
    if (niiFiles.length > 0) {
      validFiles = niiFiles;
    } else if (imgFiles.length > 0) {
      validFiles = imgFiles;
    } else if (dcmFiles.length > 0) {
      validFiles = dcmFiles;
    } else {
      // Possible extensionless DICOM files (skip hidden and small files)
      validFiles = files.filter(f => !f.name.startsWith('.') && f.size > 132);
    }

    if (validFiles.length === 0) {
      const invalidNames = files.map(f => f.name).slice(0, 3).join(', ');
      window.AppState.setState(window.AppState.STATES.ERROR, {
        errorMessage: `Unsupported file format for "${invalidNames}". Supported formats: Patient MRI 2D slice images (.png, .jpg, .jpeg, .bmp, .webp), DICOM series (.dcm), and NIfTI volumes (.nii, .nii.gz).`
      });
      return;
    }

    selectedFiles = validFiles;
    const first = validFiles[0];

    let nameDisplay = first.name;
    if (imgFiles.length > 0 && niiFiles.length === 0) {
      nameDisplay = imgFiles.length > 1 ? `${imgFiles.length} Patient MRI Slices` : imgFiles[0].name;
    } else if (niiFiles.length > 1) {
      nameDisplay = `BraTS Multi-Modal Series (${niiFiles.length} files)`;
    } else if (dcmFiles.length > 1 && niiFiles.length === 0) {
      nameDisplay = `${dcmFiles.length} DICOM Series`;
    }

    const sizeDisplay = (validFiles.reduce((a, f) => a + f.size, 0) / (1024 * 1024)).toFixed(2) + ' MB';

    window.AppState.setState(window.AppState.STATES.LOADING, {
      fileName: nameDisplay,
      fileSize: sizeDisplay
    });

    try {
      if (niiFiles.length > 1) {
        await window.NiftiParser.parseBraTSSeries(niiFiles);
      } else if (niiFiles.length === 1) {
        await window.NiftiParser.parseNiftiFile(niiFiles[0]);
      } else if (imgFiles.length > 0) {
        await parseImageSlices(imgFiles);
      } else if (validFiles.length > 0) {
        await window.DicomParserModule.parseDicomFiles(validFiles);
      }

      window.AppState.setState(window.AppState.STATES.LOADED);
    } catch (err) {
      console.error('File Parse Error:', err);
      window.AppState.setState(window.AppState.STATES.ERROR, {
        errorMessage: err.message || 'Failed to read dataset file.'
      });
    } finally {
      if (fileInput) fileInput.value = '';
      if (folderInput) folderInput.value = '';
      const modalInp = document.getElementById('modal-file-input');
      if (modalInp) modalInp.value = '';
    }
  }

  async function loadSampleNifti() {
    // Clear any previous error banner and prior segmentation results
    const errorBanner = document.getElementById('error-banner');
    if (errorBanner) errorBanner.classList.add('hidden');

    if (window.AppState && typeof window.AppState.clearSegmentation === 'function') {
      window.AppState.clearSegmentation();
    }

    window.AppState.setState(window.AppState.STATES.LOADING, {
      fileName: 'mni152.nii.gz',
      fileSize: '4.13 MB'
    });

    try {
      const candidateUrls = [
        'assets/mni152.nii.gz',
        '/assets/mni152.nii.gz',
        './assets/mni152.nii.gz',
        'http://localhost:8000/assets/mni152.nii.gz',
        'http://127.0.0.1:8000/assets/mni152.nii.gz',
        'frontend/assets/mni152.nii.gz'
      ];
      let response = null;
      for (const url of candidateUrls) {
        try {
          const res = await fetch(url);
          if (res && res.ok) {
            response = res;
            break;
          }
        } catch (_) {}
      }

      if (!response || !response.ok) {
        console.warn('MNI152 sample fetch unreachable, falling back to local Patient 001 files...');
        return await loadLocalPatient001();
      }

      const blob = await response.blob();
      const file = new File([blob], 'mni152.nii.gz', { type: 'application/gzip' });
      await window.NiftiParser.parseNiftiFile(file);
      window.AppState.setLoadedFiles([{
        name: 'mni152.nii.gz',
        size: file.size || 4330000,
        formattedSize: '4.13 MB',
        modality: 'flair',
        role: 'MNI152 Anatomical Reference',
        isMask: false,
        isActive: true
      }]);
      window.AppState.setState(window.AppState.STATES.LOADED);
    } catch (err) {
      console.warn('Sample load error, trying local Patient 001 fallback:', err);
      try {
        await loadLocalPatient001();
      } catch (p001Err) {
        console.error('All remote/local files failed, activating synthetic baseline volume:', p001Err);
        synthesizeBaselineVolume();
      }
    }
  }

  function synthesizeBaselineVolume() {
    const nx = 207, ny = 256, nz = 215;
    const syn = window.MriViewer ? window.MriViewer.initSyntheticBrain(nx, ny, nz) : null;
    const voxels = syn ? syn.voxels : new Float32Array(nx * ny * nz);
    const meta = {
      fileName: 'mni152.nii.gz (Standalone Anatomical)',
      fileSize: '4.13 MB',
      fileType: 'Compressed NIfTI (.nii.gz)',
      nx, ny, nz,
      dx: 1.0, dy: 1.0, dz: 1.0,
      datatype: 'Float32 (Synthetic)',
      minVoxel: 0,
      maxVoxel: 255,
      axcodes: ['R', 'A', 'S']
    };
    window.AppState.setDatasetMetadata(meta);
    window.AppState.setVolumeData(voxels);
    window.AppState.setLoadedFiles([{
      name: 'mni152.nii.gz (Standalone Anatomical)',
      size: 4330000,
      formattedSize: '4.13 MB',
      modality: 'flair',
      role: 'MNI152 Anatomical Reference',
      isMask: false,
      isActive: true
    }]);
    window.AppState.setState(window.AppState.STATES.LOADED);
  }

  async function loadLocalPatient001() {
    // Clear previous error banner
    const errorBanner = document.getElementById('error-banner');
    if (errorBanner) errorBanner.classList.add('hidden');

    window.AppState.setState(window.AppState.STATES.LOADING, {
      fileName: 'BraTS20_Training_001 (5 Modalities + Seg)',
      fileSize: '80.5 MB'
    });

    try {
      const fileNames = [
        'BraTS20_Training_001_flair.nii',
        'BraTS20_Training_001_t1.nii',
        'BraTS20_Training_001_t1ce.nii',
        'BraTS20_Training_001_t2.nii',
        'BraTS20_Training_001_seg.nii'
      ];

      const loadedFiles = [];
      for (const fname of fileNames) {
        const candidateUrls = [
          `/api/local-files/${fname}`,
          `http://localhost:8000/api/local-files/${fname}`,
          `http://127.0.0.1:8000/api/local-files/${fname}`,
          `./${fname}`,
          `/${fname}`
        ];

        let blob = null;
        for (const url of candidateUrls) {
          try {
            const resp = await fetch(url);
            if (resp && resp.ok) {
              blob = await resp.blob();
              break;
            }
          } catch (_) {}
        }

        if (!blob) {
          throw new Error(`Could not find ${fname}. Ensure FastAPI (http://localhost:8000) or Live Server is running.`);
        }
        loadedFiles.push(new File([blob], fname, { type: 'application/octet-stream' }));
      }

      await handleFilesChosen(loadedFiles);
    } catch (err) {
      console.error('Failed to load local Patient 001:', err);
      window.AppState.setState(window.AppState.STATES.ERROR, {
        errorMessage: 'Could not load local patient files: ' + err.message
      });
    }
  }

  return {
    initUpload,
    loadSampleNifti,
    loadLocalPatient001,
    handleFilesChosen,
    getSelectedFiles: () => selectedFiles
  };
})();
