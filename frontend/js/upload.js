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
    const { dropzone, fileInput, browseBtn, sampleBtn } = elements;

    if (browseBtn && fileInput) {
      browseBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        fileInput.value = '';
        fileInput.click();
      });
    }

    if (sampleBtn) {
      sampleBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        loadSampleNifti();
      });
    }

    if (dropzone && fileInput) {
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

    if (fileInput) {
      fileInput.addEventListener('change', (e) => {
        const files = Array.from(e.target.files);
        e.target.value = ''; // Reset file input so re-selecting triggers change
        if (files.length > 0) {
          handleFilesChosen(files);
        }
      });
    }
  }

  async function handleFilesChosen(files) {
    if (!files || files.length === 0) return;

    // Clear any previous error banner on new user action
    const errorBanner = document.getElementById('error-banner');
    if (errorBanner) errorBanner.classList.add('hidden');

    // Filter valid medical imaging files (.nii, .nii.gz, .dcm)
    const validFiles = files.filter(f => {
      const n = f.name.toLowerCase();
      return n.endsWith('.nii') || n.endsWith('.nii.gz') || n.endsWith('.dcm');
    });

    if (validFiles.length === 0) {
      const invalidNames = files.map(f => f.name).join(', ');
      window.AppState.setState(window.AppState.STATES.ERROR, {
        errorMessage: `Unsupported file format for "${invalidNames}". Please provide .nii, .nii.gz, or .dcm files.`
      });
      return;
    }

    selectedFiles = validFiles;
    const first = validFiles[0];
    const niiFiles = validFiles.filter(f => {
      const n = f.name.toLowerCase();
      return n.endsWith('.nii') || n.endsWith('.nii.gz');
    });
    const dcmFiles = validFiles.filter(f => f.name.toLowerCase().endsWith('.dcm'));

    const nameDisplay = niiFiles.length > 1
      ? `BraTS Multi-Modal Series (${niiFiles.length} files)`
      : (dcmFiles.length > 1 ? `${dcmFiles.length} DICOM Series` : first.name);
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
      } else if (dcmFiles.length > 0) {
        await window.DicomParserModule.parseDicomFiles(dcmFiles);
      }

      window.AppState.setState(window.AppState.STATES.LOADED);
    } catch (err) {
      console.error('File Parse Error:', err);
      window.AppState.setState(window.AppState.STATES.ERROR, {
        errorMessage: err.message || 'Failed to read dataset file.'
      });
    }
  }

  async function loadSampleNifti() {
    window.AppState.setState(window.AppState.STATES.LOADING, {
      fileName: 'mni152.nii.gz',
      fileSize: '4.13 MB'
    });

    try {
      let response = await fetch('assets/mni152.nii.gz').catch(() => null);
      if (!response || !response.ok) {
        response = await fetch('frontend/assets/mni152.nii.gz').catch(() => null);
      }
      if (!response || !response.ok) {
        response = await fetch('./assets/mni152.nii.gz').catch(() => null);
      }
      if (!response || !response.ok) {
        throw new Error('Sample MNI152 file not found on server.');
      }
      const blob = await response.blob();
      const file = new File([blob], 'mni152.nii.gz', { type: 'application/gzip' });
      await window.NiftiParser.parseNiftiFile(file);
      window.AppState.setState(window.AppState.STATES.LOADED);
    } catch (err) {
      console.warn('Sample load fallback:', err);
      // If fetch fails in file:// protocol, update state to demo mode
      window.AppState.setState(window.AppState.STATES.LOADED);
    }
  }

  return {
    initUpload,
    loadSampleNifti,
    getSelectedFiles: () => selectedFiles
  };
})();
