/**
 * BrainVision 3D - NIfTI Medical Image Parser Module (.nii & .nii.gz)
 * Supports standard anatomical scans and BraTS 2020 Multi-Modal series (T1, T1ce, T2, FLAIR, Seg)
 */

window.NiftiParser = (function() {
  'use strict';

  function detectModalityKey(fileName) {
    const base = fileName.toLowerCase().replace(/(\.nii|\.nii\.gz|\.gz)$/i, '');
    if (/(?:[_\-.]|^)(t1ce|t1-ce|t1_ce|t1c)(?:[_\-.]|$)/i.test(base)) {
      return 't1ce';
    }
    if (/(?:[_\-.]|^)flair(?:[_\-.]|$)/i.test(base)) {
      return 'flair';
    }
    if (/(?:[_\-.]|^)t2(?:[_\-.]|$)/i.test(base)) {
      return 't2';
    }
    if (/(?:[_\-.]|^)t1(?:[_\-.]|$)/i.test(base)) {
      return 't1';
    }
    return null;
  }

  function isSegmentationFile(fileName) {
    const base = fileName.toLowerCase().replace(/(\.nii|\.nii\.gz|\.gz)$/i, '');
    return /(?:[_\-.]|^)(seg|mask|label|truth|groundtruth)(?:[_\-.]|$)/i.test(base);
  }

  /**
   * Low-level helper to decompress & read NIfTI header and voxels from a File object
   */
  async function readNiftiRaw(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = async function(e) {
        try {
          let buffer = e.target.result;
          buffer = await window.nifti.decompressIfNeeded(buffer, file.name);

          if (!window.nifti.isNIFTI(buffer)) {
            return reject(new Error(`Invalid NIfTI signature in '${file.name}'.`));
          }

          const header = window.nifti.readHeader(buffer);
          const voxels = window.nifti.readImage(header, buffer);

          let minV = Infinity, maxV = -Infinity;
          for (let i = 0; i < voxels.length; i++) {
            const v = voxels[i];
            if (v < minV) minV = v;
            if (v > maxV) maxV = v;
          }
          if (minV === Infinity) minV = 0;
          if (maxV === -Infinity) maxV = 255;

          const meta = {
            fileName: file.name,
            fileSize: (file.size / (1024 * 1024)).toFixed(2) + ' MB',
            fileType: file.name.endsWith('.gz') ? 'Compressed NIfTI (.nii.gz)' : 'NIfTI (.nii)',
            nx: header.nx,
            ny: header.ny,
            nz: header.nz,
            dx: parseFloat((header.pixDims[0] || 1.0).toFixed(3)),
            dy: parseFloat((header.pixDims[1] || 1.0).toFixed(3)),
            dz: parseFloat((header.pixDims[2] || 1.0).toFixed(3)),
            datatype: `Float32 (${header.bitsPerVoxel || 32}-bit)`,
            minVoxel: Math.round(minV),
            maxVoxel: Math.round(maxV),
            affine: header.affine,
            axcodes: header.axcodes,
            orientation: header.orientation,
            sclSlope: header.sclSlope,
            sclInter: header.sclInter
          };

          resolve({ header, voxels, meta });
        } catch (err) {
          reject(err);
        }
      };
      reader.onerror = () => reject(new Error(`Failed to read file '${file.name}'.`));
      reader.readAsArrayBuffer(file);
    });
  }

  /**
   * Parse a single NIfTI file (modalities or standalone segmentation)
   */
  async function parseNiftiFile(file) {
    const { voxels, meta } = await readNiftiRaw(file);

    // If file is a segmentation mask
    if (isSegmentationFile(file.name)) {
      const cur = window.AppState.state.dataset;
      const isCurSample = !cur.fileName || 
                          cur.fileName.toLowerCase().includes('mni152') || 
                          cur.fileName.toLowerCase().includes('sample') || 
                          cur.fileName.toLowerCase().includes('demo');

      if (!cur.nx || cur.nx === 0 || isCurSample || meta.nx !== cur.nx || meta.ny !== cur.ny || meta.nz !== cur.nz) {
        window.AppState.setDatasetMetadata(meta);
      }
      const segMask = new Uint8Array(voxels.length);
      for (let i = 0; i < voxels.length; i++) {
        segMask[i] = Math.round(voxels[i]);
      }
      window.AppState.setSegmentationMask(segMask, {
        1: 'Necrotic Core (NCR)',
        2: 'Peritumoral Edema (ED)',
        4: 'Enhancing Tumor (ET)'
      });

      // Add to loaded files list
      const existing = (window.AppState.getLoadedFiles() || []).filter(f => f.name !== file.name);
      existing.push({
        name: file.name,
        size: file.size,
        modality: 'seg',
        role: '3D Tumor Ground Truth Mask',
        isMask: true,
        isActive: true
      });
      window.AppState.setLoadedFiles(existing);
      return meta;
    }

    // Check if this file corresponds to a specific BraTS modality
    const modKey = detectModalityKey(file.name);
    if (modKey) {
      window.AppState.addModality(modKey, voxels, meta, file);
      window.AppState.setModality(modKey);
    } else {
      window.AppState.setDatasetMetadata(meta);
      window.AppState.setVolumeData(voxels);
      window.AppState.addModality('flair', voxels, meta, file);
      window.AppState.setModality('flair');
    }

    const currentFiles = (window.AppState.getLoadedFiles() || []).filter(f => f.name !== file.name);
    currentFiles.push({
      name: file.name,
      size: file.size,
      modality: modKey || 'flair',
      role: modKey ? `${modKey.toUpperCase()} Scan` : 'NIfTI Volume',
      isMask: false
    });
    window.AppState.setLoadedFiles(currentFiles);

    return meta;
  }

  /**
   * Parse BraTS 2020 Multi-Modal series (T1, T1ce, T2, FLAIR, plus optional _seg)
   */
  async function parseBraTSSeries(files) {
    if (!files || files.length === 0) return null;

    let t1File = null;
    let t1ceFile = null;
    let t2File = null;
    let flairFile = null;
    let segFile = null;
    const others = [];

    files.forEach(f => {
      const name = f.name.toLowerCase();
      if (isSegmentationFile(name)) {
        segFile = f;
      } else {
        const mod = detectModalityKey(name);
        if (mod === 't1ce') t1ceFile = f;
        else if (mod === 'flair') flairFile = f;
        else if (mod === 't2') t2File = f;
        else if (mod === 't1') t1File = f;
        else others.push(f);
      }
    });

    // Default to FLAIR as primary modality if present, otherwise t1ce, t1, t2
    const primaryFile = flairFile || t1ceFile || t1File || t2File || files[0];
    const primaryResult = await readNiftiRaw(primaryFile);
    const { nx, ny, nz } = primaryResult.meta;

    // Build series label: e.g. "BraTS20_Validation_121 (4 Modalities)"
    const basePatientId = primaryFile.name.replace(/([_\-.](flair|t1ce|t1-ce|t1|t2|seg|mask))?(\.nii|\.nii\.gz|\.gz)$/i, '');
    const loadedMods = [
      flairFile ? 'FLAIR' : null,
      t1ceFile ? 'T1CE' : null,
      t1File ? 'T1' : null,
      t2File ? 'T2' : null
    ].filter(Boolean);

    primaryResult.meta.fileName = `${basePatientId} (${loadedMods.length > 0 ? loadedMods.join(', ') : 'BraTS'})`;

    window.AppState.setDatasetMetadata(primaryResult.meta);
    window.AppState.setVolumeData(primaryResult.voxels);

    const modalitiesMap = {};
    if (flairFile && flairFile === primaryFile) modalitiesMap['flair'] = primaryResult.voxels;
    if (t1File && t1File === primaryFile) modalitiesMap['t1'] = primaryResult.voxels;
    if (t1ceFile && t1ceFile === primaryFile) modalitiesMap['t1ce'] = primaryResult.voxels;
    if (t2File && t2File === primaryFile) modalitiesMap['t2'] = primaryResult.voxels;

    // Load remaining modalities and validate dimensions match primary volume
    const otherModFiles = [
      { key: 'flair', file: flairFile },
      { key: 't1ce', file: t1ceFile },
      { key: 't1', file: t1File },
      { key: 't2', file: t2File }
    ].filter(item => item.file && item.file !== primaryFile);

    for (const item of otherModFiles) {
      const res = await readNiftiRaw(item.file);
      if (res.meta.nx !== nx || res.meta.ny !== ny || res.meta.nz !== nz) {
        throw new Error(`Dimension mismatch in "${item.file.name}": Expected ${nx}x${ny}x${nz}, but got ${res.meta.nx}x${res.meta.ny}x${res.meta.nz}.`);
      }
      modalitiesMap[item.key] = res.voxels;
    }

    const filesMap = {};
    if (flairFile) filesMap['flair'] = flairFile;
    if (t1File) filesMap['t1'] = t1File;
    if (t1ceFile) filesMap['t1ce'] = t1ceFile;
    if (t2File) filesMap['t2'] = t2File;

    if (Object.keys(modalitiesMap).length > 0) {
      const activeKey = flairFile ? 'flair' : (t1ceFile ? 't1ce' : (t1File ? 't1' : 't2'));
      window.AppState.setModalities(modalitiesMap, activeKey, primaryResult.meta, filesMap);
    }

    // Optional segmentation file
    if (segFile) {
      const segRes = await readNiftiRaw(segFile);
      if (segRes.meta.nx !== nx || segRes.meta.ny !== ny || segRes.meta.nz !== nz) {
        throw new Error(`Dimension mismatch in segmentation file "${segFile.name}": Expected ${nx}x${ny}x${nz}, but got ${segRes.meta.nx}x${segRes.meta.ny}x${segRes.meta.nz}.`);
      }
      const segMask = new Uint8Array(segRes.voxels.length);
      for (let i = 0; i < segRes.voxels.length; i++) {
        segMask[i] = Math.round(segRes.voxels[i]);
      }
      window.AppState.setSegmentationMask(segMask, {
        1: 'Necrotic Core (NCR)',
        2: 'Peritumoral Edema (ED)',
        4: 'Enhancing Tumor (ET)'
      });
    } else {
      window.AppState.clearSegmentation();
    }

    // Build structured selected files list for tray & sidebar display
    const seriesFileList = [];
    if (flairFile) {
      seriesFileList.push({
        name: flairFile.name,
        size: flairFile.size,
        modality: 'flair',
        role: 'FLAIR (Peritumoral Edema)',
        isMask: false
      });
    }
    if (t1ceFile) {
      seriesFileList.push({
        name: t1ceFile.name,
        size: t1ceFile.size,
        modality: 't1ce',
        role: 'T1ce (Enhancing Tumor Core)',
        isMask: false
      });
    }
    if (t1File) {
      seriesFileList.push({
        name: t1File.name,
        size: t1File.size,
        modality: 't1',
        role: 'T1 (Anatomical Reference)',
        isMask: false
      });
    }
    if (t2File) {
      seriesFileList.push({
        name: t2File.name,
        size: t2File.size,
        modality: 't2',
        role: 'T2 (Fluid / Edema Sequence)',
        isMask: false
      });
    }
    if (segFile) {
      seriesFileList.push({
        name: segFile.name,
        size: segFile.size,
        modality: 'seg',
        role: 'Ground Truth Mask (ET, ED, NCR)',
        isMask: true
      });
    }
    others.forEach(oth => {
      seriesFileList.push({
        name: oth.name,
        size: oth.size,
        modality: 'other',
        role: 'Additional Scan Volume',
        isMask: false
      });
    });

    window.AppState.setLoadedFiles(seriesFileList);

    return primaryResult.meta;
  }

  /**
   * Generates a valid NIfTI-1 binary Blob from a 3D volume Float32Array buffer
   */
  function createNiftiBlob(voxels, nx, ny, nz, dx = 1.0, dy = 1.0, dz = 1.0) {
    const hdrBuffer = new ArrayBuffer(352);
    const view = new DataView(hdrBuffer);

    // sizeof_hdr = 348
    view.setInt32(0, 348, true);

    // dim[0..7] at offset 40
    view.setInt16(40, 3, true);   // 3 dimensions
    view.setInt16(42, nx, true);  // dim[1] = nx
    view.setInt16(44, ny, true);  // dim[2] = ny
    view.setInt16(46, nz, true);  // dim[3] = nz
    view.setInt16(48, 1, true);   // dim[4]
    view.setInt16(50, 0, true);
    view.setInt16(52, 0, true);
    view.setInt16(54, 0, true);

    // datatype at offset 70, bitpix at offset 72
    view.setInt16(70, 16, true);  // 16 = FLOAT32
    view.setInt16(72, 32, true);  // 32-bit

    // pixdim[0..7] at offset 76
    view.setFloat32(76, 1.0, true);
    view.setFloat32(80, dx || 1.0, true);
    view.setFloat32(84, dy || 1.0, true);
    view.setFloat32(88, dz || 1.0, true);

    // vox_offset at offset 108
    view.setFloat32(108, 352.0, true);

    // scl_slope at offset 112
    view.setFloat32(112, 1.0, true);

    // qform_code at 252, sform_code at 254
    view.setInt16(252, 1, true);
    view.setInt16(254, 1, true);

    // srow_x at 280, srow_y at 296, srow_z at 312
    view.setFloat32(280, dx || 1.0, true);
    view.setFloat32(296, dy || 1.0, true);
    view.setFloat32(312, dz || 1.0, true);

    // magic 'n+1\0' at offset 344
    const u8 = new Uint8Array(hdrBuffer);
    u8[344] = 0x6E; // 'n'
    u8[345] = 0x2B; // '+'
    u8[346] = 0x31; // '1'
    u8[347] = 0x00; // '\0'

    // Ensure voxel data is a Float32Array
    const floatVoxels = (voxels instanceof Float32Array) ? voxels : new Float32Array(voxels);
    return new Blob([hdrBuffer, floatVoxels.buffer], { type: 'application/octet-stream' });
  }

  window.createNiftiBlobFromVolume = createNiftiBlob;

  return {
    readNiftiRaw,
    parseNiftiFile,
    parseBraTSSeries,
    detectModalityKey,
    isSegmentationFile,
    createNiftiBlob
  };
})();
