/**
 * BrainVision 3D - NIfTI Medical Image Parser Module (.nii & .nii.gz)
 */

window.NiftiParser = (function() {
  'use strict';

  async function parseNiftiFile(file) {
    const reader = new FileReader();

    return new Promise((resolve, reject) => {
      reader.onload = async function(e) {
        try {
          let buffer = e.target.result;
          
          // Decompress if .nii.gz
          buffer = await window.nifti.decompressIfNeeded(buffer, file.name);

          if (!window.nifti.isNIFTI(buffer)) {
            return reject(new Error('Invalid NIfTI file format: Header magic signature not recognized.'));
          }

          const header = window.nifti.readHeader(buffer);
          const voxels = window.nifti.readImage(header, buffer);

          // Compute min & max voxel intensities
          let minV = Infinity;
          let maxV = -Infinity;
          const len = voxels.length;
          for (let i = 0; i < len; i++) {
            const val = voxels[i];
            if (val < minV) minV = val;
            if (val > maxV) maxV = val;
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
            dx: parseFloat(header.pixDims[0].toFixed(2)),
            dy: parseFloat(header.pixDims[1].toFixed(2)),
            dz: parseFloat(header.pixDims[2].toFixed(2)),
            datatype: `Float32 (${header.bitsPerVoxel}-bit)`,
            minVoxel: Math.round(minV),
            maxVoxel: Math.round(maxV)
          };

          window.AppState.setDatasetMetadata(meta);
          window.AppState.setVolumeData(voxels);
          resolve(meta);

        } catch (err) {
          reject(new Error('Failed to parse NIfTI medical dataset: ' + err.message));
        }
      };

      reader.onerror = () => reject(new Error('File reading error.'));
      reader.readAsArrayBuffer(file);
    });
  }

  return {
    parseNiftiFile
  };
})();
