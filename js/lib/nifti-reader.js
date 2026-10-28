/**
 * Standalone Browser NIfTI-1 Medical Image Parser
 * Conforms strictly to NIfTI-1 Header Field Specification Offsets.
 * Features:
 * - Full sform and qform affine matrix extraction (4x4)
 * - Orientation / axcodes detection (e.g. RAS, LAS, RAI)
 * - Proper scl_slope and scl_inter intensity transformation
 * - Safe boundary and endianness handling
 */

window.nifti = (function() {
  'use strict';

  const NIFTI_TYPE_UINT8 = 2;
  const NIFTI_TYPE_INT16 = 4;
  const NIFTI_TYPE_INT32 = 8;
  const NIFTI_TYPE_FLOAT32 = 16;
  const NIFTI_TYPE_FLOAT64 = 64;
  const NIFTI_TYPE_UINT16 = 512;
  const NIFTI_TYPE_INT8 = 256;
  const NIFTI_TYPE_UINT32 = 768;

  function isCompressed(buffer) {
    if (!buffer || buffer.byteLength < 2) return false;
    const uint8 = new Uint8Array(buffer);
    return uint8[0] === 0x1f && uint8[1] === 0x8b;
  }

  function isNIFTI(buffer) {
    if (!buffer || buffer.byteLength < 348) return false;
    const view = new DataView(buffer);
    const magic = String.fromCharCode(
      view.getUint8(344), view.getUint8(345), view.getUint8(346), view.getUint8(347)
    );
    return magic.substring(0, 3) === 'n+1' || magic.substring(0, 3) === 'ni1';
  }

  function getOrientationFromAffine(affine) {
    // Determine mapping of voxel axes (x, y, z) to anatomical RAS space
    // 0 = R/L, 1 = A/P, 2 = S/I
    const letters = [
      ['L', 'R'], // 0: - = L, + = R
      ['P', 'A'], // 1: - = P, + = A
      ['I', 'S']  // 2: - = I, + = S
    ];
    const axcodes = [];
    const orientation = [];

    for (let j = 0; j < 3; j++) {
      let maxVal = -1;
      let bestAxis = 0;
      let bestSign = 1;

      for (let i = 0; i < 3; i++) {
        const val = affine[i][j];
        if (Math.abs(val) > maxVal) {
          maxVal = Math.abs(val);
          bestAxis = i;
          bestSign = val >= 0 ? 1 : -1;
        }
      }

      const letter = letters[bestAxis][bestSign > 0 ? 1 : 0];
      axcodes.push(letter);
      orientation.push({
        inputAxis: j,
        worldAxis: bestAxis,
        sign: bestSign,
        code: letter
      });
    }

    return { axcodes, orientation };
  }

  function readHeader(buffer) {
    const view = new DataView(buffer);
    let littleEndian = true;

    // Check endianness by dim[0] at offset 40
    let dim0 = view.getInt16(40, true);
    if (dim0 < 1 || dim0 > 7) {
      littleEndian = false;
      dim0 = view.getInt16(40, false);
    }

    const sizeof_hdr = view.getInt32(0, littleEndian);

    const dims = [];
    for (let i = 0; i <= dim0; i++) {
      dims.push(view.getInt16(40 + i * 2, littleEndian));
    }

    const datatype = view.getInt16(70, littleEndian);
    const bitsPerVoxel = view.getInt16(72, littleEndian);

    const pixDims = [];
    for (let i = 0; i < 8; i++) {
      pixDims.push(view.getFloat32(80 + i * 4, littleEndian));
    }

    const voxOffset = view.getFloat32(108, littleEndian);
    let sclSlope = view.getFloat32(112, littleEndian);
    let sclInter = view.getFloat32(116, littleEndian);

    if (isNaN(sclSlope) || sclSlope === 0) sclSlope = 1.0;
    if (isNaN(sclInter)) sclInter = 0.0;

    const qform_code = view.getInt16(252, littleEndian);
    const sform_code = view.getInt16(254, littleEndian);

    let affine = null;

    if (sform_code > 0) {
      const rowX = [
        view.getFloat32(280, littleEndian),
        view.getFloat32(284, littleEndian),
        view.getFloat32(288, littleEndian),
        view.getFloat32(292, littleEndian)
      ];
      const rowY = [
        view.getFloat32(296, littleEndian),
        view.getFloat32(300, littleEndian),
        view.getFloat32(304, littleEndian),
        view.getFloat32(308, littleEndian)
      ];
      const rowZ = [
        view.getFloat32(312, littleEndian),
        view.getFloat32(316, littleEndian),
        view.getFloat32(320, littleEndian),
        view.getFloat32(324, littleEndian)
      ];
      affine = [rowX, rowY, rowZ, [0, 0, 0, 1]];
    } else if (qform_code > 0) {
      const b = view.getFloat32(256, littleEndian);
      const c = view.getFloat32(260, littleEndian);
      const d = view.getFloat32(264, littleEndian);
      const qx = view.getFloat32(268, littleEndian);
      const qy = view.getFloat32(272, littleEndian);
      const qz = view.getFloat32(276, littleEndian);
      const dx = pixDims[1] || 1.0;
      const dy = pixDims[2] || 1.0;
      const dz = pixDims[3] || 1.0;
      const qfac = pixDims[0] < 0 ? -1.0 : 1.0;

      let a = 1.0 - (b * b + c * c + d * d);
      a = a > 0 ? Math.sqrt(a) : 0;
      const r11 = a * a + b * b - c * c - d * d;
      const r12 = 2 * (b * c - a * d);
      const r13 = 2 * (b * d + a * c);
      const r21 = 2 * (b * c + a * d);
      const r22 = a * a + c * c - b * b - d * d;
      const r23 = 2 * (c * d - a * b);
      const r31 = 2 * (b * d - a * c);
      const r32 = 2 * (c * d + a * b);
      const r33 = a * a + d * d - b * b - c * c;

      affine = [
        [r11 * dx, r12 * dy, r13 * dz * qfac, qx],
        [r21 * dx, r22 * dy, r23 * dz * qfac, qy],
        [r31 * dx, r32 * dy, r33 * dz * qfac, qz],
        [0, 0, 0, 1]
      ];
    } else {
      const dx = pixDims[1] || 1.0;
      const dy = pixDims[2] || 1.0;
      const dz = pixDims[3] || 1.0;
      affine = [
        [dx, 0, 0, 0],
        [0, dy, 0, 0],
        [0, 0, dz, 0],
        [0, 0, 0, 1]
      ];
    }

    const { axcodes, orientation } = getOrientationFromAffine(affine);

    const parsedHdr = {
      sizeof_hdr: sizeof_hdr || 348,
      littleEndian,
      dims,
      dim: dims,
      nx: dims[1] || 1,
      ny: dims[2] || 1,
      nz: dims[3] || 1,
      nt: dims[4] || 1,
      datatype,
      datatypeCode: datatype,
      bitsPerVoxel,
      numBitsPerVoxel: bitsPerVoxel,
      bitpix: bitsPerVoxel,
      pixDims: [
        parseFloat((pixDims[1] || 1.0).toFixed(3)),
        parseFloat((pixDims[2] || 1.0).toFixed(3)),
        parseFloat((pixDims[3] || 1.0).toFixed(3))
      ],
      pixdim: [
        parseFloat((pixDims[0] || 1.0).toFixed(3)),
        parseFloat((pixDims[1] || 1.0).toFixed(3)),
        parseFloat((pixDims[2] || 1.0).toFixed(3)),
        parseFloat((pixDims[3] || 1.0).toFixed(3))
      ],
      voxOffset: voxOffset || 352,
      vox_offset: voxOffset || 352,
      sclSlope,
      scl_slope: sclSlope,
      sclInter,
      scl_inter: sclInter,
      sform_code,
      qform_code,
      affine,
      axcodes,
      orientation
    };

    console.log('[NIfTI Parser] Parsed Header:', {
      sizeof_hdr: parsedHdr.sizeof_hdr,
      littleEndian: parsedHdr.littleEndian,
      dim: parsedHdr.dim,
      datatype: parsedHdr.datatype,
      bitpix: parsedHdr.bitpix,
      vox_offset: parsedHdr.vox_offset,
      scl_slope: parsedHdr.scl_slope,
      scl_inter: parsedHdr.scl_inter,
      pixdim: parsedHdr.pixdim,
      sform_code: parsedHdr.sform_code,
      qform_code: parsedHdr.qform_code,
      affine: parsedHdr.affine,
      axcodes: parsedHdr.axcodes
    });

    return parsedHdr;
  }

  function readImage(header, buffer) {
    const offset = Math.floor(header.voxOffset || header.vox_offset || 352);
    const numVoxels = header.nx * header.ny * header.nz;
    const isLE = header.littleEndian;
    const slope = (header.sclSlope !== undefined) ? header.sclSlope : (header.scl_slope !== undefined ? header.scl_slope : 1.0);
    const inter = (header.sclInter !== undefined) ? header.sclInter : (header.scl_inter !== undefined ? header.scl_inter : 0.0);
    const dt = header.datatype || header.datatypeCode || NIFTI_TYPE_FLOAT32;

    // Fast zero-copy typed slice for uncompressed Float32 with identity scaling
    if (dt === NIFTI_TYPE_FLOAT32 && isLE && slope === 1.0 && inter === 0.0 && (offset % 4 === 0)) {
      const byteLen = numVoxels * 4;
      if (offset + byteLen <= buffer.byteLength) {
        return new Float32Array(buffer.slice(offset, offset + byteLen));
      }
    }

    const voxels = new Float32Array(numVoxels);

    let bytesPerVoxel = 1;
    switch (dt) {
      case NIFTI_TYPE_UINT8:
      case NIFTI_TYPE_INT8:
        bytesPerVoxel = 1; break;
      case NIFTI_TYPE_INT16:
      case NIFTI_TYPE_UINT16:
        bytesPerVoxel = 2; break;
      case NIFTI_TYPE_INT32:
      case NIFTI_TYPE_UINT32:
      case NIFTI_TYPE_FLOAT32:
        bytesPerVoxel = 4; break;
      case NIFTI_TYPE_FLOAT64:
        bytesPerVoxel = 8; break;
      default:
        bytesPerVoxel = 1;
    }

    const availableBytes = Math.max(0, buffer.byteLength - offset);
    const maxReadableVoxels = Math.min(numVoxels, Math.floor(availableBytes / bytesPerVoxel));
    const dataView = new DataView(buffer, offset, maxReadableVoxels * bytesPerVoxel);

    let getVal;
    switch (dt) {
      case NIFTI_TYPE_UINT8:
        getVal = (i) => dataView.getUint8(i); break;
      case NIFTI_TYPE_INT8:
        getVal = (i) => dataView.getInt8(i); break;
      case NIFTI_TYPE_INT16:
        getVal = (i) => dataView.getInt16(i * 2, isLE); break;
      case NIFTI_TYPE_UINT16:
        getVal = (i) => dataView.getUint16(i * 2, isLE); break;
      case NIFTI_TYPE_INT32:
        getVal = (i) => dataView.getInt32(i * 4, isLE); break;
      case NIFTI_TYPE_UINT32:
        getVal = (i) => dataView.getUint32(i * 4, isLE); break;
      case NIFTI_TYPE_FLOAT32:
        getVal = (i) => dataView.getFloat32(i * 4, isLE); break;
      case NIFTI_TYPE_FLOAT64:
        getVal = (i) => dataView.getFloat64(i * 8, isLE); break;
      default:
        getVal = (i) => dataView.getUint8(i);
    }

    for (let i = 0; i < maxReadableVoxels; i++) {
      const raw = getVal(i);
      voxels[i] = raw * slope + inter;
    }

    return voxels;
  }

  async function decompressIfNeeded(buffer, filename) {
    const uint8 = new Uint8Array(buffer);
    const isGzip = uint8[0] === 0x1f && uint8[1] === 0x8b;
    if (!isGzip && !filename.endsWith('.gz')) {
      return buffer;
    }

    // 1. Try pako if available
    if (window.pako && window.pako.ungzip) {
      try {
        const decompressed = window.pako.ungzip(uint8);
        return decompressed.buffer;
      } catch (e) {
        console.warn('Pako ungzip warning, attempting fallback:', e);
      }
    }

    // 2. Try native DecompressionStream
    if (typeof DecompressionStream !== 'undefined') {
      try {
        const ds = new DecompressionStream('gzip');
        const response = new Response(new Blob([buffer]).stream().pipeThrough(ds));
        return await response.arrayBuffer();
      } catch (err) {
        console.warn('DecompressionStream warning:', err);
      }
    }

    return buffer;
  }

  return {
    isNIFTI,
    isCompressed,
    readHeader,
    readImage,
    decompressIfNeeded,
    getOrientationFromAffine
  };
})();
