/**
 * Image preprocessing for the UnlimitedSVG encoder — browser port of the official
 * Python pipeline:
 *
 *   ImageOps.exif_transpose(img)
 *   -> flatten alpha onto WHITE background (RGBA/LA/palette-with-transparency)
 *   -> ImageOps.pad(img, (S, S), method=BICUBIC, color=(127, 127, 127))
 *      (long edge = S, aspect preserved, upscaling allowed, centered, gray fill)
 *   -> transforms.ToTensor()            (uint8 x / 255, HWC -> CHW)
 *   -> transforms.Normalize(0.5, 0.5)   ((x - 0.5) / 0.5)
 *   -> cast to bfloat16 (round-to-nearest-even)
 *
 * Pure helpers (letterbox geometry, normalization, bf16 rounding, HWC -> CHW,
 * Pillow-exact bicubic resampling) never touch the DOM and are node-testable.
 * DOM-touching functions (loadImage, flattenAlpha, letterbox, preparePixels)
 * only access document/createImageBitmap/OffscreenCanvas inside their bodies,
 * so importing this module in node never throws.
 *
 * Known deviation of the default `resample: 'canvas'` path: Chrome's
 * imageSmoothingQuality = 'high' uses a different (windowed/Mitchell-like)
 * filter than Pillow's bicubic convolution, so resized pixel values can differ
 * from the Python output by a few units. Use `resample: 'pil'` for a bit-exact
 * reproduction of Pillow's BICUBIC via resampleBicubicPIL().
 */

/* ------------------------------------------------------------------ *
 * Pure helpers (no DOM)
 * ------------------------------------------------------------------ */

/**
 * Python's round(): round-half-to-even. Math.round() differs on exact .5
 * ties (it always rounds up), which matters for ImageOps.pad offsets.
 */
export function pyRound(x) {
  const floor = Math.floor(x);
  const diff = x - floor;
  if (diff > 0.5) return floor + 1;
  if (diff < 0.5) return floor;
  return floor % 2 === 0 ? floor : floor + 1;
}

/**
 * Geometry of ImageOps.pad(img, (size, size)) with default centering=(0.5, 0.5).
 * Replicates ImageOps.contain() + the paste offset in ImageOps.pad():
 *   - scale so the long edge = size, aspect preserved (upscaling allowed)
 *   - target dimensions via Python round()
 *   - centered via pyRound((size - target) / 2)
 * Returns draw dimensions and paste offsets in pixels.
 */
export function letterboxGeometry(srcWidth, srcHeight, size) {
  const imRatio = srcWidth / srcHeight;
  const destRatio = size / size; // always 1 (square output)
  let drawWidth = size;
  let drawHeight = size;
  if (imRatio !== destRatio) {
    if (imRatio > destRatio) {
      const newHeight = pyRound((srcHeight / srcWidth) * size);
      if (newHeight !== size) {
        drawHeight = newHeight;
        drawWidth = size;
      }
    } else {
      const newWidth = pyRound((srcWidth / srcHeight) * size);
      if (newWidth !== size) {
        drawWidth = newWidth;
        drawHeight = size;
      }
    }
  }
  return {
    width: drawWidth,
    height: drawHeight,
    offsetX: pyRound((size - drawWidth) / 2),
    offsetY: pyRound((size - drawHeight) / 2),
    size,
  };
}

const bf16Buf = new Float32Array(1);
const bf16Bits = new Uint32Array(bf16Buf.buffer);

/**
 * Round a float32 value to bfloat16 with round-to-nearest-even on the 7
 * mantissa bits, returning the result as a float32 (bf16 values are exactly
 * representable in fp32). Bit trick: add 0x7fff plus the low bit of the upper
 * half, then truncate the low 16 bits. Matches torch `.to(torch.bfloat16)`.
 */
export function roundToBf16(x) {
  bf16Buf[0] = x;
  const u = bf16Bits[0];
  const expField = u & 0x7f800000;
  const mantField = u & 0x007fffff;
  // Preserve NaN payloads (adding could zero the mantissa and make it inf).
  if (expField === 0x7f800000 && mantField !== 0) return x;
  bf16Bits[0] = (u + 0x7fff + ((u >>> 16) & 1)) & 0xffff0000;
  return bf16Buf[0];
}

/**
 * torch.transforms.ToTensor() + Normalize() for one uint8 sample, in float32:
 * (x / 255 - 0.5) / 0.5, with each intermediate step rounded to float32
 * (Math.fround) exactly like torch's fp32 tensor ops, so the subsequent bf16
 * rounding matches Python bit-for-bit.
 */
export function normalize255(x) {
  let v = Math.fround(x / 255);
  v = Math.fround(v - 0.5);
  return Math.fround(v / 0.5); // dividing by 0.5 is exact scaling; fround is a no-op
}

/**
 * HWC pixel buffer -> CHW float32 tensor with normalize + bf16 rounding.
 * `pixels` is a Uint8Array/Uint8ClampedArray laid out HWC with `channels`
 * samples per pixel (4 = RGBA from canvas ImageData, 3 = RGB).
 * Returns Float32Array of length 3 * width * height, channel planes packed
 * consecutively (R plane, G plane, B plane).
 */
export function hwcToChw(pixels, width, height, channels = 4) {
  const planeLen = width * height;
  const out = new Float32Array(3 * planeLen);
  const r = out.subarray(0, planeLen);
  const g = out.subarray(planeLen, 2 * planeLen);
  const b = out.subarray(2 * planeLen, 3 * planeLen);
  for (let i = 0; i < planeLen; i++) {
    const p = i * channels;
    r[i] = roundToBf16(normalize255(pixels[p]));
    g[i] = roundToBf16(normalize255(pixels[p + 1]));
    b[i] = roundToBf16(normalize255(pixels[p + 2]));
  }
  return out;
}

/**
 * Composite one pixel over white, exactly like Pillow's
 * `white.paste(rgba, mask=alpha)` (Paste.c BLEND = DIV255(in1*(255-mask) +
 * in2*mask), with the SHIFTFORDIV255 fast division).
 */
function div255(v) {
  const t = v + 128;
  return ((t >> 8) + t) >> 8;
}

export function compositeOverWhite(r, g, b, a) {
  const blend = (src) => div255(255 * (255 - a) + src * a);
  return [blend(r), blend(g), blend(b)];
}

/* ------------------------------------------------------------------ *
 * Pillow-exact bicubic resampling (pure JS)
 *
 * Faithful port of Pillow 11.3 src/libImaging/resample.c:
 * bicubic_filter, precompute_coeffs, normalize_coeffs_8bpc (fixed point,
 * PRECISION_BITS = 22), ImagingResampleHorizontal_8bpc / Vertical_8bpc
 * (horizontal pass first), and ImageOps.contain/pad geometry.
 * ------------------------------------------------------------------ */

const PRECISION_BITS = 32 - 8 - 2; // 22, as in resample.c

function bicubicFilterPIL(x) {
  const a = -0.5;
  if (x < 0) x = -x;
  if (x < 1) return (a + 2) * x * x * x - (a + 3) * x * x + 1;
  if (x < 2) return ((x * x * x - 5 * x * x + 8 * x - 4) * a);
  return 0;
}

function clip8(ss) {
  const v = ss >> PRECISION_BITS; // arithmetic shift, same as C INT32 >>
  return v < 0 ? 0 : v > 255 ? 255 : v;
}

/** normalize_coeffs_8bpc: double coefficient -> INT32 fixed point (2^22). */
function quantizeCoeff(v) {
  return v < 0
    ? Math.trunc(-0.5 + v * (1 << PRECISION_BITS))
    : Math.trunc(0.5 + v * (1 << PRECISION_BITS));
}

/** Pillow precompute_coeffs for the bicubic filter (whole-image box). */
export function precomputeCoeffsPIL(inSize, outSize) {
  let scale = inSize / outSize;
  let filterscale = scale;
  if (filterscale < 1) filterscale = 1;
  const support = 2 * filterscale;
  const ksize = Math.ceil(support) * 2 + 1;
  const bounds = new Int32Array(outSize * 2);
  const kk = new Float64Array(outSize * ksize);
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale;
    let xmin = Math.trunc(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    let xmax = Math.trunc(center + support + 0.5);
    if (xmax > inSize) xmax = inSize;
    xmax -= xmin;
    let ww = 0;
    const k = xx * ksize;
    for (let x = 0; x < xmax; x++) {
      const w = bicubicFilterPIL((x + xmin - center + 0.5) / filterscale);
      kk[k + x] = w;
      ww += w;
    }
    if (ww !== 0) {
      for (let x = 0; x < xmax; x++) kk[k + x] /= ww;
    }
    bounds[xx * 2] = xmin;
    bounds[xx * 2 + 1] = xmax;
  }
  return { bounds, kk, ksize };
}

/**
 * Pillow BICUBIC resize of an RGB image (Uint8Array, 3 bytes/pixel, HWC).
 * Bit-exact with PIL Image.resize(..., Image.Resampling.BICUBIC) for RGB:
 * horizontal pass first, fixed-point 2^22 coefficients, clip8 saturation.
 */
export function resampleBicubicPIL(rgb, inWidth, inHeight, outWidth, outHeight) {
  const horiz = precomputeCoeffsPIL(inWidth, outWidth);
  const vert = precomputeCoeffsPIL(inHeight, outHeight);

  // normalize_coeffs_8bpc: quantize both coefficient sets to fixed point
  const quantize = ({ bounds, kk, ksize }) => {
    const q = new Int32Array(kk.length);
    for (let i = 0; i < kk.length; i++) q[i] = quantizeCoeff(kk[i]);
    return { bounds, kk: q, ksize };
  };
  const h = quantize(horiz);
  const v = quantize(vert);

  // Horizontal pass: inHeight x inWidth -> inHeight x outWidth
  const tmp = new Uint8Array(inHeight * outWidth * 3);
  const hSum = 1 << (PRECISION_BITS - 1); // rounding half (1 << 21)
  for (let yy = 0; yy < inHeight; yy++) {
    const rowIn = yy * inWidth * 3;
    const rowOut = yy * outWidth * 3;
    for (let xx = 0; xx < outWidth; xx++) {
      const xmin = h.bounds[xx * 2];
      const xmax = h.bounds[xx * 2 + 1];
      const k = h.kk;
      let ss0 = hSum;
      let ss1 = hSum;
      let ss2 = hSum;
      const kc = xx * h.ksize;
      for (let x = 0; x < xmax; x++) {
        const p = rowIn + (x + xmin) * 3;
        const w = k[kc + x];
        ss0 += rgb[p] * w;
        ss1 += rgb[p + 1] * w;
        ss2 += rgb[p + 2] * w;
      }
      tmp[rowOut + xx * 3] = clip8(ss0);
      tmp[rowOut + xx * 3 + 1] = clip8(ss1);
      tmp[rowOut + xx * 3 + 2] = clip8(ss2);
    }
  }

  // Vertical pass: inHeight x outWidth -> outHeight x outWidth
  const out = new Uint8Array(outHeight * outWidth * 3);
  for (let yy = 0; yy < outHeight; yy++) {
    const xmin = v.bounds[yy * 2];
    const xmax = v.bounds[yy * 2 + 1];
    const k = v.kk;
    const kc = yy * v.ksize;
    const rowOut = yy * outWidth * 3;
    for (let xx = 0; xx < outWidth; xx++) {
      let ss0 = hSum;
      let ss1 = hSum;
      let ss2 = hSum;
      for (let x = 0; x < xmax; x++) {
        const p = (x + xmin) * outWidth * 3 + xx * 3;
        const w = k[kc + x];
        ss0 += tmp[p] * w;
        ss1 += tmp[p + 1] * w;
        ss2 += tmp[p + 2] * w;
      }
      out[rowOut + xx * 3] = clip8(ss0);
      out[rowOut + xx * 3 + 1] = clip8(ss1);
      out[rowOut + xx * 3 + 2] = clip8(ss2);
    }
  }
  return out;
}

/**
 * Pure-JS equivalent of ImageOps.pad(rgbImg, (size, size), BICUBIC,
 * color=(127, 127, 127)): contain-resize with Python round(), then paste
 * centered over the gray fill.
 */
export function padPixelsPIL(rgb, srcWidth, srcHeight, size, color = [127, 127, 127]) {
  const geo = letterboxGeometry(srcWidth, srcHeight, size);
  const resized =
    geo.width === srcWidth && geo.height === srcHeight
      ? rgb
      : resampleBicubicPIL(rgb, srcWidth, srcHeight, geo.width, geo.height);
  if (geo.width === size && geo.height === size) return resized;

  const out = new Uint8Array(size * size * 3);
  for (let i = 0; i < out.length; i += 3) {
    out[i] = color[0];
    out[i + 1] = color[1];
    out[i + 2] = color[2];
  }
  const { offsetX: x, offsetY: y } = geo;
  for (let row = 0; row < geo.height; row++) {
    const src = row * geo.width * 3;
    const dst = ((row + y) * size + x) * 3;
    out.set(resized.subarray(src, src + geo.width * 3), dst);
  }
  return out;
}

/** RGBA -> RGB via compositeOverWhite for every pixel. */
export function flattenAlphaPixels(rgba) {
  const n = rgba.length >> 2;
  const out = new Uint8Array(n * 3);
  for (let i = 0; i < n; i++) {
    const [r, g, b] = compositeOverWhite(rgba[i * 4], rgba[i * 4 + 1], rgba[i * 4 + 2], rgba[i * 4 + 3]);
    out[i * 3] = r;
    out[i * 3 + 1] = g;
    out[i * 3 + 2] = b;
  }
  return out;
}

/* ------------------------------------------------------------------ *
 * DOM helpers
 * ------------------------------------------------------------------ */

/** Create a 2D canvas (OffscreenCanvas when available, else DOM canvas). */
function makeCanvas(width, height) {
  if (typeof OffscreenCanvas !== 'undefined') return new OffscreenCanvas(width, height);
  if (typeof document !== 'undefined') {
    const c = document.createElement('canvas');
    c.width = width;
    c.height = height;
    return c;
  }
  throw new Error('no canvas implementation available (OffscreenCanvas/document)');
}

function canvasContext(canvas) {
  return canvas.getContext('2d', { willReadFrequently: true });
}

/**
 * Decode an image File/Blob into an ImageBitmap with EXIF orientation applied
 * by the browser and no alpha premultiplication. Falls back to an <img>
 * element + object URL if createImageBitmap rejects.
 */
export async function loadImage(blobOrFile) {
  if (typeof createImageBitmap !== 'undefined') {
    try {
      return await createImageBitmap(blobOrFile, {
        imageOrientation: 'from-image',
        premultiplyAlpha: 'none',
      });
    } catch {
      // fall through to the <img> path
    }
  }
  if (typeof document === 'undefined' || typeof URL === 'undefined' || !URL.createObjectURL) {
    throw new Error('createImageBitmap rejected and no DOM fallback available');
  }
  const url = URL.createObjectURL(blobOrFile);
  try {
    return await new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error('image decode failed'));
      img.src = url;
    });
  } finally {
    URL.revokeObjectURL(url);
  }
}

/**
 * flattenAlpha step: draw the source onto an opaque WHITE canvas so fully
 * transparent pixels become white (not black) and semi-transparent pixels
 * composite over white, mirroring the Python white-background composite.
 * Returns the canvas (width/height preserved).
 */
export function flattenAlpha(source) {
  const canvas = makeCanvas(source.width, source.height);
  const ctx = canvasContext(canvas);
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(source, 0, 0);
  return canvas;
}

/**
 * letterbox step: produce an S x S canvas with the image scaled to
 * (long edge = S, aspect preserved, upscaling allowed) and centered over a
 * rgb(127,127,127) background.
 *
 * resample: 'canvas' (default) uses drawImage with imageSmoothingQuality
 * 'high' — fast, but Chrome's filter is NOT Pillow's bicubic, so resized
 * pixel values can deviate by a few units from the Python reference.
 * resample: 'pil' resamples with the pure-JS Pillow-exact bicubic
 * (resampleBicubicPIL) and matches Python bit-for-bit, at JS speed.
 */
export function letterbox(imageBitmap, size, { resample = 'canvas' } = {}) {
  const geo = letterboxGeometry(imageBitmap.width, imageBitmap.height, size);
  const canvas = makeCanvas(size, size);
  const ctx = canvasContext(canvas);
  ctx.fillStyle = 'rgb(127,127,127)';
  ctx.fillRect(0, 0, size, size);

  if (resample === 'pil') {
    // Get source RGBA via a temp canvas, composite over white, PIL-resize,
    // paste over gray at the PIL-parity geometry.
    const srcCanvas = makeCanvas(imageBitmap.width, imageBitmap.height);
    const srcCtx = canvasContext(srcCanvas);
    srcCtx.drawImage(imageBitmap, 0, 0);
    const srcData = srcCtx.getImageData(0, 0, imageBitmap.width, imageBitmap.height);
    const rgb = flattenAlphaPixels(srcData.data);
    const padded = padPixelsPIL(rgb, imageBitmap.width, imageBitmap.height, size);
    // ImageData is always RGBA: expand the RGB buffer with alpha 255.
    const rgba = new Uint8ClampedArray(size * size * 4);
    for (let i = 0, j = 0; i < padded.length; i += 3, j += 4) {
      rgba[j] = padded[i];
      rgba[j + 1] = padded[i + 1];
      rgba[j + 2] = padded[i + 2];
      rgba[j + 3] = 255;
    }
    ctx.putImageData(new ImageData(rgba, size, size), 0, 0);
    return canvas;
  }

  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(imageBitmap, geo.offsetX, geo.offsetY, geo.width, geo.height);
  return canvas;
}

/**
 * toTensorFloat step: ImageData or canvas -> Float32Array of length 3*S*S in
 * CHW order, values (x/255 - 0.5)/0.5 rounded to bfloat16 (returned as
 * float32). Width/height of the input must equal S.
 */
export function toTensorFloat(imageDataOrCanvas, size) {
  const isImageData =
    imageDataOrCanvas && imageDataOrCanvas.data instanceof Uint8ClampedArray;
  const width = isImageData ? imageDataOrCanvas.width : imageDataOrCanvas.width;
  const height = isImageData ? imageDataOrCanvas.height : imageDataOrCanvas.height;
  if (width !== size || height !== size) {
    throw new Error(`expected ${size}x${size} input, got ${width}x${height}`);
  }
  const pixels = isImageData
    ? imageDataOrCanvas.data
    : canvasContext(imageDataOrCanvas).getImageData(0, 0, size, size).data;
  return hwcToChw(pixels, size, size, 4);
}

/**
 * Full pipeline from a decoded ImageBitmap to the encoder input tensor:
 * flatten alpha on white -> letterbox to S x S (gray fill) -> normalized,
 * bf16-rounded CHW float32 tensor.
 * Returns { data: Float32Array, width: size, height: size, canvas }.
 */
export function preparePixels(bitmap, size = 1024, { resample = 'canvas' } = {}) {
  const flat = flattenAlpha(bitmap);
  const canvas = letterbox(flat, size, { resample });
  const data = toTensorFloat(canvas, size);
  return { data, width: size, height: size, canvas };
}
