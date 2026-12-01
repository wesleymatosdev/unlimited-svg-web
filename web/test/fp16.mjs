/**
 * float16 <-> float32 conversion helpers (pure, no DOM — node-testable).
 *
 * f32ToF16Bits rounds to nearest, ties to even (the IEEE-754 `half` /
 * onnxruntime / WebGL default), producing the 16-bit encoding of a float32
 * value. Overflow -> ±Infinity, values below half the smallest fp16 subnormal
 * -> ±0, NaN payloads are truncated to the canonical quiet NaN 0x7e00/0xfe00
 * (with the top payload bit preserved).
 */

const _f32 = new Float32Array(1);
const _u32 = new Uint32Array(_f32.buffer);

/**
 * float32 value -> uint16 IEEE-754 binary16 bit pattern
 * (round-to-nearest, ties-to-even).
 */
export function f32ToF16Bits(value) {
  _f32[0] = value;
  const x = _u32[0];
  const sign = (x >>> 16) & 0x8000;
  const exp = (x >>> 23) & 0xff;
  let mant = x & 0x007fffff;

  if (exp === 0xff) {
    // Inf, or NaN (keep the top payload bit so NaN stays NaN)
    return mant !== 0 ? sign | 0x7e00 | (mant >>> 13) : sign | 0x7c00;
  }

  // Re-bias the exponent: fp32 bias 127 -> fp16 bias 15.
  const e = exp - 112; // 127 - 15

  if (e >= 0x1f) return sign | 0x7c00; // overflow -> Infinity (RNE can't exceed max finite by <=0.5 ulp? see note in tests)

  if (e <= 0) {
    // fp16 subnormal or zero.
    if (e < -10) return sign; // < half of smallest subnormal -> 0 (even)
    // Append the implicit leading 1 and shift into the subnormal grid,
    // rounding the dropped bits to nearest-even.
    const full = mant | 0x00800000;
    const shift = 14 - e; // 14..24 dropped/kept split (e in [-10,0] -> shift 24..14)
    let m = full >>> shift;
    const rest = (full << (32 - shift)) >>> 0; // dropped bits left-aligned (shift <= 24, so 32-shift >= 8); >>> 0 makes the comparison unsigned
    if (rest > 0x80000000 || (rest === 0x80000000 && (m & 1) === 1)) m += 1;
    return sign | m;
  }

  // Normal fp16: keep the top 7 mantissa bits, round the dropped 13 to
  // nearest-even. The increment can carry into the exponent (max finite ->
  // Infinity, as RNE requires) — uint16 arithmetic below stays in range
  // because h <= 0x7bff before the increment.
  let h = sign | (e << 10) | (mant >>> 13);
  const low = mant & 0x1fff;
  if (low > 0x1000 || (low === 0x1000 && (h & 1) === 1)) h += 1;
  return h;
}

/** uint16 IEEE-754 binary16 bit pattern -> float32 value (exact). */
export function f16BitsToF32(h) {
  _u32[0] = f16BitsToF32Bits(h);
  return _f32[0];
}

/** uint16 binary16 bits -> uint32 binary32 bits (exact, no rounding needed). */
export function f16BitsToF32Bits(h) {
  const sign = (h & 0x8000) << 16;
  const exp = (h >>> 10) & 0x1f;
  const mant = h & 0x03ff;
  if (exp === 0) {
    if (mant === 0) return sign; // ±0
    // Subnormal: normalize. value = mant * 2^-24; after s shifts the leading
    // bit lands on 0x400 and the fp32 exponent field is 113 - s.
    let m = mant;
    let e = 113; // 127 - 15 + 1
    while ((m & 0x0400) === 0) {
      m <<= 1;
      e -= 1;
    }
    return sign | (e << 23) | ((m & 0x03ff) << 13);
  }
  if (exp === 0x1f) return sign | 0x7f800000 | (mant << 13); // Inf / NaN
  return sign | ((exp + 112) << 23) | (mant << 13); // bias 15 -> 127
}

/** Convenience: float32 value -> binary16 value as a float32 (exact). */
export function f32ToF16(value) {
  return f16BitsToF32(f32ToF16Bits(value));
}

/**
 * Convert an ORT float16 buffer to a Float32Array. ORT represents fp16
 * tensors as raw uint16 bit patterns (tensor.data / getData() return a
 * Uint16Array or an ArrayBuffer of them), never JS numbers.
 */
export function f16DataToF32(data) {
  const u16 =
    data instanceof Uint16Array
      ? data
      : data instanceof ArrayBuffer
        ? new Uint16Array(data)
        : data && data.buffer instanceof ArrayBuffer
          ? new Uint16Array(data.buffer, data.byteOffset, data.byteLength >> 1)
          : null;
  if (!u16) throw new Error(`f16DataToF32: unsupported buffer type ${data?.constructor?.name}`);
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) out[i] = f16BitsToF32(u16[i]);
  return out;
}

/** Float32Array -> Uint16Array of binary16 bit patterns (element-wise RNE). */
export function f32ArrayToF16Bits(arr) {
  const out = new Uint16Array(arr.length);
  for (let i = 0; i < arr.length; i++) out[i] = f32ToF16Bits(arr[i]);
  return out;
}
