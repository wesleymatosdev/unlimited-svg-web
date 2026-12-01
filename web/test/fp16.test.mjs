/**
 * Tests for web/test/fp16.mjs (float16 <-> float32 conversion helpers).
 * Run: node --test web/test/
 *
 * Node >= 24 ships Float16Array natively, so when available the helpers are
 * cross-checked for exact bit equality against the engine's own binary16
 * implementation over 100k random values (reported as a count).
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import {
  f32ToF16Bits,
  f16BitsToF32,
  f16BitsToF32Bits,
  f32ToF16,
  f16DataToF32,
  f32ArrayToF16Bits,
} from './fp16.mjs';

const hasFloat16 = typeof Float16Array === 'function';

// ---------------------------------------------------------------- known values
test('known values', () => {
  assert.equal(f32ToF16Bits(0), 0x0000);
  assert.equal(f32ToF16Bits(-0), 0x8000);
  assert.equal(f32ToF16Bits(1), 0x3c00);
  assert.equal(f32ToF16Bits(-1), 0xbc00);
  assert.equal(f32ToF16Bits(2), 0x4000);
  assert.equal(f32ToF16Bits(0.5), 0x3800);
  assert.equal(f32ToF16Bits(65504), 0x7bff, 'max finite');
  assert.equal(f32ToF16Bits(-65504), 0xfbff);
  assert.equal(f32ToF16Bits(65520), 0x7c00, 'exact tie above max finite -> inf (even mantissa)');
  assert.equal(f32ToF16Bits(65519), 0x7bff, 'below the tie -> max finite');
  assert.equal(f32ToF16Bits(1e-8), 0x0000, '1e-8 < half of min subnormal -> 0');
  assert.equal(f32ToF16Bits(-1e-8), 0x8000);
  assert.equal(f32ToF16Bits(2e-8), 0x0000, '2e-8 < half of min subnormal -> 0');
  assert.equal(f32ToF16Bits(6e-8), 0x0001, '6e-8 > half of min subnormal -> smallest subnormal');
  assert.equal(f32ToF16Bits(Number.MAX_VALUE), 0x7c00);
  assert.equal(f32ToF16Bits(Infinity), 0x7c00);
  assert.equal(f32ToF16Bits(-Infinity), 0xfc00);
  assert.ok((f32ToF16Bits(NaN) & 0x7e00) === 0x7e00, 'NaN keeps exponent 0x1f + nonzero payload');
  // exact binary16 values round-trip through the same bits
  assert.equal(f32ToF16Bits(f16BitsToF32(0x3c01)), 0x3c01);
  assert.equal(f32ToF16Bits(f16BitsToF32(0x0400)), 0x0400, 'min normal');
  assert.equal(f32ToF16Bits(f16BitsToF32(0x0001)), 0x0001, 'min subnormal');
  assert.equal(f32ToF16Bits(f16BitsToF32(0x03ff)), 0x03ff, 'max subnormal');
});

test('known values: bits -> float32', () => {
  assert.equal(f16BitsToF32(0x0000), 0);
  assert.equal(f16BitsToF32(0x8000), -0);
  assert.equal(f16BitsToF32(0x3c00), 1);
  assert.equal(f16BitsToF32(0xbc00), -1);
  assert.equal(f16BitsToF32(0x7bff), 65504);
  assert.equal(f16BitsToF32(0x0400), 2 ** -14, 'min normal 2^-14');
  assert.equal(f16BitsToF32(0x0001), 2 ** -24, 'min subnormal 2^-24');
  assert.equal(f16BitsToF32(0x03ff), 1023 * 2 ** -24, 'max subnormal');
  assert.equal(f16BitsToF32(0x7c00), Infinity);
  assert.equal(f16BitsToF32(0x7e00) instanceof Number || Number.isNaN(f16BitsToF32(0x7e00)), true);
  assert.ok(Number.isNaN(f16BitsToF32(0x7e00)));
  assert.ok(Number.isNaN(f16BitsToF32(0xfe00)));
  assert.equal(f16BitsToF32(0x3555), f16BitsToF32(0x3555)); // stable
});

// ------------------------------------------------------- round-to-nearest-even
test('halfway cases round to even', () => {
  // Region around 1 + 2^-11: fp16 ulp at [1,2) is 2^-10.
  // 1 + 2^-11 is the exact tie between 0x3c00 (even mantissa) and 0x3c01.
  const tie = Math.fround(1 + 2 ** -11);
  assert.equal(f32ToF16Bits(tie), 0x3c00, 'tie rounds to even mantissa (1.0)');
  // Just above the tie -> round up to 1 + 2^-10 (2^-23 is the fp32 ulp at 1.0).
  const above = Math.fround(1 + 2 ** -11 + 2 ** -23);
  assert.equal(f32ToF16Bits(above), 0x3c01);
  // Just below the tie -> round down to 1.0.
  const below = Math.fround(1 + 2 ** -11 - 2 ** -23);
  assert.equal(f32ToF16Bits(below), 0x3c00);
  // 1 + 3*2^-11 = halfway between 0x3c01 (odd) and 0x3c02 (even) -> 0x3c02.
  assert.equal(f32ToF16Bits(Math.fround(1 + 3 * 2 ** -11)), 0x3c02);
  // 1 + 2^-10 is exact and exactly on the fp16 grid -> 0x3c01.
  assert.equal(f32ToF16Bits(Math.fround(1 + 2 ** -10)), 0x3c01);
  // Exponent carry: 1.9990234375 (1 + 2047*2^-11) is the tie between
  // 0x3bff (odd mantissa) and 2.0 = 0x4000 (even) -> rounds to 2.0.
  assert.equal(f32ToF16Bits(Math.fround(1 + 2047 * 2 ** -11)), 0x4000);
  // Carry out of max finite through a NON-tie value: 65504 + 16 is the exact
  // tie (even -> inf); 65504 + 15.999 is closer to 65504.
  assert.equal(f32ToF16Bits(Math.fround(65504 + 15)), 0x7bff);
});

test('subnormal rounding ties to even', () => {
  // Grid: min subnormal 2^-24. Tie between 0 and 2^-24 is 2^-25 -> even (0).
  assert.equal(f32ToF16Bits(2 ** -25), 0x0000, 'tie at half of min subnormal -> 0 (even)');
  assert.equal(f32ToF16Bits(Math.fround(2 ** -25 + 2 ** -40)), 0x0001, 'just above tie -> 1');
  assert.equal(f32ToF16Bits(Math.fround(2 ** -25 - 2 ** -40)), 0x0000, 'just below tie -> 0');
  // Tie between 2^-24 (odd mantissa 1) and 2*2^-24 (even) -> even.
  assert.equal(f32ToF16Bits(3 * 2 ** -25), 0x0002);
  // Underflow to zero: below half of min subnormal.
  assert.equal(f32ToF16Bits(2 ** -26), 0x0000);
  assert.equal(f32ToF16Bits(-3 * 2 ** -25), 0x8002);
});

// ------------------------------------------------------- aggregate conversions
test('array helpers', () => {
  const f32 = new Float32Array([0, 1, -1, 0.1, 65504, 1e-8, NaN, Infinity]);
  const bits = f32ArrayToF16Bits(f32);
  assert.ok(bits instanceof Uint16Array);
  assert.equal(bits.length, f32.length);
  assert.equal(bits[1], 0x3c00);
  const back = f16DataToF32(bits);
  assert.ok(back instanceof Float32Array);
  assert.equal(back[1], 1);
  assert.equal(back[4], 65504);
  assert.equal(back[5], 0);
  assert.ok(Number.isNaN(back[6]));
  assert.equal(back[7], Infinity);
  // ArrayBuffer input path
  const fromBuf = f16DataToF32(bits.buffer);
  assert.equal(fromBuf[1], 1);
  assert.throws(() => f16DataToF32('nope'), /unsupported buffer type/);
  // f32ToF16 scalar convenience
  assert.equal(f32ToF16(0.1), f16BitsToF32(f32ToF16Bits(0.1)));
});

// ------------------------------------------------------------- roundtrip (10k)
test('roundtrip property over 10k random values', () => {
  const buf = new ArrayBuffer(4);
  const u32 = new Uint32Array(buf);
  const f32v = new Float32Array(buf);
  let checked = 0;
  for (let i = 0; i < 10000; i++) {
    // Bit-pattern noise: covers normals, subnormals, NaN/Inf payloads.
    u32[0] = (Math.random() * 0x100000000) >>> 0;
    const x = f32v[0];
    if (Number.isNaN(x)) continue;
    const bits = f32ToF16Bits(x);
    const back = f16BitsToF32(bits);
    assert.equal(back, Math.fround(f16BitsToF32(bits))); // trivially true; real check below
    assert.equal(bits, f32ToF16Bits(back), `re-encoding the f16 value must be idempotent (x=${x})`);
    // The decoded value must be the nearest f16 grid point: no f16 value is
    // strictly closer to x than `back` (ties allow either neighbor, but the
    // RNE choice is one of the two nearest).
    assert.ok(
      Math.abs(back - x) <= 0.5 * ulp16(bits) * 1.0000001 + 1e-30,
      `|back - x| must be <= half an fp16 ulp (x=${x}, back=${back})`
    );
    checked++;
  }
  assert.ok(checked > 9000, `expected >9000 non-NaN samples, got ${checked}`);
});

/** ulp of the binary16 value with bit pattern h, as a float32 step. */
function ulp16(h) {
  const exp = (h >>> 10) & 0x1f;
  if (exp === 0) return 2 ** -24;
  if (exp >= 0x1f) return Infinity;
  return 2 ** (exp - 15) * 2 ** -10;
}

// --------------------------------------------- cross-check vs engine Float16Array
test('exact bit equality vs Node Float16Array over 100k random values', { skip: !hasFloat16 && 'Float16Array unavailable in this Node' }, (t) => {
  const ref = new Float16Array(1);
  const N = 100000;
  const buf = new ArrayBuffer(4);
  const u32 = new Uint32Array(buf);
  const f32v = new Float32Array(buf);
  let match = 0;
  let compared = 0;
  let nanMatch = 0;
  for (let i = 0; i < N; i++) {
    // Mix of bit noise and magnitude-scaled randoms (more realistic tensors).
    if (i % 2 === 0) {
      u32[0] = (Math.random() * 0x100000000) >>> 0;
    } else {
      f32v[0] = (Math.random() * 2 - 1) * Math.pow(10, Math.random() * 9 - 4.5);
    }
    const x = f32v[0];
    ref[0] = x; // engine f32 -> f16 (RNE)
    const engineBits = new Uint16Array(ref.buffer)[0];
    const ourBits = f32ToF16Bits(x);
    compared++;
    if (Number.isNaN(x)) {
      if ((ourBits & 0x7e00) === (engineBits & 0x7e00) && (ourBits & 0x7e00) === 0x7e00) nanMatch++;
    } else if (ourBits === engineBits) {
      match++;
    } else if (process.env.VERBOSE_FP16) {
      console.log(`MISMATCH x=${x} ours=0x${ourBits.toString(16)} engine=0x${engineBits.toString(16)}`);
    }
  }
  console.log(`fp16 cross-check: ${match}/${compared} exact bit matches (non-NaN), ${nanMatch} NaN samples consistent`);
  assert.equal(match + nanMatch, compared, 'every value must match the engine bit-for-bit');
});

test('reference decoder matches DataView-style math', () => {
  // Independent decode: sign * exp * mant, computed with plain arithmetic.
  const decode = (h) => {
    const s = h & 0x8000 ? -1 : 1;
    const e = (h >>> 10) & 0x1f;
    const m = h & 0x03ff;
    if (e === 0) return s * m * 2 ** -24;
    if (e === 0x1f) return m ? NaN : s * Infinity;
    return s * (1 + m * 2 ** -10) * 2 ** (e - 15);
  };
  for (let h = 0; h < 0x8000; h++) {
    const a = f16BitsToF32(h);
    const b = decode(h);
    if (Number.isNaN(b)) assert.ok(Number.isNaN(a), `0x${h.toString(16)}`);
    else assert.equal(a, b, `bits 0x${h.toString(16).padStart(4, '0')}`);
  }
});

test('round-to-nearest-even is symmetric around zero', () => {
  for (const x of [0.1, 0.33333, 1 / 3, 2 ** -11, 65520, 1e-8, 3 * 2 ** -25]) {
    assert.equal(f32ToF16Bits(x) & 0x7fff, f32ToF16Bits(-x) & 0x7fff);
  }
  // 0.1 and 1/3 have no exact binary16 representation -> nearest grid point.
  const near01 = f32ToF16Bits(0.1);
  assert.ok(Math.abs(f16BitsToF32(near01) - 0.1) <= 0.5 * 2 ** -11 * 1.001);
  const near13 = f32ToF16Bits(0.33333);
  assert.ok(Math.abs(f16BitsToF32(near13) - 1 / 3) <= 0.5 * 2 ** -11 * 1.001);
});
