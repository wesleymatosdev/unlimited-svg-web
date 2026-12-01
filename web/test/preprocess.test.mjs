/**
 * Node tests for web/preprocess.mjs pure helpers, against Python/Pillow-
 * generated fixtures under fixtures/. Run: node web/test/preprocess.test.mjs
 *
 * Fixture provenance (generated with .venv/bin/python):
 *   bf16_case.json          1000 random fp32 in [-1,1] and torch
 *                           `.to(torch.bfloat16).float()` bit patterns
 *   geometry.json           ImageOps.contain/pad geometry from PIL itself
 *   <WxH_toS>_input_rgb.bin / _prepared_rgb.bin / _pixels.bin
 *                           random RGB image, ImageOps.pad(bicubic, gray 127)
 *                           output, and the bf16-rounded normalized CHW tensor
 *   composite_input_rgba.bin / composite_expected_rgb.bin
 *                           white.paste(rgba, mask=alpha) composite
 */
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

import {
  pyRound,
  letterboxGeometry,
  roundToBf16,
  normalize255,
  hwcToChw,
  compositeOverWhite,
  resampleBicubicPIL,
  padPixelsPIL,
  flattenAlphaPixels,
} from '../preprocess.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const FIX = path.join(HERE, 'fixtures');

let passed = 0;
let failed = 0;
const failures = [];

function check(name, fn) {
  try {
    fn();
    passed++;
    console.log(`  ok  ${name}`);
  } catch (err) {
    failed++;
    failures.push(`${name}: ${err.message}`);
    console.error(`FAIL  ${name}\n      ${err.message}`);
  }
}

function assert(cond, msg = 'assertion failed') {
  if (!cond) throw new Error(msg);
}

import { deepStrictEqual } from 'node:assert';

function readBits(strs) {
  const u32 = new Uint32Array(strs.length);
  for (let i = 0; i < strs.length; i++) u32[i] = parseInt(strs[i], 16);
  return new Float32Array(u32.buffer);
}

function readBin(name) {
  return new Uint8Array(readFileSync(path.join(FIX, name)));
}

const FIXTURE_SIZES = [
  ['37x23_to64', 37, 23, 64],
  ['300x120_to256', 300, 120, 256],
  ['2000x900_to512', 2000, 900, 512],
];

/* ---------------------------------------------------------- bf16 rounding */
check('bf16: 1000 random floats in [-1,1] match torch .to(bfloat16).float()', () => {
  const case_ = JSON.parse(readFileSync(path.join(FIX, 'bf16_case.json'), 'utf8'));
  const input = readBits(case_.input_bits);
  const expected = readBits(case_.expected_bits);
  assert(input.length === 1000, `expected 1000 samples, got ${input.length}`);
  const mismatches = [];
  for (let i = 0; i < input.length; i++) {
    const got = roundToBf16(input[i]);
    if (got !== expected[i]) mismatches.push(`#${i}: ${input[i]} -> ${got}, want ${expected[i]}`);
  }
  assert(mismatches.length === 0, `${mismatches.length}/1000 mismatches: ${mismatches.slice(0, 5).join('; ')}`);
});

check('bf16: known values (0.5, 1.0, -1.0, ties round to even mantissa)', () => {
  assert(roundToBf16(0.5) === 0.5, '0.5 must stay 0.5');
  assert(roundToBf16(1) === 1, '1.0 must stay 1.0');
  assert(roundToBf16(-1) === -1, '-1.0 must stay -1.0');
  assert(roundToBf16(0) === 0, '0 must stay 0');
  // 1.00390625 = 1 + 2^-8: bf16 has 7 mantissa bits, tie between
  // 1.0000000 and 1.0000001 steps of 2^-7 -> rounds to even (1.0)
  assert(roundToBf16(1.00390625) === 1, 'exact tie must round to even mantissa');
  // 1.005859375 = 1 + 3*2^-9 -> between steps, nearest is 1.0078125
  assert(roundToBf16(1.005859375) === 1.0078125, 'non-tie must round to nearest');
});

/* ------------------------------------------------------- letterbox geometry */
check('letterboxGeometry matches PIL contain/pad for 9 aspect ratios', () => {
  const cases = JSON.parse(readFileSync(path.join(FIX, 'geometry.json'), 'utf8'));
  for (const c of cases) {
    const geo = letterboxGeometry(c.w, c.h, c.size);
    const got = `${geo.width}x${geo.height}+${geo.offsetX}+${geo.offsetY}`;
    const want = `${c.drawWidth}x${c.drawHeight}+${c.offsetX}+${c.offsetY}`;
    assert(got === want, `${c.w}x${c.h} -> S=${c.size}: got ${got}, want ${want}`);
  }
});

check('letterboxGeometry: wide image centers vertically, tall horizontally', () => {
  const wide = letterboxGeometry(2000, 900, 512);
  assert(wide.width === 512 && wide.offsetX === 0, 'wide image must span full width');
  const tall = letterboxGeometry(900, 2000, 512);
  assert(tall.height === 512 && tall.offsetY === 0, 'tall image must span full height');
});

/* --------------------------------------------------- Pillow bicubic + pad */
for (const [name, w, h, S] of FIXTURE_SIZES) {
  check(`resampleBicubicPIL/padPixelsPIL bit-exact vs PIL for ${w}x${h} -> ${S}x${S}`, () => {
    const input = readBin(`${name}_input_rgb.bin`);
    const expected = readBin(`${name}_prepared_rgb.bin`);
    const got = padPixelsPIL(input, w, h, S);
    assert(got.length === expected.length, `length ${got.length} != ${expected.length}`);
    let diff = 0;
    let maxDiff = 0;
    for (let i = 0; i < got.length; i++) {
      if (got[i] !== expected[i]) {
        diff++;
        maxDiff = Math.max(maxDiff, Math.abs(got[i] - expected[i]));
      }
    }
    assert(diff === 0, `${diff}/${got.length} bytes differ (max ${maxDiff})`);
  });
}

check('resampleBicubicPIL is bit-exact vs PIL on a pure resize (no pad)', () => {
  // 300x120 -> 256x102: contain() target of the 300x120_to256 fixture
  const input = readBin('300x120_to256_input_rgb.bin');
  const padded = readBin('300x120_to256_prepared_rgb.bin');
  const resized = resampleBicubicPIL(input, 300, 120, 256, 102);
  // compare against the pasted region of the padded fixture
  const y0 = 77; // from geometry.json
  let diff = 0;
  for (let y = 0; y < 102; y++) {
    for (let x = 0; x < 256 * 3; x++) {
      if (resized[y * 256 * 3 + x] !== padded[((y0 + y) * 256) * 3 + x]) diff++;
    }
  }
  assert(diff === 0, `${diff} bytes differ in resized region`);
});

/* -------------------------------------------------------- HWC -> CHW tensor */
for (const [name, , , S] of FIXTURE_SIZES) {
  check(`hwcToChw + normalize255 + bf16 bit-exact vs Python tensor for ${name}`, () => {
    const rgb = readBin(`${name}_prepared_rgb.bin`);
    const expectedBuf = readFileSync(path.join(FIX, `${name}_pixels.bin`));
    const expected = new Float32Array(expectedBuf.buffer, expectedBuf.byteOffset, expectedBuf.byteLength / 4);
    const got = hwcToChw(rgb, S, S, 3);
    assert(got.length === 3 * S * S, `length ${got.length} != ${3 * S * S}`);
    let diff = 0;
    let maxDiff = 0;
    for (let i = 0; i < got.length; i++) {
      if (got[i] !== expected[i]) {
        diff++;
        maxDiff = Math.max(maxDiff, Math.abs(got[i] - expected[i]));
      }
    }
    assert(diff === 0, `${diff}/${got.length} floats differ (max ${maxDiff})`);
  });
}

check('hwcToChw: CHW layout — channel planes are contiguous', () => {
  // 2x1 RGB image, RGBA buffer (channels=4): pixel0=(10,128,255,a), pixel1=(0,255,64,a)
  const rgba = new Uint8Array([10, 128, 255, 255, 0, 255, 64, 255]);
  const got = hwcToChw(rgba, 2, 1, 4);
  assert(got.length === 6, `length ${got.length} != 6`);
  const nrm = (x) => roundToBf16(normalize255(x));
  // R plane first
  assert(got[0] === nrm(10) && got[1] === nrm(0), 'R plane must come first in CHW order');
  // G plane second
  assert(got[2] === nrm(128) && got[3] === nrm(255), 'G plane must come second in CHW order');
  // B plane last
  assert(got[4] === nrm(255) && got[5] === nrm(64), 'B plane must come last in CHW order');
});

check('normalize255: (x/255 - 0.5)/0.5 in float32 semantics (pre-bf16 fp32)', () => {
  assert(normalize255(0) === -1, '0 -> -1');
  assert(normalize255(255) === 1, '255 -> 1');
  // fp32 rounding at each torch step, exactly as ToTensor().div(255) + Normalize
  const fp32Pipeline = (x) => Math.fround(Math.fround(Math.fround(x / 255) - 0.5) / 0.5);
  for (const x of [127, 128, 64, 200, 31]) {
    assert(normalize255(x) === fp32Pipeline(x), `${x}: ${normalize255(x)} != ${fp32Pipeline(x)}`);
  }
});

/* --------------------------------------------------- alpha-over-white blend */
check('compositeOverWhite matches PIL white.paste(mask) on random 8x8 RGBA', () => {
  const rgba = readBin('composite_input_rgba.bin');
  const expected = readBin('composite_expected_rgb.bin');
  const got = flattenAlphaPixels(rgba);
  let diff = 0;
  for (let i = 0; i < got.length; i++) if (got[i] !== expected[i]) diff++;
  assert(diff === 0, `${diff}/${got.length} bytes differ`);
});

check('compositeOverWhite: alpha 0 -> white, alpha 255 -> source', () => {
  deepStrictEqual(compositeOverWhite(0, 0, 0, 0), [255, 255, 255], 'fully transparent -> white');
  deepStrictEqual(compositeOverWhite(10, 20, 30, 255), [10, 20, 30], 'opaque -> source');
  deepStrictEqual(compositeOverWhite(98, 0, 0, 192)[0], 137, 'known PIL blend value');
});

/* ------------------------------------------------------------------- report */
console.log(`\n${passed} passed, ${failed} failed`);
if (failed > 0) {
  console.error(failures.join('\n'));
  process.exit(1);
}
