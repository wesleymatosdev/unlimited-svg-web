// Decoder WebGPU test harness (see decoder.html). Runs the exported decoder ONNX graph
// (or the tiny stand-in with the identical I/O contract) against dumped fixtures.
//
// Usage: /test/decoder.html?model=<dir>&steps=<n>&fixtures=<dir>
//   model    model dir relative to /test/            default ../models/decoder
//   steps    number of decode steps after prefill    default: min(fixtures decode_ids, 64)
//   fixtures fixture dir relative to /test/          default ./fixtures/decoder
//
// Result is placed on window.__result (plain JSON) and rendered in <pre id="out">.
// document.getElementById('status').textContent ends with 'DONE'.
import * as ort from '../../node_modules/onnxruntime-web/dist/ort.webgpu.min.mjs';

// Single-threaded wasm, main thread — same as web/app.mjs.
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;
ort.env.logLevel = 'warning';

const LAYERS = 12, HEADS = 10, HEAD_DIM = 128;
const kvNames = [];
for (let i = 0; i < 2 * LAYERS; i++) kvNames.push(`${i % 2 === 0 ? 'k' : 'v'}${i >> 1}`); // k0, v0, ...
const pastName = (n) => `past_${n.slice(1)}_${n[0]}`, newName = (n) => `new_${n.slice(1)}_${n[0]}`;

// ------------------------------------------------------------------ status / output
const $ = (id) => document.getElementById(id);
function setStatus(s) { $('status').textContent = s; }
function render(result) {
  $('out').textContent = JSON.stringify(result, null, 2);
}

// ORT writes EP-placement + errors through console.error; keep the useful lines.
const ortLog = [];
const _err = console.error.bind(console);
console.error = (...a) => {
  const s = a.map((x) => (typeof x === 'string' ? x : String(x))).join(' ');
  if (/ placed |Falling back|ERROR/.test(s)) {
    const line = s.replace(/\s+/g, ' ').slice(0, 320);
    ortLog.push(line);
    console.warn('ort: ' + line);
  } else _err(...a);
};

// ------------------------------------------------------------------ GPU counters
const G = { dispatch: 0, submit: 0, buffers: 0 };
function instrumentGPU() {
  if (!navigator.gpu) return;
  const P = Object.getPrototypeOf(navigator.gpu);
  if (P.__instrumented) return;
  P.__instrumented = true;
  const origRequest = P.requestAdapter;
  P.requestAdapter = async function (...a) {
    const adapter = await origRequest.apply(this, a);
    const origDevice = adapter.requestDevice;
    adapter.requestDevice = async function (...b) {
      const device = await origDevice.apply(this, b);
      const QP = Object.getPrototypeOf(device.queue);
      const origSubmit = QP.submit;
      QP.submit = function (...c) { G.submit++; return origSubmit.apply(this, c); };
      const CP = Object.getPrototypeOf(device.createCommandEncoder());
      for (const m of ['dispatchWorkgroups', 'dispatchWorkgroupsIndirect']) {
        const o = CP[m];
        CP[m] = function (...c) { G.dispatch++; return o.apply(this, c); };
      }
      const origCreateBuffer = device.createBuffer.bind(device);
      device.createBuffer = function (desc, ...rest) { G.buffers++; return origCreateBuffer(desc, ...rest); };
      return device;
    };
    return adapter;
  };
}

// ------------------------------------------------------------------ float16 <-> float32
// f32 -> f16 bits, round-to-nearest-even, bit-exact with numpy's float16 casting
// (verified against np.float16 over 20k random + edge values).
const _f32 = new Float32Array(1);
const _i32 = new Int32Array(_f32.buffer);
export function f32ToF16Bits(val) {
  _f32[0] = val;
  const x = _i32[0];
  const bits = (x >> 16) & 0x8000;
  const exp = (x >> 23) & 0xff;
  const man = x & 0x7fffff;
  if (exp === 255) return man ? (bits | 0x7e00) : (bits | 0x7c00); // NaN / Inf
  if (exp > 142) return bits | 0x7c00;                             // overflow -> Inf
  const M = 0x800000 + man;                                        // value = M * 2^(exp-150)
  const roundNE = (q, r, half) => (r > half || (r === half && (q & 1))) ? q + 1 : q;
  if (exp < 113) {                                                 // half subnormal (ULP 2^-24)
    const shift = 126 - exp;                                       // q = M >> shift, >= 13
    if (shift > 24) return bits;                                   // < 2^-25 -> rounds to zero
    const q = roundNE(M >>> shift, M & ((1 << shift) - 1), 1 << (shift - 1));
    return q >= 1024 ? (bits | (1 << 10)) : (bits | q);            // q==1024 -> smallest normal
  }
  let q = roundNE(M >> 13, M & 0x1fff, 0x1000);                    // normal (ULP 2^(e_h-25))
  let e_h = exp - 112;
  if (q === 2048) { q = 1024; e_h += 1; }                          // mantissa carry into exponent
  if (e_h >= 31) return bits | 0x7c00;                             // rounds up to Inf
  return bits | (e_h << 10) | (q - 1024);
}
// f16 bits -> f32 value.
export function f16BitsToF32(h) {
  const s = (h & 0x8000) !== 0;
  const e = (h & 0x7c00) >> 10;
  const f = h & 0x03ff;
  let v;
  if (e === 0) v = f * 2 ** -24;
  else if (e === 31) v = f ? NaN : Infinity;
  else v = (1 + f / 1024) * 2 ** (e - 15);
  return s ? -v : v;
}
export function f32ArrayToF16Bits(f32) {
  const out = new Uint16Array(f32.length);
  for (let i = 0; i < f32.length; i++) out[i] = f32ToF16Bits(f32[i]);
  return out;
}
export function f16BitsToF32Array(u16) {
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) out[i] = f16BitsToF32(u16[i]);
  return out;
}

// ------------------------------------------------------------------ helpers
async function fetchBin(dir, name) {
  const r = await fetch(`${dir}/${name}`);
  if (!r.ok) throw new Error(`fetch ${dir}/${name}: HTTP ${r.status}`);
  return new Float32Array(await r.arrayBuffer());
}
async function loadExternalData(dir) {
  const r = await fetch(`${dir}/external-data.json`);
  if (!r.ok) return null; // 404 -> model has no external data; omit the option entirely
  const locs = await r.json();
  return locs.map((l) => ({ data: `${dir}/${l}`, path: l }));
}
function idsTensor(ids) {
  return new ort.Tensor('int64', BigInt64Array.from(ids.map(BigInt)), [1, ids.length]);
}
function emptyPast() {
  const o = {};
  for (const n of kvNames) o[pastName(n)] = new ort.Tensor('float16', new Uint16Array(0), [1, HEADS, 0, HEAD_DIM]);
  return o;
}
// Values of an output tensor whether it landed on the GPU (getData) or CPU (.data).
async function tensorValues(t) {
  if (t.getData) return await t.getData();
  return t.data;
}
function firstDivergence(a, b) {
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) if (a[i] !== b[i]) return i;
  return a.length === b.length ? null : n;
}

// ------------------------------------------------------------------ main
export async function run() {
  const result = { params: {}, gpu: null, session: null, prefill: null, decode: null, compare: null, ortLog };
  try {
    const q = new URLSearchParams(location.search);
    const modelDir = q.get('model') || '../models/decoder';
    const fixturesDir = q.get('fixtures') || './fixtures/decoder';
    const stepsParam = q.get('steps');
    result.params = { modelDir, fixturesDir, steps: stepsParam };

    setStatus('checking WebGPU');
    instrumentGPU();
    if (!navigator.gpu) throw new Error('navigator.gpu is missing — WebGPU must be enabled');
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new Error('requestAdapter() returned null');
    const info = adapter.info || {};
    result.gpu = {
      vendor: info.vendor || null, architecture: info.architecture || null,
      description: info.description || null,
      maxBufferBytes: adapter.limits ? adapter.limits.maxBufferSize : null,
    };

    setStatus('loading fixtures');
    const manifest = await (await fetch(`${fixturesDir}/manifest.json`)).json();
    result.manifest = { source: manifest.source, decode_ids: manifest.decode_ids, prefill_argmax: manifest.prefill_argmax };
    const ve = await fetchBin(fixturesDir, manifest.vision_embeds.file); // [273,1280] fp32
    const prefillLogits = manifest.prefill_logits
      ? await fetchBin(fixturesDir, manifest.prefill_logits.file) : null; // [129280] fp32 or null

    const steps = stepsParam !== null ? parseInt(stepsParam, 10)
      : Math.min(manifest.decode_ids.length || 64, 64);

    setStatus('creating session');
    const externalData = await loadExternalData(modelDir);
    // KV + logits stay on the GPU and are fed straight back in; only argmax lands on the CPU.
    const preferredOutputLocation = { logits: 'gpu-buffer' };
    for (const n of kvNames) preferredOutputLocation[newName(n)] = 'gpu-buffer';
    const opts = { executionProviders: ['webgpu'], graphOptimizationLevel: 'all', preferredOutputLocation };
    if (externalData) opts.externalData = externalData;
    const t0 = performance.now();
    const modelFile = await resolveModelFile(modelDir);
    const session = await ort.InferenceSession.create(`${modelDir}/${modelFile}`, opts);
    result.session = {
      seconds: (performance.now() - t0) / 1000,
      modelFile,
      externalData: externalData ? externalData.map((e) => e.path) : null,
      inputNames: session.inputNames, outputNames: session.outputNames,
    };

    // ---- prefill: T=276, P=0, vision_embeds cast fp32 -> fp16 in JS
    setStatus('prefill');
    const promptIds = manifest.prompt.input_ids;
    const veT = new ort.Tensor('float16', f32ArrayToF16Bits(ve), [1, ve.length / 1280, 1280]);
    const t1 = performance.now();
    let out = await session.run({ input_ids: idsTensor(promptIds), vision_embeds: veT, ...emptyPast() });
    const prefillCold = (performance.now() - t1) / 1000;
    // second identical run = steady state (first run pays WebGPU shader JIT for the prefill shapes)
    const t1b = performance.now();
    out = await session.run({ input_ids: idsTensor(promptIds), vision_embeds: veT, ...emptyPast() });
    const prefillWarm = (performance.now() - t1b) / 1000;
    result.prefill = { seconds: prefillCold, secondsWarm: prefillWarm, promptLen: promptIds.length };

    const prefillId = Number((await tensorValues(out.argmax))[0]);
    result.prefill.argmax = prefillId;
    if (prefillLogits) {
      const bits = await tensorValues(out.logits); // Uint16Array of fp16 bits
      const f32 = f16BitsToF32Array(bits instanceof Uint16Array ? bits : new Uint16Array(bits.buffer, bits.byteOffset, bits.length / 2));
      let maxAbs = 0, sumAbs = 0;
      for (let i = 0; i < f32.length; i++) {
        const d = Math.abs(f32[i] - prefillLogits[i]);
        if (d > maxAbs) maxAbs = d;
        sumAbs += d;
      }
      result.prefill.logitsDiff = { maxAbs, meanAbs: sumAbs / f32.length, n: f32.length };
    } else {
      result.prefill.logitsDiff = null; // no prefill_logits fixture
    }

    // ---- decode: T=1 steps, feed new_* back
    setStatus('decoding');
    const t2 = performance.now();
    const genIds = [prefillId];
    const stepMs = [];
    for (let s = 0; s < steps; s++) {
      const ts = performance.now();
      const feeds = { input_ids: idsTensor([genIds[genIds.length - 1]]), vision_embeds: veT };
      for (const n of kvNames) feeds[pastName(n)] = out[newName(n)];
      const prev = out;
      out = await session.run(feeds);
      genIds.push(Number((await tensorValues(out.argmax))[0]));
      for (const t of Object.values(prev)) t.dispose?.(); // release GPU-resident KV outputs (ORT does not do this itself)
      stepMs.push(performance.now() - ts);
    }
    const decodeS = (performance.now() - t2) / 1000;
    // steady state = skip the first 3 steps (decode-shape shader JIT lands there)
    const warm = stepMs.slice(3);
    const warmS = warm.reduce((a, b) => a + b, 0) / 1000;
    // mean ms per 50-step bucket -> shows rate drift over a long generation (GC / GPU-buffer growth)
    const bucketMs = [];
    for (let b = 0; b < stepMs.length; b += 50) bucketMs.push(Math.round(stepMs.slice(b, b + 50).reduce((a, c) => a + c, 0) / Math.min(50, stepMs.length - b)));
    result.decode = {
      steps, seconds: decodeS, msPerToken: (decodeS * 1000) / steps, tokPerS: steps / decodeS,
      msPerTokenWarm: warm.length ? (warmS * 1000) / warm.length : null,
      tokPerSWarm: warm.length ? warm.length / warmS : null,
      stepMsFirst3: stepMs.slice(0, 3).map((v) => Math.round(v)),
      bucketMsPer50: bucketMs,
    };

    // ---- compare against fixtures
    const refIds = manifest.decode_ids || [];
    const agree = refIds.reduce((acc, id, i) => acc + (genIds[i] === id ? 1 : 0), 0);
    result.compare = {
      prefillArgmax: { got: prefillId, expected: manifest.prefill_argmax, match: prefillId === manifest.prefill_argmax },
      decodeIds: {
        agreeCount: agree, of: Math.min(genIds.length, refIds.length),
        firstDivergence: firstDivergence(genIds, refIds),
        got: genIds.slice(0, 32), expected: refIds.slice(0, 32),
      },
    };

    result.gpuCounters = { ...G, note: 'dispatches / submits / buffers created since instrumentation' };
    result.ortLog = ortLog.slice();
    result.status = 'DONE';
    window.__result = result;
    render(result);
    setStatus('DONE');
  } catch (e) {
    result.error = { message: String(e && e.message || e), stack: e && e.stack || null, ortLog: ortLog.slice() };
    result.status = 'ERROR';
    window.__result = result;
    render(result);
    setStatus('ERROR — see window.__result.error');
  }
}

// The model file name varies between the real export (unlsvg-decoder-fp16.onnx) and stand-ins
// (e.g. unlsvg-decoder-tiny.onnx): probe the conventional candidates in the model dir.
const MODEL_FILE_CANDIDATES = ['unlsvg-decoder-fp16.onnx', 'unlsvg-decoder-tiny.onnx'];
async function resolveModelFile(dir) {
  for (const name of MODEL_FILE_CANDIDATES) {
    const r = await fetch(`${dir}/${name}`, { method: 'HEAD' });
    if (r.ok) return name;
  }
  throw new Error(`no *.onnx found in ${dir} (tried ${MODEL_FILE_CANDIDATES.join(', ')})`);
}
