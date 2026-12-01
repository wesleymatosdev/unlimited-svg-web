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
const VERBOSE = new URLSearchParams(location.search).has('verbose');
if (VERBOSE) ort.env.logLevel = 'verbose'; // wasm-side log filter: session options alone do not raise it

const LAYERS = 12, HEADS = 10, HEAD_DIM = 128, IMAGE_TOKEN = 128815;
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
const _err = console.error.bind(console), _warn = console.warn.bind(console);
const _push = (s) => { if (ortLog.length < 4000) ortLog.push(s); };
function hookOrtLog(a) {
  const s = a.map((x) => (typeof x === 'string' ? x : String(x))).join(' ');
  if (/ placed |Falling back|ERROR|Unsupported|not supported|CPUExecutionProvider|MemcpyToHost|MemcpyFromHost|JsExecutionProvider|Kernel|KernelDef|Type\(|Tensor type/.test(s)) {
    const line = s.replace(/\s+/g, ' ').slice(0, 320);
    _push(line);
    if (!VERBOSE) console.warn('ort: ' + line);
    return true;
  }
  return false;
}
console.error = (...a) => { if (!hookOrtLog(a)) _err(...a); };
console.warn = (...a) => { if (!hookOrtLog(a)) _warn(...a); };

// ------------------------------------------------------------------ GPU counters
const G = { dispatch: 0, submit: 0, bind: 0, buffers: 0, device: null };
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
      const CP = Object.getPrototypeOf(device.createCommandEncoder().beginComputePass());
      for (const m of ['dispatchWorkgroups', 'dispatchWorkgroupsIndirect']) {
        const o = CP[m];
        CP[m] = function (...c) { G.dispatch++; return o.apply(this, c); };
      }
      const origBind = device.createBindGroup.bind(device);
      device.createBindGroup = function (...c) { G.bind++; return origBind(...c); };
      const origCreateBuffer = device.createBuffer.bind(device);
      device.createBuffer = function (desc, ...rest) { G.buffers++; return origCreateBuffer(desc, ...rest); };
      G.device = device;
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
function gpuTensor(type, gpuBuffer, dims) { return new ort.Tensor({ location: 'gpu-buffer', type, gpuBuffer, dims }); }
// Fixed GPU buffers for the one-token graph (same design as web/app.mjs): every feed is reused each run (the
// contract graph capture needs), the KV cache is 24 app-owned buffers of `slots` slots, and each run's new K/V
// (2.5 KB per layer) is copied into slot `pos` after the run. `argmax` (8 bytes) is the only read-back.
// ORT exposes inputMetadata as a name-keyed object, a Map, or a per-position array depending on the build.
function inputShape(session, name) {
  const md = session.inputMetadata, i = session.inputNames.indexOf(name);
  const v = md instanceof Map ? md.get(name) : md?.[name] ?? (Array.isArray(md) ? md[i] : null);
  return v?.shape ?? v?.dims;
}
function decoderState(session) {
  const device = G.device, slots = inputShape(session, 'past_0_k')[2]; // fixed by the export
  const rowBytes = HEADS * HEAD_DIM * 2;
  const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
  const cache = kvNames.map(() => device.createBuffer({ size: slots * rowBytes, usage }));
  const idsBuf = device.createBuffer({ size: 16, usage }), posBuf = device.createBuffer({ size: 16, usage }); // int32 ids, fp32 pos
  const veBuf = device.createBuffer({ size: 1280 * 2, usage });
  const staging = device.createBuffer({ size: 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const feeds = {
    input_ids: gpuTensor('int32', idsBuf, [1, 1]), vision_embeds: gpuTensor('float16', veBuf, [1, 1280]), pos: gpuTensor('float32', posBuf, [1]),
  };
  kvNames.forEach((n, i) => { feeds[pastName(n)] = gpuTensor('float16', cache[i], [1, HEADS, slots, HEAD_DIM]); });
  return { slots, rowBytes, cache, idsBuf, posBuf, veBuf, staging, feeds };
}
function resetCache(D) {
  const e = G.device.createCommandEncoder();
  for (const b of D.cache) e.clearBuffer(b);
  G.device.queue.submit([e.finish()]);
}
// Each run's new K/V is [1, HEADS, 1, HEAD_DIM] (all heads contiguous) but a cache slot is [HEADS, slots, HEAD_DIM], so
// head h of slot `pos` lives at (h * slots + pos) * HEAD_DIM elements: one strided copy per head, per layer.
function copySlot(enc, out, D, pos) {
  const row = HEAD_DIM * 2;
  kvNames.forEach((n, i) => {
    for (let h = 0; h < HEADS; h++) enc.copyBufferToBuffer(out[newName(n)].gpuBuffer, h * row, D.cache[i], (h * D.slots + pos) * row, row);
  });
}
async function decodeStep(session, tok, pos, veRowBits, D) {
  const device = G.device, q = device.queue, enc = device.createCommandEncoder();
  q.writeBuffer(D.idsBuf, 0, new Int32Array([tok]));
  q.writeBuffer(D.posBuf, 0, new Float32Array([pos]));
  if (veRowBits) q.writeBuffer(D.veBuf, 0, veRowBits);
  const out = await session.run(D.feeds);
  copySlot(enc, out, D, pos);
  enc.copyBufferToBuffer(out.argmax.gpuBuffer, 0, D.staging, 0, 8);
  q.submit([enc.finish()]);
  await D.staging.mapAsync(GPUMapMode.READ);
  const id = Number(new BigInt64Array(D.staging.getMappedRange())[0]);
  D.staging.unmap();
  return { id, out };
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
    // Every output stays on the GPU (new K/V are copied into the app's cache; argmax is read back via a staging
    // buffer). Graph capture is on unless &nocapture: the graph is static by design.
    const capture = !q.has('nocapture');
    const preferredOutputLocation = {};
    for (const n of ['argmax', 'logits', ...kvNames.map(newName)]) preferredOutputLocation[n] = 'gpu-buffer';
    const verbose = q.has('verbose');
    const opts = { executionProviders: ['webgpu'], graphOptimizationLevel: q.get('opt') || 'all', preferredOutputLocation,
      logSeverityLevel: verbose ? 0 : 2, logVerbosityLevel: verbose ? 1 : 0 };
    result.sessionOpt = { graphOptimizationLevel: opts.graphOptimizationLevel };
    if (capture) opts.enableGraphCapture = true;
    if (externalData) opts.externalData = externalData;
    const t0 = performance.now();
    const modelFile = await resolveModelFile(modelDir);
    const session = await ort.InferenceSession.create(`${modelDir}/${modelFile}`, opts);
    result.session = {
      seconds: (performance.now() - t0) / 1000, capture,
      modelFile,
      externalData: externalData ? externalData.map((e) => e.path) : null,
      inputNames: session.inputNames, outputNames: session.outputNames,
      inputMetadataKind: Object.prototype.toString.call(session.inputMetadata),
      inputMetadataSample: JSON.stringify(session.inputMetadata instanceof Map ? [...session.inputMetadata].slice(0, 3) : session.inputMetadata).slice(0, 300),
    };

    // ---- prefill: one run per prompt token (static one-token graph), K/V copied into slot `pos`
    setStatus('prefill');
    const promptIds = manifest.prompt.input_ids;
    const veBits = f32ArrayToF16Bits(ve); // [273*1280] fp16 bits, one row per image slot
    const D = decoderState(session);
    result.session.cacheSlots = D.slots;
    resetCache(D);
    const prefillMs = [];
    const early = []; // per-position top-3 for the first positions (&dump), to localise a feed/weights divergence
    let out = null, pos = 0, imgSeen = 0;
    for (const tok of promptIds) {
      const ts = performance.now();
      const row = tok === IMAGE_TOKEN ? veBits.subarray(imgSeen++ * 1280, imgSeen * 1280) : null;
      out = await decodeStep(session, tok, pos++, row, D);
      prefillMs.push(performance.now() - ts);
      if (q.has('dump') && (pos <= 4 || (pos - 1) % 16 === 0 || pos === promptIds.length)) {
        const lg = await out.out.logits.getData();
        const idx = Array.from(lg.keys()).sort((a, b) => lg[b] - lg[a]).slice(0, 3);
        early.push({ pos: pos - 1, tok, argmax: out.id, argmaxGetData: Number((await out.out.argmax.getData())[0]), argmaxBuf: out.out.argmax.gpuBuffer?.size, logitsBuf: out.out.logits.gpuBuffer?.size,
          top3: idx.map((i) => [i, +lg[i].toFixed(2)]) });
        if (pos <= 4) { // in-graph ArgMax triage: NaN count, JS argmax, and the isolated ArgMax kernel on the very same logits buffer
          let nan = 0, best = 0; for (let i = 0; i < lg.length; i++) { if (!Number.isFinite(lg[i])) nan++; else if (lg[i] > lg[best]) best = i; }
          if (!window.__am) window.__am = await ort.InferenceSession.create('/models/toy/op-argmax_big.onnx', { executionProviders: ['webgpu'], preferredOutputLocation: 'gpu-buffer' });
          const dims = inputShape(window.__am, window.__am.inputNames[0]);
          const iso = await window.__am.run({ [window.__am.inputNames[0]]: gpuTensor('float32', out.out.logits.gpuBuffer, dims) });
          const isoV = await iso[window.__am.outputNames[0]].getData();
          early[early.length - 1].triage = { nan, jsArgmax: best, isoArgmax: Number(isoV[0]), isoInput: window.__am.inputNames[0], isoDims: dims, logit223: lg[223], logit4: lg[4] };
        }
        if (pos <= 2) { // K/V written into the cache this step, layer 0 and 11 (compare with the Python wrapper)
          const k0 = await out.out.new_0_k.getData(), v0 = await out.out.new_0_v.getData(), k11 = await out.out.new_11_k.getData();
          const stat = (a) => { let m = 0; for (const v of a) m = Math.max(m, Math.abs(v)); return { n: a.length, maxAbs: +m.toFixed(4), first4: Array.from(a.slice(0, 4)).map((v) => +v.toFixed(4)) }; };
          early.push({ pos: pos - 1, kv: { k0: stat(k0), v0: stat(v0), k11: stat(k11) } });
        }
      }
    }
    result.prefillEarly = early;
    const prefillS = prefillMs.reduce((a, b) => a + b, 0) / 1000;
    const prefillWarmMs = prefillMs.slice(3).reduce((a, b) => a + b, 0) / (prefillMs.length - 3); // skip 3: recording + JIT
    result.prefill = { seconds: prefillS, msPerRun: (prefillS * 1000) / prefillMs.length, msPerRunWarm: prefillWarmMs, promptLen: promptIds.length, first3Ms: prefillMs.slice(0, 3).map((v) => Math.round(v)) };

    const prefillId = out.id;
    result.prefill.argmax = prefillId;
    if (prefillLogits) {
      const f32 = await out.out.logits.getData(); // logits is fp32 [1, V] on the GPU (decodeStep returns {id, out})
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

    // ---- decode: one run per new token
    setStatus('decoding');
    const t2 = performance.now();
    const genIds = [prefillId];
    const stepMs = [];
    const g0 = { ...G };
    for (let s = 0; s < steps; s++) {
      const ts = performance.now();
      out = await decodeStep(session, genIds[genIds.length - 1], pos++, null, D);
      genIds.push(out.id);
      stepMs.push(performance.now() - ts);
    }
    const decodeS = (performance.now() - t2) / 1000;
    result.decode = {
      steps, seconds: decodeS, msPerToken: (decodeS * 1000) / steps, tokPerS: steps / decodeS,
      perStep: { dispatch: (G.dispatch - g0.dispatch) / steps, bind: (G.bind - g0.bind) / steps, submit: (G.submit - g0.submit) / steps, buffers: (G.buffers - g0.buffers) / steps },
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
