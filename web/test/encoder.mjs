// Encoder verification harness (see encoder.html). ES module, no build.
// Mirrors web/app.mjs: single-threaded wasm, WebGPU EP, GPU instrumentation,
// and capture of ORT placement/fallback/error lines from console.error.
import * as ort from '../node_modules/onnxruntime-web/dist/ort.webgpu.min.mjs';
import { loadImage, preparePixels } from '../preprocess.mjs';
import { f16DataToF32 } from './fp16.mjs';

ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;
ort.env.logLevel = 'warning';

const $ = (id) => document.getElementById(id);
const statusEl = $('status');
const outEl = $('out');

const params = new URLSearchParams(location.search);
const MODEL_URL = params.get('model') || '../models/encoder/unlsvg-encoder-fp32.onnx';
const FIXTURES = (params.get('fixtures') || './fixtures/encoder').replace(/\/?$/, '/');

const ortLines = [];
const _err = console.error.bind(console);
console.error = (...a) => {
  const s = a.map((x) => (typeof x === 'string' ? x : String(x))).join(' ');
  if (/^\[(?:onnxruntime|[VEWIF]):| placed |Falling back|ERROR/.test(s)) {
    const line = s.replace(/\s+/g, ' ').slice(0, 320);
    ortLines.push(line);
    statusEl.textContent = 'ort: ' + line;
  } else _err(...a);
};

// ---------------------------------------------------------------- GPU counters
const G = { dispatch: 0, submit: 0, mapAsync: 0, mapMs: 0, buffers: 0 };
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
      const origCreateShaderModule = device.createShaderModule.bind(device);
      device.createShaderModule = function (desc, ...rest) {
        const mod = origCreateShaderModule(desc, ...rest);
        const origGet = mod.getCompilationInfo.bind(mod);
        mod.getCompilationInfo = async function () {
          const info = await origGet();
          for (const m of info.messages) if (m.type === 'error') ortLines.push('shader error: ' + m.message.slice(0, 200) + ' @' + m.lineNum);
          return info;
        };
        return mod;
      };
      return device;
    };
    return adapter;
  };
}

// ------------------------------------------------------------------- fixtures
async function fetchBin(dir, spec, expectDtype = 'float32') {
  const res = await fetch(dir + spec.file);
  if (!res.ok) throw new Error(`fetch ${dir}${spec.file}: HTTP ${res.status}`);
  const buf = await res.arrayBuffer();
  const want = spec.shape.reduce((a, b) => a * b, 1) * 4;
  if (buf.byteLength !== want) throw new Error(`${spec.file}: byteLength ${buf.byteLength} != prod(shape)*4 = ${want}`);
  if (expectDtype !== 'float32') throw new Error(`unsupported fixture dtype ${expectDtype}`);
  return new Float32Array(buf);
}

// ---------------------------------------------------------------- comparisons
function cosine(a, aOff, b, bOff, len) {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < len; i++) {
    const x = a[aOff + i], y = b[bOff + i];
    dot += x * y; na += x * x; nb += y * y;
  }
  return dot / (Math.sqrt(na) * Math.sqrt(nb) || 1);
}

function compare(actual, expected, rowLen = 1280) {
  const n = Math.min(actual.length, expected.length);
  const rows = Math.floor(n / rowLen);
  let maxAbs = 0, sumAbs = 0, dot = 0, na = 0, nb = 0;
  let bf16Bad = 0, exact = 0;
  const rowCos = new Float64Array(rows);
  for (let r = 0; r < rows; r++) {
    let rd = 0, ra = 0, rb = 0;
    const off = r * rowLen;
    for (let i = 0; i < rowLen; i++) {
      const x = actual[off + i], y = expected[off + i];
      const d = Math.abs(x - y);
      if (d > maxAbs) maxAbs = d;
      sumAbs += d;
      if (x === y) exact++;
      if (d > 0.01 * (Math.abs(y) + 0.01)) bf16Bad++;
      rd += x * y; ra += x * x; rb += y * y;
    }
    dot += rd; na += ra; nb += rb;
    rowCos[r] = rd / (Math.sqrt(ra) * Math.sqrt(rb) || 1);
  }
  let rowCosMin = Infinity;
  for (const c of rowCos) if (c < rowCosMin) rowCosMin = c;
  return {
    n,
    maxAbsDiff: maxAbs,
    meanAbsDiff: sumAbs / n,
    cosine: dot / (Math.sqrt(na) * Math.sqrt(nb) || 1),
    perRowCosineMin: rowCosMin,
    bf16StyleRelBadFrac: bf16Bad / n, // fraction with |diff| > 0.01*(|expected|+0.01)
    exactlyEqualFrac: exact / n,
  };
}

// ----------------------------------------------------------------------- main
const result = {
  model: MODEL_URL,
  fixtures: FIXTURES,
  userAgent: navigator.userAgent,
  webgpu: false,
  ortLines,
};
window.__result = result;

function finish(ok, error) {
  result.status = ok ? 'DONE' : 'ERROR';
  if (error) result.error = { message: String(error?.message || error), stack: error?.stack || null };
  result.gpu = { ...G };
  statusEl.textContent = result.status + (error ? ` — ${result.error.message}` : '');
  outEl.textContent = JSON.stringify(result, null, 2);
}

try {
  instrumentGPU();
  if (!navigator.gpu) throw new Error('navigator.gpu is missing — WebGPU required');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('requestAdapter() returned null');
  result.webgpu = true;
  result.adapter = { ...(adapter.info || {}) };
  result.adapterLimits = {
    maxBufferMB: Math.round((adapter.limits?.maxStorageBufferBindingSize || 0) / 2 ** 20),
  };

  // ---- fixtures
  const manifest = await (await fetch(FIXTURES + 'manifest.json')).json();
  result.manifest = { ...manifest, pixels: { ...manifest.pixels }, vision_embeds_cpu: { ...manifest.vision_embeds_cpu } };
  const pixelsRef = await fetchBin(FIXTURES, manifest.pixels);
  const expected = await fetchBin(FIXTURES, manifest.vision_embeds_cpu);
  result.fixtureBytes = { pixels: pixelsRef.byteLength, vision_embeds_cpu: expected.byteLength };

  // ---- session
  const t0 = performance.now();
  const session = await ort.InferenceSession.create(MODEL_URL, {
    executionProviders: ['webgpu'], graphOptimizationLevel: 'all', logSeverityLevel: 2, logVerbosityLevel: 0,
  });
  result.sessionLoadS = (performance.now() - t0) / 1000;
  result.inputNames = session.inputNames;
  result.outputNames = session.outputNames;
  result.ortLines = ortLines;

  const runEncoder = async (pixelsF32) => {
    const t = performance.now();
    const feeds = { pixels: new ort.Tensor('float32', pixelsF32, [1, 3, 1024, 1024]) };
    const out = await session.run(feeds);
    const ve = out.vision_embeds;
    let f32;
    if (ve.type !== 'float16') {
      f32 = ve.data instanceof Float32Array ? ve.data : Float32Array.from(ve.data);
    } else {
      const raw = ve.location === 'gpu-buffer' ? await ve.getData() : ve.data;
      f32 = f16DataToF32(raw);
    }
    return { f32, dims: [...ve.dims], location: ve.location, type: ve.type, runS: (performance.now() - t) / 1000 };
  };

  // ---- RUN A: fixture pixels -> encoder -> compare with vision_embeds_cpu.bin
  {
    const r = await runEncoder(pixelsRef);
    result.runA = {
      dims: r.dims, outputLocation: r.location, outputType: r.type, runS: r.runS,
      compare: compare(r.f32, expected),
    };
  }

  // ---- RUN B: logo.png -> preprocess (Pillow-exact bicubic) -> pixels and encoder
  {
    const res = await fetch(FIXTURES + manifest.image);
    if (!res.ok) throw new Error(`fetch ${FIXTURES}${manifest.image}: HTTP ${res.status}`);
    const blob = await res.blob();
    const file = new File([blob], manifest.image, { type: blob.type || 'image/png' });
    const bitmap = await loadImage(file);
    result.runB = { imageSize: [bitmap.width, bitmap.height] };
    const t = performance.now();
    const prepared = preparePixels(bitmap, 1024, { resample: 'pil' });
    result.runB.preprocessS = (performance.now() - t) / 1000;
    result.runB.pixelsCompare = (() => {
      const n = Math.min(prepared.data.length, pixelsRef.length);
      let maxAbs = 0, sumAbs = 0, exact = 0;
      for (let i = 0; i < n; i++) {
        const d = Math.abs(prepared.data[i] - pixelsRef[i]);
        if (d > maxAbs) maxAbs = d;
        sumAbs += d;
        if (prepared.data[i] === pixelsRef[i]) exact++;
      }
      return { n, count: prepared.data.length, maxAbsDiff: maxAbs, meanAbsDiff: sumAbs / n, exactlyEqual: exact, exactlyEqualFrac: exact / n };
    })();
    const r = await runEncoder(prepared.data);
    result.runB.encoder = { dims: r.dims, outputLocation: r.location, runS: r.runS, compare: compare(r.f32, expected) };
  }

  finish(true);
} catch (e) {
  console.error(e);
  finish(false, e);
}
