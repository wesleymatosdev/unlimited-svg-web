// Unlimited-SVG in the browser: image → SAM+CLIP encoder → DeepseekV2-MoE decoder → SVG text.
// Everything runs in this tab on WebGPU; no upload leaves the machine.
import * as ort from './ort/ort.webgpu.min.mjs'; // scripts/build_site.sh copies the ORT-Web runtime here (gitignored)
import { extractSvg, openElements, prefixOf, repairPartial, sanitizeXml } from './svgtools.mjs';
import { CACHE_NAME, formatProgress, shouldRetry, retryDelayMs, mapLimit } from './modelfetch.mjs';
import { loadImage, preparePixels } from './preprocess.mjs';
import { loadVocab, createDetokenizer } from './detokenize.mjs';

// Single-threaded wasm: no cross-origin isolation on the dev server, and the CPU work is tiny (every kernel runs
// on WebGPU; only the 8-byte argmax comes back per token). Keep the session on the main thread (proxy=false).
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;
ort.env.logLevel = 'warning';
// ORT 1.22 resolves a *string* wasmPaths against its own script URL (./ort/), which doubled the path
// (…/ort/ort/…) and left InferenceSession.create() pending forever. Pass exact URLs instead.
ort.env.wasm.wasmPaths = {
  mjs: new URL('./ort/ort-wasm-simd-threaded.jsep.mjs', import.meta.url).href,
  wasm: new URL('./ort/ort-wasm-simd-threaded.jsep.wasm', import.meta.url).href,
}; // wasm glue (.mjs) + binary sit next to the bundle
// Ask for the discrete GPU: on dual-GPU Windows laptops Chrome's default adapter can be the integrated one, which
// makes this dispatch-bound decoder several times slower (and the UI would report the wrong adapter).
ort.env.webgpu.powerPreference = 'high-performance';

const LAYERS = 12, HEADS = 10, HEAD_DIM = 128;
const EOS = 1n, IMAGE_TOKEN = 128815, IMAGE_SLOTS = 273;
const MODEL_CONTEXT = 32768; // unlsvg/config.json max_position_embeddings: the positions the model was trained for
const TEXT_IDS = [125430, 28];            // " SVG:"  (reference/1024/prompt.json)
const BOS = 0;
// Model files live in ./models (local export). A deployed site ships config.json = {"models": "<https base>"} — the
// Hugging Face repo for the public build — and ?models=<base> overrides both; resolved once in init().
let ENC_DIR = './models/encoder', DEC_DIR = './models/decoder';
let ENC_MODEL = `${ENC_DIR}/unlsvg-encoder-fp32.onnx`, DEC_MODEL = `${DEC_DIR}/unlsvg-decoder-fp16.onnx`;
function setModelBase(base) {
  ENC_DIR = `${base}/encoder`; DEC_DIR = `${base}/decoder`;
  ENC_MODEL = `${ENC_DIR}/unlsvg-encoder-fp32.onnx`; DEC_MODEL = `${DEC_DIR}/unlsvg-decoder-fp16.onnx`;
  ENC_MODEL = new URL(ENC_MODEL, location.href).href; DEC_DIR = new URL(`${DEC_DIR}/`, location.href).href; // absolute: Cache Storage keys
  log(`models: ${base}`);
}
async function resolveModelBase() {
  const clean = (s) => s.trim().replace(/\/+$/, '');
  const q = PARAMS.get('models');
  if (q) return clean(q);
  try { const c = await (await fetch('./config.json', { cache: 'no-cache' })).json(); if (c.models) return clean(c.models); } catch { /* no config.json: local export in ./models */ }
  return './models';
}

const $ = (id) => document.getElementById(id);
const ui = {
  gpu: $('gpu'), gpurow: $('gpurow'), bar: $('bar').firstElementChild, stage: $('stage'), timing: $('timing'), tok: $('tok'), tps: $('tps'),
  log: $('log'), drop: $('drop'), file: $('file'), inbody: $('drop').parentElement, ininfo: $('ininfo'), outinfo: $('outinfo'), svgpane: $('svgpane'),
  stop: $('stop'), download: $('download'), raw: $('rawtext'),
  barEl: $('bar'), rawdetails: $('rawdetails'), rawinfo: $('rawinfo'),
};
// ?replay=<url>[&tokps=21] streams a recorded model output through the exact UI path with no model loaded
// (dev seam: lets the streaming preview / raw panel be exercised in a tab that holds no GPU memory).
const PARAMS = new URLSearchParams(location.search);
const REPLAY = PARAMS.get('replay'), REPLAY_TOKPS = Number(PARAMS.get('tokps')) || 21, REPLAY_PREFILL = Number(PARAMS.get('prefill')) || 0;
// ?max_tokens=N = new tokens to generate (what the status bar counts; upstream's max_new_tokens), clamped to the
// model's context minus the prompt. Default: that whole room. Upstream's demo defaults to 8192; dense images exceed
// it, and the run used to end as a silent truncation.
const MAX_TOKENS_PARAM = Number(PARAMS.get('max_tokens'));
// &profile: ORT's per-kernel GPU timestamps (needs 'timestamp-query'), summarized per kernel type after a run.
const PROFILE = PARAMS.has('profile'), PROF = { on: false, recs: [] };
// Graph capture is the default: ORT records the dispatch list on the first run and replays it (the JS encode was
// ~40 ms of every ~85 ms token). The decoder graph is static (one token per run, fixed cache slots, GPU-only I/O)
// precisely so this works; &nocapture runs the same graph eagerly (A/B measurement), and a session that cannot be
// captured falls back to eager automatically.
const CAPTURE = !PARAMS.has('nocapture');
async function summarizeProfile(tokens, secs) {
  await new Promise((r) => setTimeout(r, 800)); // the last flushes resolve through mapAsync
  const by = new Map();
  for (const r of PROF.recs) { const k = `${r.kernelType}|${r.kernelName}`; const g = by.get(k) || { n: 0, us: 0 }; g.n++; g.us += (r.endTime - r.startTime) / 1000; by.set(k, g); }
  const rows = [...by].map(([k, g]) => ({ k, n: g.n, perTok: g.n / tokens, usPerTok: g.us / tokens })).sort((a, b) => b.usPerTok - a.usPerTok);
  const tot = rows.reduce((s, r) => ({ n: s.n + r.n, us: s.us + r.usPerTok }), { n: 0, us: 0 });
  log(`profile: ${tot.n} dispatches over ${tokens} tokens = ${(tot.n / tokens).toFixed(0)} per token · GPU busy ${(tot.us / 1000).toFixed(1)} ms/token (sum of kernels) · wall ${(secs * 1000 / tokens).toFixed(1)} ms/token`);
  for (const r of rows.slice(0, 16)) log(`  ${r.k.padEnd(34)} ${r.perTok.toFixed(1).padStart(6)}/tok · ${(r.usPerTok / r.perTok).toFixed(1).padStart(7)} µs each · ${(r.usPerTok / 1000).toFixed(2)} ms/tok`);
  window.__profile = rows;
}
function tokenBudget(promptLen) {
  const room = Math.min(MODEL_CONTEXT, DST?.slots ?? MODEL_CONTEXT) - promptLen; // the cache has DST.slots slots
  return MAX_TOKENS_PARAM > 0 ? Math.min(Math.floor(MAX_TOKENS_PARAM), room) : room;
}

// ----------------------------------------------------------------------------- logging
function log(msg, cls = '') {
  const d = document.createElement('div');
  if (cls) d.className = cls;
  d.textContent = msg;
  ui.log.appendChild(d);
  ui.log.scrollTop = ui.log.scrollHeight;
}
// ORT writes EP-placement + errors through console.error; keep the useful lines visible.
const _err = console.error.bind(console);
console.error = (...a) => {
  const s = a.map((x) => (typeof x === 'string' ? x : String(x))).join(' ');
  if (/^\[(?:onnxruntime|[VEWIF]):| placed |Falling back|ERROR/.test(s)) {
    log('ort: ' + s.replace(/\s+/g, ' ').slice(0, 320), 'muted');
  } else _err(...a);
};

function setStage(name) { ui.stage.textContent = name; }
function setProgress(f) { ui.bar.style.width = `${Math.round(f * 100)}%`; }
// Phases that compute inside one opaque ORT/WebGPU call have no progress callback: show motion, not a frozen bar.
function setBusy(on) { ui.barEl.classList.toggle('busy', on); }
// Status line inside the output pane while there is nothing drawable yet (never a blank pane).
let capEl = null;
function caption(msg) {
  if (capEl && !capEl.isConnected) capEl = null; // renderSvg() replaced the pane's children
  if (!msg) { capEl?.remove(); capEl = null; return; }
  if (!capEl) { capEl = document.createElement('div'); capEl.className = 'cap'; ui.svgpane.appendChild(capEl); }
  capEl.textContent = msg;
}

// ----------------------------------------------------------------------------- model downloads
// ORT's own fetches are opaque: a cross-origin host without Timing-Allow-Origin (Hugging Face) reports zero
// bytes, and nothing persists between loads. So every model file is fetched here — streamed with bytes / rate /
// ETA, retried on 429 and transient 5xx — and a complete read is stored in Cache Storage so later loads come
// from disk. Only GETs to the model host leave the tab.
const ENC_BYTES = 1603944488;                  // unlsvg-encoder-fp32.onnx (one file)
const DEC_BYTES = 5871866859;                  // unlsvg-decoder-fp16.onnx + its 145 external files (see README)
const gib = (b) => `${(b / 2 ** 30).toFixed(2)} GiB`;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const DL = { bytes: 0, total: 0, t0: 0, lastUi: 0, fromCache: false, persisted: false, cacheState: 'off' }; // one phase at a time
let modelCache = null;
async function openModelCache() {
  if (modelCache === null) { try { modelCache = await caches.open(CACHE_NAME); DL.cacheState = 'on'; } catch { modelCache = false; } }
  return modelCache || null;
}
function dlStart(total) { Object.assign(DL, { bytes: 0, total, t0: performance.now(), lastUi: 0, fromCache: false }); }
// Accounting only: DL.bytes += n; the phase's (bytes, total, bytes/s) callback fires at most every 100 ms
// (always on completion) — one DOM write per 64 KB chunk kept the main thread busy for the whole download.
function dlTick(n, onProgress) {
  DL.bytes += n;
  const now = performance.now();
  if (!onProgress || (now - DL.lastUi < 100 && DL.bytes < DL.total)) return;
  DL.lastUi = now;
  const dt = (now - DL.t0) / 1000;
  onProgress(DL.bytes, DL.total, DL.fromCache ? 0 : dt > 0.5 ? DL.bytes / dt : 0);
}
// Stream a body into one Uint8Array, preallocated when Content-Length is present (no 1.6 GB concat copy).
async function readAll(res, onChunk) {
  const len = Number(res.headers.get('Content-Length')) || 0;
  let buf = len ? new Uint8Array(len) : null, inBuf = 0, total = 0;
  const extra = [];
  const reader = res.body.getReader();
  for (let i = 0;; i++) {
    const { done, value } = await reader.read();
    if (done) break;
    if (buf && inBuf + value.byteLength <= len) { buf.set(value, inBuf); inBuf += value.byteLength; }
    else { if (buf) { extra.push(buf.subarray(0, inBuf)); buf = null; } extra.push(value); } // wrong/absent length
    total += value.byteLength; onChunk?.(value.byteLength);
    // A fast source keeps the stream buffer full, so this loop would run entirely on microtasks and starve
    // rendering; hand the event loop a turn every ~4 MB.
    if ((i & 63) === 63) await new Promise((r) => setTimeout(r, 0));
  }
  if (buf) return buf;
  const out = new Uint8Array(total); let o = 0;
  for (const c of extra) { out.set(c, o); o += c.byteLength; }
  return out;
}
class HttpError extends Error { constructor(status, retryAfter, file) { super(`HTTP ${status} fetching ${file}`); this.status = status; this.retryAfter = retryAfter; } }
// One model file as bytes: Cache Storage first, else the network (up to 5 attempts); only complete reads get cached.
// onBytes(n) receives chunk sizes for the phase's accounting (dlTick); it is not a progress callback.
async function fetchModel(url, onBytes) {
  const cache = await openModelCache();
  const hit = cache && await cache.match(url).catch(() => null);
  if (hit) { DL.fromCache = true; const buf = new Uint8Array(await hit.arrayBuffer()); onBytes?.(buf.byteLength); return buf; }
  for (let attempt = 0, got = 0;; attempt++) {
    let res, buf;
    try {
      res = await fetch(url);
      if (!res.ok) throw new HttpError(res.status, res.headers.get('Retry-After'), url.split('/').pop());
      buf = await readAll(res, (n) => { got += n; onBytes?.(n); });
    } catch (e) {
      DL.bytes -= got; got = 0; // the attempt is discarded, so are its bytes
      try { await res?.body?.cancel(); } catch { /* already consumed */ }
      if (attempt >= 4 || !shouldRetry(e?.status || 0)) throw e;
      const wait = retryDelayMs(attempt, e?.retryAfter);
      log(`${e?.status ? `HTTP ${e.status}` : e?.name || 'Error'} from the model host · retrying in ${Math.round(wait / 1000)} s`, 'muted');
      await sleep(wait);
      continue;
    }
    // Awaited on purpose: Cache Storage discards an entry whose body is still being written when the tab goes
    // away, so an un-awaited put silently lost the 1.6 GB encoder whenever the page was left soon after "ready".
    if (cache) await cache.put(url, new Response(buf, { headers: { 'Content-Type': 'application/octet-stream', 'Content-Length': String(buf.byteLength) } })).catch(() => { DL.cacheState = 'quota'; });
    return buf;
  }
}
async function fetchModelJson(url) { return JSON.parse(new TextDecoder().decode(await fetchModel(url))); }

// ----------------------------------------------------------------------------- WebGPU counters (proof of GPU residency)
const G = { dispatch: 0, submit: 0, mapAsync: 0, mapMs: 0, buffers: 0, device: null };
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
      G.device = device; // ORT's device: the app's fixed input/cache buffers must live on it too
      const QP = Object.getPrototypeOf(device.queue);
      const origSubmit = QP.submit;
      QP.submit = function (...c) { G.submit++; return origSubmit.apply(this, c); };
      const CP = Object.getPrototypeOf(device.createCommandEncoder().beginComputePass()); // the compute-pass encoder, not the command encoder
      for (const m of ['dispatchWorkgroups', 'dispatchWorkgroupsIndirect']) {
        const o = CP[m];
        CP[m] = function (...c) { G.dispatch++; return o.apply(this, c); };
      }
      const origCreateBuffer = device.createBuffer.bind(device);
      device.createBuffer = function (desc, ...rest) { G.buffers++; return origCreateBuffer(desc, ...rest); };
      const BP = Object.getPrototypeOf(device.createBuffer({ size: 4, usage: GPUBufferUsage.COPY_DST }));
      const origMapAsync = BP.mapAsync;
      BP.mapAsync = async function (...c) { G.mapAsync++; const t = performance.now(); try { return await origMapAsync.apply(this, c); } finally { G.mapMs += performance.now() - t; } };
      const origCreateShaderModule = device.createShaderModule.bind(device);
      device.createShaderModule = function (desc, ...rest) {
        const mod = origCreateShaderModule(desc, ...rest);
        const origGet = mod.getCompilationInfo.bind(mod);
        mod.getCompilationInfo = async function () {
          const info = await origGet();
          for (const m of info.messages) if (m.type === 'error') log(`shader: ${m.message.slice(0, 200)} @${m.lineNum}`, 'err');
          return info;
        };
        return mod;
      };
      return device;
    };
    return adapter;
  };
}

// ----------------------------------------------------------------------------- SVG partial rendering (text side: svgtools.mjs)
function parseError(svgText) {
  const doc = new DOMParser().parseFromString(svgText, 'image/svg+xml');
  const err = doc.querySelector('parsererror');
  if (!err) return null;
  const m = /error on line \d+ at column \d+:\s*([^\n]{0,120})/.exec(err.textContent);
  return m ? m[1].trim() : err.textContent.trim().slice(0, 120);
}
function renderSvg(svgText) {
  const doc = new DOMParser().parseFromString(sanitizeXml(svgText), 'image/svg+xml');
  if (doc.querySelector('parsererror')) return false;
  const svg = doc.documentElement;
  svg.setAttribute('width', '100%');
  svg.setAttribute('height', '100%');
  ui.svgpane.replaceChildren(svg);
  return true;
}
function svgInfo(svgText) {
  const vb = /viewBox="([^"]+)"/.exec(svgText);
  const paths = (svgText.match(/<path\b/g) || []).length;
  return `viewBox ${vb ? vb[1] : '?'} · ${paths} path${paths === 1 ? '' : 's'} · ${(svgText.length / 1024).toFixed(1)} KB`;
}

// ----------------------------------------------------------------------------- sessions
// 144 external files, four streams at a time (what a browser opens for ordinary resources; more only earns
// 429s from HF). ORT takes blob: URLs for external data, so the bytes live in Chrome's blob store — disk-backed
// once it exceeds its in-memory budget — instead of sitting in both the JS heap and the wasm heap.
async function loadExternalData(dir, onProgress) {
  const names = await fetchModelJson(`${dir}/external-data.json`);
  const urls = await mapLimit(names, 4, async (name) => {
    const bytes = await fetchModel(`${dir}/${name}`, (n) => dlTick(n, onProgress));
    return URL.createObjectURL(new Blob([bytes], { type: 'application/octet-stream' }));
  });
  return names.map((path, k) => ({ data: urls[k], path }));
}
async function createEncoderSession(onProgress, onBuild) {
  dlStart(ENC_BYTES);
  const bytes = await fetchModel(ENC_MODEL, (n) => dlTick(n, onProgress));
  onBuild?.();
  return ort.InferenceSession.create(bytes, {
    executionProviders: ['webgpu'], graphOptimizationLevel: 'all', logSeverityLevel: 2, logVerbosityLevel: 0,
  });
}
async function createDecoderSession(onProgress, onBuild) {
  dlStart(DEC_BYTES);
  const model = await fetchModel(DEC_MODEL, (n) => dlTick(n, onProgress));
  const externalData = await loadExternalData(DEC_DIR, onProgress);
  // Every output stays on the GPU: the new K/V are copied into the app's cache buffers, `argmax` (8 bytes) is the
  // only read-back. In a captured session ORT owns these output buffers and reuses them on every replay (never dispose).
  const preferredOutputLocation = {};
  for (const n of ['argmax', 'logits', ...kvNames.map(newName)]) preferredOutputLocation[n] = 'gpu-buffer';
  onBuild?.();
  if (PROFILE) ort.env.webgpu.profiling = { ondata: (e) => { if (PROF.on) PROF.recs.push(e); } };
  const opts = (capture) => ({
    executionProviders: ['webgpu'], graphOptimizationLevel: 'all', externalData, preferredOutputLocation,
    logSeverityLevel: 2, logVerbosityLevel: 0, ...(capture ? { enableGraphCapture: true } : {}),
  });
  try {
    const s = await ort.InferenceSession.create(model, opts(CAPTURE));
    s.captured = CAPTURE;
    if (CAPTURE) log('decoder session: graph capture on (dispatch list recorded on the first run, replayed after)', 'ok');
    return s;
  } catch (e) {
    if (!CAPTURE) throw e;
    log(`graph capture refused (${String(e).slice(0, 240)}) — running the same graph eagerly`, 'warn');
    const s = await ort.InferenceSession.create(model, opts(false));
    s.captured = false;
    return s;
  } finally { for (const e of externalData) URL.revokeObjectURL(e.data); }
}
const kvNames = [];
for (let i = 0; i < 2 * LAYERS; i++) kvNames.push(`${i % 2 === 0 ? 'k' : 'v'}${i >> 1}`); // k0, v0, k1, v1 ...
const pastName = (n) => `past_${n.slice(1)}_${n[0]}`, newName = (n) => `new_${n.slice(1)}_${n[0]}`; // n = "k10" -> past_10_k (n[1] would drop the second digit)

// ----------------------------------------------------------------------------- decoder state (fixed GPU buffers)
// One decoder run == one token (static graph: input_ids[1,1], vision_embeds[1,1280], pos[1], past_{i}_k/v[1,10,S,128]).
// Every feed is a GPU buffer owned here and reused for every run — the contract graph capture needs. The KV cache
// is just 24 buffers of S slots; each run's new K/V (2.5 KB per layer) is copied into slot `pos` after the run.
let DST = null;
function gpuTensor(type, gpuBuffer, dims) { return new ort.Tensor({ location: 'gpu-buffer', type, gpuBuffer, dims }); }
// ORT exposes inputMetadata as a name-keyed object, a Map, or a per-position array depending on the build.
function inputShape(session, name) {
  const md = session.inputMetadata, i = session.inputNames.indexOf(name);
  const v = md instanceof Map ? md.get(name) : md?.[name] ?? (Array.isArray(md) ? md[i] : null);
  return v?.shape ?? v?.dims;
}
function decoderState() {
  if (DST) return DST;
  const device = G.device, slots = inputShape(decoder, 'past_0_k')[2]; // fixed by the export
  const rowBytes = HEADS * HEAD_DIM * 2; // one fp16 K or V slot
  const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
  const cache = kvNames.map(() => device.createBuffer({ size: slots * rowBytes, usage }));
  // 16-byte input buffers (storage binding granularity); ids are int32 and pos fp32 (see export_decoder.py).
  const idsBuf = device.createBuffer({ size: 16, usage }), posBuf = device.createBuffer({ size: 16, usage });
  const veBuf = device.createBuffer({ size: 1280 * 2, usage });
  const staging = device.createBuffer({ size: 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const feeds = {
    input_ids: gpuTensor('int32', idsBuf, [1, 1]), vision_embeds: gpuTensor('float16', veBuf, [1, 1280]), pos: gpuTensor('float32', posBuf, [1]),
  };
  kvNames.forEach((n, i) => { feeds[pastName(n)] = gpuTensor('float16', cache[i], [1, HEADS, slots, HEAD_DIM]); });
  DST = { slots, rowBytes, cache, idsBuf, posBuf, veBuf, staging, feeds };
  return DST;
}
function promptIds() { return [BOS, ...new Array(IMAGE_SLOTS).fill(IMAGE_TOKEN), ...TEXT_IDS]; }
// Each run's new K/V is [1, HEADS, 1, HEAD_DIM] (all heads contiguous) but a cache slot is [HEADS, slots, HEAD_DIM], so
// head h of slot `pos` lives at (h * slots + pos) * HEAD_DIM elements: one strided copy per head, per layer.
function copySlot(enc, out, D, pos) {
  const row = HEAD_DIM * 2;
  kvNames.forEach((n, i) => {
    for (let h = 0; h < HEADS; h++) enc.copyBufferToBuffer(out[newName(n)].gpuBuffer, h * row, D.cache[i], (h * D.slots + pos) * row, row);
  });
}
// One run. Before it: the token, its position and (image slots only) the encoder row go into the fixed input
// buffers via writeBuffer (ordered ahead of the run's submit on the same queue). After it: the new K/V of every
// layer is copied into cache slot `pos`, and the 8-byte argmax is read back through one persistent staging buffer.
async function decodeStep(tok, pos, veRow, D) {
  const device = G.device, q = device.queue, enc = device.createCommandEncoder();
  q.writeBuffer(D.idsBuf, 0, new Int32Array([tok]));
  q.writeBuffer(D.posBuf, 0, new Float32Array([pos]));
  if (veRow) q.writeBuffer(D.veBuf, 0, veRow);
  const out = await decoder.run(D.feeds);
  copySlot(enc, out, D, pos);
  enc.copyBufferToBuffer(out.argmax.gpuBuffer, 0, D.staging, 0, 8);
  q.submit([enc.finish()]);
  await D.staging.mapAsync(GPUMapMode.READ);
  const id = new BigInt64Array(D.staging.getMappedRange())[0];
  D.staging.unmap();
  return { id, out };
}

// ----------------------------------------------------------------------------- pipeline
let encoder = null, decoder = null, detok = null, running = false, stopRequested = false;
let finalSvg = null;

async function init() {
  instrumentGPU();
  if (!navigator.gpu) { ui.gpu.textContent = 'WebGPU unavailable'; log('navigator.gpu is missing — WebGPU must be enabled in this browser.', 'err'); return; }
  try {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }); // same choice ORT makes (env.webgpu.powerPreference)
    if (!adapter) throw new Error('requestAdapter() returned null');
    const info = adapter.info || {};
    ui.gpu.textContent = `WebGPU · ${info.architecture || info.vendor || 'adapter'}${info.description ? ' · ' + info.description : ''}`;
    ui.gpurow.textContent = `max buffer ${((adapter.limits?.maxStorageBufferBindingSize || 0) / 2 ** 30).toFixed(2)} GiB · maxBufferSize ${((adapter.limits?.maxBufferSize || 0) / 2 ** 30).toFixed(2)} GiB`;
  } catch (e) { ui.gpu.textContent = 'WebGPU unavailable'; log(String(e), 'err'); return; }

  setModelBase(await resolveModelBase());

  const t0 = performance.now();
  setStage('loading vocabulary');
  detok = createDetokenizer(await loadVocab('./vocab.json'));
  log(`vocab loaded (${((performance.now() - t0) / 1000).toFixed(1)} s)`);
  if (REPLAY) { setProgress(1); setStage('replay mode — drop an image'); return; }

  // Downloads show real bytes/rate/ETA (or "from cache"); the session build is one opaque WebGPU call → busy bar.
  navigator.storage?.persist?.().then((p) => { DL.persisted = p; }).catch(() => {});
  const dlProgress = (label, from, span) => (b, tot, rate) => {
    setStage(formatProgress(label, b, tot, rate, { cached: DL.fromCache })); setProgress(from + span * Math.min(1, b / tot));
  };
  const building = (what) => () => { setBusy(true); setStage(`${what} downloaded · building the WebGPU session (~10 s)`); };
  let t = performance.now();
  encoder = await createEncoderSession(dlProgress('loading encoder', 0.1, 0.2), building('encoder'));
  setBusy(false);
  log(`encoder session ready in ${((performance.now() - t) / 1000).toFixed(1)} s${DL.fromCache ? ' (from cache)' : ''}`, 'ok');

  setProgress(0.3);
  t = performance.now();
  decoder = await createDecoderSession(dlProgress('loading decoder', 0.3, 0.6), building('decoder'));
  const loadS = (performance.now() - t) / 1000;
  setBusy(false);
  log(`decoder session ready in ${loadS.toFixed(1)} s${DL.fromCache ? ' (from cache)' : ''}`, 'ok');
  setProgress(1);
  setStage('ready — drop an image');
  if (DL.cacheState !== 'on') log(`model cache unavailable (${DL.cacheState}) — every load downloads the weights again`, 'muted');
  else if (navigator.storage?.estimate) navigator.storage.estimate().then(({ usage, quota }) => log(`model cache: ${gib(usage)} stored · ${gib(quota)} available · ${DL.persisted ? 'persistent' : 'evictable'}`)).catch(() => {});
}

async function run(file) {
  if ((!decoder && !REPLAY) || running) return;
  running = true; stopRequested = false; finalSvg = null;
  ui.stop.disabled = false; ui.download.disabled = true; ui.raw.textContent = '';
  ui.rawdetails.open = true; ui.rawinfo.textContent = ''; ui.outinfo.textContent = '';
  ui.svgpane.replaceChildren(); caption('waiting for the first token…');
  // Narrow windows (<900px) stack the panes: bring the live output into view as soon as a run starts.
  requestAnimationFrame(() => ui.svgpane.closest('section')?.scrollIntoView({ block: 'nearest', behavior: 'smooth' }));
  G.dispatch = G.submit = G.mapAsync = 0; G.mapMs = 0;
  const marks = {};
  const lap = (k) => { marks[k] = performance.now(); return marks[k]; };
  let tick = null, phaseTick = null;
  try {
    lap('start');
    setStage('preprocessing');
    // resample 'pil' = pure-JS port of Pillow BICUBIC, bit-exact with the Python reference encoder input
    // (the default canvas path differs by up to ~55/255 per pixel on high-frequency images)
    const { canvas, data } = preparePixels(await loadImage(file), 1024, { resample: 'pil' });
    // the 'pil' path returns an OffscreenCanvas, which replaceChildren() would stringify ("[object OffscreenCanvas]")
    const preview = canvas instanceof HTMLCanvasElement ? canvas : Object.assign(document.createElement('canvas'), { width: canvas.width, height: canvas.height });
    if (preview !== canvas) preview.getContext('2d').drawImage(canvas, 0, 0);
    ui.inbody.replaceChildren(preview);
    ui.ininfo.textContent = `${file.name} · ${file.size > 1 << 20 ? (file.size / 2 ** 20).toFixed(1) + ' MB' : (file.size / 1024).toFixed(0) + ' KB'}`;
    log(`preprocess ${canvas.width}×${canvas.height} (${((performance.now() - marks.start) / 1000).toFixed(2)} s)`);

    setStage('encoder (SAM-ViT-B → CLIP-L)');
    lap('enc');
    // Encoder + prefill are two opaque GPU calls (~0.6 s + ~15 s) with no progress callback: count the seconds
    // out loud so the panel never sits at "0 tokens" looking dead until the first token lands.
    let phase = 'encoder';
    const phaseStart = marks.enc;
    setBusy(true);
    phaseTick = setInterval(() => {
      const s = ((performance.now() - phaseStart) / 1000).toFixed(1);
      ui.tok.textContent = phase === 'prefill' ? `prefill · ${s} s · one run per prompt token` : `encoder · ${s} s`;
    }, 100);
    let ve = null, out = null, id = EOS, replayText = '', D = null, pos = 0;
    if (REPLAY) {
      // &prefill=<seconds> fakes the opaque prefill wait so its readout can be checked without the model
      if (REPLAY_PREFILL) { phase = 'prefill'; await new Promise((r) => setTimeout(r, REPLAY_PREFILL * 1000)); }
      replayText = await (await fetch(REPLAY)).text();
      lap('prefill'); lap('dec');
    } else {
      const pixels = new ort.Tensor('float32', data, [1, 3, 1024, 1024]);
      const encOut = await encoder.run({ pixels });
      ve = encOut.vision_embeds; // fp16 [1,273,1280] on the CPU: each row is written into the decoder's fixed input buffer
      lap('prefill'); phase = 'prefill';
      const prompt = promptIds();
      setStage(`prefill (${prompt.length} tokens, one run each)`);
      log(`encoder → vision_embeds ${ve.dims.join('×')} ${ve.type} in ${((marks.prefill - marks.enc) / 1000).toFixed(2)} s`);
      D = decoderState();
      { const e = G.device.createCommandEncoder(); for (const b of D.cache) e.clearBuffer(b); G.device.queue.submit([e.finish()]); } // fresh cache per image
      pos = 0;
      let imgSeen = 0;
      for (const tok of prompt) {
        const row = tok === IMAGE_TOKEN ? ve.data.subarray(imgSeen++ * 1280, imgSeen * 1280) : null;
        out = await decodeStep(tok, pos++, row, D);
      }
      id = out.id;
      lap('dec');
      log(`prefill: ${prompt.length} runs in ${((marks.dec - marks.prefill) / 1000).toFixed(2)} s (${((marks.dec - marks.prefill) / prompt.length).toFixed(0)} ms/token) · first token ${id}`, 'ok');
    }
    clearInterval(phaseTick); phaseTick = null; setBusy(false);

    setStage('decoding');
    const stream = REPLAY ? null : detok.stream();
    let text = '', n = 0, lastRender = 0, renderFailures = 0, lastParseError = '';
    // Every 150 ms: raw panel + header counts + the live preview (whatever parses so far). Never a blank pane —
    // and when it IS empty, the caption says exactly why (still inside <defs> / nothing drawable / parse error).
    const renderLive = (force = false) => {
      const now = performance.now();
      if (!force && now - lastRender < 150) return;
      lastRender = now;
      ui.raw.textContent = text; ui.raw.scrollTop = ui.raw.scrollHeight;
      const paths = (text.match(/<path\b/g) || []).length;
      const grads = (text.match(/<(?:linear|radial)Gradient\b/g) || []).length;
      ui.rawinfo.textContent = `${text.length} chars${grads ? ` · ${grads} gradient${grads === 1 ? '' : 's'}` : ''}`;
      const p = repairPartial(text);
      const drawn = p ? renderSvg(p) : false;
      if (p && !drawn) renderFailures++;
      // A prefix that is only <defs> parses fine but draws nothing: keep the caption until a shape is really on screen.
      const visible = drawn && ui.svgpane.querySelectorAll('svg :is(path,rect,circle,ellipse,polygon,polyline,line,image,text,use):not(defs *)').length > 0;
      let why = null;
      if (!visible) {
        if (!p) why = `${text.length} chars · waiting for <svg>…`;
        else if (!drawn) {
          const msg = parseError(p);
          if (msg && msg !== lastParseError) { lastParseError = msg; log(`preview parse error (keeping the last good preview): ${msg}`, 'warn'); }
          why = `${text.length} chars · preview parse error · still decoding`;
        } else {
          const open = openElements(prefixOf(text)); // pre-repair: repairPartial has already closed everything
          why = open.includes('defs') ? `${text.length} chars · still inside <defs> (${grads} gradient${grads === 1 ? '' : 's'} so far) · shapes follow`
            : open.length ? `${text.length} chars · inside <${open[open.length - 1]}> · nothing drawable yet`
            : `${text.length} chars · no drawable shapes yet`;
        }
      }
      caption(why);
      ui.outinfo.textContent = visible ? `${text.length} chars · ${paths} path${paths === 1 ? '' : 's'} so far` : `${text.length} chars · no shapes yet`;
    };
    tick = setInterval(() => {
      const s = (performance.now() - marks.dec) / 1000;
      ui.tps.textContent = `${(n / s).toFixed(1)} tok/s`;
      ui.tok.textContent = `${n} tokens · ${s.toFixed(1)} s`;
    }, 250);
    if (REPLAY) {
      // Time-based (~2.3 chars per token at the reference rate), not tick-based: background tabs throttle timers
      // to 1 Hz, and the position must not depend on how often the tick fires.
      const charsPerSec = REPLAY_TOKPS * 2.3, decStart = performance.now();
      while (text.length < replayText.length && !stopRequested) {
        await new Promise((r) => setTimeout(r, 150));
        text = replayText.slice(0, Math.min(replayText.length, Math.round(((performance.now() - decStart) / 1000) * charsPerSec)));
        n = Math.round(text.length / 2.3);
        renderLive(true);
      }
    } else {
      const promptLen = promptIds().length, maxNew = tokenBudget(promptLen); // ?max_tokens=, else the context minus the prompt
      if (MAX_TOKENS_PARAM > 0) log(`token budget: ${maxNew} new tokens (?max_tokens=${MAX_TOKENS_PARAM}${maxNew < MAX_TOKENS_PARAM ? ', clamped to the model context' : ''})`);
      PROF.on = PROFILE;
      while (id !== EOS && n < maxNew && !stopRequested) {
        text += stream.push(Number(id));
        n++;
        renderLive();
        const prev = out;
        out = await decodeStep(Number(id), pos++, null, D);
        id = out.id;
        (window.__toks ||= []).push([Number(id), Math.round(performance.now())]);
        // An eager session allocates fresh GPU outputs per run: without this the GPU process grows ~50 MB/step and
        // the generation stalls after ~800 tokens (measured: 35 GB footprint). A captured session reuses ORT-owned
        // buffers on every replay — those must never be disposed.
        if (!decoder.captured) for (const t of Object.values(prev.out)) t.dispose?.();
      }
    }
    clearInterval(tick); tick = null;
    PROF.on = false;
    if (PROFILE && n > 0) await summarizeProfile(n, (performance.now() - marks.dec) / 1000);
    lap('end');
    const secs = (marks.end - marks.dec) / 1000;
    if (secs > 0) { ui.tps.textContent = `${(n / secs).toFixed(1)} tok/s`; ui.tok.textContent = `${n} tokens · ${secs.toFixed(1)} s`; } // the ticker's last beat may never fire on short runs
    renderLive(true);
    finalSvg = extractSvg(text);
    if (finalSvg && sanitizeXml(finalSvg) !== finalSvg) log('escaped a bare & or < in the output so the file is valid XML (the raw panel keeps the model\'s exact text)', 'warn');
    if (finalSvg && renderSvg(finalSvg)) {
      caption(null);
      ui.outinfo.textContent = svgInfo(finalSvg);
      ui.download.disabled = false;
    } else {
      caption('incomplete SVG');
      ui.outinfo.textContent = 'incomplete SVG';
      const err = finalSvg ? parseError(finalSvg) : null;
      log(`model output does not contain a parseable complete <svg>…</svg>${err ? `: ${err}` : ' (no closing tag before the run ended)'}`, 'warn');
    }
    const why = stopRequested ? 'stopped' : (id === EOS || REPLAY) ? (REPLAY ? 'replay' : 'eos') : 'token limit';
    if (why === 'token limit') {
      const capped = MAX_TOKENS_PARAM > 0 && MAX_TOKENS_PARAM < MODEL_CONTEXT;
      const limit = capped ? `?max_tokens=${MAX_TOKENS_PARAM}` : `the model's ${MODEL_CONTEXT}-token context minus the ${promptIds().length}-token prompt`;
      caption('truncated at the token limit');
      ui.outinfo.textContent = `incomplete SVG · truncated after ${n} tokens (${limit})`;
      log(`stopped at the token limit after ${n} tokens — ${limit}${capped ? '; raise it with ?max_tokens=' : '; the model cannot produce more in one run'}. The SVG is cut off where it stopped.`, 'warn');
    }
    log(`decode ${n} tokens in ${secs.toFixed(1)} s = ${(n / secs).toFixed(1)} tok/s (${why}) · preview parse failures: ${renderFailures}`, stopRequested ? 'warn' : 'ok');
    ui.timing.textContent = `preprocess ${((marks.enc - marks.start) / 1000).toFixed(2)} s · encoder ${((marks.prefill - marks.enc) / 1000).toFixed(2)} s · prefill ${((marks.dec - marks.prefill) / 1000).toFixed(2)} s · total ${((marks.end - marks.start) / 1000).toFixed(1)} s`;
    setStage(why === 'token limit' ? 'truncated · token limit' : `done · ${why}`);
    const buf = `GPU: ${G.dispatch.toLocaleString()} dispatches · ${G.submit.toLocaleString()} submits · ${G.buffers.toLocaleString()} buffers created · mapAsync ${G.mapAsync} (${G.mapMs.toFixed(0)} ms)`;
    ui.gpurow.textContent += ` · ${buf}`;
    log(buf);
  } catch (e) {
    log(e?.stack || String(e), 'err');
    setStage('error');
  } finally {
    clearInterval(tick); clearInterval(phaseTick); setBusy(false);
    running = false;
    ui.stop.disabled = true;
  }
}

// ----------------------------------------------------------------------------- UI wiring
ui.drop.addEventListener('click', () => ui.file.click());
ui.file.addEventListener('change', () => { if (ui.file.files[0]) run(ui.file.files[0]); ui.file.value = ''; });
['dragover', 'dragenter'].forEach((ev) => ui.drop.addEventListener(ev, (e) => { e.preventDefault(); ui.drop.classList.add('over'); }));
['dragleave', 'drop'].forEach((ev) => ui.drop.addEventListener(ev, (e) => { e.preventDefault(); ui.drop.classList.remove('over'); }));
document.addEventListener('drop', (e) => { e.preventDefault(); const f = e.dataTransfer?.files?.[0]; if (f && !running) run(f); });
ui.stop.addEventListener('click', () => { stopRequested = true; setStage('stopping…'); });
ui.download.addEventListener('click', () => {
  if (!finalSvg) return;
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([sanitizeXml(finalSvg)], { type: 'image/svg+xml' }));
  a.download = 'unlimited-svg-output.svg';
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
});

init();
