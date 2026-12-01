// Unlimited-SVG in the browser: image → SAM+CLIP encoder → DeepseekV2-MoE decoder → SVG text.
// Everything runs in this tab on WebGPU; no upload leaves the machine.
import * as ort from './node_modules/onnxruntime-web/dist/ort.webgpu.min.mjs';
import { loadImage, preparePixels } from './preprocess.mjs';
import { loadVocab, createDetokenizer } from './detokenize.mjs';

// Single-threaded wasm: no cross-origin isolation on the dev server, and the CPU work is tiny
// (12 TopK fallbacks per token). Keep the session on the main thread (proxy=false) for simplicity.
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;
ort.env.logLevel = 'warning';

const LAYERS = 12, HEADS = 10, HEAD_DIM = 128;
const EOS = 1n, IMAGE_TOKEN = 128815, IMAGE_SLOTS = 273, MAX_TOKENS = 8192;
const TEXT_IDS = [125430, 28];            // " SVG:"  (reference/1024/prompt.json)
const BOS = 0;
const ENC_DIR = './models/encoder', DEC_DIR = './models/decoder';
const ENC_MODEL = `${ENC_DIR}/unlsvg-encoder-fp32.onnx`, DEC_MODEL = `${DEC_DIR}/unlsvg-decoder-fp16.onnx`;

const $ = (id) => document.getElementById(id);
const ui = {
  gpu: $('gpu'), gpurow: $('gpurow'), bar: $('bar').firstElementChild, stage: $('stage'), timing: $('timing'), tok: $('tok'), tps: $('tps'),
  log: $('log'), drop: $('drop'), file: $('file'), inbody: $('drop').parentElement, ininfo: $('ininfo'), outinfo: $('outinfo'), svgpane: $('svgpane'),
  stop: $('stop'), download: $('download'), raw: $('rawtext'),
};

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

// ----------------------------------------------------------------------------- WebGPU counters (proof of GPU residency)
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

// ----------------------------------------------------------------------------- SVG partial rendering
function extractSvg(text) {
  const m = /<svg\b[\s\S]*?<\/svg>/.exec(text);
  return m ? m[0] : null;
}
function repairPartial(text) {
  const i = text.indexOf('<svg');
  if (i < 0) return null;
  let t = text.slice(i).replace(/<[^>]*$/, ''); // drop a trailing incomplete tag
  if (!/<\/svg>\s*$/.test(t)) {
    const opens = (t.match(/<g[\s>]/g) || []).length - (t.match(/<\/g>/g) || []).length;
    for (let k = 0; k < Math.max(0, opens); k++) t += '</g>';
    t += '</svg>';
  }
  return t;
}
function renderSvg(svgText) {
  const doc = new DOMParser().parseFromString(svgText, 'image/svg+xml');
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
async function loadExternalData(dir) {
  const locs = await (await fetch(`${dir}/external-data.json`)).json();
  return locs.map((l) => ({ data: `${dir}/${l}`, path: l }));
}
const kvNames = [];
for (let i = 0; i < 2 * LAYERS; i++) kvNames.push(`${i % 2 === 0 ? 'k' : 'v'}${i >> 1}`); // k0, v0, k1, v1 ...
const pastName = (n) => `past_${n.slice(1)}_${n[0]}`, newName = (n) => `new_${n.slice(1)}_${n[0]}`; // n = "k10" -> past_10_k (n[1] would drop the second digit)

async function createEncoderSession() {
  return ort.InferenceSession.create(ENC_MODEL, {
    executionProviders: ['webgpu'], graphOptimizationLevel: 'all', logSeverityLevel: 2, logVerbosityLevel: 0,
  });
}
async function createDecoderSession() {
  const externalData = await loadExternalData(DEC_DIR);
  // KV + logits stay on the GPU and are fed straight back in; only `argmax` (default) lands on the CPU.
  const preferredOutputLocation = {};
  preferredOutputLocation.logits = 'gpu-buffer';
  for (const n of kvNames) preferredOutputLocation[newName(n)] = 'gpu-buffer';
  return ort.InferenceSession.create(DEC_MODEL, {
    executionProviders: ['webgpu'], graphOptimizationLevel: 'all', externalData, preferredOutputLocation,
    logSeverityLevel: 2, logVerbosityLevel: 0,
  });
}

function emptyPast() {
  const o = {};
  for (const n of kvNames) o[pastName(n)] = new ort.Tensor('float16', new Uint16Array(0), [1, HEADS, 0, HEAD_DIM]);
  return o;
}
function promptIds() { return [BOS, ...new Array(IMAGE_SLOTS).fill(IMAGE_TOKEN), ...TEXT_IDS]; }
function idsTensor(ids) { return new ort.Tensor('int64', BigInt64Array.from(ids.map(BigInt)), [1, ids.length]); }

// ----------------------------------------------------------------------------- pipeline
let encoder = null, decoder = null, detok = null, running = false, stopRequested = false;
let finalSvg = null;

async function init() {
  instrumentGPU();
  if (!navigator.gpu) { ui.gpu.textContent = 'WebGPU unavailable'; log('navigator.gpu is missing — WebGPU must be enabled in this browser.', 'err'); return; }
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new Error('requestAdapter() returned null');
    const info = adapter.info || {};
    ui.gpu.textContent = `WebGPU · ${info.architecture || info.vendor || 'adapter'}${info.description ? ' · ' + info.description : ''}`;
    ui.gpurow.textContent = `max buffer ${((adapter.limits?.maxStorageBufferBindingSize || 0) / 2 ** 30).toFixed(2)} GiB · maxBufferSize ${((adapter.limits?.maxBufferSize || 0) / 2 ** 30).toFixed(2)} GiB`;
  } catch (e) { ui.gpu.textContent = 'WebGPU unavailable'; log(String(e), 'err'); return; }

  const t0 = performance.now();
  setStage('loading vocabulary');
  detok = createDetokenizer(await loadVocab('./vocab.json'));
  log(`vocab loaded (${((performance.now() - t0) / 1000).toFixed(1)} s)`);

  setStage('loading encoder');
  setProgress(0.1);
  let t = performance.now();
  encoder = await createEncoderSession();
  log(`encoder session ready in ${((performance.now() - t) / 1000).toFixed(1)} s`, 'ok');

  setStage('loading decoder (5.9 GB, ~20 s)');
  setProgress(0.3);
  t = performance.now();
  decoder = await createDecoderSession();
  const loadS = (performance.now() - t) / 1000;
  log(`decoder session ready in ${loadS.toFixed(1)} s`, 'ok');
  setProgress(1);
  setStage('ready — drop an image');
}

async function run(file) {
  if (!decoder || running) return;
  running = true; stopRequested = false; finalSvg = null;
  ui.stop.disabled = false; ui.download.disabled = true; ui.raw.textContent = '';
  ui.svgpane.replaceChildren();
  G.dispatch = G.submit = G.mapAsync = 0; G.mapMs = 0;
  const marks = {};
  const lap = (k) => { marks[k] = performance.now(); return marks[k]; };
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
    const pixels = new ort.Tensor('float32', data, [1, 3, 1024, 1024]);
    const encOut = await encoder.run({ pixels });
    const ve = encOut.vision_embeds; // fp16 [1,273,1280]
    lap('prefill');
    log(`encoder → vision_embeds ${ve.dims.join('×')} ${ve.type} in ${((marks.prefill - marks.enc) / 1000).toFixed(2)} s`);

    setStage('prefill (276 tokens)');
    const feeds = { input_ids: idsTensor(promptIds()), vision_embeds: ve, ...emptyPast() };
    let out = await decoder.run(feeds);
    let id = out.argmax.data[0];
    lap('dec');
    log(`prefill in ${((marks.dec - marks.prefill) / 1000).toFixed(2)} s · first token ${id}`, 'ok');

    setStage('decoding');
    const stream = detok.stream();
    let text = '', n = 0, lastRender = 0, renderFailures = 0;
    const tick = setInterval(() => {
      const s = (performance.now() - marks.dec) / 1000;
      ui.tps.textContent = `${(n / s).toFixed(1)} tok/s`;
      ui.tok.textContent = `${n} tokens · ${s.toFixed(1)} s`;
    }, 250);
    while (id !== EOS && n < MAX_TOKENS && !stopRequested) {
      text += stream.push(Number(id));
      n++;
      const now = performance.now();
      if (now - lastRender > 150) {
        lastRender = now;
        const p = repairPartial(text);
        if (p && !renderSvg(p)) renderFailures++;
      }
      const f = { input_ids: idsTensor([Number(id)]), vision_embeds: ve };
      for (const k of kvNames) f[pastName(k)] = out[newName(k)];
      const prev = out;
      out = await decoder.run(f);
      id = out.argmax.data[0];
      // ORT never auto-releases GPU-resident outputs: without this the GPU process grows ~50 MB/step and the
      // generation stalls after ~800 tokens (measured: 35 GB footprint). The previous step's tensors are no
      // longer referenced once this run has consumed them as inputs.
      for (const t of Object.values(prev)) t.dispose?.();
    }
    clearInterval(tick);
    lap('end');
    const secs = (marks.end - marks.dec) / 1000;
    ui.raw.textContent = text;
    finalSvg = extractSvg(text);
    if (finalSvg && renderSvg(finalSvg)) {
      ui.outinfo.textContent = svgInfo(finalSvg);
      ui.download.disabled = false;
    } else {
      ui.outinfo.textContent = 'incomplete SVG';
      log('model output does not contain a complete <svg>…</svg>', 'warn');
    }
    const why = stopRequested ? 'stopped' : id === EOS ? 'eos' : 'max tokens';
    log(`decode ${n} tokens in ${secs.toFixed(1)} s = ${(n / secs).toFixed(1)} tok/s (${why}) · preview parse failures: ${renderFailures}`, stopRequested ? 'warn' : 'ok');
    ui.timing.textContent = `preprocess ${((marks.enc - marks.start) / 1000).toFixed(2)} s · encoder ${((marks.prefill - marks.enc) / 1000).toFixed(2)} s · prefill ${((marks.dec - marks.prefill) / 1000).toFixed(2)} s · total ${((marks.end - marks.start) / 1000).toFixed(1)} s`;
    setStage(`done · ${why}`);
    const buf = `GPU: ${G.dispatch.toLocaleString()} dispatches · ${G.submit.toLocaleString()} submits · ${G.buffers.toLocaleString()} buffers created · mapAsync ${G.mapAsync} (${G.mapMs.toFixed(0)} ms)`;
    ui.gpurow.textContent += ` · ${buf}`;
    log(buf);
  } catch (e) {
    log(e?.stack || String(e), 'err');
    setStage('error');
  } finally {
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
  a.href = URL.createObjectURL(new Blob([finalSvg], { type: 'image/svg+xml' }));
  a.download = 'unlimited-svg-output.svg';
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
});

init();
