# Unlimited-SVG in the browser — spike results (2026-12-01)

Question: can the 3B-MoE decoder (baidu/Unlimited-SVG, DeepSeek-OCR arch, 0.5B active) run
entirely in the browser on WebGPU at a usable rate? Spike = export the decoder to ONNX with
random fp32 weights (same shapes → same memory traffic), run it in ORT-Web, measure.

## Answer: yes — 16.4 tok/s decode on this Mac (61 ms/token), unoptimized graph

| bench mode | ms/tok | tok/s | mapAsync/tok | notes |
|---|---|---|---|---|
| `?mode=cpuio` — KV downloaded + re-uploaded each step (v1 bench) | 70 | 14.21 | 36 (11 TopK + 25 output downloads, ~68 MB) | |
| `?mode=gpuio` — KV stays on GPU, fed back as GPU buffers (realistic loop) | **54–61** | **16.4–18.7** | **11 (TopK only)** | default mode; 3 runs |

Both modes: past=1100 KV, 30 steps after warmup, logits `[1,1,129280]`, KV grows 1100→1130 in gpuio mode.
Session creation 19–23 s (fetch 5.87 GB + upload). Run-to-run spread ≈ ±6 ms/tok.
The last gpuio run (54 ms) used the graph produced end-to-end by `export_decoder.py` (3532 nodes,
144 initializers → 5.87 GB across 145 files in `bench/decode/`, peak RSS 13.1 GB, EXIT=0).

## Evidence it is really on the GPU

- ORT session placement: `Node(s) placed on [JsExecutionProvider]. Number of nodes: 2096`,
  `[CPUExecutionProvider]. Number of nodes: 92`, plus the "not assigned to the preferred
  execution providers" warning (the 92 = 11 TopK, Range/int64 + metadata ops Shape/Reshape/
  Squeeze/Unsqueeze/Constant that ORT pins to CPU by design, no tensor traffic).
- WebGPU residency at session creation: **12.17 GB in 302 GPU buffers** (prototype-wrapped
  `GPUDevice.createBuffer`). 151 submits (uploads), 0 dispatches before first run.
- Per token: **1721 dispatches, 195–243 submits, 0 pipelines after warmup** (7 compiled lazily as
  KV length changed). Single-threaded wasm could not stream 5.87 GB in 61 ms; only the GPU path can.
- mapAsync wait ≈ 47 ms of the 61: it is issued after the token's submits, so it measures the GPU
  critical path *including* the 11 TopK stalls; remaining ~13 ms is CPU-side orchestration.

## Model as exported (torch 2.8.0 legacy TorchScript exporter, opset 17, native fp16)

`bench/decode/unlsvg-decode-fp16.onnx` + 144 external weight files named by tensor
(`embed.weight`, `layers.N.moe.w13`, `layers.N.moe.w2`, `onnx__MatMul_*` for attention /
shared experts / lm_head). 5.87 GB fp16, 3532 nodes, 25 inputs (`input_ids` + 24 KV) / 25 outputs.
Op set: Add Cast Concat Constant ConstantOfShape Cos Div Equal Expand Gather Greater LessOrEqual
MatMul Mul Neg Pow Range ReduceMean Reshape Shape Sigmoid Sin Slice Softmax Sqrt Squeeze TopK
Transpose Unsqueeze Where. Validation vs upstream fp32 logits: `prefill 0.00000 | decode 0.00000`.
Export peak RSS 17–18 GB (one wrapper at a time; upstream dropped before serialization).

## Things that cost time to learn (ORT-Web 1.22.0 specifics)

1. **External data must be declared up front.** `Module.MountedFiles is not available` /
   `Failed to load external data file "X"` at session creation means the `externalData` session
   option was not passed. Use the object form — `externalData: locations.map(l => ({ data: '<dir>/' + l, path: l }))`
   — because `mountExternalData(path, bytes)` keys the map by `path` and the wasm looks up the proto's
   bare `location` string (a leading `./` is stripped). The string form would key by the full URL → mismatch.
2. **`logSeverityLevel` is ORT's scale (0 verbose … 4 fatal)**, not JS console levels; 3 = errors only,
   which silently hides the EP-placement warning. Use 0 for one diagnostic run, 2 afterwards.
   ORT-Web routes every C++ log line to `console.error`, so filter on the `[V:|I:|W:|E:` prefix.
3. **ORT-Web's WebGPU EP reports as `JsExecutionProvider`** in placement logs.
4. **No WebGPU kernel for `TopK` or `ScatterElements`** in 1.22.0 (confirmed by grep against the shipped
   bundle + `WEBGPU_OP_RESOLVE_RULES`). `Range` with int64 bounds is partial. See
   `notes/webgpu-op-coverage.md`.
5. **GPU residency is 2× the weights (12.17 GB)** — ORT's WebGPU transpose optimizer materializes
   pre-transposed copies of the large MatMul initializers. Fine on 48 GB unified memory, fatal on
   16 GB devices. Fix at export time: store weights already in the layout ORT consumes so no
   Transpose sits on a weight for the optimizer to fuse.
6. **Downloading the KV every token costs ~9 ms/tok** (68 MB): always use
   `preferredOutputLocation: 'gpu-buffer'` and feed `new_*` back as inputs.
7. Instrument WebGPU by wrapping the **prototypes with regular `function`s** (arrow functions lose
   `this` → "Illegal invocation"): `GPUDevice.createBuffer`, `GPUQueue.submit`, `GPUBuffer.mapAsync`,
   `GPUComputePassEncoder.dispatchWorkgroups`.

## Levers, in order of expected payoff (not yet done)

1. Kill the 11 TopK CPU round-trips per token: top-6-of-64 can be 6 × (`ArgMax` + mask + `Gather`),
   all with WebGPU kernels (`argminmax.ts`, `where.ts`, `gather.ts`). ~+385 tiny dispatches, −11 stalls.
2. Move RoPE cos/sin and the attention mask out of the graph: for decode the mask is all-zeros
   (single query), cos/sin are a function of position only → JS feeds them. Removes Range/Where/
   Cos/Sin/Concat/Slice chains ≈ −300 dispatches/token and the int64-Range fallback.
3. Pre-transposed weights (item 5 above): −5.9 GB GPU memory.
4. Consolidate the 144 weight files into one external file for deployment (144 fetches is fine on
   localhost, not on a real origin).
5. RMSNorm is decomposed into ~8 ops (ORT-Web has no RMSNorm kernel); fusing would need a custom
   shader or accepting it.

## Still unmeasured / open for the full port

- Prefill throughput (the graph was exported and validated but its weights were overwritten by a
  second random export during cleanup; re-export with `--mode prefill` into `bench/prefill/`).
- Encoder (SAM-ViT-B + CLIP-L) on WebGPU — see `notes/encoder-and-prompt-spec.md` for the export
  plan (fixed 1024×1024, standalone wrapper, JS preprocessing).
- Lower-memory devices: 12 GB GPU residency is the hard floor today.
- Real weights: the random-weight graph proves perf, not numerics; fp16 accumulations in the
  1280-wide RMSNorm path and fp16 lm_head over 129280 vocab need a check on real weights.

## Reproduce

```bash
cd ~/.hermes/cache/scratch/unlimited-svg-spike
./.venv/bin/python export_decoder.py --mode validate            # VALIDATE PASS
./.venv/bin/python export_decoder.py --mode decode --dtype fp16 # → bench/decode/ (~1 min)
(cd bench && python3 serve.py 8765 &)                            # 127.0.0.1 only
# open http://127.0.0.1:8765/index.html            (gpuio)   …/index.html?mode=cpuio (v1 bench)
```
