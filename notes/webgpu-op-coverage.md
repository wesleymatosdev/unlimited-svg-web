# WebGPU op coverage for the Unlimited-SVG decoder ONNX export (ORT Web 1.22.0)

Date: 2026-12-01. Scope: ops emitted by a torch 2.8.0 TorchScript export (`torch.onnx.export`, opset 17, dynamic_axes, do_constant_folding=True) of the MHA + top-6-of-64 MoE decoder, and whether each op has a native WebGPU kernel in onnxruntime-web **1.22.0**.

Evidence sources used:

- **Probe**: `notes/op_probe.py` (written for this spike), run with the spike venv (`torch 2.8.0`, `onnx 1.19.1`), full stdout saved to `notes/op_probe_output.txt`.
- **Kernel registry**: extracted verbatim from the *installed* package's sourcemap `bench/node_modules/onnxruntime-web/dist/ort.webgpu.bundle.min.mjs.map` → `sourcesContent`. In v1.22.0 the file formerly known as `webgpu-op-impl.ts` is **`js/web/src/wasm/jsep/webgpu/op-resolve-rules.ts`** (the registration map `WEBGPU_OP_RESOLVE_RULES`, line 63). Extracted copies are saved under `notes/ort-src/webgpu/` so every line citation below is checkable locally. The installed package's `package.json` says `"version": "1.22.0"`.
- **Cross-check against the shipped bundle**: `grep` over `dist/ort.webgpu.bundle.min.mjs` (results in the tables) and over `dist/ort-wasm-simd-threaded.jsep.wasm` (CPU-EP fallback behavior).
- GitHub was not reachable from this machine (see "Could not verify"), so the registry evidence is the official v1.22.0 npm build's own sourcemap, which embeds the unminified TypeScript sources — this is the exact code that ships.

---

## 1. Probe: ONNX ops emitted at opset 17 (empirical)

`notes/op_probe.py` builds a tiny module using the same torch ops as `export_decoder.py` (embedding lookup, `F.linear`, `torch.matmul` incl. batched + transposed, `softmax`, `torch.topk`, `F.silu`, int64-index tensor indexing `w13[idx]`, `scatter`, RMSNorm math (`pow`/`mean`/`rsqrt`), rotary (`neg`/`cat`/`mul`/`add`), `torch.where`, KV `cat`, `h[:, -1:, :]` slicing, reshape/view/transpose, `arange` from *dynamic* shapes, comparisons, dtype casts), exports to an in-memory buffer at opset 17 with dynamic axes, and prints the graph. Verbatim stdout (head section):

```
== opset_import ==
domain='' version=17
== emitted ONNX ops (opset 17 graph) ==
Add: 9 node(s)
Cast: 16 node(s)
Concat: 10 node(s)
Constant: 153 node(s)
ConstantOfShape: 2 node(s)
Div: 2 node(s)
Equal: 1 node(s)
Expand: 1 node(s)
Gather: 25 node(s)
Gemm: 1 node(s)
Identity: 1 node(s)
MatMul: 17 node(s)
Mul: 26 node(s)
Neg: 1 node(s)
Pow: 1 node(s)
Range: 1 node(s)
ReduceMean: 1 node(s)
Reshape: 7 node(s)
ScatterElements: 1 node(s)
Shape: 8 node(s)
Sigmoid: 6 node(s)
Slice: 21 node(s)
Softmax: 2 node(s)
Sqrt: 1 node(s)
Squeeze: 12 node(s)
TopK: 1 node(s)
Transpose: 17 node(s)
Unsqueeze: 28 node(s)
Where: 1 node(s)
```

Per-node detail is in `notes/op_probe_output.txt` (356 nodes). Findings that transfer to the real export:

- `nn.Embedding` → `Gather`; `F.linear` → `MatMul` (folded weight transpose); the 3-D `lm_head` slice path exported once as `Gemm` — expect a handful of Gemm nodes in the real graph.
- `torch.rsqrt` has no ONNX op: it exports as `Constant(1) → Div` by `Sqrt` (nodes 26–28: `Add → Sqrt → Div`).
- `self.w13[idx]` with a 1-D int64 index tensor exports as **`Gather` (axis 0)**, *not* GatherElements. `GatherElements` did **not** appear in the probe.
- `torch.topk` → `TopK` with k as a Constant input.
- The MoE decode loop unrolls: 6× (`Gather indices → Gather w13 → Transpose → MatMul → Squeeze → Slice → Sigmoid → Mul → Slice → Mul → bmm…`).
- `zeros_like().scatter(1, ti, tw)` → `Shape → ConstantOfShape → ScatterElements` (nodes 356–357 in the detail listing).
- `build_mask` **fully constant-folds**: `torch.arange` with Python-int bounds + `<=` + `torch.where` collapse to a single `Constant` (the probe's `wm` output is produced by `Constant` node — see detail listing). So the real prefill/decode graphs likely contain **no** Range/LessOrEqual/Where nodes from the mask.
- `position_ids = torch.arange(past_len, past_len+t, dtype=int64)` with *dynamic* bounds (decode mode) does **not** fold → emits a real **`Range` node with int64 inputs** (probe node 14: `Range (/Cast_output_0, /Cast_1_output_0, /Constant_5_output_0)`).
- Rotary `rotate_half` → `Slice + Neg + Concat`; the `q*cos + rotate_half(q)*sin` broadcast exported via `Expand` *and* an `Equal → Where → ConstantOfShape` pattern (how the TorchScript exporter lowers broadcasting expand).
- `Identity` is a trace artifact (output aliasing); probe-only.
- Not emitted (checked, contrary to the task's suspicion list): `GatherElements`, `Erf` (GELU — not used; SiLU exports as `Sigmoid+Mul`), `Sub` (rotate_half uses Neg+Concat), `LessOrEqual`/`Greater` (constant-folded), `BatchNormalization`, `LSTM`, anything contrib.
- One node type the real export will **not** have: `RandomNormalLike` — removed from the probe before the final run.

---

## 2. Coverage table: native WebGPU kernel in ORT Web 1.22.0?

Registry = `WEBGPU_OP_RESOLVE_RULES` Map, `notes/ort-src/webgpu/op-resolve-rules.ts` (lines 63–162). "Bundle grep" = case-sensitive count of `"<OpName>"` in `dist/ort.webgpu.bundle.min.mjs`. Registered ⇒ the JSEP WebGPU EP claims the node; not registered ⇒ the node falls to the WASM CPU EP.

| ONNX op (probe count) | WebGPU native? | Evidence (registry line / bundle grep) | Notes & conditions |
|---|---|---|---|
| Add (9) | **yes** | rules.ts:67 `['Add', [binaryOps.add]]` / grep 3 | fp16 & fp32 OK (generic binary-op shader) |
| Cast (16) | **yes** | rules.ts:80 `['Cast', [unaryOps.cast, ...]]` / 3 | |
| Concat (10) | **yes** | rules.ts:83 / 3 | incl. KV-cache concat |
| Constant (153) | n/a — CPU by design | not in registry; wasm string: "ORT explicitly assigns shape related ops to CPU to improve perf" | initializer/metadata; zero GPU traffic |
| ConstantOfShape (2) | no (CPU fallback) | not in registry / 0 | tiny output (zeros/scalar fill); negligible cost |
| Div (2) | **yes** | rules.ts:91 / 3 | |
| Equal (1) | **yes** | rules.ts:94 / 3 | only from broadcast-expand lowering |
| Expand (1) | **yes** | rules.ts:97 / 2 | |
| Gather (25) | **yes** | rules.ts:101 / 3 | axis-0 gather with 1-D int64 indices is the ordinary path (`gather.ts` builds the shader from `inputs[1].dataType`; negative indices handled, gather.ts:57–60). Same int64-as-little-endian-i32 treatment as gather-elements.ts:59 ("int64 indices would be treated as little endian i32 with assumption they fall in i32 limits") — fine for vocab/topk indices |
| Gemm (1) | **yes** | rules.ts:106 / 3 | |
| Identity (1) | n/a — CPU by design | not in registry / trace artifact | alias, no data movement |
| MatMul (17) | **yes** | rules.ts:120 / 3 | `matmul.ts:20–28`: broadcast via `BroadcastUtil.calcShape`; naive shader when N<8 && K<8, packed shader otherwise. Attention logits matmul is dynamic-shape friendly (Q/K/V come from dynamic dims) |
| Mul (26) | **yes** | rules.ts:124 / 3 | |
| Neg (1) | **yes** | rules.ts:126 / 3 | |
| Pow (1) | **yes** | rules.ts:129 / 3 | RMSNorm `x.pow(2)` |
| Range (1) | **yes, but PARTIAL — verify int64** | rules.ts:131 / 3 | **`range.ts:69–77`: the kernel only decodes its 3 input scalars when `inputs[0].dataType` is `int32` or `float`.** Torch emits `Range` with **int64** inputs/outputs for `position_ids`. int64 falls through both branches (`start=limit=delta=0`) and the output tensor would be typed int64, which WGSL cannot store natively. This must be verified in the browser or avoided (compute `position_ids` outside the graph, or pass int32) |
| ReduceMean (1) | **yes** | rules.ts:134 / 3 | RMSNorm variance |
| Reshape (7) | n/a — CPU by design | not in registry | metadata-only (no buffer download) |
| ScatterElements (1) | **NO** | **not in registry** (only `ScatterND` at rules.ts:146) / grep `"ScatterElements"` = 0 in `ort.webgpu.bundle.min.mjs` | Prefill path (`zeros_like().scatter(1, ti, tw)`); runs on WASM CPU EP |
| Shape (8) | n/a — CPU by design | not in registry | metadata-only |
| Sigmoid (6) | **yes** | rules.ts:147 / 3 | SiLU = Sigmoid+Mul, both GPU |
| Slice (21) | **yes** | rules.ts:150 / 3 | opset-13 input-based starts/ends supported |
| Softmax (2) | **yes** | rules.ts:154 / 3 | softmax.ts is dtype-generic (fp16 shader allowed; fp32 path used since exporter blocks fp16 conversion for Softmax) |
| Sqrt (1) | **yes** | rules.ts:153 / 3 | |
| Squeeze (12) | n/a — CPU by design | not in registry | metadata-only |
| **TopK (1)** | **NO** | **not in registry** / grep `"TopK"` = **0** in `ort.webgpu.bundle.min.mjs`; CPU TopK kernel confirmed present in `ort-wasm-simd-threaded.jsep.wasm` | Runs on WASM CPU EP. There is **no** WebGPU TopK kernel at all in 1.22.0, so the "k must be constant / last-axis-only" style constraints do not apply here — the entire op is a CPU fallback. (Those constraints describe other ORT EPs, not js/webgpu.) |
| Transpose (17) | **yes** | rules.ts:160 / 3 | |
| Unsqueeze (28) | n/a — CPU by design | not in registry | metadata-only |
| Where (1) | **yes** | rules.ts:161 / 3 | where.ts: output dtype = inputs[1] (`where.ts:80`) |

Also asked about, not emitted by this export at opset 17: **GatherElements** — registered (`rules.ts:102`, grep 3) so it *would* run on GPU; **Erf** — registered (rules.ts:95); **GreaterOrEqual** — registered (rules.ts:110); **LessOrEqual** — registered (rules.ts:118); **Sub** — registered (rules.ts:155); **ScatterND** — registered (rules.ts:146); **LayerNormalization** — registered (rules.ts:115) if you switch RMSNorm to the fused op; **BatchNormalization** — registered (rules.ts:77) but unused here.

Summary: every arithmetic/tensor op in the decoder runs on WebGPU except **TopK** and **ScatterElements** (hard CPU fallbacks) plus the metadata ops (`Constant`, `ConstantOfShape`, `Shape`, `Reshape`, `Squeeze`, `Unsqueeze`, `Identity`) that ORT intentionally keeps on CPU with no tensor data movement (the wasm binary contains the literal string "ORT explicitly assigns shape related ops to CPU to improve perf."). **Range is registered but its kernel is int64-blind** — treat it as partial.

---

## 3. What happens at runtime for the no/partial ops

ORT Web 1.22.0's `webgpu` execution provider is the JS/JSEP EP. Partitioning happens in the wasm core: nodes not claimed via `WEBGPU_OP_RESOLVE_RULES` land in a CPU-EP subgraph.

- **CPU fallback nodes (`TopK`, `ScatterElements`)**: each execution triggers a GPU→CPU download of the input (gpu-data-manager.ts: `download()` → `downloadGpuData()` → `gpuReadBuffer.mapAsync(GPUMapMode.READ)`, lines 172 and 385–390 of `notes/ort-src/webgpu/ops/../gpu-data-manager.ts`), runs the WASM CPU kernel, then uploads the result back to GPU. `mapAsync` cannot complete until all previously enqueued GPU work finishes ⇒ **a full GPU pipeline flush / GPU-CPU sync per fallback node, per run**.
  - Decode graph: TopK input is the routing softmax `[N, 129280]` fp32 (the exporter's `op_block_list` keeps TopK fp32) ≈ **0.5 MB downloaded + indices/values uploaded, 12× per generated token** — at N=1 the transfer + flush typically dominates over the 6×(2 tiny bmm) GPU work around it. The subsequent `w13[idx]` Gather consumes the CPU-produced int64 indices (small upload), which is cheap.
  - Prefill graph: ScatterElements runs once per layer on `[N, 129280]` fp32 — same sync pattern, once per layer per prefill.
- **Metadata CPU ops** (`Shape`, `Reshape`, `Squeeze`, `Unsqueeze`, `Constant`, `Identity`): operate on tensor metadata only; no GPU download is triggered, negligible cost. `ConstantOfShape` produces a small constant buffer on CPU.
- **Range (partial)**: if the int64 Range actually fails or misbehaves at runtime, expect either a session-creation/perf warning or silently wrong `position_ids`; safest mitigations: emit `position_ids` as a graph input, use int32, or fold it out. (Not verified in-browser — see below.)

Mitigation option for TopK specifically: replace `topk + w13[idx]` gather routing with a dense weighted-expert formulation (the prefill branch's trick) so only `ScatterElements` remains, or restructure routing in JS (run the small gate matmul+topk outside ONNX). That's a modeling change, out of scope here.

---

## 4. Recipe: log node→EP assignment at session creation

Two independent switches matter (both verified in the extracted sources):

```js
import * as ort from 'onnxruntime-web';   // or ort.webgpu bundle

// (a) env-level: routes all JS-side logging; levels: 'verbose'|'info'|'warning'|'error'|'fatal'
ort.env.logLevel = 'info';                // 'verbose' also enables extra JS debug output

// (b) session-level: passed into the wasm core logger
const session = await ort.InferenceSession.create(modelBuffer, {
  executionProviders: ['webgpu'],
  logSeverityLevel: 4,      // 0..4; default 2 (warning) — session-options.ts:180
  logVerbosityLevel: 4,     // default 0 — session-options.ts:185
});
```

- `logSeverityLevel`/`logVerbosityLevel` options: `notes/ort-src/wasm/session-options.ts:180–187` (defaults documented in-file); type defs at `notes/ort-src/common/lib/inference-session.ts:142–149`.
- The JS logger that prints the wasm core's messages is `notes/ort-src/wasm/jsep/log.ts`: it wires `ort.env.logLevel` (configured in `backend-webgpu.ts:266`, `configureLogger(env.logLevel!, !!env.debug)`) and prints lines in the format:

  ```
  [<V|I|W|E|F>,<ISO-timestamp>]<message>     // e.g. [W,2026-12-01T12:00:00.000Z]Some nodes were not assigned...
  ```

- Log lines to expect at session creation (exact substrings confirmed via `strings dist/ort-wasm-simd-threaded.jsep.wasm`):
  - Info-level placement summary listing the EP types, from the graph partitioner:
    `Node(s) placed on [` … `]` and `All nodes placed on [` …
  - **The definitive fallback signal** — a warning emitted when any node was left to the CPU EP:
    `Some nodes were not assigned to the preferred execution providers which may or may not have an negative impact on performance. e.g. ORT explicitly assigns shape related ops to CPU to improve perf.`
    (If you see *no* such warning beyond the shape-ops caveat text itself, and see the placement info listing `WebGpu`, everything except the always-CPU metadata ops went to GPU.)
- Practical check for THIS model: with the decode graph you **will** see the "Some nodes were not assigned…" warning (TopK/ScatterElements fallbacks). It is a one-line warning per session, not per node — the core does not print a per-node EP table by default.
- **Programmatic API to enumerate partitioned/fallback nodes: none.** onnxruntime-web 1.22.0 exposes no JS API returning the EP assignment list (`InferenceSession` public API, `notes/ort-src/common/lib/inference-session.ts`, has only inputs/outputs/metadata/profiling). Session option `enableProfiling` + `endProfiling()` exists (`session-handler-inference.ts:151`) and returns a Chrome-trace JSON, but this build's wasm contains no per-node `provider` field string, so it is **not** a reliable EP audit; use the log recipe above.

---

## 5. Could not verify

- **GitHub source fetch**: `raw.githubusercontent.com` and `api.github.com` return 404 for *everything* from this environment (even `microsoft/onnxruntime/main/README.md`), so the task-specified `webgpu-op-impl.ts` at tag v1.22.0 could not be fetched and its existence at that tag could not be confirmed. Note that `js/webgpu/src/webgpu-op-impl.ts` does not match any path in the v1.22.0 npm package's own sourcemap; the equivalent registration map is `js/web/src/wasm/jsep/webgpu/op-resolve-rules.ts`. Coverage claims are therefore grounded in the installed v1.22.0 build's embedded sources (exact shipped code), not in the GitHub file.
- **Browser runtime verification**: no in-browser run was performed (no WebGPU device available here), so the runtime log-line shapes in §4 are derived from the extracted logger code + strings in the shipped wasm, not from an observed console session; and the int64 `Range` behavior (§2, partial) is inferred from `range.ts` source, not observed.
- **Per-node cost numbers** (§3) are derived from tensor shapes and the download/upload code path, not measured.
- The real `export_decoder.py` graphs were not exported (per task rules), so the final op list of the 1B-param graphs may contain additional foldable variants (e.g. more `Constant`/`Gemm`); the probe covers the op *types* in play.

---

## 6. Verification artifacts & commands

- `notes/op_probe.py` — probe script (run: `./.venv/bin/python notes/op_probe.py` from the spike dir).
- `notes/op_probe_output.txt` — full probe stdout (op counts + 356-node detail).
- `notes/ort-src/` — unminified v1.22.0 sources extracted from the installed bundle's sourcemap (registry + op kernels + session options + logger).
- `notes/webgpu-op-coverage.md` — this report.

```sh
test -s notes/op_probe.py && echo ok1
test -s notes/webgpu-op-coverage.md && echo ok2
./.venv/bin/python notes/op_probe.py | head -35   # prints the op table above
```
