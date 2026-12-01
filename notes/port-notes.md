# Port notes — Unlimited-SVG → ONNX Runtime Web / WebGPU

Engineering log for the browser port. Companion docs: `notes/spike-results.md` (random-weight decoder perf spike), `notes/encoder-and-prompt-spec.md` (encoder path + prompt format, with file:line citations into the vendored upstream code), `notes/webgpu-op-coverage.md` (ORT-Web 1.22 op coverage). Every number below names its source.

## 1. Where the port stands (2026-12-01)

| Component | State | Source |
|---|---|---|
| Checkpoint | downloaded: `weights/hf/model-00001-of-000001.safetensors`, 6,672,547,088 bytes, 2710 tensors (hf CLI from huggingface.co/baidu/Unlimited-SVG) | parent tool output; `weights/download.log` |
| Encoder ONNX (real weights) | exported + validated: `web/models/encoder/unlsvg-encoder-fp32.onnx`, 1.60 GB, 5972 nodes | logs/export-encoder.log:33–34 |
| Decoder ONNX (real weights) | exported + validated: `web/models/decoder/unlsvg-decoder-fp16.onnx` + 144 external files + `external-data.json`, 5.87 GB, 4315 nodes, 26 in / 26 out, 32 op types, no Einsum | logs/export-decoder.log |
| Decoder perf (random-weight spike, shapes exact) | 54–61 ms/token = 16.4–18.7 tok/s with KV on GPU (`preferredOutputLocation 'gpu-buffer'`); cpuio variant 70 ms/tok | notes/spike-results.md:9–12 |
| Decoder perf (real weights, WebGPU) | ~50 ms/token = 19.3–20.8 tok/s, flat over 600 steps (per-50 buckets 47–54 ms); prefill 15–24 s cold / 13–22 s warm; session load 14–24 s | decoder.html harness runs, 2026-12-01 (numbers in README "Status") |
| Browser pipeline code | written and exercised end-to-end: preprocess → encoder → prefill → greedy streaming decode → detokenize → live SVG preview | web/app.mjs |
| Browser end-to-end run | **done, real weights**: logo.png → 1514 tokens at 20.8 tok/s (eos), 88.5 s total, complete SVG (15 paths / 3.4 KB); first 16 ids identical to the fp32 CPU reference | reference/browser/logo-1024-webgpu/ |

## 2. Numerical validation matrix (so far)

| Comparison | max&#124;Δ&#124; | mean&#124;Δ&#124; | cosine | row-cosine min | Source |
|---|---|---|---|---|---|
| Encoder ONNX (ORT CPU) vs torch fp32 wrapper | 0.00122 | 4e-6 | 1.000011 | — | logs/export-encoder.log:36 (output is fp16, so tiny rounding expected) |
| Encoder ONNX (ORT CPU) vs bf16 MPS reference | 0.1924 | 0.00404 | 0.999365 | 0.985544 | logs/export-encoder.log:37 |
| Decoder spike graph vs upstream fp32 logits (random weights, graph-math check) | prefill 0.00000 &#124; decode 0.00000 | — | — | — | notes/spike-results.md:39 |
| Decoder prefill hidden states, CPU vs MPS, layer by layer | ≤ 5.913e-05 (embed 0; layers 0–11 rise 1.4e-06 → 5.2e-05) | ≤ 1.083e-06 | ≥ 1.000018 | — | logs/mps-bisect.log:13–25 |
| Exporter `build_model()` vs HF loader, per block (attn0 / mlp0 / hidden 1–12 / logits) | 0.000 | — | — | — | `scripts/model_bisect.py` after the rotary re-init (before it: attn0_out 0.85, logits 28.17, argmax 5395) |
| fp32 ONNX graph (2 layers) vs upstream | 0.0000 (4/4 ids) | — | — | — | export_decoder `--mode validate` phase B |
| fp16 ONNX graph vs fp32 upstream, prefill logits | 0.1345 (top-1/top-2 margin 31.311); 16/16 greedy ids | — | — | — | export_decoder `--mode validate` phase C |
| WebGPU decoder (browser, fp16) vs fp32 CPU reference | prefill logits 0.567 (mean 0.100, 64,640 sampled; 1.8% of the 31.3 margin); 17/17 ids (prefill + 16 steps) | — | — | — | web/test/decoder.html, 2026-12-01 |

Other pinning from logs/export-encoder.log: encoder = 401M params, torch forward 1.42 s, traced in 10 s, ONNX CPU inference 4.73 s; state-dict load clean (sam 179 tensors, clip 293 tensors + 1 expected-missing `embeddings.position_ids` buffer, projector 2 tensors — lines 1–5). The exported op set (32 types, top counts Constant 2076 / Unsqueeze 747 / Cast 337 / MatMul 217 / LayerNormalization 73 / Conv 5, log:34) was checked against ORT-Web 1.22's WebGPU op-resolve rules: every op type has a WebGPU kernel (parent tool output today).

For the decoder, the real-weight checks the port had to pass (fp16 accumulations in the 1280-wide RMSNorm path and the fp16 lm_head over the 129280 vocab, notes/spike-results.md:86–87) now run inside `scripts/export_decoder.py --mode validate` as three phases with hard gates: A exporter model vs the independent reference (prefill logits max|Δ| ≤ 1e-2, all greedy ids), B fp32 2-layer graph math, C full fp16 wrapper vs fp32 ids.

## 3. The MPS decoder issue (RESOLVED — PyTorch MPS bug)

**Symptom.** The PyTorch reference harness (`scripts/reference.py`) on Apple MPS produced degenerate decoder output in both fp32 and bf16: 4 tokens then EOS, text `</text>.</text>`, no SVG (`[09:59:39] generated 4 tokens … eos=True | svg found=False` then `</text>.</text>` — logs/reference.log:26–27). The same model on CPU fp32 generates a correct SVG start: 16 tokens `[127993, 126942, 6900, …]` → `<svg xmlns="http://www.w3.org/2000/svg" width="1024"` (logs/dec-G-fp32cpu-bf16embeds.log:20–21). Encoder outputs on MPS match CPU to bf16 noise (§2, row 2), so the problem is decoder-side and generation-specific.

**Experiments that isolated it** (all on the real checkpoint, same prompt):

| Run | Decoder device/dtype | Embeddings | Result |
|---|---|---|---|
| logs/dec-F-bf16mps-fp32embeds.log | MPS bf16 | fp32 | **still fails** — 9 tokens, degenerate `</text> <&#124;det&#124;> fields="none"/>` style output (log:20–22) |
| logs/dec-G-fp32cpu-bf16embeds.log | CPU fp32 | bf16 (MPS-produced) | **matches CPU fp32 exactly for 16 tokens** — correct `<svg xmlns=…` start (log:20–21) |
| logs/mps-bisect.log | fp32 CPU vs MPS, layer by layer at prefill | — | hidden states agree to float noise (max&#124;Δ&#124; ≤ 5.9e-05, log:13–25); last-position top-5 identical `[618, 563, 211, 418, 1265]` (log:11–12); all 12 MoE layers route the **same experts with the same probabilities** (log:26–36) |

**Reading (as of the bisect).** bf16 precision of the embeddings is not the trigger (dec-G works with bf16 embeddings); MPS prefill math and MoE routing are sound (bisect). The divergence appears during *generation* under MPS.

**Root cause.** PyTorch's MPS kernel for the in-place `Tensor.masked_scatter_` writes garbage when the mask lives on MPS (max|Δ| 349 on the spliced embeddings vs CPU). The model splices the 273 vision embeddings into the 276-token prompt with exactly that call, so every MPS run — fp32 and bf16 — started generation from corrupted inputs, while the CPU-vs-MPS prefill bisect above never exercised the splice. Fix: boolean-index assignment in `unlsvg/modeling_unlimitedsvg.py` (notes/pytorch-mps-masked-scatter-bug.md). After the fix the bf16-MPS prefill argmax is 127993, matching fp32 CPU. A full-length MPS generation has not been re-run (the attempt was killed by the memory crunch, exit 137).

**Impact on the port: none, by construction.** The browser runs the decoder on WebGPU, not MPS, and the port's validation target is the CPU fp32 reference (`scripts/reference.py --device cpu`; the reference harness's `--device` flag exists for exactly this comparison, reference.py:19). MPS is only the reference harness's convenience device.

## 4. ORT-Web 1.22 gotchas already paid for

Condensed from notes/spike-results.md:44–64 — details there.

1. External data must be declared up front via the **object form** `externalData: [{data, path}, …]`; `mountExternalData` keys by `path` and the wasm looks up the proto's bare `location` string (app.mjs `loadExternalData`).
2. `logSeverityLevel` is ORT's scale (3 = errors only, which hides the EP-placement warning); ORT-Web routes C++ log lines to `console.error` — app.mjs filters on the `[V:|I:|W:|E:` prefix.
3. The WebGPU EP reports as `JsExecutionProvider` in placement logs.
4. No WebGPU kernel for `TopK`/`ScatterElements`; int64 `Range` partial → 12 CPU round-trips per run, 11 mapAsync ≈ 47 ms of the 61 ms token (spike-results.md:9–12, 53–54).
5. GPU residency 2× weights (12.17 GB in 302 buffers) from the transpose optimizer; fix is pre-transposed weights at export (spike-results.md:55–59).
6. Never download KV per token: `preferredOutputLocation: 'gpu-buffer'` + feed `new_*` back (saves ~9 ms/tok / 68 MB).
7. Instrument WebGPU by wrapping prototypes with regular `function`s (arrow functions lose `this` → "Illegal invocation") (app.mjs `instrumentGPU`).

## 5. Open questions

- Port code license (upstream weights and code are MIT; the port's own code is undecided).
- Whether a dense all-experts prefill (expected ~1–2 s vs the measured 15–22 s) is worth the export complexity.
- Full-length bf16-MPS generation after the `masked_scatter_` fix — unverified; the run was killed for memory.
- Browser e2e on a second image is done (illustration: 743 tokens / 48.6 s in the browser vs 718 tokens on fp32 CPU; text identical for 239 chars, then a one-unit color drift `#ff913b` vs `#ff903b`; 11 paths in both, visually indistinguishable — reference/browser/illu-1024-webgpu/compare.png).

## 6. Next steps

1. Apply the spike's lever list in payoff order: dense all-experts prefill, ArgMax-replaces-TopK, pre-transposed weights, consolidated external-data files (spike-results.md:66–77).
2. Second reference image (illustration) → browser e2e, ids + SVG diffed against the fp32 CPU run.
3. If quality demands it: 2048 global view (1057 vision slots) and/or crop mode — requires revisiting the fixed-1024 export assumption that no pos-embed interpolation fires (encoder-and-prompt-spec.md §6.2, §3).

## 2026-12-01 — Quality A/B on the shipped logo (official PyTorch path, CPU fp32, greedy, ngram=0)
Same image (weights/hf/assets/logo.png, 2049x376), three official input settings, renders in reference/render/:
| setting | prompt tok | gen tok | SVG | verdict (vision-judged, zoom-verified) |
|---|---|---|---|---|
| 1024 global (= our browser port) | 278 | 1357 | 3.2 KB / 22 paths | worst: paw = blob (no toes, "du" painted on), wobbly 百度, hollow hexagon, stray bar |
| 2048 global (README demo) | 1060 | 1824 | 4.2 KB / 24 paths | best emblem: toes separated, solid divider, 3D hexagon, no strays; but 百 = solid slab |
| crop 5x640 + global (infer() default) | 786 | 1687 | 3.9 KB / 22 paths | best 百度 strokes + hexagon; paw corrupted ("GO" white voids), divider = sliver |
Conclusions: (1) 1024 global is clearly the worst -> the port's resolution is a real quality bug, not a model limit.
(2) The model itself is a 3B approximator: every setting trades one element for another (~4 KB stylized sketch, not a trace).
(3) 2048 global wins on emblems/shapes; crop mode wins on text but stitches with artifacts. For wide images crop mode
    puts far more pixels on the content (each 640 tile fills the band; 5x1 layout for this logo).
(4) Browser wall for 2048 global: SAM global-attn layers (2/5/8/11) attend over 16,384 patches ->
    scores [12,16384,16384] fp16 = 6.4 GB per layer > 2 GiB (Windows) / 4 GiB (Mac) max buffer. Must chunk queries
    at export time (e.g. 8 x 2048 -> 800 MB) and bake the pos-embed/rel-pos interpolations (Resize on constants) as
    initializers. rel-pos is decomposed (q_h=128 side) so tables are tiny. Crop mode has no memory issue (640 tiles).
(5) README eval_mode=True uses no_repeat_ngram_size=35 — the browser decode has no repetition guard; cheap to add.

## 2026-12-01 — Decoder: static one-token graph + ORT-Web graph capture (191 -> 86 ms/token)
Export (scripts/export_decoder.py): L=1 static graph, fixed S-slot fp16 K/V cache as app-owned input
buffers (S=32768, 2 GB), in-graph vision splice, in-graph RoPE from a `pos` input, MoE routing as an
ArgMax/Where loop (TopK has no WebGPU kernel behind a GPU producer), int32 ids / fp32 pos (no int64
Equal/Less/Cast on the JS EP). One session.run per token; the app copies the run's new K/V into slot `pos`.
ORT-Web 1.22 facts learned the hard way:
- Shader programs for reduce-style ops (ArgMax, Reduce*) are cached by op + input RANK + attributes while the
  loop bounds are baked into the WGSL from the dims: the 72 routing ArgMax nodes ([1,64]) lent their 64-wide
  shader to the final ArgMax over [1,129280] (best-of-first-64 token). Never let two such nodes share rank +
  attributes with different dims; the export sets axis=1 on the final ArgMax.
- `to(dtype)` on a module casts scalar buffers too: image_id_f (128815) -> inf in fp16, Equal never true, the
  vision splice silently dead (model drew an SVG from the text prompt alone). Scalars + `slots` stay fp32.
- Feeding/copying [1,H,S,D] data: head h slot s is at (h*S + s)*D; a contiguous copy of [1,H,1,D] lands in
  head 0's next slots. `copySlot` does one strided copy per head.
- `replay()` re-records every kernel in JS and `queue.submit`s every 16 dispatches. One submit per replay is
  SLOWER (102 vs 86 ms/token): the cost is ~1873 tiny GPU dispatches per token (~45 us each), i.e. kernel count.
Measured (Chrome 158, Apple GPU, captured): prefill 276 runs x 91 ms = 25 s; decode 86 ms/token (11.5 tok/s),
eager 191 ms/token. Correctness: prefill argmax = reference, decode ids 33/33 on the fixture, app e2e agrees
with the fp32 CPU run for the first 43 ids then a near-tie fp16 flip (both valid SVGs).
Model cache: `web/modelfetch.mjs` is cache-first with no revalidation keyed by URL — bump CACHE_NAME whenever
a model file changes under the same URL (a re-export was served stale and broke the app, not the harness).
Next levers, payoff order: (a) chunked prefill (L=64 static graph + dense all-experts MoE) — prefill 25 s ->
~2 s at 1024 and the enabler for the 2048 prompt (1057 tokens = 96 s today); (b) fewer dispatches per decode
step (per-expert Gather/Concat -> batched expert MatMul) ~1873 -> ~1200 nodes; (c) repetition guard.
