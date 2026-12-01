# Unlimited-SVG in the browser

Run [baidu/Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) — an image-to-SVG vision-language model (SAM-ViT-B + CLIP-L-14 encoder feeding a DeepseekV2-style 12-layer MHA decoder with 64 routed + 2 shared experts, top-6 routing, vocab 129280, hidden 1280) — entirely in the browser with ONNX Runtime Web 1.22.0 on WebGPU. Images never leave the machine: preprocessing, encoder, decoder and detokenization all run in the tab; the dev server is a static file server bound to 127.0.0.1 only (`web/serve.py`).

## Pipeline

```
image file
  → preprocess (web/preprocess.mjs)      EXIF transpose → alpha over white → ImageOps.pad
                                          letterbox to 1024×1024, gray (127,127,127) fill,
                                          Pillow-exact bicubic, (x/255−0.5)/0.5 → [1,3,1024,1024] fp32
  → encoder ONNX (web/models/encoder/)   SAM-ViT-B → [1,1024,16,16]; CLIP-L-14 with SAM features
                                          injected at blocks 2,5,8,11 → [1,257,1024]; concat(clip[:,1:],
                                          sam.flatten) → [1,256,2048] → Linear(2048→1280) → row
                                          newlines + view separator → [1,273,1280] fp16
  → prefill (decoder ONNX)               prompt [0] + [128815]×273 + [125430, 28] = 276 tokens;
                                          vision embeddings spliced in-graph; → logits + 24 KV pairs
  → streaming decode (decoder ONNX)      greedy argmax, eos id 1; new tokens up to the model's 32,768
                                          context minus the prompt (upstream's demo caps at 8192; `?max_tokens=N`
                                          lowers it). A run ends as eos / token limit / stopped and the UI says which.
                                          KV + logits stay on the GPU ('gpu-buffer') and are fed straight back
  → detokenize (web/detokenize.mjs)      pure-JS DeepSeek byte-level BPE, incremental UTF-8
  → SVG                                  regex /<svg\b[\s\S]*?<\/svg>/, live partial render while decoding
```

Status is shown live in the page: encoder session, prefill timing, tok/s, and WebGPU counters (dispatches / submits / buffers / mapAsync) from prototype instrumentation in `web/app.mjs`.

## Status

| Area | Status |
|---|---|
| Preprocessing (Pillow-exact in JS) | **Works** — `web/preprocess.mjs`, with a bit-exact `resample: 'pil'` bicubic path; default `'canvas'` path can differ from Pillow by a few pixel units (preprocess.mjs header) |
| Encoder export with real weights | **Works** — `web/models/encoder/unlsvg-encoder-fp32.onnx`, 1.60 GB, 5972 nodes, validated (logs/export-encoder.log) |
| Encoder numerics vs torch fp32 | **Verified** — ONNX Runtime CPU vs torch fp32: max&#124;Δ&#124; 0.00122, mean 4e-6, cosine 1.000011 (logs/export-encoder.log:36) |
| Decoder perf (random-weight spike, shapes exact) | 16.4–18.7 tok/s (notes/spike-results.md); the real-weight export measures the same (below) |
| Decoder export with real weights | **Works** — `web/models/decoder/unlsvg-decoder-fp16.onnx` + 144 external files, 5.87 GB, 4,315 nodes, 26 inputs / 26 outputs, 32 op types (WebGPU kernels throughout; TopK falls back to CPU). `--mode validate` gates the exporter's own model against the independent reference run (prefill logits max&#124;Δ&#124; 0.00, 16/16 greedy ids), then checks the fp32 graph math (max&#124;Δ&#124; 0.0000) and the fp16 wrapper (16/16 ids; logit noise 0.13 max against a 31.3 top-1/top-2 margin) |
| Browser end-to-end (real weights, WebGPU) | **Works** — logo.png: preprocess 0.07 s · encoder 0.66 s · prefill 14.95 s · 1,514 tokens at 20.8 tok/s · **88.5 s total** → complete SVG (15 paths, 3.4 KB), Download enabled. illustration.png: 743 tokens at 21.9 tok/s · **48.6 s total** → complete SVG (11 paths), visually indistinguishable from the fp32 CPU trace (reference/browser/*-webgpu/). The decoder harness reproduces the fp32 CPU reference's first 16 ids exactly and holds ~50 ms/token flat over 600 steps |
| PyTorch reference harness on MPS | **Fixed** — the degenerate output was a PyTorch MPS bug (in-place `masked_scatter_` with an MPS-resident mask writes garbage), patched in `unlsvg/modeling_unlimitedsvg.py` (notes/pytorch-mps-masked-scatter-bug.md). The same PyTorch MPS bug class is reported on baidu/Unlimited-OCR#18 and datalab-to/surya#517. CPU fp32 remains the ground truth |

## Prior art — what is new here

Checked on 2026-12-01, the day upstream released. This is a search-based claim, not a proof.

- **Not new**: the model (baidu/Unlimited-SVG, MIT), ONNX Runtime Web, WebGPU, VLMs in the browser (transformers.js runs Florence-2 and Qwen3-VL-2B), MoE LLMs in the browser (LFM2-MoE 8.3B via transformers.js, March 2026), a single ONNX decoder graph with an in-graph KV cache (transformers.js `decoder_model_merged`), and the PyTorch MPS `masked_scatter_` bug (baidu/Unlimited-OCR#18, datalab-to/surya#517).
- **New, as far as we can find**: a *generative* image→SVG model — not a tracer (potrace/vtracer in WASM) and not a discriminative vectorization network (yig/Deep-Sketch-Vectorization-Web, ONNX Runtime Web) — running client-side with no upload. The ~20 Unlimited-SVG derivative repos that appeared on release day are all server-side or native runtimes (ComfyUI nodes, MLX/MPS ports, GGUF, HIP/C++, hosted workers). A third-party survey from October 2026 listed every image→SVG code model as "needs a CUDA GPU, none run in a browser" (inlaytrace.com/docs/research).
- **Worth reusing**: the hard-gated exporter (the exporter's own model must reproduce an independent reference run before anything is exported — a wrapper checked only against itself passed at Δ 0.0000 with RoPE silently disabled) and per-step `Tensor.dispose()` for `gpu-buffer` outputs on ORT-Web 1.22 (without it the GPU process grew to 43 GB and generation stalled without an error).

## Requirements

- macOS + Chrome with WebGPU (the spike was measured on Chrome/WebGPU; ORT-Web 1.22.0).
- Memory: the browser's GPU process holds ~10 GB with the decoder session alone and ~21 GB with both app sessions loaded, with a transient peak of ~27 GB while a session is being created (model bytes copied into wasm, then uploaded). Measured with `footprint -p <gpu-process pid>`; `ps` RSS does not show this memory. Needs ≥32 GB unified memory in practice.
- ~15 GB disk: checkpoint 6.7 GB (`weights/hf/model-00001-of-000001.safetensors`, 6,672,547,088 bytes) + encoder ONNX 1.6 GB + decoder ONNX 5.87 GB (+ ~0.5 GB of reference outputs).
- Python 3 (venv) for the export scripts; Node only for the pure-helper unit tests (`node --test web/test/*.test.mjs`).

## Run it

```bash
# 1. Download the checkpoint (~7 GB; the two env vars speed the download up)
HF_HUB_ENABLE_HF_TRANSFER=1 HF_HUB_DISABLE_XET=1 \
  hf download baidu/Unlimited-SVG --local-dir weights/hf

# 2. Python venv + deps used by the scripts
python3 -m venv .venv
.venv/bin/pip install torch safetensors onnx onnxruntime numpy addict pillow transformers

# 3. Export the encoder (real weights, validated)
.venv/bin/python scripts/export_encoder.py --mode both

# 4. Generate the fp32 CPU reference the decoder gates check against (16.7 GB RAM, ~1 min)
.venv/bin/python scripts/reference.py --image weights/hf/assets/logo.png --size 1024 \
  --device cpu --dtype fp32 --max-new-tokens 8192 --out reference/logo-1024-fp32cpu

# 5. Validate, then export the decoder (11–13 GB RAM). validate refuses to export unless its
#    own model reproduces the reference run's prefill logits and greedy ids.
.venv/bin/python scripts/export_decoder.py --mode validate
.venv/bin/python scripts/export_decoder.py --mode export

# 6. Web dependencies (onnxruntime-web ^1.22.0, web/package.json) + the ORT-Web runtime copied into web/ort/
cd web && npm ci && cd .. && scripts/build_site.sh

# 7. Serve (127.0.0.1 only — correct MIME for .mjs/.wasm/.onnx)
python3 web/serve.py 8766

# 8. Open http://127.0.0.1:8766/ and drop an image (sessions load in ~20 s, a logo takes ~90 s)
#    The bar tracks the decoder download (in GiB, or in finished files when the host hides byte counts), then
#    shimmers while the WebGPU session is built. After an image lands, encoder + prefill are ~15 s of opaque GPU
#    work before the first token — the counter counts those seconds out loud, then the SVG streams live (raw
#    output panel open; while the pane is still empty its caption says why: inside <defs> with N gradients so far,
#    nothing drawable yet, or a parse error — also logged once with the parser's message).
```

## Hosting (public build)

Shell and weights live on different hosts — the weights cannot ship with a static site (Cloudflare Pages caps a file at 25 MiB; the decoder is 5.87 GB in 145 files):

- **App shell** → Cloudflare Pages, https://vectorize.wmatos.dev. `scripts/build_site.sh` builds `dist/` (app files + `vocab.json` + the ORT-Web runtime copied from `node_modules`, plus `_headers`) and writes `config.json` = `{"models": "<weights base URL>"}` — the loader reads that in `init()`, and `?models=<base>` overrides it (e.g. `?models=./models` against a local export). The default base pins a HF commit (`HF_REV`, overridable) because the app caches weights by URL — a moving `main` would keep serving stale files. Deploy: `wrangler pages deploy dist --project-name vectorize --branch main`.
- **Weights** → Hugging Face, [`wesleymatosdev/Unlimited-SVG-ONNX`](https://huggingface.co/wesleymatosdev/Unlimited-SVG-ONNX) (MIT, `encoder/` + `decoder/`, same layout as `web/models/`): `hf upload wesleymatosdev/Unlimited-SVG-ONNX web/models/encoder encoder --repo-type model`, likewise `decoder`. HF answers `resolve/` with CORS for any origin but without `Timing-Allow-Origin`, so ORT's own fetches would be invisible — the app downloads every file itself (`web/modelfetch.mjs` + `fetchModel`) with bytes / rate / ETA in the status line, retries on 429/5xx (HF rate-limits anonymous IPs), and stores complete files in **Cache Storage**: the second visit reads the 7.4 GB from disk ("encoder session ready … (from cache)") instead of the network. Expect a first load of minutes on a ~50–100 Mbit/s line (the encoder alone is 1.5 GB); the status line says how far along it is.
- Nothing about the user's image changes: the browser fetches static weights and runs everything locally.

## Verify it

- `scripts/reference.py` — ground truth on the real checkpoint: reproduces the official path (plain prompt `<image> SVG:`, global view only, gray-fill pad, pure greedy) on CPU fp32 and dumps every intermediate the port must reproduce (`reference/<name>/pixels.npy`, `vision_embeds.npy`, `prefill_logits.npy`, `gen_ids.json`, `output.txt/.svg`, `timing.json`). The browser port is validated against this CPU fp32 reference; `reference/logo-1024-fp32cpu/` is the one the gates and fixtures read.
- `web/test/decoder.html` — decoder harness on the real 5.87 GB graph (default) or the synthetic contract model (`?model=../models/decoder-tiny&steps=4`); `?steps=600` for a long run. Checks prefill argmax + logits against `fixtures/decoder/prefill_logits.bin`, decodes N steps feeding the GPU-resident KV back, compares ids with the reference `gen_ids.json`, reports cold/warm prefill and per-50-step decode buckets.
- `web/test/encoder.html` — encoder harness: pixels → `vision_embeds` on WebGPU vs the ORT-CPU fixture (cosine 0.999999996, per-row min 0.9999998), plus the JS preprocess vs the Python-prepared pixels (bit-exact with `resample: 'pil'`).
- `node --test web/test/*.test.mjs` (glob, not the directory — Node 26 rejects the dir form): `detokenize.test.mjs` 96 checks vs HF `tokenizer.decode` including the real 1,357-token SVG stream; `preprocess.test.mjs` 15 checks vs Pillow/torch fixtures (`web/test/generate_fixtures.py`); `fp16.test.mjs` 11; `svgtools.test.mjs` 5 (partial-tag repair, open-element stack, entity escaping — the pure text side of the live preview).
- `http://127.0.0.1:8766/?replay=./test/fixtures/replay/logo.txt&tokps=21&prefill=15` — streams a recorded reference output through the real UI path with **no model loaded** (a tab that holds no GPU memory): exercises the prefill readout, the live SVG preview (partial tags auto-closed, caption until the first visible shape), the raw panel and the final render. `tokps` sets the replay rate, `prefill` fakes the prefill wait in seconds. `replay/bigdefs.txt` is a synthetic 37.8 KB output with 250 gradients and bare `&`/`<` in text: the caption must read "still inside <defs> (N gradients so far)" throughout, then the final render must show 6 shapes and log one "escaped a bare & or <" line.
- `scripts/export_encoder.py --mode validate` — re-runs the ONNX-vs-torch comparison logged in logs/export-encoder.log.
- `scripts/export_decoder.py --mode validate` — phase A: exporter model vs the independent reference (hard gates: prefill logits max&#124;Δ&#124; ≤ 1e-2, all greedy ids), phase B: fp32 2-layer graph math, phase C: full fp16 wrapper vs fp32 ids.
- `scripts/model_bisect.py --mode official|mine` — per-layer hidden-state bisect between the HF-loaded model and the exporter's `build_model()` (found the zeroed RoPE tables).
- `scripts/mps_bisect.py` (→ logs/mps-bisect.log) — layer-by-layer CPU-vs-MPS comparison used while chasing the MPS bug.

## Repo layout

```
scripts/            export_encoder.py, export_decoder.py, reference.py, decode_from.py,
                    compare_pixels.py, mps_bisect.py, build_site.sh (dist/ for Cloudflare Pages)
unlsvg/             vendored upstream model code, MIT (c) Baidu, notice kept in unlsvg/LICENSE
                    (modeling_unlimitedsvg.py, modeling_deepseekv2.py, deepencoder.py, configuration, conversation)
web/                app.mjs (pipeline + UI), svgtools.mjs (preview text helpers, unit-tested), modelfetch.mjs (download/
                    cache helpers, unit-tested), preprocess.mjs,
                    detokenize.mjs, serve.py, index.html, vocab.json, package.json (onnxruntime-web ^1.22.0),
                    models/ + ort/ (gitignored: exported weights; ORT-Web runtime copied by build_site.sh),
                    test/ (harnesses + fixtures)
notes/              spike-results.md, encoder-and-prompt-spec.md, webgpu-op-coverage.md, port-notes.md
reference/          per-size reference intermediates from scripts/reference.py
logs/               export/validation/bisect logs (gitignored)
weights/hf/         HF checkpoint download (gitignored; contains the upstream LICENSE + README)
```

`.gitignore` excludes `.venv/`, `weights/`, `web/node_modules/`, `web/models/`, `web/ort/`, `dist/`, `*.onnx`, `*.log` — i.e. everything multi-GB is local-only.

## Design decisions

- **One unified decoder graph** (prefill + incremental decode in a single ONNX file, `forward(input_ids[1,T], vision_embeds[1,273,1280], past_{i}_k/v[1,10,P,128]) → logits[1,1,V], argmax[1], new_{i}_k/v[1,10,P+T,128]`): one ORT-Web session and one ~12 GB GPU residency instead of two (scripts/export_decoder.py docstring). The vision splice is done in-graph via `Where(input_ids == 128815, vision_embeds[cumsum(mask)-1], embed(input_ids))` using Equal/CumSum/Gather/Where — all with WebGPU kernels; concat-style splicing is preferred over `masked_scatter_`/ScatterND, which is poorly supported on WebGPU (scripts/export_decoder.py docstring; notes/encoder-and-prompt-spec.md §7).
- **Encoder fp32, decoder fp16**: the encoder runs once per image (~401M params, 1.6 GB) and fp32 avoids overflow questions in the ViT attention sums; its output is cast to fp16 at the end, exactly matching the decoder graph's `vision_embeds` input (scripts/export_encoder.py docstring; logs/export-encoder.log:5). The decoder is fp16 for size/traffic (5.87 GB in the spike), with fp16-vs-fp32 greedy agreement checked by `--mode validate` before export.
- **KV on GPU**: `preferredOutputLocation: 'gpu-buffer'` for logits + all 24 KV outputs, fed straight back as inputs (web/app.mjs `createDecoderSession`). Downloading the KV every token cost ~9 ms/tok (68 MB) in the spike (notes/spike-results.md).
- **Pillow-exact resampling in JS**: the encoder is resolution- and fill-sensitive; Chrome's canvas `imageSmoothingQuality='high'` uses a windowed/Mitchell-like filter, not Pillow's bicubic convolution, so `preprocess.mjs` implements `resampleBicubicPIL()` plus Python round-half-to-even (`pyRound`) for the `ImageOps.pad` geometry (web/preprocess.mjs header).
- **Pure-JS DeepSeek BPE detokenizer**: zero dependencies, no tokenizer.wasm; mirrors HF decoding (inverse bytes_to_unicode map, incremental UTF-8 with `{stream:true}`, added tokens decode literally, stop before EOS id 1) so it can stream tokens into the live SVG preview (web/detokenize.mjs header).
- **Hard gates before export**: `build_model()` loads on the meta device with `assign=True`, so the 13 GB fp32 model never exists twice. That path leaves non-persistent buffers uninitialised — the 12 rotary `inv_freq` tables came out as zeros, i.e. RoPE silently disabled and logits off by 28 — so `build_model` recomputes them, and `--mode validate` refuses to export unless the exporter's model reproduces the independently loaded reference run (prefill logits + greedy ids). A wrapper-vs-its-own-upstream check alone passed at Δ 0.0000 while both were wrong.
- **Explicit `dispose()` of GPU-resident outputs**: ORT-Web 1.22 never releases `gpu-buffer` outputs by itself; in the KV feedback loop the GPU process grew to 43 GB and generation stalled at ~830 tokens with no error. `app.mjs` disposes the previous step's outputs once the next run has consumed them as inputs (~50 ms/token flat over 600 steps, ~10 GB footprint).
- **In-graph RoPE from `inv_freq`**: cos/sin are computed in the graph (Sin/Cos have WebGPU kernels) instead of tracing the upstream's 163,840-row cache tables — as a broadcast `Mul`, because `torch.outer` traces to Einsum, which has no WebGPU kernel.

## Known limitations

- **TopK CPU fallback**: ORT-Web 1.22 has no WebGPU kernel for TopK (or ScatterElements) → 12 CPU round-trips per run; in the spike that was 11 mapAsync per token, ≈47 ms of the 61 ms token time (notes/spike-results.md; scripts/export_decoder.py docstring). The real-weight graph lands at ~50 ms/token. Planned fix: 6 × (ArgMax + mask + Gather) at export time, all with WebGPU kernels.
- **Prefill is 15–22 s** for the 276-token prompt on WebGPU: the sparse MoE path gathers expert weights per token slot at T=276. A dense all-experts prefill (compute all 64 experts for all tokens, then select) reads the same weights once and should take ~1–2 s; not implemented.
- **Memory**: ~10 GB GPU-process footprint for 5.87 GB of weights with the decoder session alone, ~21 GB with both app sessions, transient ~27 GB during session creation (measured with `footprint`). 16 GB devices are out.
- **fp16 drift over a full generation**: the first 16 tokens match the fp32 CPU reference exactly; the greedy paths then diverge at a numeric coordinate (~156 chars in: `y1="494"` vs `"495"`), giving a different but complete SVG (1,514 tokens / 15 paths vs 1,357 / 22). Both render the logo recognisably; the trace quality (wavy glyph strokes) is the model's, not the port's.
- **1024×1024 global view only, no crops**: the port targets the `crop_mode=False` path at 1024 (273 vision slots); the upstream 2048 path (1057 slots) and crop tiling are not implemented (notes/encoder-and-prompt-spec.md §1, §3).

## License

- This port (everything here that is not upstream code): **MIT**, Copyright (c) 2026 Wesley Matos — see `LICENSE`.
- Upstream model weights and code (`unlsvg/`, `weights/hf/`): **MIT**, Copyright (c) 2026 Baidu — the upstream notice is kept at `unlsvg/LICENSE` (also in the HF download at `weights/hf/LICENSE`; the HF README frontmatter declares `license: mit`). `unlsvg/modeling_unlimitedsvg.py` carries one local patch, marked in a comment.
