# Unlimited-SVG Encoder + Prompt Spec for ONNX / Browser Port

Target: run the baidu/Unlimited-SVG vision encoder fully in-browser (ONNX Runtime Web, WebGPU), image → SVG, no cloud. This document covers the ENCODER + PROMPT side only; the decoder export is handled separately in `export_decoder.py`.

All paths are relative to the spike dir. Citation format `file:line`. Facts that could not be pinned to source are in §8.

---

## 1. Preprocessing (raw image → encoder input tensor)

### 1.1 Code path in `modeling_unlimitedsvg.py`

1. **Load + EXIF**: `load_image()` opens with PIL and applies `ImageOps.exif_transpose` (modeling_unlimitedsvg.py:27-41).
2. **Alpha handling**: `load_pil_images()` calls `pil_img.convert("RGB")` (modeling_unlimitedsvg.py:300). This *discards* alpha — transparent pixels become black in the bare repo path. The official README example fixes this by compositing onto white first (`flatten_alpha`: RGBA pasted onto a white RGB canvas through the alpha mask) before anything else (README.md:118-125, 154-157).
3. **Geometry — two regimes**:
   - `infer()` defaults: `base_size=1024, image_size=640, crop_mode=True` (modeling_unlimitedsvg.py:703). In crop mode, images larger than 640×640 are split by `dynamic_preprocess()` into 2–9 tiles of 640×640 chosen by closest aspect ratio (`min_num=2, max_num=9, image_size=640` at modeling_unlimitedsvg.py:172-210, branch at 773-784).
   - **Global-only (what the README demo and the browser port want)**: `crop_mode=False, base_size=2048, image_size=2048` (README.md:161-162). The image is padded (letterboxed) to a square with `ImageOps.pad(image, (image_size, image_size), color=(127,127,127))` — long edge scaled to the target, aspect preserved, remainder filled with **gray** `tuple(int(x * 255) for x in mean)` = (127,127,127) (modeling_unlimitedsvg.py:847-848 for the non-crop path; same construction in the crop path at 788-789). README.md:64-67 confirms: "resize the long edge … preserving the aspect ratio, then center … without tiling".
   - For the browser port at 1024: same `ImageOps.pad` to (1024,1024), gray fill; the plain-resize branch (`image.resize`) only fires for `image_size <= 640` (modeling_unlimitedsvg.py:843-845), so 1024 uses pad, not distort-resize.
4. **Normalize**: `BasicImageTransform(mean=(0.5,0.5,0.5), std=(0.5,0.5,0.5), normalize=True)` (modeling_unlimitedsvg.py:757) → `transforms.ToTensor()` (scales to [0,1], HWC→CHW) followed by `transforms.Normalize(0.5,0.5)` (modeling_unlimitedsvg.py:329-337, 214-226). Net effect: pixel ∈ [-1, 1], no interpolation spec here (PIL `ImageOps.pad` default resample is bicubic; README pins `method=Image.Resampling.BICUBIC`, README.md:155-156). `processor_config.json` agrees: `image_mean=[0.5,0.5,0.5]`, `image_std=[0.5,0.5,0.5]`, `normalize=true`, `patch_size=16`, `downsample_ratio=4`, `candidate_resolutions=[[1024,1024]]` (processor_config.json:3-25). No tiling is required for the port since the decoder-side config sets `candidate_resolutions=[[1024,1024]]` and `tile_tag="2D"` exists but is unused in global-only mode (config.json:3-9, 62).
5. **Dtype**: the transformed tensor is cast `.to(torch.bfloat16)` before stacking (modeling_unlimitedsvg.py:849).
6. **What the encoder receives** (`UnlimitedSVGModel.forward` receives `images=[(images_crop, images_ori)]` from `infer` at modeling_unlimitedsvg.py:918): `image[0]` = local crop stack (`patches`), `image[1]` = global view (`image_ori`) (modeling_unlimitedsvg.py:413-414). For global-only, the crop stack is a zeros tensor `torch.zeros((1, 3, base_size, base_size))` (modeling_unlimitedsvg.py:908) and the `torch.sum(patches).item() != 0` guard (modeling_unlimitedsvg.py:419) routes to the no-crop branch (473-494). **A zero-sum image would be misrouted to "no patches"** — acceptable for real images, but the JS side should just never send crops.

### 1.2 README wording (official demo)

- 2048×2048 canvas, `ImageOps.pad` BICUBIC, gray (127,127,127) fill, no tiling (README.md:64-67, 154-157).
- Transparent pixels composited onto white first (README.md:66-67, 118-125).
- Prompt `"<image> SVG:"`, `base_size=2048, image_size=2048, crop_mode=False, eval_mode=True` (README.md:159-163).
- The HF Space demo runs 2048×2048; the browser port targets 1024×1024 — same pipeline, just `base_size=image_size=1024`. Note `dynamic_preprocess` and the crop branch can be deleted entirely from the JS port.

---

## 2. Encoder forward path, module by module (tensor shapes at 1024×1024 input)

Entry point: `UnlimitedSVGModel.__init__` builds `self.sam_model = build_sam_vit_b()`, `self.vision_model = build_clip_l()`, `self.projector = MlpProjector(Dict(projector_type="linear", input_dim=2048, n_embed=1280))` plus two learned vectors `image_newline` (1280) and `view_seperator` (1280) (modeling_unlimitedsvg.py:360-367). Weights match config.json: SAM width 768, 12 layers, 12 heads, global-attn layers [2,5,8,11], downsample channels [512,1024]; CLIP width 1024, 24 layers, 16 heads, patch 14 (config.json:65-93).

### 2.1 SAM branch (`ImageEncoderViT`, deepencoder.py:606-711; built by `_build_sam` deepencoder.py:1021-1045)

Input: `[1, 3, 1024, 1024]` fp (bf16 in training code; export fp32/fp16).

1. `patch_embed`: `PatchEmbed` = Conv2d 3→768, k=16, s=16, p=0 (deepencoder.py:971-1002, params at 1030, 1039) → `[1, 768, 64, 64]` → permute → `[1, 64, 64, 768]` (deepencoder.py:998-1001, forward call at 699).
2. Absolute pos embed: parameter `[1, 64, 64, 768]` (deepencoder.py:654-659, img_size 1024 / patch 16); added via `get_abs_pos_sam(self.pos_embed, x.size(1))` — since src 64 == tgt 64 **no interpolation fires** at 1024 (deepencoder.py:700-702, 548-567, interp branch 554-565). → `[1, 64, 64, 768]`.
3. 12 transformer `Block`s (deepencoder.py:661-675, 714-777). Per block:
   - `norm1` LayerNorm(768, eps=1e-6) (deepencoder.py:746, 1037).
   - `Attention` (deepencoder.py:780-847): qkv Linear 768→2304 bias=True (deepencoder.py:807), reshape/permute to `[3, B*heads, HW, head_dim]` (deepencoder.py:822-824), `use_rel_pos=True` so `add_decomposed_rel_pos` computes decomposed relative-position biases (deepencoder.py:827-828, 934-968), then `F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)` (deepencoder.py:834-838). `proj` Linear 768→768 (deepencoder.py:808).
   - Windowing: layers ≠ [2,5,8,11] use `window_size=14` (`window_size=14` at deepencoder.py:1043, `window_size if i not in global_attn_indexes else 0` at 672, global indexes `[2,5,8,11]` at 1010). `window_partition` pads 64→70 (64 % 14 = 8), reshapes to `[B*num_windows, 14, 14, 768]` (deepencoder.py:850-871); `window_unpartition` reverses and crops (deepencoder.py:874-896). Global-attn blocks skip partitioning (deepencoder.py:765-772).
   - Residual adds, then `norm2` + `MLPBlock`: Linear 768→3072, `nn.GELU`, Linear 3072→768 (deepencoder.py:572-585, 757, mlp_ratio=4 at deepencoder.py:1036).
4. `neck`: Conv2d 768→256 k=1 → `LayerNorm2d(256)` → Conv2d 256→256 k=3 p=1 → `LayerNorm2d(256)` (deepencoder.py:677-693, applied at 707 after permute to `[1,768,64,64]`). `LayerNorm2d` is hand-written mean/pow/sqrt math over the channel dim (deepencoder.py:590-602).
5. Progressive downsampling: `net_2` Conv2d 256→512 k=3 s=2 p=1 → `[1,512,32,32]`; `net_3` Conv2d 512→1024 k=3 s=2 p=1 → `[1,1024,16,16]` (deepencoder.py:695-696, 708-709). **Return: `[1, 1024, 16, 16]`** — this 16×16 grid is the token grid for 1024 input (256 tokens). (At 2048 input the grid would be 32×32 = 1024 tokens; the pos-embed and rel-pos interpolations then activate.)

### 2.2 CLIP branch (`VitModel`, deepencoder.py:446-511; built by `build_clip_l` with cfg at deepencoder.py:514-532)

Called as `vision_model(pixel_tensor, sam_output)` — the SAM feature map is passed as `patch_embeds`, so **the CLIP patch-conv is bypassed** (`if patch_embeds is not None: … else: self.patch_embedding(...)` at deepencoder.py:274-278); `pixel_values` is only read for `batch_size` (deepencoder.py:267-268).

1. `CLIPVisionEmbeddings` (deepencoder.py:243-292): `patch_embeds.flatten(2).transpose(1,2)` → `[1, 256, 1024]`; prepend `class_embedding` → `[1, 257, 1024]` (deepencoder.py:283-287); add interpolated absolute pos embed via `get_abs_pos` — src grid 16 (257-1 tokens, deepencoder.py:214) == tgt 16 → **no interpolation** at 1024 (deepencoder.py:218-235, call at 290). → `[1, 257, 1024]`.
2. `pre_layrnorm` LayerNorm(1024, eps=1e-5) (deepencoder.py:463-473, 504).
3. `NoTPTransformer`: 24 × `NoTPTransformerBlock` (deepencoder.py:399-441, 373-396). Per block: LayerNorm → `NoTPAttention` (qkv fused Linear 1024→3072 bias=True, split into 3, permute, `F.scaled_dot_product_attention`, out Linear 1024→1024; deepencoder.py:314-371, no windowing, no rel-pos) → residual → LayerNorm → `NoTPFeedForward` (Linear 1024→4096, `quick_gelu` = `x * sigmoid(1.702x)` at deepencoder.py:237-239, 295-309, Linear 4096→1024) → residual.
4. **Return: `[1, 257, 1024]`**.

### 2.3 Combination + projector (modeling_unlimitedsvg.py:422-427, no-crop branch 474-477)

- `torch.cat((clip_out[:, 1:], sam_out.flatten(2).permute(0, 2, 1)), dim=-1)`: drops the CLIP CLS token (257→256 rows) and flattens SAM's `[1,1024,16,16]` to `[1,256,1024]`; channel-concat → **`[1, 256, 2048]`** (modeling_unlimitedsvg.py:426/476).
- `self.projector`: `MlpProjector` with `projector_type="linear"` → a single `nn.Linear(2048, 1280)` (modeling_unlimitedsvg.py:364; constructor branch deepencoder.py:31-32; config.json:56-61). **`[1, 256, 1280]`**. (The token-pooling / downsample / unfold variants of MlpProjector exist in deepencoder.py:56-169 but are NOT instantiated here.)
- Row/line assembly for the sequence: reshape to `[16, 16, 1280]`, concat an `image_newline` vector at the end of each row → `[16, 17, 1280]` → flatten → `[272, 1280]`; finally append one `view_seperator` vector → **`[273, 1280]`** (modeling_unlimitedsvg.py:482-494). In crop mode locals come first, then global, then the separator (modeling_unlimitedsvg.py:448-463).

### 2.4 Op types appearing in an ONNX trace of this path

- `Conv` — SAM patch embed (16×16 s16), neck 1×1 + 3×3, net_2/net_3 3×3 s2. (CLIP patch conv exists as weights deepencoder.py:252-258 but is dead in the traced path because `patch_embeds` is always supplied — ideally exclude it from the export.)
- `MatMul` (+`Add` for biases) — all Linear layers; attention `QK^T` and `attn·V`; rel-pos einsum decomposes to MatMul/Transpose.
- `LayerNorm` — CLIP pre-norm, CLIP block norms, SAM block norms.
- `ReduceMean, Sub, Pow, Sqrt, Div, Mul, Add, Reshape` — hand-written `LayerNorm2d` (deepencoder.py:597-602).
- `GELU` — SAM MLP blocks (deepencoder.py:582-585). `Sigmoid`+`Mul` — CLIP quick_gelu (deepencoder.py:237-239).
- `Softmax` — attention (via SDPA decomposition; SAM SDPA carries a float `attn_mask` bias → exported as `Add` before Softmax, deepencoder.py:838).
- `Resize` — only if pos-embed/rel-pos interpolation fires (§6). At fixed 1024 it should not appear at all.
- `Transpose/Permute, Reshape/View, Flatten, Squeeze/Unsqueeze` — everywhere (patch layout, qkv split `Split`/`Unbind`, window partition/unpartition, SAM flatten).
- `Concat` — qkv fusion, class token, CLIP⊕SAM channel concat, image_newline/view_separator row assembly.
- `Pad` — `window_partition` F.pad 64→70 (deepencoder.py:863-866).
- `Gather` — `rel_pos_resized[relative_coords.long()]` (deepencoder.py:931), CLIP position embedding.
- `Range`/constant — coord aranges (deepencoder.py:927-929); mostly constant-foldable.
- No einops `rearrange` is actually executed: it is imported (deepencoder.py:11) but never called anywhere in deepencoder.py or modeling_unlimitedsvg.py.
- No custom ops; everything is standard ONNX opset-17-expressible math.

---

## 3. Injection into the decoder

- **Token count per image** (1024×1024 global-only): 16×16 = 256 vision features + 16 newline vectors + 1 view separator = **273 sequence slots**. Slot layout is defined by `tokenized_image = ([image_token_id] * num_queries + [image_token_id]) * num_queries + [image_token_id]` with `num_queries = ceil((image_size // patch_size) / downsample_ratio) = ceil((1024//16)/4) = 16` (modeling_unlimitedsvg.py:866-869). (At the README's 2048: 32×32=1024 features, 1057 slots; README.md:56 rounds this to "1024 vision tokens".) The `valid_img_tokens` counter using `ratio` (modeling_unlimitedsvg.py:747-754, 791-794) is a compression-statistic only, not the real count.
- **Placeholder token**: string `"<image>"`, id **128815** (modeling_unlimitedsvg.py:760-761; `"<image>"` also in processor_config.json:21). Verified: id 128815 is a special added token in tokenizer.json (`"content": "<image>", "special": true`); it sits beyond the 128,000 base-vocab entries (model vocab_size 129280, config.json:119).
- **Position relative to text**: the tokenized prompt is built by splitting the formatted prompt string on the literal `'<image>'` (modeling_unlimitedsvg.py:762), encoding each text chunk (769-771), inserting the run of `image_token_id` placeholders where the placeholder string was (834), and prepending BOS id 0 to the whole sequence (883-885). For the README prompt `"<image> SVG:"` the sequence is: `[0 (BOS)] [128815 ×273] [<SVG: tokens>]`. So vision tokens sit at the **head** of the sequence (matches `global_view_pos: "head"`, config.json:9).
- **Mechanism**: NOT a separate path — the decoder consumes pure `inputs_embeds`. `UnlimitedSVGModel.forward` computes `inputs_embeds = self.get_input_embeddings()(input_ids)` (modeling_unlimitedsvg.py:391-393), runs the encoder, then `inputs_embeds[idx].masked_scatter_(images_seq_mask[idx].unsqueeze(-1), images_in_this_batch)` overwrites the embedding rows where the boolean `images_seq_mask` is True with the encoder output vectors (modeling_unlimitedsvg.py:505). `images_seq_mask` is built token-by-token alongside the ids (`[True] * len(tokenized_image)`, modeling_unlimitedsvg.py:835, 873, 885). The downstream `DeepseekV2Model` is called with `input_ids=None, inputs_embeds=...` (modeling_unlimitedsvg.py:510-515).
- **Decode-step gate**: the vision branch is skipped once `input_ids.shape[1] == 1` (incremental decoding) — `if sam_model is not None and (input_ids.shape[1] != 1 or self.training) and ...` (modeling_unlimitedsvg.py:403); the KV cache carries the vision context after prefill.

---

## 4. Prompt template

- `infer()` builds a two-message conversation with roles `"<|User|>"` / `"<|Assistant|>"`, user content = the caller's prompt string, assistant content = `""` (modeling_unlimitedsvg.py:710-722).
- It is rendered with `format_messages(conversations=conversation, sft_format='plain', system_prompt='')` (modeling_unlimitedsvg.py:741). The `plain` template has **empty roles and empty separators** (`roles=("", ""), sep="", sep2=""`, conversation.py:227-241) and `PLAIN` style just concatenates message + sep (conversation.py:75-88); the empty assistant message contributes nothing (conversation.py:86-87). `format_messages` also `.strip()`s each message and the final prompt (modeling_unlimitedsvg.py:249-251).
- **Net effect: there is no system prompt, no role markers, no chat markup — the model input is exactly the raw content string.** The official image-to-SVG prompt is:

  ```
  <image> SVG:
  ```

  (README.md:160, Transformers demo; identical text in the vLLM request README.md:264.) Commented-out alternatives in `infer` show other task prompts like `"<image>\nFree OCR. "` (modeling_unlimitedsvg.py:716-718) — none of them used.
- Tokenization of that string: split on `'<image>'` (the placeholder is removed and replaced by 273 × id 128815, §3); text chunks encoded with `add_special_tokens=False` (modeling_unlimitedsvg.py:257, 769); manual BOS id 0 prepended (883-885). Tokenizer specials (verified from tokenizer_config.json / tokenizer.json): bos `<｜begin▁of▁sentence｜>` = 0, eos `<｜end▁of▁sentence｜>` = 1, pad `<｜▁pad▁｜>`.
- For the JS port the entire prompt is therefore: `[0] + [128815]×273 + encode(" SVG:")` with `images_seq_mask = [false] + [true]×273 + [false]×len(" SVG:")`.

---

## 5. Generation and SVG extraction

- `infer()` calls `self.generate(...)` with `temperature=0.0, eos_token_id=tokenizer.eos_token_id, max_new_tokens=8192, no_repeat_ngram_size=20, use_cache=True` (modeling_unlimitedsvg.py:923-928); `eval_mode` differs only in `no_repeat_ngram_size=35` (941-945). `do_sample`/`num_beams` are commented out (921-922, 939-940) — `temperature=0.0` with HF `generate` behaves as greedy only insofar as generation config defaults allow; the README demo makes it unambiguous by **overriding to `do_sample=False, temperature popped, repetition_penalty=1, no_repeat_ngram_size=0, max_new_tokens=30000`** via a `generate` monkeypatch (README.md:142-150); vLLM likewise `temperature=0, top_p=1, max_tokens=30000` (README.md:266-267). For the browser port: plain greedy (argmax) is the documented-correct setting.
- **eos**: id **1**, string `<｜end▁of▁sentence｜>` (config.json:95-96; tokenizer.json id 1 verified; `text_encode`'s hardcoded `eos_id = 1` modeling_unlimitedsvg.py:258-259). `conversation.py` registers stop_token_ids `[100001]` for the chat templates, but the model runs on the `plain` template and `generate` uses `tokenizer.eos_token_id` (conversation.py:204, 238; modeling_unlimitedsvg.py:924).
- **Extraction**: generated ids are sliced past the prompt length (`output_ids[0, input_len:]`, modeling_unlimitedsvg.py:950), decoded, the stop string `<｜end▁of▁sentence｜>` is stripped if suffix-matched, then whitespace-stripped (950-955). The `NoEOSTextStreamer` only substitutes the eos text with `\n` for pretty streaming (343-348) and does not affect final output. The repo's ref/box post-processing (`re_match`, modeling_unlimitedsvg.py:44-58, 981-990) is for grounding tasks, irrelevant to SVG.
- **SVG extraction (README, the relevant recipe)**: regex `r"<svg\b.*?</svg>"` with `re.DOTALL` over the raw text; if no match → error "Incomplete SVG"; the match is XML-validated with `ElementTree.fromstring` and written out (README.md:166-171, 273-278). For JS: `/]*>([\s\S]*?)/` plus a DOMParser-based validity check is the direct analogue.

---

## 6. Export blockers and risks (ENCODER-specific)

Ordered by severity.

1. **`UnlimitedSVGModel.forward` itself is untraceable** — do not export it. Concrete hazards inside one function: `.item()` calls force GPU→CPU sync and break tracing (`torch.sum(images[0][1]).item() != 0` at modeling_unlimitedsvg.py:403; `torch.sum(patches).item() != 0` at 419); data-dependent branch crop-vs-no-crop (419 vs 473); a Python `zip` loop over the batch with a manual `idx` counter (410, 507); `print` of tensor shapes (435-438, 478-481); in-place `masked_scatter_` into the graph input `inputs_embeds` (505). **Mitigation: export a small standalone wrapper module containing only `sam_model`, `vision_model`, `projector`, `image_newline`, `view_seperator` and the reshape/newline/separator assembly (modeling_unlimitedsvg.py:482-494) — everything else (embedding, scatter) moves to JS.**
2. **Bicubic `F.interpolate(..., antialias=True)` for pos embeds** (CLIP `get_abs_pos` deepencoder.py:222-228; SAM `get_abs_pos_sam` deepencoder.py:557-563; rel-pos `get_rel_pos` linear mode deepencoder.py:917-921). ONNX `Resize` only gained `antialias` in opset 18 and ORT-Web/WebGPU support for antialiased bicubic is unreliable; the PyTorch exporter warns and drops `antialias`, silently changing numerics. **At the fixed 1024×1024 target none of these interpolations fire** (SAM src 64 == tgt 64, deepencoder.py:554; CLIP src 16 == tgt 16, deepencoder.py:218) — **bake this in**: export with fixed input shape so the `src_size != tgt_size` Python branches constant-fold away and the Resize nodes never exist. If a dynamic-resolution export is ever attempted, this becomes a hard blocker.
3. **Window-attention Python loops + partition math**: 12 sequential `Block` calls (deepencoder.py:704-705) just unroll the graph (fine, but 12× weight duplication of activation memory during trace is worth checking); `window_partition` computes pad sizes from H,W (deepencoder.py:863-867) — data-independent at fixed shapes, but produces `Pad`+6-D `Reshape`/`Transpose`/`Contiguous`; `window_unpartition` slices padded regions (deepencoder.py:894-895). All traceable at fixed shapes, none dynamic-safe.
4. **Decomposed rel-pos** (`add_decomposed_rel_pos` deepencoder.py:934-968): two `einsum`s (`"bhwc,hkc->bhwk"`, 961-962) export as MatMul+Transpose chains; the `rel_pos_resized[relative_coords.long()]` gather (931) builds a `[HW, HW]`-shaped pair of bias tensors per attention → with global blocks at 64×64=4096 tokens this creates ~4096×4096 float bias tensors (`attn_bias` view at 837) — 4 of the 12 blocks are global (indexes 2,5,8,11, deepencoder.py:1010). Watch memory: each global block's bias Add is ~16M elements in fp16 (67 MB); exporting in fp32 doubles that. Consider precomputing/folding the rel-pos bias into constants per block.
5. **`F.scaled_dot_product_attention`**: three distinct uses (SAM windowed with float bias deepencoder.py:838, SAM global without bias 841, CLIP 351/367). Exporter decomposes to MatMul/Softmax — fine — but the windowed variant's broadcast `Add` of the bias must be checked for ORT-Web shape inference.
6. **`@torch.jit.script` on `quick_gelu`** (deepencoder.py:237-239): tracing through a scripted callee works, but if the export ever switches to `torch.onnx.export(..., dynamo=True)` it can clash; trivial to inline as `x * torch.sigmoid(1.702 * x)` in a wrapper.
7. **Python-level shape math**: `int(math.sqrt(...))`, `** 0.5`, `h = w = int(hw ** 0.5)` (deepencoder.py:214-215; modeling_unlimitedsvg.py:441, 444, 483) read tensor shapes into Python ints — static-safe at fixed resolution, immediate blocker under dynamic axes.
8. **Dead weights in the graph**: `CLIPVisionEmbeddings.patch_embedding` Conv2d (deepencoder.py:252-258) is never executed (patch_embeds always supplied, deepencoder.py:274-278) but will be carried as constants unless the wrapper drops it; same for all unused `MlpProjector` variants (deepencoder.py:42-108) — instantiate only the `linear` projector.
9. **dtype/autocast**: inference runs under `torch.autocast("cuda", bfloat16)` (modeling_unlimitedsvg.py:914) and inputs are cast bf16 (802, 849). Export in fp32 then convert to fp16 (the decoder exporter already does fp16 conversion with `keep_io_types=True` and an op block list, export_decoder.py:244-258 — mirror that; add `Resize`/`Gelu` to the block list if any Resize survives).
10. **Preprocessing stays outside ONNX**: EXIF transpose, alpha-flatten, `ImageOps.pad`, ToTensor+Normalize (§1) are PIL/torchvision ops — implement in JS canvas; do NOT try to fold a Resize into the encoder graph (the pad fill color 127 gray must match exactly, modeling_unlimitedsvg.py:788-789, 847-848).
11. **Non-issue confirmed**: einops `rearrange` is imported but never used (deepencoder.py:11); no file reads at forward time (the `torch.load(checkpoint)` path in `_build_sam` only runs when a checkpoint arg is passed, deepencoder.py:1047-1056 — `build_sam_vit_b()` is called without one, modeling_unlimitedsvg.py:360). Avoid `build_sam_fast_vit_b` (torch.compile, deepencoder.py:1014-1018) entirely.

---

## 7. `inputs_embeds` prefill proposal (prose + pseudocode, no edits)

### Current decoder-export pattern

`DecoderExport.forward(input_ids, *past)` looks up `x = self.embed(input_ids)` then runs layers with explicit KV IO, returning `(logits, *new_past)`; prefill is exported with `input_ids [1, seq]` dynamic on axis 1 and `logits` sliced to the last position (`h[:, -1:, :]`), export_decoder.py:176-201, 221-228. The wrapper pattern to keep: build config from config.json's `language_config` (export_decoder.py:44-56), ExportLayer with eager attention and explicit `torch.cat([past_k, k])`, static causal mask builder (export_decoder.py:140-173).

### Minimal change

Option A (recommended — smallest graph change, JS keeps nothing extra): make the prefill graph take `input_ids` **plus** the vision embedding block and a static position constant.

- The vision slots are contiguous and their count is fixed per resolution (273 at 1024 global-only, at fixed offset after BOS: positions 1..273 for the README prompt). Bake `VISION_POS = [1, 2, …, 273]` as a constant buffer in the wrapper.

```python
class PrefillExportVision(nn.Module):           # wraps DecoderExport pattern
    def __init__(self, model, vision_len=273, vision_start=1):
        super().__init__()
        ...same embed/norm/lm_head/layers wiring as DecoderExport...
        self.register_buffer("vision_pos",
                            torch.arange(vision_start, vision_start + vision_len))

    def forward(self, input_ids, vision_embeds, *past):
        # input_ids : int64  [1, T]         (prompt incl. dummy image-token ids)
        # vision_embeds : float [1, 273, 1280]  (encoder ONNX output, already
        #                        newline/separator-assembled by JS or by the
        #                        encoder graph)
        x = self.embed(input_ids)                 # [1, T, 1280]
        x = torch.cat([
            x[:, :self.vision_pos[0]],            # [BOS]
            vision_embeds,                        # 273 vision vectors
            x[:, self.vision_pos[-1] + 1:],       # text suffix
        ], dim=1)                                 # splice instead of scatter
        ...identical layer loop / mask / lm_head as DecoderExport...
```

Splicing by concat is preferred over `masked_scatter_`/`index_copy` because it exports to plain `Concat`+`Slice` (static shapes) rather than `ScatterND`, which is poorly supported on WebGPU. If the prompt layout must stay fully dynamic (arbitrary user prompts with the placeholder anywhere), fall back to Option B.

Option B (fully dynamic): change `DecoderExport.forward` to accept `inputs_embeds` directly — signature `(inputs_embeds, *past)`, body replaces `x = self.embed(input_ids)` with `x = inputs_embeds` and the export dummy becomes `torch.zeros([1, 7, 1280])` with dynamic axes `{1: "seq", 2: None}`. The text-part embeddings must then be produced in JS, which requires shipping the 1280×129280 embedding matrix — too heavy. So under Option B keep a second tiny export of `embed_tokens` as a `Gather` graph and have JS concat `[bos_embed, vision_embeds(273), text_embeds]` before feeding prefill. Option A avoids that entirely.

### JS-side flow (either option)

1. canvas → RGBA → composite alpha over white → letterbox to 1024×1024 with #7f7f7f fill → `Float32Array [1,3,1024,1024]`, `(x/255 − 0.5)/0.5`.
2. Run `encoder.onnx` → `[1, 273, 1280]` fp16 (graph includes projector + newline/separator assembly, §2.3).
3. Build `input_ids = [0] + [128815]×273 + encode(" SVG:")`, run vision-prefill ONNX → logits + 24 KV pairs.
4. Greedy decode loop with the existing `unlsvg-decode.onnx` until id 1; detokenize; strip `<｜end▁of▁sentence｜>`; extract `<svg>…</svg>` by regex.

---

## 8. Could not determine

- The exact contents/keys of `model-00001-of-000001.safetensors` (not downloaded, per task rules): cannot confirm from source that `sam_model.*`, `vision_model.*`, `projector.*`, `image_newline`, `view_seperator` are the checkpoint key prefixes, nor the exact dtype stored.
- Whether `tokenizer.eos_token_id` resolves to 1 at runtime: `config.json` and tokenizer.json both say 1 and `infer` passes `tokenizer.eos_token_id` (modeling_unlimitedsvg.py:924); the tokenizer_config carries `"eos_token": "<｜end▁of▁sentence｜>"` — consistent, but the loaded `GenerationToken`/generation_config.json file is not in the fetched set, so the HF `generate`-defaults interplay with `temperature=0.0` (a value HF normally rejects with `do_sample=True`) could not be fully pinned; the README override (README.md:142-150) is the authoritative usage.
- The precise resampling kernel used by `ImageOps.pad` in the repo's own path (README pins BICUBIC explicitly, README.md:156, but that is the README's code; `modeling_unlimitedsvg.py`'s `ImageOps.pad` calls at 788-789/847-848 omit `method`, i.e. PIL default — bicubic in current Pillow, but version-dependent historically).
- How `processor_config.json`'s `DeepseekVLV2Processor` class would behave (the file names it, processor_config.json:26, but no processor source was fetched; all preprocessing claims above are from `modeling_unlimitedsvg.py` + README).
- `sft_format="deepseek"` in processor_config.json (line 27) vs the actually-used `sft_format='plain'` in `infer` (modeling_unlimitedsvg.py:741) — whether any deployment path uses the deepseek markup with this model is not determinable from the fetched sources.
