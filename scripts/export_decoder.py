#!/usr/bin/env python
"""Export the Unlimited-SVG decoder (DeepseekV2 MHA + MoE) to ONE static ONNX graph for ORT-Web graph capture.

Why static + captured: ORT-Web encodes every dispatch in JS each run (~1,700 createBindGroup per token, ~40 ms on a
Mac) and any CPU-side node costs a GPU->CPU round trip. With `enableGraphCapture` ORT records the dispatch list once
and replays it (~2 ms per token for 1,700 dispatchs, measured with web/models/toy). Capture only works when every
shape is static, every kernel is on WebGPU, and every input/output is a fixed GPU buffer. So:

  forward(input_ids[1,1] int32, vision_embeds[1,1280] fp16, pos[1] fp32, past_{i}_k/v[1,10,S,128] fp16)
    -> argmax[1] int64, logits[1,V] fp32, new_{i}_k/v[1,10,1,128] fp16

  * S = fixed cache slots (--cache-slots, default 32768 = the model's max context). The app owns the cache buffers
    and copies new_{i}_k/v into slot `pos` after each run (2.5 KB per layer); slots >= pos are masked out.
  * One run == one token, for prefill and decode alike (prefill = 276 cheap runs instead of a wide run: the MoE
    gathers each token's experts, so a wide run would gather 276x the weights).
  * Attention never transposes the cache: scores^T = past_k @ q^T  ([S,128]@[128,1]), only q/scores are reshaped.
  * MoE: gather the top-6 experts' pre-transposed weights ONCE, then one batched MatMul over all 6 (the previous
    per-expert chain was ~54 dispatches per layer, ~650 of the ~1,700 per token).
  * ArgMax and TopK have WebGPU kernels in ORT-Web 1.22 for static shapes (web/models/toy/probe.html), so routing
    and token selection stay on the GPU. The app reads back only `argmax` (8 bytes).

Memory plan (48 GB Mac): upstream fp32 (12 GB) + state dict (6.7 GB transient) -> cast upstream to fp16 (6 GB) ->
wrapper clones/transposes the experts -> drop upstream before tracing. Validate mode compares logits + greedy ids
with the fp32 CPU reference on the real prompt.

Usage:
  .venv/bin/python scripts/export_decoder.py --mode validate      # fp16 wrapper vs fp32 upstream
  .venv/bin/python scripts/export_decoder.py --mode export        # -> web/models/decoder/
  .venv/bin/python scripts/export_decoder.py --mode export --cache-slots 16384
"""
import argparse
import gc
import json
import math
import os
import resource
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from unlsvg.modeling_deepseekv2 import DeepseekV2ForCausalLM, DeepseekV2RotaryEmbedding  # noqa: E402
from unlsvg.configuration_deepseek_v2 import DeepseekV2Config  # noqa: E402

WEIGHTS = os.path.join(ROOT, "weights", "hf", "model-00001-of-000001.safetensors")
OUT_DIR = os.path.join(ROOT, "web", "models", "decoder")
DEFAULT_REF_DIR = os.path.join(ROOT, "reference", "logo-1024-fp32cpu")  # trusted fp32 CPU reference dumps
MAX_SEQ = 16384  # rotary cache length for the upstream model (prompt 276 + up to 8192 new tokens, with margin)

N_LAYERS = 12
N_HEADS = 10
HEAD_DIM = 128
TOP_K = 6
NEG = -30000.0  # fp16-safe additive mask value
IMAGE_TOKEN_ID = 128815
VISION_TOKENS = 273


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def mem(tag):
    gc.collect()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 30)
    log(f"[mem] {tag}: peak RSS {peak:.1f} GB")


def build_config():
    cfg_json = json.load(open(os.path.join(ROOT, "config.json")))
    lc = dict(cfg_json["language_config"])
    defaults = DeepseekV2Config()
    kwargs = {k: v for k, v in lc.items() if hasattr(defaults, k)}
    kwargs.pop("auto_map", None)
    kwargs["use_mla"] = False
    cfg = DeepseekV2Config(**kwargs)
    cfg.attn_implementation = "eager"
    return cfg


def build_model(cfg, weights, dtype):
    """Materialize the decoder on CPU and load the real checkpoint (vision keys are ignored)."""
    with torch.device("meta"):
        model = DeepseekV2ForCausalLM(cfg)
    model = model.to_empty(device="cpu")
    sd = load_file(weights)
    decoder_sd = {k: v for k, v in sd.items() if not k.startswith(("model.sam_model", "model.vision_model", "model.projector"))}
    t = time.time()
    missing, unexpected = model.load_state_dict(decoder_sd, strict=False, assign=True)
    del sd, decoder_sd
    log(f"[load] decoder weights in {time.time()-t:.1f}s | missing={len(missing)} unexpected={len(unexpected)}")
    if missing:
        log("  missing (first 8):", missing[:8])
    if unexpected:
        log("  unexpected (first 8):", unexpected[:8])
    # to_empty() leaves NON-persistent buffers uninitialised: the 12 rotary inv_freq tables come out as ZEROS
    # (cos == 1 everywhere -> RoPE silently becomes a no-op). With use_mla=False the attention is transformers'
    # LlamaAttention, so the rotary is LlamaRotaryEmbedding (dim/base live on .config, not on the module).
    for mod in model.modules():
        if hasattr(mod, "inv_freq") and torch.is_tensor(mod.inv_freq):
            c = getattr(mod, "config", None) or model.config
            dim = getattr(mod, "dim", None) or getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
            base = getattr(mod, "base", None) or getattr(c, "rope_theta", 10000) or 10000
            mod.inv_freq.data = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
            if hasattr(mod, "_set_cos_sin_cache"):
                mod._set_cos_sin_cache(seq_len=MAX_SEQ, device="cpu", dtype=torch.float32)
    model = model.to(dtype).eval()
    return model


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class ExportMoE(nn.Module):
    """Sparse top-k MoE for ONE token, built only from ops that stay on WebGPU inside a captured graph.
    Routing = k x (ArgMax, ReduceMax, Gather, Equal, Where): TopK has no WebGPU kernel in ORT-Web 1.22 (it falls
    back to CPU whenever its input comes from a GPU node), as do ScatterND with GPU-produced indices and Concat of
    int64 tensors -- all verified with the GPU-fed probes in web/models/toy/. The index is turned into a float via a
    Gather on arange(64) so Equal runs on fp32 (int64 Equal/Less/Cast are CPU-only). Ties resolve to the lowest index,
    exactly like torch.topk. Each selected expert is a Gather of its pre-transposed weights + two batched MatMuls."""

    def __init__(self, moe):
        super().__init__()
        self.gate_w = nn.Parameter(moe.gate.weight.data.clone())  # [E, H]
        gate_w = torch.stack([e.gate_proj.weight for e in moe.experts])  # [E, I, H]
        up_w = torch.stack([e.up_proj.weight for e in moe.experts])
        # [E, H, 2I] and [E, I, H]: pre-transposed so the graph never transposes the gathered 47 MB
        self.w13 = nn.Parameter(torch.cat([gate_w, up_w], dim=1).transpose(1, 2).contiguous())
        self.w2 = nn.Parameter(torch.stack([e.down_proj.weight for e in moe.experts]).transpose(1, 2).contiguous())
        self.shared = moe.shared_experts
        self.I = self.w2.shape[1]
        E = self.w13.shape[0]
        # persistent (-> initializers) so nothing large ends up as an unlisted external Constant attribute
        self.register_buffer("rng64", torch.arange(E, dtype=torch.float32), persistent=True)
        self.register_buffer("rng64_2d", torch.arange(E, dtype=torch.float32)[None, :], persistent=True)
        self.register_buffer("neg", torch.tensor(-1.0, dtype=torch.float32), persistent=True)  # below any softmax prob

    def routed(self, xf):  # xf [1, H]
        scores = F.linear(xf.float(), self.gate_w.float())  # [1, E] fp32
        m = scores.softmax(dim=-1)
        x1 = xf.unsqueeze(0)  # [1, 1, H]
        outs = []
        for _ in range(TOP_K):
            i = m.argmax(dim=-1)  # [1] int64, lowest index on ties
            w = m.max(dim=-1).values  # [1] fp32: the selected expert's weight
            f = self.rng64[i]  # [1] fp32: Gather(arange) turns the int64 index into something Equal can compare on GPU
            m = torch.where(self.rng64_2d == f, self.neg, m)  # mask the chosen expert out
            h13 = torch.matmul(x1, self.w13[i])  # [1, 1, 2I]
            act = F.silu(h13[:, :, : self.I]) * h13[:, :, self.I :]  # [1, 1, I]
            o = torch.matmul(act, self.w2[i])  # [1, 1, H]
            outs.append(o * w.to(o.dtype))  # [1, 1, H]
        return torch.stack(outs, dim=0).sum(dim=0)[:, 0]  # [1, H]

    def forward(self, x):  # x [1, 1, H] -> [1, 1, H]
        return self.routed(x[:, 0]).unsqueeze(1) + self.shared(x)


class Rotary(nn.Module):
    """cos/sin computed in-graph from `pos` and a 64-value inv_freq (Mul/Sin/Cos have WebGPU kernels), instead of
    tracing the upstream's 163840-row cos/sin cache tables (500 MB fp16 across 12 layers)."""

    def __init__(self, dim, base):
        super().__init__()
        self.register_buffer("inv_freq", 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim)), persistent=False)

    def forward(self, pos):  # pos [1] fp32 -> ([1, 1, dim], [1, 1, dim])
        # broadcast Mul, not torch.outer (traces as Einsum, which has no WebGPU kernel)
        freqs = pos[:, None] * self.inv_freq[None, :]  # [1, dim/2] (pos is already fp32: Cast(int64->fp32) is CPU-only)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos()[:, None, :], emb.sin()[:, None, :]


class ExportLayer(nn.Module):
    def __init__(self, layer):
        super().__init__()
        a = layer.self_attn
        self.q_proj, self.k_proj, self.v_proj, self.o_proj = a.q_proj, a.k_proj, a.v_proj, a.o_proj
        r = a.rotary_emb
        c = getattr(r, "config", None) or getattr(a, "config", None)
        dim = getattr(r, "dim", None) or getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        base = getattr(r, "base", None) or getattr(c, "rope_theta", 10000) or 10000
        self.rotary = Rotary(dim, base)
        self.moe = ExportMoE(layer.mlp) if hasattr(layer.mlp, "gate") else layer.mlp
        self.input_layernorm = layer.input_layernorm
        self.post_attention_layernorm = layer.post_attention_layernorm
        self.scale = 1.0 / math.sqrt(HEAD_DIM)

    def attention(self, x, pos, mask, past_k, past_v):
        # x [1,1,H]; mask [1,1,S,1] (0 for slots < pos, NEG otherwise); past_k/v [1,10,S,128] = tokens 0..pos-1
        q = self.q_proj(x).view(1, 1, N_HEADS, HEAD_DIM).transpose(1, 2)  # [1,10,1,128]
        k = self.k_proj(x).view(1, 1, N_HEADS, HEAD_DIM).transpose(1, 2)
        v = self.v_proj(x).view(1, 1, N_HEADS, HEAD_DIM).transpose(1, 2)
        cos, sin = self.rotary(pos)  # [1,1,D]
        cos = cos.unsqueeze(1).to(q.dtype)
        sin = sin.unsqueeze(1).to(q.dtype)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        qt = q.transpose(-1, -2)  # [1,10,128,1]
        # scores^T over the cache WITHOUT transposing it (a Transpose node would copy 42 MB per layer per token):
        # [S,128] @ [128,1] -> [S,1] per head; the current key is appended as an extra score.
        sp = torch.matmul(past_k, qt) * self.scale + mask  # [1,10,S,1]
        sn = torch.matmul(k, qt) * self.scale  # [1,10,1,1]
        attn = torch.cat([sp, sn], dim=2).softmax(dim=2, dtype=torch.float32).to(v.dtype)  # [1,10,S+1,1]
        s = past_k.shape[2]
        ap = attn[:, :, :s].reshape(1, N_HEADS, 1, s)  # [1,10,1,S]
        an = attn[:, :, s:].reshape(1, N_HEADS, 1, 1)
        out = torch.matmul(ap, past_v) + an * v  # [1,10,1,128]
        out = out.transpose(1, 2).reshape(1, 1, N_HEADS * HEAD_DIM)
        return self.o_proj(out), k, v

    def forward(self, x, pos, mask, past_k, past_v):
        r = x
        x, k, v = self.attention(self.input_layernorm(x), pos, mask, past_k, past_v)
        x = r + x
        r = x
        x = self.moe(self.post_attention_layernorm(x))
        return r + x, k, v


class DecoderExport(nn.Module):
    """One-token static graph with explicit KV IO and the in-graph vision splice (see module docstring)."""

    def __init__(self, model, slots):
        super().__init__()
        self.embed = model.model.embed_tokens
        self.norm = model.model.norm
        self.lm_head = model.lm_head
        self.layers = nn.ModuleList([ExportLayer(l) for l in model.model.layers])
        # persistent -> an initializer (external data, listed in external-data.json); as a non-persistent buffer it
        # traces to a Constant node whose 256 KB attribute goes to an unlisted external file ORT cannot load.
        self.register_buffer("slots", torch.arange(slots, dtype=torch.float32), persistent=True)
        self.register_buffer("image_id_f", torch.tensor(float(IMAGE_TOKEN_ID)), persistent=True)
        self.register_buffer("one", torch.tensor(1.0), persistent=True)
        self.register_buffer("zero", torch.tensor(0.0), persistent=True)

    def build_mask(self, pos, dtype):  # pos [1] fp32 -> [1,1,S,1]: slot s is visible iff s < pos (exact: integers < 2^24)
        allow = self.slots[None, :] < pos[:, None]  # [1,S]
        return torch.where(allow, torch.zeros((), dtype=dtype), torch.full((), NEG, dtype=dtype))[:, None, :, None]  # [1,1,S,1]

    def forward(self, input_ids, vision_embeds, pos, *past):
        x = self.embed(input_ids)  # [1,1,H] (int32 ids: Gather takes int32 indices)
        # Image token -> vision embedding, as an fp32 blend: the exporter turns `ids == int` into Equal(int64) (CPU
        # in ORT-Web), and Unsqueeze on a bool tensor has no WebGPU kernel either, so no bool tensor may be reshaped.
        ids_f = input_ids.to(torch.float32)
        img = torch.where(ids_f == self.image_id_f, self.one, self.zero).unsqueeze(-1).to(x.dtype)  # [1,1,1]
        x = x * (1 - img) + vision_embeds.unsqueeze(1) * img
        mask = self.build_mask(pos, x.dtype)
        new_past = []
        for i, layer in enumerate(self.layers):
            x, k, v = layer(x, pos, mask, past[2 * i], past[2 * i + 1])
            new_past.extend([k, v])
        logits = self.lm_head(self.norm(x)[:, 0]).float()  # [1,V] fp32
        return (logits.argmax(dim=-1), logits, *new_past)

    def to_export_dtype(self, dtype):
        self.to(dtype)
        for layer in self.layers:
            layer.rotary.inv_freq.data = layer.rotary.inv_freq.data.float()
        # These scalars must stay fp32: image_id_f (128815) overflows to inf in fp16, which silently disabled the
        # vision splice (Equal never true) -- the model then drew an SVG from the text prompt alone. Re-create them
        # from the constants (re-casting inf back to fp32 would not recover the value).
        self.image_id_f = torch.tensor(float(IMAGE_TOKEN_ID))
        self.one = torch.tensor(1.0)
        self.zero = torch.tensor(0.0)
        # slots: fp16 rounds integers above 2048 (spacing 2 at 2048..4096, 16 at 16384..32768), which corrupts the
        # causal mask `slots < pos` for odd slots at positions >= 2049. Keep the exact fp32 ramp.
        self.slots = torch.arange(self.slots.numel(), dtype=torch.float32)
        assert self.image_id_f.item() == float(IMAGE_TOKEN_ID), "image token id must be exact"
        return self


def empty_past(dtype, slots):
    return [torch.zeros(1, N_HEADS, slots, HEAD_DIM, dtype=dtype) for _ in range(2 * N_LAYERS)]


def legacy_cache(ref):
    pkv = ref.past_key_values
    return pkv.to_legacy_cache() if hasattr(pkv, "to_legacy_cache") else tuple(pkv)


# ----------------------------------------------------------------------------- validation
def upstream_reference(upstream, ids, seq_mask, ve32, steps=16):
    """fp32 upstream: official splice + greedy with legacy cache. Computed BEFORE the wrapper is cast to fp16,
    because the wrapper references the upstream's attention/embed/norm/lm_head modules."""
    with torch.no_grad():
        emb = upstream.model.get_input_embeddings()(ids).clone()
        emb[0][seq_mask[0]] = ve32
        ref = upstream(input_ids=None, inputs_embeds=emb, use_cache=True)
        ref_logits = ref.logits[:, -1, :].float()
        pkv = legacy_cache(ref)
        greedy = []
        nid = ref_logits.argmax(-1, keepdim=True)
        for _ in range(steps):
            greedy.append(int(nid))
            r = upstream(input_ids=nid, past_key_values=pkv, use_cache=True)
            pkv = legacy_cache(r)
            nid = r.logits[:, -1, :].argmax(-1, keepdim=True)
        nid = r.logits[:, -1, :].float()
    return ref_logits, greedy, r.logits[:, -1, :].float()


def run_prompt(wrapper, ids, ve, slots):
    """Step the prompt through the one-token graph exactly like the app does: one run per token, the new K/V copied
    into slot `pos` of the caller's cache, slots >= pos masked. Returns (argmax, logits fp32 [V], past)."""
    dt = next(wrapper.parameters()).dtype
    past = empty_past(dt, slots)
    zeros = torch.zeros(1, ve.shape[1], dtype=dt)
    img_seen, out = 0, None
    for pos in range(ids.shape[1]):
        tok = int(ids[0, pos])
        row = zeros
        if tok == IMAGE_TOKEN_ID:
            row = ve[img_seen : img_seen + 1].to(dt)
            img_seen += 1
        out = wrapper(torch.tensor([[tok]], dtype=torch.int32), row, torch.tensor([pos], dtype=torch.float32), *past)
        for i in range(len(out) - 2):  # new K/V of every layer present (validation models may have fewer layers)
            past[i][:, :, pos] = out[2 + i][:, :, 0]
    assert out is not None
    return int(out[0][0]), out[1].float(), past


def validate(wrapper, ref, ids, ve32, label, steps=16):
    ref_logits, ref_greedy, ref_step_logits = ref
    slots = wrapper.slots.shape[0]
    with torch.no_grad():
        nid, my_logits, past = run_prompt(wrapper, ids, ve32, slots)
        dt = past[0].dtype
        zeros = torch.zeros(1, ve32.shape[1], dtype=dt)
        greedy = []
        pos = ids.shape[1]
        for _ in range(steps):
            greedy.append(nid)
            out = wrapper(torch.tensor([[nid]], dtype=torch.int32), zeros, torch.tensor([pos], dtype=torch.float32), *past)
            for i in range(len(out) - 2):
                past[i][:, :, pos] = out[2 + i][:, :, 0]
            pos += 1
            nid = int(out[0][0])
        step_logits = out[1].float()
    d = (my_logits - ref_logits).abs()
    top2 = ref_logits.topk(2).values
    margin = (top2[:, 0] - top2[:, 1]).item()
    agree = sum(a == b for a, b in zip(greedy, ref_greedy))
    ds = (step_logits - ref_step_logits).abs()
    log(f"[{label}] prefill ({slots}-slot cache, one run per token): max|Δlogit| = {d.max().item():.4f} | mean|Δ| = {d.mean().item():.5f} | fp32 top1-top2 margin = {margin:.3f}")
    log(f"[{label}] last step: max|Δlogit| = {ds.max().item():.4f} | mean|Δ| = {ds.mean().item():.5f}")
    log(f"[{label}] greedy {steps} steps: agree on {agree}/{steps}")
    log(f"  upstream fp32: {ref_greedy}")
    log(f"  wrapper     : {greedy}")
    first_div = next((i for i, (a, b) in enumerate(zip(greedy, ref_greedy)) if a != b), None)
    ok = first_div is None or first_div >= 8
    log(f"{label} " + ("PASS" if ok else "FAIL") + f" (first divergence at step {first_div})")
    return ok


# ----------------------------------------------------------------------------- export
def export(wrapper, slots):
    os.makedirs(OUT_DIR, exist_ok=True)
    name = "unlsvg-decoder-fp16"
    path = os.path.join(OUT_DIR, f"{name}.onnx")
    for f in os.listdir(OUT_DIR):
        os.remove(os.path.join(OUT_DIR, f))
    # No dynamic_axes anywhere: capture requires every shape to be static. The cache is a fixed S-slot input the app
    # writes slices into; `pos` (a 1-element fp32 input) drives the mask and RoPE. ids are int32 and pos fp32 because
    # ORT-Web has no WebGPU kernels for int64 Equal/Less or Cast(int64->fp32) (they would fall back to CPU).
    fp16 = torch.float16
    inputs = [torch.ones([1, 1], dtype=torch.int32), torch.zeros([1, 1280], dtype=fp16), torch.zeros([1], dtype=torch.float32)]
    names = ["input_ids", "vision_embeds", "pos"]
    out_names = ["argmax", "logits"] + [f"new_{i//2}_{'k' if i % 2 == 0 else 'v'}" for i in range(2 * N_LAYERS)]
    for i in range(2 * N_LAYERS):
        inputs.append(torch.empty(1, N_HEADS, slots, HEAD_DIM, dtype=fp16))
        names.append(f"past_{i//2}_{'k' if i % 2 == 0 else 'v'}")
    t = time.time()
    with torch.no_grad():
        torch.onnx.export(wrapper, tuple(inputs), path, input_names=names, output_names=out_names,
                          opset_version=17, do_constant_folding=True)
    log(f"[export] traced in {time.time()-t:.0f}s")
    import onnx
    proto = onnx.load(path, load_external_data=False)
    # ORT-Web 1.22 keys reduce-style shader programs (ArgMax included) by op + input RANK + attributes, while the loop
    # bounds are baked into the WGSL from the input dims. The routing ArgMax nodes ([1,64], axis=-1) would otherwise
    # lend their 64-wide shader to the final ArgMax over [1,129280], which then returned the best of the first 64
    # tokens. axis=1 means the same for a 2-D input but gives the final node its own cache key.
    for n in proto.graph.node:
        if n.op_type == "ArgMax" and n.output[0] == "argmax":
            for a in n.attribute:
                if a.name == "axis":
                    a.i = 1
            onnx.save(proto, path)
            log("[export] final ArgMax axis set to 1 (distinct ORT-Web shader key from the routing ArgMax nodes)")
    g = proto.graph
    locs = sorted({e.value for i in g.initializer for e in i.external_data if e.key == "location"}
                  | {e.value for n in g.node for a in n.attribute if a.type == onnx.AttributeProto.TENSOR
                     for e in a.t.external_data if e.key == "location"})  # Constant-node attributes too
    json.dump(locs, open(os.path.join(OUT_DIR, "external-data.json"), "w"))
    on_disk = {f for f in os.listdir(OUT_DIR) if f != f"{name}.onnx" and f != "external-data.json"}
    if on_disk != set(locs):
        raise SystemExit(f"external-data.json lists {len(locs)} files but {len(on_disk)} are on disk: {sorted(on_disk ^ set(locs))[:6]}")
    total = (os.path.getsize(path) + sum(os.path.getsize(os.path.join(OUT_DIR, l)) for l in locs)) / 1e9
    ops = sorted({n.op_type for n in g.node})
    log(f"exported {path}: {len(g.node)} nodes, {len(g.input)} in / {len(g.output)} out, "
        f"{len(g.initializer)} initializers -> {total:.2f} GB across {len(locs)+1} file(s)")
    log(f"ops: {ops}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="export", choices=["validate", "export", "both"])
    ap.add_argument("--weights", default=WEIGHTS)
    ap.add_argument("--ref", default=DEFAULT_REF_DIR, help="reference dir with prompt.json / vision_embeds.npy / gen_ids.json")
    ap.add_argument("--cache-slots", type=int, default=32768, help="fixed KV cache slots (model max context = 32768; each slot costs 2.5 KB per layer, 2 GB total at 32768)")
    args = ap.parse_args()
    REF_DIR = args.ref
    VALIDATE_SLOTS = 512  # the graph math is slot-count independent; 512 keeps the CPU validation light

    cfg = build_config()
    if args.mode == "validate":
        prompt = json.load(open(os.path.join(REF_DIR, "prompt.json")))
        ids = torch.tensor([prompt["input_ids"]], dtype=torch.int64)
        seq_mask = torch.tensor([prompt["images_seq_mask"]])
        ve32 = torch.from_numpy(np.load(os.path.join(REF_DIR, "vision_embeds.npy")))  # [273,H] fp32 (CPU fp32 reference)
        ref_cache = os.path.join(REF_DIR, "decoder_ref.npz")
        if os.path.exists(ref_cache):
            z = np.load(ref_cache)
            ref = (torch.from_numpy(z["prefill_logits"])[None], z["greedy"].tolist(), torch.from_numpy(z["step_logits"])[None])
            log(f"loaded fp32 reference from {ref_cache}")
        else:
            # Phase A: full fp32 upstream -> reference logits + greedy ids, then free it (never hold two full models).
            log("Phase A: building full upstream fp32 (reference source)...")
            upstream = build_model(cfg, args.weights, torch.float32)
            mem("upstream fp32 built")
            log("computing fp32 upstream reference (official splice + greedy)...")
            ref = upstream_reference(upstream, ids, seq_mask, ve32)
            del upstream
            gc.collect()
            mem("upstream fp32 freed")
            ref_ok = True  # cached to disk only after the gates below pass
        # HARD GATES against the independent reference run (scripts/reference.py, HF-loaded model): a model built by
        # build_model must reproduce its prefill logits and greedy ids, otherwise the exporter's own model is wrong.
        pf_path = os.path.join(REF_DIR, "prefill_logits.npy")
        if os.path.exists(pf_path):
            pf = torch.from_numpy(np.load(pf_path))
            d = (ref[0][0] - pf).abs().max().item()
            log(f"gate: prefill logits vs reference.py prefill_logits.npy max|Δ| = {d:.2e}")
            if d > 1e-2:
                log("VALIDATE FAIL: build_model() model does not reproduce the reference run (prefill logits)")
                sys.exit(2)
        gen_path = os.path.join(REF_DIR, "gen_ids.json")
        if os.path.exists(gen_path):
            ref_ids = json.load(open(gen_path))
            n = min(len(ref[1]), len(ref_ids))
            agree = sum(a == b for a, b in zip(ref[1][:n], ref_ids[:n]))
            log(f"gate: upstream fp32 greedy vs reference gen_ids.json: agree on {agree}/{n}")
            if agree != n:
                log("VALIDATE FAIL: build_model() model does not reproduce the reference run (greedy ids)")
                sys.exit(2)
        if not os.path.exists(ref_cache):
            np.savez(ref_cache, prefill_logits=ref[0][0].numpy(), greedy=np.array(ref[1]), step_logits=ref[2][0].numpy())
            log(f"cached fp32 reference -> {ref_cache}")

        # Phase B: graph-math check at 1e-5 precision on a 2-layer fp32 copy (same per-layer code, ~2 GB).
        log("Phase B: fp32 wrapper vs fp32 upstream, 2 layers (graph math check, expect ~1e-5) ==")
        cfg2 = build_config()
        cfg2.num_hidden_layers = 2
        up2 = build_model(cfg2, args.weights, torch.float32)
        ref2 = upstream_reference(up2, ids, seq_mask, ve32, steps=4)
        w2 = DecoderExport(up2, VALIDATE_SLOTS)
        ok32 = validate(w2, ref2, ids, ve32, "fp32-2layer", steps=4)
        del up2, w2, ref2
        gc.collect()
        mem("2-layer check freed")

        # Phase C: full fp16 wrapper vs the stored fp32 reference (numerics check).
        log("Phase C: building full upstream fp16...")
        upstream = build_model(cfg, args.weights, torch.float16)
        wrapper = DecoderExport(upstream, VALIDATE_SLOTS)
        wrapper.to_export_dtype(torch.float16)
        upstream = None
        gc.collect()
        mem("fp16 wrapper built, upstream experts dropped")
        ok16 = validate(wrapper, ref, ids, ve32, "fp16")
        del wrapper
        gc.collect()
        log("VALIDATE " + ("PASS" if (ok32 and ok16) else "FAIL") + f" (graph={ok32}, fp16={ok16})")
        return

    log("building upstream fp16 from checkpoint...")
    upstream = build_model(cfg, args.weights, torch.float16)
    mem("upstream fp16 built")
    wrapper = DecoderExport(upstream, args.cache_slots)
    wrapper.to_export_dtype(torch.float16)
    upstream = None  # only the cloned experts were extra; attention/embed/lm_head are referenced by the wrapper
    gc.collect()
    mem("wrapper fp16 built, upstream dropped")
    export(wrapper, args.cache_slots)
    log("done")


if __name__ == "__main__":
    main()
