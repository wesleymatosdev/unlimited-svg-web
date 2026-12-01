#!/usr/bin/env python
"""Export the Unlimited-SVG decoder (DeepseekV2 MHA + MoE) to ONE ONNX graph with the real checkpoint.

One graph serves both prefill and incremental decode (one ORT-Web session, one ~12 GB GPU
residency instead of two):

  forward(input_ids[1,T] int64, vision_embeds[1,273,1280] fp16, past_{i}_k/v[1,10,P,128] fp16)
    -> logits[1,1,V] (last position), argmax[1] int64, new_{i}_k/v[1,10,P+T,128]

  * Prefill: T = prompt length (276 for "<image> SVG:" at 1024), P = 0 (ORT-Web accepts zero-length past).
  * Decode : T = 1, P grows; feed new_* back as GPU-buffer tensors, vision_embeds is ignored when
             input_ids has no image token (the Where passes the token embedding through).
  * Vision splice in-graph: where(input_ids == 128815, vision_embeds[cumsum(mask)-1], embed(input_ids))
    -> Equal / CumSum / Gather / Where, all with WebGPU kernels in ORT-Web 1.22.
  * MoE: sparse top-6 expert gather (the decode path). Prefill pays ~1.3 GB of gathered weights per
    expert slot per layer (T x 6 experts), a few seconds once; decode reads ~0.5 GB/token as before.
    TopK has no WebGPU kernel -> 12 CPU round-trips per run (the known decode cost).

Memory plan (48 GB Mac): upstream fp32 (12 GB) + state dict (6.7 GB transient) -> cast upstream to
fp16 (6 GB) -> wrapper clones the experts (5 GB) -> drop upstream before tracing. Validate mode keeps
an fp32 upstream copy and compares logits + greedy ids on the real prompt.

Usage:
  .venv/bin/python scripts/export_decoder.py --mode validate      # fp16 wrapper vs fp32 upstream
  .venv/bin/python scripts/export_decoder.py --mode export        # -> web/models/decoder/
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
    """Sparse top-k MoE: gather the k routed experts per token. Gate in fp32 like upstream
    (emits Cast nodes in an fp16 trace, intended)."""

    def __init__(self, moe):
        super().__init__()
        self.gate_w = nn.Parameter(moe.gate.weight.data.clone())  # [E, H]
        gate_w = torch.stack([e.gate_proj.weight for e in moe.experts])  # [E, I, H]
        up_w = torch.stack([e.up_proj.weight for e in moe.experts])
        self.w13 = nn.Parameter(torch.cat([gate_w, up_w], dim=1))  # [E, 2I, H]
        self.w2 = nn.Parameter(torch.stack([e.down_proj.weight for e in moe.experts]))  # [E, H, I]
        self.shared = moe.shared_experts
        self.I = self.w2.shape[2]

    def routed(self, xf):
        scores = F.linear(xf.float(), self.gate_w.float())
        probs = scores.softmax(dim=-1)
        tw, ti = torch.topk(probs, TOP_K, dim=-1)  # [N, K]
        out = None
        for k in range(TOP_K):
            idx = ti[:, k]
            w13 = self.w13[idx]  # [N, 2I, H]
            h13 = torch.bmm(xf.unsqueeze(1), w13.transpose(1, 2)).squeeze(1)
            act = F.silu(h13[:, : self.I]) * h13[:, self.I :]
            o = torch.bmm(act.unsqueeze(1), self.w2[idx].transpose(1, 2)).squeeze(1)
            wk = tw[:, k : k + 1].to(o.dtype)
            out = o * wk if out is None else out + o * wk
        return out

    def forward(self, x):
        B, T, H = x.shape
        return self.routed(x.view(B * T, H)).view(B, T, H) + self.shared(x)


class Rotary(nn.Module):
    """cos/sin computed in-graph from a 32-value inv_freq (Sin/Cos have WebGPU kernels), instead of tracing the
    upstream's 163840-row cos/sin cache tables (500 MB fp16 across 12 layers)."""

    def __init__(self, dim, base):
        super().__init__()
        self.register_buffer("inv_freq", 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim)), persistent=False)

    def forward(self, position_ids):  # [1, T] int64 -> ([1, T, dim], [1, T, dim])
        # broadcast Mul, not torch.outer (traces as Einsum, which has no WebGPU kernel)
        freqs = position_ids.squeeze(0).float()[:, None] * self.inv_freq[None, :]  # [T, dim/2]
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos()[None], emb.sin()[None]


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

    def attention(self, x, mask, position_ids, past_k, past_v):
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, N_HEADS, HEAD_DIM).transpose(1, 2)
        k = self.k_proj(x).view(b, t, N_HEADS, HEAD_DIM).transpose(1, 2)
        v = self.v_proj(x).view(b, t, N_HEADS, HEAD_DIM).transpose(1, 2)
        cos, sin = self.rotary(position_ids)  # [1, t, D]
        cos = cos.unsqueeze(1).to(q.dtype)
        sin = sin.unsqueeze(1).to(q.dtype)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        k = torch.cat([past_k, k], dim=2)
        v = torch.cat([past_v, v], dim=2)
        attn = torch.matmul(q, k.transpose(-1, -2)) * self.scale + mask
        attn = attn.softmax(dim=-1, dtype=torch.float32).to(v.dtype)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, t, N_HEADS * HEAD_DIM)
        return self.o_proj(out), k, v

    def forward(self, x, mask, position_ids, past_k, past_v):
        r = x
        x, k, v = self.attention(self.input_layernorm(x), mask, position_ids, past_k, past_v)
        x = r + x
        r = x
        x = self.moe(self.post_attention_layernorm(x))
        return r + x, k, v


def build_mask(past_len, t, dtype):
    kq = torch.arange(past_len, past_len + t, dtype=torch.float32)
    kk = torch.arange(past_len + t, dtype=torch.float32)
    allow = (kk.unsqueeze(0) <= kq.unsqueeze(1)).to(torch.float32)  # [t, t+P]
    return torch.where(allow > 0, torch.zeros((), dtype=dtype), torch.full((), NEG, dtype=dtype))[None, None]


class DecoderExport(nn.Module):
    """Unified prefill+decode graph with explicit KV IO and the in-graph vision splice."""

    def __init__(self, model):
        super().__init__()
        self.embed = model.model.embed_tokens
        self.norm = model.model.norm
        self.lm_head = model.lm_head
        self.layers = nn.ModuleList([ExportLayer(l) for l in model.model.layers])

    def splice(self, input_ids, vision_embeds):
        x = self.embed(input_ids)  # [1,T,H]
        img = input_ids == IMAGE_TOKEN_ID  # [1,T]
        idx = torch.cumsum(img.to(torch.int32), dim=1) - 1
        idx = torch.where(img, idx, torch.zeros_like(idx))
        ve = vision_embeds.squeeze(0)[idx]  # [1,T,H]
        return torch.where(img.unsqueeze(-1), ve, x)

    def forward(self, input_ids, vision_embeds, *past):
        _, t = input_ids.shape
        pos0 = past[0].shape[2]
        position_ids = torch.arange(pos0, pos0 + t, dtype=torch.int64).unsqueeze(0)
        x = self.splice(input_ids, vision_embeds)
        mask = build_mask(pos0, t, x.dtype)
        new_past = []
        for i, layer in enumerate(self.layers):
            x, k, v = layer(x, mask, position_ids, past[2 * i], past[2 * i + 1])
            new_past.extend([k, v])
        logits = self.lm_head(self.norm(x)[:, -1:, :])  # [1,1,V]
        return (logits, logits.argmax(dim=-1), *new_past)

    def to_export_dtype(self, dtype):
        self.to(dtype)
        for layer in self.layers:
            layer.rotary.inv_freq.data = layer.rotary.inv_freq.data.float()
        return self


def empty_past(dtype, length=0):
    return [torch.zeros(1, N_HEADS, length, HEAD_DIM, dtype=dtype) for _ in range(2 * N_LAYERS)]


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


def validate(wrapper, ref, ids, seq_mask, ve32, label, steps=16):
    ref_logits, ref_greedy, ref_step_logits = ref
    dt = next(wrapper.parameters()).dtype
    with torch.no_grad():
        mine = wrapper(ids, ve32.to(dt).unsqueeze(0), *empty_past(dt))
        my_logits = mine[0][:, -1, :].float()
        past = list(mine[2:])
        greedy = []
        nid = int(mine[1][0, 0])
        for _ in range(steps):
            greedy.append(nid)
            out = wrapper(torch.tensor([[nid]]), ve32.to(dt).unsqueeze(0), *past)
            past = list(out[2:])
            nid = int(out[1][0, 0])
        step_logits = out[0][:, -1, :].float()
    d = (my_logits - ref_logits).abs()
    top2 = ref_logits.topk(2).values
    margin = (top2[:, 0] - top2[:, 1]).item()
    agree = sum(a == b for a, b in zip(greedy, ref_greedy))
    ds = (step_logits - ref_step_logits).abs()
    log(f"[{label}] prefill: max|Δlogit| = {d.max().item():.4f} | mean|Δ| = {d.mean().item():.5f} | fp32 top1-top2 margin = {margin:.3f}")
    log(f"[{label}] last step: max|Δlogit| = {ds.max().item():.4f} | mean|Δ| = {ds.mean().item():.5f}")
    log(f"[{label}] greedy {steps} steps: agree on {agree}/{steps}")
    log(f"  upstream fp32: {ref_greedy}")
    log(f"  wrapper     : {greedy}")
    first_div = next((i for i, (a, b) in enumerate(zip(greedy, ref_greedy)) if a != b), None)
    ok = first_div is None or first_div >= 8
    log(f"{label} " + ("PASS" if ok else "FAIL") + f" (first divergence at step {first_div})")
    return ok


# ----------------------------------------------------------------------------- export
def export(wrapper):
    os.makedirs(OUT_DIR, exist_ok=True)
    name = "unlsvg-decoder-fp16"
    path = os.path.join(OUT_DIR, f"{name}.onnx")
    for f in os.listdir(OUT_DIR):
        os.remove(os.path.join(OUT_DIR, f))
    inputs = [torch.ones([1, 7], dtype=torch.int64), torch.zeros([1, VISION_TOKENS, 1280], dtype=torch.float16)]
    names = ["input_ids", "vision_embeds"]
    dyn = {"input_ids": {1: "seq"}, "vision_embeds": {}, "logits": {2: "vocab"}, "argmax": {}}
    out_names = ["logits", "argmax"] + [f"new_{i//2}_{'k' if i % 2 == 0 else 'v'}" for i in range(2 * N_LAYERS)]
    for i in range(2 * N_LAYERS):
        nm = f"past_{i//2}_{'k' if i % 2 == 0 else 'v'}"
        inputs.append(torch.zeros(1, N_HEADS, 4, HEAD_DIM, dtype=torch.float16))
        names.append(nm)
        dyn[nm] = {2: "past"}
    for nm in out_names[2:]:
        dyn[nm] = {2: "total"}
    t = time.time()
    with torch.no_grad():
        torch.onnx.export(wrapper, tuple(inputs), path, input_names=names, output_names=out_names,
                          dynamic_axes=dyn, opset_version=17, do_constant_folding=True)
    log(f"[export] traced in {time.time()-t:.0f}s")
    import onnx
    proto = onnx.load(path, load_external_data=False)
    g = proto.graph
    locs = sorted({e.value for i in g.initializer for e in i.external_data if e.key == "location"})
    json.dump(locs, open(os.path.join(OUT_DIR, "external-data.json"), "w"))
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
    args = ap.parse_args()
    REF_DIR = args.ref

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
        w2 = DecoderExport(up2)
        ok32 = validate(w2, ref2, ids, seq_mask, ve32, "fp32-2layer", steps=4)
        del up2, w2, ref2
        gc.collect()
        mem("2-layer check freed")

        # Phase C: full fp16 wrapper vs the stored fp32 reference (numerics check).
        log("Phase C: building full upstream fp16...")
        upstream = build_model(cfg, args.weights, torch.float16)
        wrapper = DecoderExport(upstream)
        wrapper.to_export_dtype(torch.float16)
        upstream = None
        gc.collect()
        mem("fp16 wrapper built, upstream experts dropped")
        ok16 = validate(wrapper, ref, ids, seq_mask, ve32, "fp16")
        del wrapper
        gc.collect()
        log("VALIDATE " + ("PASS" if (ok32 and ok16) else "FAIL") + f" (graph={ok32}, fp16={ok16})")
        return

    log("building upstream fp16 from checkpoint...")
    upstream = build_model(cfg, args.weights, torch.float16)
    mem("upstream fp16 built")
    wrapper = DecoderExport(upstream)
    wrapper.to_export_dtype(torch.float16)
    upstream = None  # only the cloned experts were extra; attention/embed/lm_head are referenced by the wrapper
    gc.collect()
    mem("wrapper fp16 built, upstream dropped")
    export(wrapper)
    log("done")


if __name__ == "__main__":
    main()
