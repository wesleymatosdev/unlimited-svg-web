"""Export the Unlimited-SVG decoder (DeepseekV2 MHA + MoE) to ONNX.

Builds the repo's decoder with random fp32 weights (same shapes as the real
checkpoint -> same memory traffic, valid perf numbers), wraps it in a
traceable graph with explicit KV-cache IO, validates logits against the
upstream code path, exports prefill + decode graphs.

Memory plan (this Mac has 48 GB and runs other services; never hold three
copies of the weights at once):
  validate : upstream (11.7 GB) + ONE wrapper (~10 GB clone) at a time  -> ~22 GB peak
  export   : upstream + one wrapper, then `del upstream` (frees the cloned-from
             experts), cast wrapper to fp16 (10 -> 5 GB), trace natively in fp16
             so no 10 GB fp32 file + ORT conversion pass is needed.

Usage: .venv/bin/python export_decoder.py [--mode prefill|decode|both|validate] [--dtype fp16|fp32]
  --dtype fp16 (default): cast the wrapper to fp16 before tracing -> native fp16 graph
  --dtype fp32          : export fp32 then convert with onnxruntime (2x disk + memory)

Outputs go to bench/ so the ORT-Web page can load them over HTTP:
  bench/unlsvg-{prefill,decode}-fp16.onnx (+ external .data weights)
"""
import argparse
import gc
import glob
import importlib
import json
import math
import os
import resource
import shutil
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(ROOT, "bench")
sys.path.insert(0, ROOT)

PKG = os.path.join(ROOT, "unlsvg")
os.makedirs(PKG, exist_ok=True)
for f in ["modeling_deepseekv2.py", "configuration_deepseek_v2.py"]:
    src = os.path.join(ROOT, f)
    if os.path.exists(src) and not os.path.exists(os.path.join(PKG, f)):
        shutil.copy(src, os.path.join(PKG, f))
if not os.path.exists(os.path.join(PKG, "__init__.py")):
    open(os.path.join(PKG, "__init__.py"), "w").close()

mds2 = importlib.import_module("unlsvg.modeling_deepseekv2")

N_LAYERS = 12
N_HEADS = 10
HEAD_DIM = 128
TOP_K = 6
NEG = -30000.0  # fp16-safe additive mask value


def log(msg):
    print(msg, flush=True)


def mem(tag):
    gc.collect()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 30)  # bytes on macOS
    log(f"[mem] {tag}: peak RSS {peak:.1f} GB")


def build_config():
    cfg_json = json.load(open(os.path.join(ROOT, "config.json")))
    lc = dict(cfg_json["language_config"])
    from unlsvg.configuration_deepseek_v2 import DeepseekV2Config

    defaults = DeepseekV2Config()
    kwargs = {k: v for k, v in lc.items() if hasattr(defaults, k)}
    kwargs.pop("auto_map", None)
    kwargs["use_mla"] = False
    log(f"config kwargs: {kwargs}")
    cfg = DeepseekV2Config(**kwargs)
    cfg.attn_implementation = "eager"
    return cfg


def build_random_model(cfg):
    with torch.device("meta"):
        model = mds2.DeepseekV2ForCausalLM(cfg)
    model = model.to_empty(device="cpu")
    n = 0
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0.0, 0.02)
            n += p.numel()
    log(f"materialized {n/1e9:.2f}B params (random fp32)")
    return model


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class ExportMoE(nn.Module):
    """Traceable MoE. mode 'decode' gathers the 6 routed experts per token;
    mode 'prefill' computes all 64 experts densely and weights by a sparse
    score matrix (avoids [N, 2I, H] intermediate gathers)."""

    def __init__(self, moe, mode):
        super().__init__()
        self.mode = mode
        self.gate_w = nn.Parameter(moe.gate.weight.data.clone())  # [E, H]
        gate_w = torch.stack([e.gate_proj.weight for e in moe.experts])  # [E, I, H]
        up_w = torch.stack([e.up_proj.weight for e in moe.experts])
        self.w13 = nn.Parameter(torch.cat([gate_w, up_w], dim=1))  # [E, 2I, H]
        self.w2 = nn.Parameter(torch.stack([e.down_proj.weight for e in moe.experts]))
        self.shared = moe.shared_experts
        self.E = self.w13.shape[0]
        self.I = self.w2.shape[2]

    def routed(self, xf):
        N, H = xf.shape
        # gate in fp32 like upstream -> emits Cast nodes in an fp16 trace (intended)
        scores = F.linear(xf.float(), self.gate_w.float())
        probs = scores.softmax(dim=-1)
        tw, ti = torch.topk(probs, TOP_K, dim=-1)  # [N, K]
        if self.mode == "decode":
            out = None
            for k in range(TOP_K):
                idx = ti[:, k]
                w13 = self.w13[idx]  # [N, 2I, H]   (Gather axis 0)
                h13 = torch.bmm(xf.unsqueeze(1), w13.transpose(1, 2)).squeeze(1)
                act = F.silu(h13[:, : self.I]) * h13[:, self.I :]
                o = torch.bmm(act.unsqueeze(1), self.w2[idx].transpose(1, 2)).squeeze(1)
                wk = tw[:, k : k + 1].to(o.dtype)
                out = o * wk if out is None else out + o * wk
            return out  # [N, H]
        # dense: [1,N,H] @ [E,H,2I] -> [E,N,2I]
        h13 = torch.matmul(xf.unsqueeze(0), self.w13.transpose(1, 2))
        act = F.silu(h13[..., : self.I]) * h13[..., self.I :]
        o = torch.matmul(act, self.w2.transpose(1, 2))  # [E,N,H]
        w_sparse = torch.zeros_like(probs).scatter(1, ti, tw)
        ws = w_sparse.transpose(0, 1).unsqueeze(-1).to(o.dtype)  # [E,N,1]
        return (o * ws).sum(dim=0)  # [N, H]

    def forward(self, x):
        B, T, H = x.shape
        xf = x.view(B * T, H)
        y = self.routed(xf).view(B, T, H)
        return y + self.shared(x)


class ExportLayer(nn.Module):
    def __init__(self, layer, mode, has_past):
        super().__init__()
        a = layer.self_attn  # transformers LlamaAttention (mha_eager)
        self.q_proj, self.k_proj, self.v_proj, self.o_proj = (
            a.q_proj, a.k_proj, a.v_proj, a.o_proj,
        )
        self.rotary = a.rotary_emb
        self.moe = ExportMoE(layer.mlp, mode) if hasattr(layer.mlp, "gate") else layer.mlp
        self.input_layernorm = layer.input_layernorm
        self.post_attention_layernorm = layer.post_attention_layernorm
        self.scale = 1.0 / math.sqrt(HEAD_DIM)
        self.has_past = has_past

    def attention(self, x, mask, position_ids, past_k, past_v):
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, N_HEADS, HEAD_DIM).transpose(1, 2)
        k = self.k_proj(x).view(b, t, N_HEADS, HEAD_DIM).transpose(1, 2)
        v = self.v_proj(x).view(b, t, N_HEADS, HEAD_DIM).transpose(1, 2)
        cos, sin = self.rotary(v, position_ids)  # [b, t, D]
        cos = cos.unsqueeze(1).to(q.dtype)
        sin = sin.unsqueeze(1).to(q.dtype)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        if self.has_past:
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
    zero = torch.zeros((), dtype=dtype)
    neg = torch.full((), NEG, dtype=dtype)
    return torch.where(allow > 0, zero, neg)[None, None, :, :]


class DecoderExport(nn.Module):
    def __init__(self, model, mode, has_past):
        super().__init__()
        self.embed = model.model.embed_tokens
        self.norm = model.model.norm
        self.lm_head = model.lm_head
        self.layers = nn.ModuleList(
            [ExportLayer(l, mode, has_past) for l in model.model.layers]
        )
        self.has_past = has_past

    def forward(self, input_ids, *past):
        b, t = input_ids.shape
        pos0 = past[0].shape[2] if self.has_past else 0
        position_ids = torch.arange(pos0, pos0 + t, dtype=torch.int64).unsqueeze(0)
        x = self.embed(input_ids)
        mask = build_mask(pos0, t, x.dtype)
        new_past = []
        for i, layer in enumerate(self.layers):
            pk = past[2 * i] if self.has_past else None
            pv = past[2 * i + 1] if self.has_past else None
            x, k, v = layer(x, mask, position_ids, pk, pv)
            new_past.extend([k, v])
        h = self.norm(x)
        logits = self.lm_head(h[:, -1:, :])
        return (logits, *new_past)

    def to_export_dtype(self, dtype):
        """Cast weights; keep the RoPE inv_freq buffer in fp32 (values down to 1e-4
        lose precision in fp16, and the trace already computes RoPE in fp32)."""
        self.to(dtype)
        for layer in self.layers:
            layer.rotary.inv_freq.data = layer.rotary.inv_freq.data.float()
        return self


def export_graph(wrapper, name, has_past, dtype, dummy_past_len=4):
    """Trace `wrapper` and write bench/<graph>/<name>.onnx (+ one external file per initializer,
    named by tensor name — that is how torch's legacy exporter emits >2 GB models). Also writes
    external-data.json (the location list ORT-Web needs declared up front) and reports true size."""
    suffix = "-fp16" if dtype == torch.float16 else ""
    out_dir = os.path.join(OUT_DIR, name.replace("unlsvg-", ""))
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}{suffix}.onnx")
    out_names = ["logits"] + [
        f"new_{i//2}_{'k' if i % 2 == 0 else 'v'}" for i in range(2 * N_LAYERS)
    ]
    if has_past:
        inputs = [torch.ones([1, 1], dtype=torch.int64)]
        names = ["input_ids"]
        dyn = {"logits": {2: "vocab"}}
        for i in range(2 * N_LAYERS):
            nm = f"past_{i//2}_{'k' if i % 2 == 0 else 'v'}"
            inputs.append(torch.randn(1, N_HEADS, dummy_past_len, HEAD_DIM, dtype=dtype))
            names.append(nm)
            dyn[nm] = {2: "past"}
        for nm in out_names[1:]:
            dyn[nm] = {2: "total"}
    else:
        inputs = [torch.ones([1, 7], dtype=torch.int64)]
        names = ["input_ids"]
        dyn = {"input_ids": {1: "seq"}, "logits": {2: "vocab"}}
        for nm in out_names[1:]:
            dyn[nm] = {2: "seq"}
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            tuple(inputs),
            path,
            input_names=names,
            output_names=out_names,
            dynamic_axes=dyn,
            opset_version=17,
            do_constant_folding=True,
        )
    import onnx
    proto = onnx.load(path, load_external_data=False)
    locs = sorted({e.value for i in proto.graph.initializer for e in i.external_data if e.key == "location"})
    json.dump(locs, open(os.path.join(out_dir, "external-data.json"), "w"))
    total = (os.path.getsize(path) + sum(os.path.getsize(os.path.join(out_dir, l)) for l in locs)) / 1e9
    g = proto.graph
    log(f"exported {path}: {len(g.node)} nodes, {len(g.input)} in / {len(g.output)} out, "
        f"{len(g.initializer)} initializers -> {total:.2f} GB across {len(locs) + 1} file(s) in {out_dir}")
    return path


def to_fp16(path):
    import onnx
    from onnxruntime.transformers.onnx_model import OnnxModel

    m = OnnxModel(onnx.load(path))
    m.convert_float_to_float16(
        keep_io_types=True, op_block_list=["Softmax", "TopK", "ReduceMax"]
    )
    out = path.replace(".onnx", "-fp16.onnx")
    m.save_model_to_file(out, use_external_data_format=True)
    for f in [path, path + ".data"]:
        if os.path.exists(f):
            os.remove(f)
    log(f"saved {out} ({sum(os.path.getsize(out+ext) for ext in ['','.data'])/1e9:.2f} GB)")
    return out


def validate_prefill(prefill, upstream):
    ids = torch.randint(0, 100000, (1, 7), dtype=torch.int64)
    with torch.no_grad():
        ref = upstream(input_ids=ids, use_cache=True)
        mine = prefill(ids)
    d = (mine[0] - ref.logits[:, -1:, :]).abs().max().item()
    log(f"prefill max|logit diff| = {d:.5f}")
    return d


def legacy_cache(ref):
    """The repo's model returns an already-legacy tuple when use_legacy_cache=True;
    HF's DynamicCache needs to_legacy_cache(). Accept both."""
    pkv = ref.past_key_values
    return pkv.to_legacy_cache() if hasattr(pkv, "to_legacy_cache") else tuple(pkv)


def validate_decode(decode, upstream):
    ids = torch.randint(0, 100000, (1, 7), dtype=torch.int64)
    with torch.no_grad():
        ref = upstream(input_ids=ids, use_cache=True)
        legacy = legacy_cache(ref)
        log(f"upstream cache: {len(legacy)} layers, k {tuple(legacy[0][0].shape)} v {tuple(legacy[0][1].shape)}")
        nid = torch.randint(0, 100000, (1, 1), dtype=torch.int64)
        ref2 = upstream(input_ids=nid, past_key_values=legacy, use_cache=True)
        mine2 = decode(nid, *[t.contiguous() for pair in legacy for t in pair])
    return (mine2[0] - ref2.logits[:, -1:, :]).abs().max().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="both", choices=["prefill", "decode", "both", "validate"])
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "fp32"])
    args = ap.parse_args()

    cfg = build_config()
    log("building upstream model (weights + validation source)...")
    upstream = build_random_model(cfg)
    mem("upstream built")

    if args.mode == "validate":
        pre = DecoderExport(upstream, "prefill", has_past=False)
        mem("prefill wrapper built")
        d1 = validate_prefill(pre, upstream)
        del pre
        dec = DecoderExport(upstream, "decode", has_past=True)
        mem("decode wrapper built (prefill wrapper released)")
        d2 = validate_decode(dec, upstream)
        log(f"prefill max|logit diff| = {d1:.5f} | decode = {d2:.5f}")
        log("VALIDATE " + ("PASS" if (d1 < 1e-3 and d2 < 1e-3) else "FAIL"))
        return

    wanted = {"prefill": ("prefill", False), "decode": ("decode", True)}
    modes = ["prefill", "decode"] if args.mode == "both" else [args.mode]
    dtype = torch.float16 if args.dtype == "fp16" else torch.float32
    for m in modes:
        wrapper = DecoderExport(upstream, wanted[m][0], wanted[m][1])
        mem(f"{m} wrapper built (upstream still alive)")
        # The wrapper cloned the routed experts and *references* everything else it
        # needs, so the upstream shell (with its now-redundant ~10 GB expert list) can go.
        upstream = None
        wrapper.to_export_dtype(dtype)
        mem(f"{m} wrapper cast to {str(dtype).replace('torch.', '')}")
        path = export_graph(wrapper, f"unlsvg-{m}", wanted[m][1], dtype)
        if args.dtype == "fp32":
            to_fp16(path)
        del wrapper
        mem(f"{m} export released")
        if args.mode == "both" and m == "prefill":
            log("rebuilding upstream for the decode graph...")
            upstream = build_random_model(cfg)
    log("done")


if __name__ == "__main__":
    main()
