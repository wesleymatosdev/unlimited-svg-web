#!/usr/bin/env python
"""Export the Unlimited-SVG vision encoder to one ONNX graph with the real checkpoint.

  SAM-ViT-B (12 blocks, window 14, global attention at 2/5/8/11)  -> [1,1024,S/64,S/64]
  CLIP-L-14 (24 blocks, takes the SAM map as patch embeds, CLS dropped) -> [1,(S/64)^2+1,1024]
  concat -> Linear(2048->1280) -> [1,(S/64)^2,1280] -> row newlines + 1 view separator -> [1,N,1280]
    S=1024: 16x16 grid, N = 273      S=2048: 32x32 grid, N = 1057 (README demo / HF Space resolution)

Input : pixels [1,3,S,S] fp32, fixed shape.
Output: vision_embeds [1,N,1280] fp16 — exactly what the decoder graph's `vision_embeds` input takes.

Two things only matter at S=2048 (they are no-ops / trivial at 1024):
  * Position tables are BAKED. get_abs_pos_sam / get_abs_pos (bicubic + antialias) and get_rel_pos (linear)
    interpolate constant parameters; ONNX Resize has no antialias and the result is constant for a fixed S, so we
    evaluate them once in torch and the tracer records initializers. The graph has no Resize node.
  * Global attention is CHUNKED over the query axis. Attention.forward materialises
    attn_bias = (rel_h + rel_w).view(B, heads, HW, HW) = [1,12,16384,16384] = 12.9 GB fp32 / 6.4 GB fp16 per
    global layer, over the WebGPU max buffer size (2 GiB on Windows, 4 GiB on macOS). Queries are processed in
    blocks of --chunk (default 2048 -> 1.6 GB fp32 / 805 MB fp16 per block) with identical math.

Precision: 1024 is kept fp32 (runs once per image, no overflow question in the ViT attention sums). At 2048 the
fp16 copy is what the browser should load (half the bytes, chunk temporaries 805 MB); it is validated against
torch fp32 below (cosine + per-row minimum) before anything is shipped.

Usage:
  .venv/bin/python scripts/export_encoder.py --mode validate                      # 1024, as before
  .venv/bin/python scripts/export_encoder.py --size 2048 --mode both --fp16        # -> unlsvg-encoder-2048-fp16.onnx
"""
import argparse
import gc
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from addict import Dict
from safetensors.torch import load_file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import unlsvg.deepencoder as de  # noqa: E402
from unlsvg.deepencoder import build_sam_vit_b, build_clip_l, MlpProjector  # noqa: E402

WEIGHTS = os.path.join(ROOT, "weights", "hf", "model-00001-of-000001.safetensors")
OUT_DIR = os.path.join(ROOT, "web", "models", "encoder")
REF_DIRS = {1024: os.path.join(ROOT, "reference", "1024"), 2048: os.path.join(ROOT, "reference", "logo-2048-fp32cpu")}


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------------------------------------
# Export-time surgery on the upstream modules (no change to the math).
# ---------------------------------------------------------------------------------------------
def bake_position_tables():
    """Make the three positional-table functions return cached constants for the shapes seen at export."""
    orig_abs_sam, orig_abs, orig_rel = de.get_abs_pos_sam, de.get_abs_pos, de.get_rel_pos
    cache = {}

    def cached(fn, key):
        if key not in cache:
            cache[key] = fn().detach().clone()
        return cache[key]

    # Key on the parameter's identity, not only its shape: rel_pos_h and rel_pos_w have the same shape and, for
    # square inputs, the same sizes, so a shape key handed the rel_h table to the rel_w call.
    def abs_sam(abs_pos, tgt_size):
        return cached(lambda: orig_abs_sam(abs_pos, tgt_size), ("sam", id(abs_pos), tgt_size))

    def abs_clip(abs_pos, tgt_size):
        return cached(lambda: orig_abs(abs_pos, tgt_size), ("clip", id(abs_pos), tgt_size))

    def rel(q_size, k_size, rel_pos):
        return cached(lambda: orig_rel(q_size, k_size, rel_pos), ("rel", id(rel_pos), q_size, k_size))

    de.get_abs_pos_sam, de.get_abs_pos, de.get_rel_pos = abs_sam, abs_clip, rel


def make_chunked_attention_forward(chunk):
    """Drop-in for Attention.forward (deepencoder.py:819) that processes global attention in query blocks.
    Identical math to the upstream (softmax(q k^T / sqrt(d) + rel_h + rel_w) v), evaluated block by block."""

    def forward(self, x):
        B, H, W, _ = x.shape
        N = H * W
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.reshape(3, B * self.num_heads, N, -1).unbind(0)
        q = q.view(B, self.num_heads, N, -1)
        k = k.view(B, self.num_heads, N, -1)
        v = v.view(B, self.num_heads, N, -1)
        d = q.shape[-1]
        scale = 1.0 / math.sqrt(d)

        def finish(x):                                              # [B, nh, N, d] -> [B, H, W, C], as upstream
            return self.proj(x.view(B, self.num_heads, H, W, -1).permute(0, 2, 3, 1, 4).reshape(B, H, W, -1))

        if not self.use_rel_pos:
            attn = torch.softmax(q @ k.transpose(-1, -2) * scale, dim=-1)
            return finish(attn @ v)

        Rh = de.get_rel_pos(H, H, self.rel_pos_h)   # [H, H, d]  (baked constant)
        Rw = de.get_rel_pos(W, W, self.rel_pos_w)   # [W, W, d]
        idx = torch.arange(N)
        h_idx, w_idx = idx // W, idx % W            # row / col of each flattened query

        out = []
        for s in range(0, N, chunk):
            e = min(s + chunk, N)
            qc = q[:, :, s:e]                                        # [B, nh, n, d]
            n = e - s
            # Same math as add_decomposed_rel_pos: rel_h[b,h,q,k_row] = sum_d qc[b,h,q,d] * Rh[h_idx[q],k_row,d]
            rel_h = torch.einsum("bhqd,qkd->bhqk", qc, Rh[h_idx[s:e]])   # [B, nh, n, H]
            rel_w = torch.einsum("bhqd,qkd->bhqk", qc, Rw[w_idx[s:e]])   # [B, nh, n, W]
            bias = (rel_h.unsqueeze(-1) + rel_w.unsqueeze(-2)).reshape(B, self.num_heads, n, N)  # key index = h' * W + w'
            attn = torch.softmax(qc @ k.transpose(-1, -2) * scale + bias, dim=-1)
            out.append(attn @ v)                                     # [B, nh, n, d]
        x = torch.cat(out, dim=2)                                    # [B, nh, N, d]
        return finish(x)

    return forward


def patch_global_attention(sam, chunk):
    """Window blocks (window_size > 0) are untouched; global blocks get the chunked forward."""
    patched = 0
    for blk in sam.blocks:
        if blk.window_size == 0:
            blk.attn.forward = make_chunked_attention_forward(chunk).__get__(blk.attn)
            patched += 1
    return patched


# ---------------------------------------------------------------------------------------------
class EncoderExport(nn.Module):
    """The no-crop branch of UnlimitedSVGModel.forward (modeling_unlimitedsvg.py:473-494), traceable."""

    def __init__(self, sam, clip, projector, newline, separator):
        super().__init__()
        self.sam, self.clip, self.projector = sam, clip, projector
        self.newline = nn.Parameter(newline.clone())    # [1280]
        self.separator = nn.Parameter(separator.clone())  # [1280]

    def forward(self, pixels):
        sam_out = self.sam(pixels)                       # [1,1024,S/64,S/64]
        clip_out = self.clip(pixels, sam_out)            # [1,(S/64)^2+1,1024]
        feats = torch.cat((clip_out[:, 1:], sam_out.flatten(2).permute(0, 2, 1)), dim=-1)
        proj = self.projector(feats)                     # [1,(S/64)^2,1280]
        h = w = int(proj.shape[1] ** 0.5)
        n = proj.shape[-1]
        g = proj.view(h, w, n)
        g = torch.cat([g, self.newline[None, None, :].expand(h, 1, n)], dim=1).view(-1, n)
        return torch.cat([g, self.separator[None, :]], dim=0).unsqueeze(0).to(torch.float16)


def build(weights):
    sd = load_file(weights)
    sam_sd = {k[len("model.sam_model."):]: v for k, v in sd.items() if k.startswith("model.sam_model.")}
    clip_sd = {k[len("model.vision_model."):]: v for k, v in sd.items() if k.startswith("model.vision_model.")}
    proj_sd = {k[len("model.projector."):]: v for k, v in sd.items() if k.startswith("model.projector.")}
    newline, separator = sd["model.image_newline"], sd["model.view_seperator"]
    del sd
    gc.collect()
    sam, clip = build_sam_vit_b(), build_clip_l()
    projector = MlpProjector(Dict(projector_type="linear", input_dim=2048, n_embed=1280))
    for name, mod, part in [("sam", sam, sam_sd), ("clip", clip, clip_sd), ("projector", projector, proj_sd)]:
        missing, unexpected = mod.load_state_dict(part, strict=False, assign=True)
        log(f"[load] {name}: {len(part)} tensors | missing={len(missing)} unexpected={len(unexpected)}")
        if missing:
            log("   missing:", missing[:6])
        if unexpected:
            log("   unexpected:", unexpected[:6])
        del part
    return EncoderExport(sam.float(), clip.float(), projector.float(), newline.float(), separator.float()).eval()


def to_fp16(src, dst):
    import onnx
    from onnxruntime.transformers import float16
    t = time.time()
    m = onnx.load(src)
    m16 = float16.convert_float_to_float16(m, keep_io_types=True, disable_shape_infer=True)
    onnx.save(m16, dst)
    log(f"[fp16] {dst} ({os.path.getsize(dst)/1e9:.2f} GB) converted in {time.time()-t:.0f}s")
    del m, m16
    gc.collect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="both", choices=["validate", "export", "both"])
    ap.add_argument("--size", type=int, default=1024, choices=[1024, 2048])
    ap.add_argument("--chunk", type=int, default=2048, help="query block size for SAM global attention")
    ap.add_argument("--fp16", action="store_true", help="also write an fp16 copy and validate it")
    ap.add_argument("--weights", default=WEIGHTS)
    ap.add_argument("--ref", default=None, help="reference dir with pixels.npy + vision_embeds.npy")
    args = ap.parse_args()
    size = args.size

    bake_position_tables()
    t = time.time()
    enc = build(args.weights)
    patched = patch_global_attention(enc.sam, args.chunk)
    log(f"[build] encoder ready in {time.time()-t:.0f}s | params {sum(p.numel() for p in enc.parameters())/1e6:.0f}M | "
        f"global-attn blocks patched: {patched} (chunk={args.chunk})")

    ref_dir = args.ref or REF_DIRS.get(size) or REF_DIRS[1024]
    pixels = torch.from_numpy(np.load(os.path.join(ref_dir, "pixels.npy")))  # [1,3,S,S] fp32 (bf16-rounded)
    assert pixels.shape[-1] == size, f"pixels {tuple(pixels.shape)} != size {size}"
    with torch.no_grad():
        t = time.time()
        ref_torch = enc(pixels)
        log(f"[torch] forward {time.time()-t:.2f}s -> {tuple(ref_torch.shape)}")

    path = os.path.join(OUT_DIR, "unlsvg-encoder-fp32.onnx" if size == 1024 else f"unlsvg-encoder-{size}-fp32.onnx")
    if args.mode != "validate":
        os.makedirs(OUT_DIR, exist_ok=True)
        t = time.time()
        with torch.no_grad():
            torch.onnx.export(enc, (pixels,), path, input_names=["pixels"], output_names=["vision_embeds"],
                              opset_version=17, do_constant_folding=True)
        log(f"[export] {path} ({os.path.getsize(path)/1e9:.2f} GB) traced in {time.time()-t:.0f}s")
        import onnx
        g = onnx.load(path, load_external_data=False).graph
        ops = {}
        for n in g.node:
            ops[n.op_type] = ops.get(n.op_type, 0) + 1
        log(f"[export] {len(g.node)} nodes | Resize nodes: {ops.get('Resize', 0)} | ops: {dict(sorted(ops.items(), key=lambda kv: -kv[1])[:14])}")
        del g
        if args.fp16:
            to_fp16(path, path.replace("-fp32.onnx", "-fp16.onnx"))

    import onnxruntime as ort

    def check(p, label):
        so = ort.SessionOptions()
        so.log_severity_level = 3
        sess = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
        t = time.time()
        (out,) = sess.run(None, {"pixels": pixels.numpy()})
        out = torch.from_numpy(out).float()[0]
        b = ref_torch.float()[0]
        cos = torch.nn.functional.cosine_similarity(out.flatten(), b.flatten(), dim=0).item()
        log(f"[validate:{label}] CPU inference {time.time()-t:.1f}s | vs torch fp32: max|Δ|={(out-b).abs().max().item():.5f} "
            f"mean|Δ|={(out-b).abs().mean().item():.6f} cosine={cos:.6f} "
            f"row-cos min={torch.nn.functional.cosine_similarity(out, b, dim=-1).min().item():.6f}")
        rp = os.path.join(ref_dir, "vision_embeds.npy")
        if os.path.exists(rp):
            r = torch.from_numpy(np.load(rp)).float()
            if r.shape == out.shape:
                log(f"[validate:{label}] vs reference.py vision_embeds: cosine="
                    f"{torch.nn.functional.cosine_similarity(out.flatten(), r.flatten(), dim=0).item():.6f}")
        del sess

    check(path, "fp32")
    if args.fp16:
        check(path.replace("-fp32.onnx", "-fp16.onnx"), "fp16")
    log("done")


if __name__ == "__main__":
    main()
