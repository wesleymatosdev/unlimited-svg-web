#!/usr/bin/env python
"""Export the Unlimited-SVG vision encoder to one ONNX graph with the real checkpoint.

  SAM-ViT-B (12 blocks, window 14, global attention at 2/5/8/11)  -> [1,1024,16,16]
  CLIP-L-14 (24 blocks, takes the SAM map as patch embeds, CLS dropped) -> [1,256,1024]
  concat -> Linear(2048->1280) -> [1,256,1280] -> 16 row newlines + 1 view separator -> [1,273,1280]

Input : pixels [1,3,1024,1024] fp32 (fixed shape: the pos-embed / rel-pos bicubic interpolations never
        fire at 1024, so no Resize nodes exist).
Output: vision_embeds [1,273,1280] fp16 — exactly what the decoder graph's `vision_embeds` input takes.

Kept in fp32 on purpose: the encoder runs once per image (~0.4 B params, 1.6 GB), fp32 avoids any
overflow question in the ViT attention sums, and the output is cast to fp16 at the end.

Usage:
  .venv/bin/python scripts/export_encoder.py --mode validate   # torch fp32 vs ONNX Runtime CPU vs bf16 reference
  .venv/bin/python scripts/export_encoder.py --mode export     # -> web/models/encoder/unlsvg-encoder-fp32.onnx
"""
import argparse
import gc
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
from unlsvg.deepencoder import build_sam_vit_b, build_clip_l, MlpProjector  # noqa: E402

WEIGHTS = os.path.join(ROOT, "weights", "hf", "model-00001-of-000001.safetensors")
OUT_DIR = os.path.join(ROOT, "web", "models", "encoder")
REF_DIR = os.path.join(ROOT, "reference", "1024")
PREFIXES = ("model.sam_model.", "model.vision_model.", "model.projector.")
SCALARS = ("model.image_newline", "model.view_seperator")


def log(*a):
    print(*a, flush=True)


class EncoderExport(nn.Module):
    """The no-crop branch of UnlimitedSVGModel.forward (modeling_unlimitedsvg.py:473-494), traceable."""

    def __init__(self, sam, clip, projector, newline, separator):
        super().__init__()
        self.sam, self.clip, self.projector = sam, clip, projector
        self.newline = nn.Parameter(newline.clone())    # [1280]
        self.separator = nn.Parameter(separator.clone())  # [1280]

    def forward(self, pixels):
        sam_out = self.sam(pixels)                       # [1,1024,16,16]
        clip_out = self.clip(pixels, sam_out)            # [1,257,1024]
        feats = torch.cat((clip_out[:, 1:], sam_out.flatten(2).permute(0, 2, 1)), dim=-1)  # [1,256,2048]
        proj = self.projector(feats)                     # [1,256,1280]
        h = w = int(proj.shape[1] ** 0.5)
        n = proj.shape[-1]
        g = proj.view(h, w, n)
        g = torch.cat([g, self.newline[None, None, :].expand(h, 1, n)], dim=1).view(-1, n)  # [272,1280]
        return torch.cat([g, self.separator[None, :]], dim=0).unsqueeze(0).to(torch.float16)  # [1,273,1280]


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="both", choices=["validate", "export", "both"])
    ap.add_argument("--weights", default=WEIGHTS)
    args = ap.parse_args()

    t = time.time()
    enc = build(args.weights)
    log(f"[build] encoder ready in {time.time()-t:.0f}s | params {sum(p.numel() for p in enc.parameters())/1e6:.0f}M")

    pixels = torch.from_numpy(np.load(os.path.join(REF_DIR, "pixels.npy")))  # [1,3,1024,1024] fp32 (bf16-rounded)
    with torch.no_grad():
        t = time.time()
        ref_torch = enc(pixels)  # [1,273,1280] fp16
        log(f"[torch] forward {time.time()-t:.2f}s -> {tuple(ref_torch.shape)}")

    if args.mode == "validate":
        path = os.path.join(OUT_DIR, "unlsvg-encoder-fp32.onnx")
    else:
        os.makedirs(OUT_DIR, exist_ok=True)
        path = os.path.join(OUT_DIR, "unlsvg-encoder-fp32.onnx")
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
        log(f"[export] {len(g.node)} nodes | ops: {dict(sorted(ops.items(), key=lambda kv: -kv[1]))}")

    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    t = time.time()
    (out,) = sess.run(None, {"pixels": pixels.numpy()})
    out = torch.from_numpy(out)  # fp16 [1,273,1280]
    log(f"[onnx] CPU inference {time.time()-t:.2f}s")
    a, b = out.float()[0], ref_torch.float()[0]
    log(f"[validate] ONNX vs torch fp32: max|Δ| = {(a-b).abs().max().item():.5f} | mean|Δ| = {(a-b).abs().mean().item():.6f} | "
        f"cosine = {torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item():.6f}")
    ref_path = os.path.join(REF_DIR, "vision_embeds.npy")
    if os.path.exists(ref_path):
        r = torch.from_numpy(np.load(ref_path)).float()  # bf16/MPS reference
        log(f"[validate] ONNX vs bf16 MPS reference: max|Δ| = {(a-r).abs().max().item():.4f} | mean|Δ| = {(a-r).abs().mean().item():.5f} | "
            f"cosine = {torch.nn.functional.cosine_similarity(a.flatten(), r.flatten(), dim=0).item():.6f} | "
            f"row-cosine min = {torch.nn.functional.cosine_similarity(a, r, dim=-1).min().item():.6f}")
    np.save(os.path.join(OUT_DIR if os.path.isdir(OUT_DIR) else REF_DIR, "vision_embeds_onnx_cpu.npy"), out.float().numpy())
    log("done")


if __name__ == "__main__":
    main()
