#!/usr/bin/env python
"""Generate with a FIXED vision-embedding tensor, bypassing the encoder, to separate encoder vs decoder numerics.

The model's projector is replaced by a module that returns rows 0..255 of the injected [273,1280]
embedding (the forward then re-appends its own newline rows + separator, reproducing the exact tensor).

Usage: .venv/bin/python scripts/decode_from.py --embeds reference/logo-1024-fp32cpu/vision_embeds.npy \
           --prompt reference/1024/prompt.json --device mps --dtype bf16 --max 16
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from reference import build_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeds", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--max", type=int, default=16)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dev = torch.device(args.device)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "weights", "hf"), trust_remote_code=True)
    model = build_model(dev, dtype)
    inj = torch.from_numpy(np.load(args.embeds)).to(device=dev, dtype=dtype)  # [273,1280]
    rows = int(round((inj.shape[0] - 1) / inj.shape[0] * 16))  # 16 rows of 17

    class Inject(nn.Module):
        def forward(self, x):
            return inj[: rows * 17].view(rows, 17, -1)[:, :16, :].reshape(1, rows * 16, -1)

    model.projector = Inject()
    p = json.load(open(args.prompt))
    ids = torch.tensor([p["input_ids"]], device=dev)
    mask = torch.tensor([p["images_seq_mask"]], device=dev)
    crops = torch.zeros((1, 3, 1024, 1024), device=dev, dtype=dtype)
    pixels = torch.zeros((1, 3, 1024, 1024), device=dev, dtype=dtype)
    pixels[:, :, 0, 0] = 1  # non-zero so the forward's encoder branch triggers (output is ignored)
    t = time.time()
    with torch.no_grad():
        out = model.generate(input_ids=ids, images=[(crops, pixels)], images_seq_mask=mask, images_spatial_crop=torch.tensor([[1, 1]]),
                             do_sample=False, repetition_penalty=1.0, no_repeat_ngram_size=0,
                             max_new_tokens=args.max, eos_token_id=1, use_cache=True)
    if dev.type == "mps":
        torch.mps.synchronize()
    gen = out[0, ids.shape[1]:].tolist()
    text = tok.decode(gen)
    print(f"[{args.device}/{args.dtype}] {len(gen)} tokens in {time.time()-t:.1f}s | ids {gen[:16]}")
    print(text[:400])
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        json.dump({"gen_ids": gen, "text": text}, open(args.out, "w"))


if __name__ == "__main__":
    main()
