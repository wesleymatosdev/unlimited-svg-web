#!/usr/bin/env python
"""Bisect CPU-vs-MPS divergence on the decoder with identical inputs: prefill (T=276) then one cached
decode step (T=1, P=276), per device, comparing hidden states per layer and logits.

Usage: .venv/bin/python scripts/mps_bisect.py [--token N]   (default: the fp32 CPU reference's first id)
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from reference import build_model  # noqa: E402
from unlsvg.modeling_deepseekv2 import DeepseekV2Model  # noqa: E402

REF = os.path.join(ROOT, "reference", "1024")
EMB = os.path.join(ROOT, "reference", "logo-1024-fp32cpu", "vision_embeds.npy")

ap = argparse.ArgumentParser()
ap.add_argument("--token", type=int, default=None)
args = ap.parse_args()

p = json.load(open(os.path.join(REF, "prompt.json")))
ids = torch.tensor([p["input_ids"]])
mask = torch.tensor([p["images_seq_mask"]])[0]
ve = torch.from_numpy(np.load(EMB))  # fp32 [273,1280]
next_id = args.token if args.token is not None else json.load(open(os.path.join(ROOT, "reference", "logo-1024-fp32cpu", "gen_ids.json")))[0]

model = build_model(torch.device("cpu"), torch.float32)
lm = model.model
with torch.no_grad():
    emb = lm.get_input_embeddings()(ids).clone()
    emb[0].masked_scatter_(mask.unsqueeze(-1), ve)


def cos(a, b):
    return torch.nn.functional.cosine_similarity(a.flatten().float().cpu(), b.flatten().float().cpu(), dim=0).item()


def diff(tag, a, b):
    a, b = a.float().cpu(), b.float().cpu()
    d = (a - b).abs()
    print(f"{tag}: max|Δ| {d.max().item():.3e} mean|Δ| {d.mean().item():.3e} | ref absmax {a.abs().max().item():.3e} | cos {cos(a, b):.7f}", flush=True)


def run(dev, tag, use_mask):
    T = emb.shape[1]
    with torch.no_grad():
        am = torch.ones(1, T, dtype=torch.long, device=dev) if use_mask else None
        pre = DeepseekV2Model.forward(lm, inputs_embeds=emb.to(dev), attention_mask=am, use_cache=True, output_hidden_states=True)
        pre_logits = model.lm_head(pre.last_hidden_state[:, -1:])
        tok = int(pre_logits.argmax(-1))
        cache = pre.past_key_values
        am1 = torch.ones(1, T + 1, dtype=torch.long, device=dev) if use_mask else None
        step = DeepseekV2Model.forward(lm, input_ids=torch.tensor([[next_id]], device=dev), attention_mask=am1, past_key_values=cache,
                                       use_cache=True, output_hidden_states=True)
        step_logits = model.lm_head(step.last_hidden_state[:, -1:])
    cache_len = cache[0][0].shape[2] if isinstance(cache, tuple) else cache.get_seq_length()
    print(f"[{tag}] mask={use_mask} prefill argmax {tok} | step argmax {int(step_logits.argmax(-1))} | cache len {cache_len}", flush=True)
    return [h[0] for h in pre.hidden_states], pre_logits[0, 0], [h[0] for h in step.hidden_states], step_logits[0, 0], cache


results = {}
for dev_name in ("cpu", "mps"):
    if dev_name == "mps":
        model.to("mps")
    for use_mask in (False, True):
        results[(dev_name, use_mask)] = run(torch.device(dev_name), dev_name, use_mask)

for use_mask in (False, True):
    hs_pre_cpu, pl_cpu, hs_step_cpu, sl_cpu, cache_cpu = results[("cpu", use_mask)]
    hs_pre_mps, pl_mps, hs_step_mps, sl_mps, cache_mps = results[("mps", use_mask)]

    print(f"== attention_mask={'ones' if use_mask else 'None'} ==")
    print("== prefill (T=276) ==")
    for k in range(len(hs_pre_cpu)):
        diff(f"  hidden[{k:2d}]", hs_pre_cpu[k], hs_pre_mps[k])
    diff("  logits", pl_cpu, pl_mps)
    print("== KV cache after prefill ==")
    for i in range(12):
        kc, vc = cache_cpu[i]
        km, vm = cache_mps[i]
        diff(f"  layer {i:2d} k", kc, km)
        diff(f"  layer {i:2d} v", vc, vm)
    print(f"== decode step (T=1, P=276, token {next_id}) ==")
    for k in range(len(hs_step_cpu)):
        diff(f"  hidden[{k:2d}]", hs_step_cpu[k], hs_step_mps[k])
    diff("  logits", sl_cpu, sl_mps)
    print(f"  cpu top5 {sl_cpu.topk(5).indices.tolist()}  mps top5 {sl_mps.topk(5).indices.tolist()}")
