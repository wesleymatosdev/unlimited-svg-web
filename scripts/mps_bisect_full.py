#!/usr/bin/env python
"""Bisect the FULL UnlimitedSVGForCausalLM.forward (vision branch + in-forward splice) on CPU vs MPS.
Captures the tensor entering layer 0 (the spliced inputs_embeds) and compares it to the reference splice,
then compares hidden states per layer and the logits."""
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from reference import build_model  # noqa: E402

REF = os.path.join(ROOT, "reference", "1024")
CPU_REF = os.path.join(ROOT, "reference", "logo-1024-fp32cpu")

p = json.load(open(os.path.join(REF, "prompt.json")))
ids = torch.tensor([p["input_ids"]])
mask = torch.tensor([p["images_seq_mask"]])
pixels = torch.from_numpy(np.load(os.path.join(REF, "pixels.npy")))  # fp32 [1,3,1024,1024]
ve = torch.from_numpy(np.load(os.path.join(CPU_REF, "vision_embeds.npy")))  # fp32 [273,1280] (hook path, CPU fp32)

model = build_model(torch.device("cpu"), torch.float32)
with torch.no_grad():
    emb_ref = model.model.embed_tokens(ids).clone()
    emb_ref[0].masked_scatter_(mask[0].unsqueeze(-1), ve)

captured = {}


def run(dev_name):
    dev = torch.device(dev_name)
    model.to(dev)
    layer0 = model.model.layers[0]

    def pre_hook(mod, args, kwargs):
        x = args[0] if args else kwargs.get("hidden_states")
        captured[dev_name] = x.detach()[0].float().cpu()

    h = layer0.register_forward_pre_hook(pre_hook, with_kwargs=True)
    with torch.no_grad():
        out = model(input_ids=ids.to(dev), images=[(torch.zeros((1, 3, 1024, 1024), device=dev), pixels.to(dev))],
                    images_seq_mask=mask.to(dev), images_spatial_crop=torch.tensor([[1, 1]]), use_cache=False, output_hidden_states=True)
    h.remove()
    logits = out.logits[0, -1].float().cpu()
    print(f"[{dev_name}] full-forward argmax {int(logits.argmax())} top5 {logits.topk(5).indices.tolist()}", flush=True)
    return [hs[0].float().cpu() for hs in out.hidden_states], logits


def diff(tag, a, b):
    d = (a - b).abs()
    c = torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
    print(f"{tag}: max|Δ| {d.max().item():.3e} mean|Δ| {d.mean().item():.3e} | cos {c:.7f}")


hs_cpu, lg_cpu = run("cpu")
hs_mps, lg_mps = run("mps")
print("== layer-0 input (spliced embeddings) vs reference splice ==")
diff("  cpu", captured["cpu"], emb_ref[0])
diff("  mps", captured["mps"], emb_ref[0])
m = mask[0]
print(f"  image positions: cpu max|Δ| {(captured['cpu'][m]-ve).abs().max().item():.3e}  mps max|Δ| {(captured['mps'][m]-ve).abs().max().item():.3e}")
print(f"  text positions : cpu max|Δ| {(captured['cpu'][~m]-emb_ref[0][~m]).abs().max().item():.3e}  mps max|Δ| {(captured['mps'][~m]-emb_ref[0][~m]).abs().max().item():.3e}")
print(f"  mps text-position rows equal to embed_tokens? {(captured['mps'][~m] - model.model.embed_tokens(ids)[0][~m].float().cpu()).abs().max().item():.3e}")
print("== hidden states cpu vs mps ==")
for k in range(len(hs_cpu)):
    diff(f"  hidden[{k:2d}]", hs_cpu[k], hs_mps[k])
diff("  logits", lg_cpu, lg_mps)
