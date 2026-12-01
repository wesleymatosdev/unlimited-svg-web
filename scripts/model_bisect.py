"""Bisect build_model() (meta + to_empty + assign) against the official loader (UnlimitedSVGForCausalLM + load_state_dict).

Both models get the SAME spliced input (reference/logo-1024-fp32cpu/prompt.json + vision_embeds.npy); we compare the
per-layer hidden states and logits. One model in memory at a time (13 GB fp32 each)."""
import argparse, json, os, sys, time
import numpy as np
import torch
from safetensors.torch import load_file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
REF = os.path.join(ROOT, "reference", "logo-1024-fp32cpu")
OUT = os.path.join(REF, "bisect_official.npz")
HF_DIR = os.path.join(ROOT, "weights", "hf")


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def run(model, label):
    """Pure-LM forward with the reference splice; returns hidden states per layer (via hooks) + logits."""
    p = json.load(open(os.path.join(REF, "prompt.json")))
    ids = torch.tensor([p["input_ids"]], dtype=torch.int64)
    mask = torch.tensor([p["images_seq_mask"]], dtype=torch.bool)
    ve = torch.from_numpy(np.load(os.path.join(REF, "vision_embeds.npy")))
    lm = model.model  # DeepseekV2Model (or UnlimitedSVGModel subclass)
    captured = {}

    def pre_hook(name):
        def h(mod, args, kwargs):
            captured[name] = (args[0] if args else kwargs["hidden_states"]).detach()[0].float().numpy()
        return h

    def post_hook(name):
        def h(mod, args, out):
            captured[name] = (out[0] if isinstance(out, (tuple, list)) else out).detach()[0].float().numpy()
        return h

    handles = [lm.layers[0].register_forward_pre_hook(pre_hook("h0"), with_kwargs=True)]
    for i, layer in enumerate(lm.layers):
        handles.append(layer.register_forward_hook(post_hook(f"h{i+1}")))
    # sub-blocks of layer 0: norm out, attention out, mlp in/out
    sub = {"input_layernorm": ("ln0_out", post_hook), "self_attn": ("attn0_out", post_hook), "post_attention_layernorm": ("ln1_out", post_hook),
           "mlp": ("mlp0_out", post_hook)}
    for name, (tag, mk) in sub.items():
        handles.append(getattr(lm.layers[0], name).register_forward_hook(mk(tag)))
    r = lm.layers[0].self_attn.rotary_emb
    info = {k: (getattr(r, k, "<absent>") if not torch.is_tensor(getattr(r, k, None)) else tuple(getattr(r, k).shape)) for k in ["rope_type", "attention_scaling", "dim", "max_position_embeddings", "base"]}
    info["config.rope_scaling"] = getattr(getattr(r, "config", None), "rope_scaling", "<absent>")
    info["config.type"] = type(getattr(r, "config", None)).__name__
    log(f"{label}: layer0 rotary {info}")
    if hasattr(r, "inv_freq"):
        with torch.no_grad():
            cs = r(torch.zeros(1, 8, 128), torch.arange(8)[None])
            info["cos[0,:3,0]"] = cs[0][0, :3, 0].tolist(); info["cos[0,1,:2]"] = cs[0][0, 1, :2].tolist()
            log(f"{label}: rotary probe cos(pos0..2)[0]={info['cos[0,:3,0]']} cos(pos1)[:2]={info['cos[0,1,:2]']}")
    with torch.no_grad():
        emb = lm.get_input_embeddings()(ids).clone()
        emb[0][mask[0]] = ve
        from unlsvg.modeling_deepseekv2 import DeepseekV2Model
        # what the wrapper's forward does after its own splice: super().forward(input_ids=None, inputs_embeds=...)
        out = DeepseekV2Model.forward(lm, input_ids=None, inputs_embeds=emb, use_cache=False)
    for h in handles:
        h.remove()
    hs = [captured[f"h{i}"] for i in range(len(lm.layers) + 1)]
    logits = model.lm_head(out[0][:, -1]).float()[0].detach().numpy()
    log(f"{label}: hidden states {len(hs)} x {hs[0].shape}, argmax {int(logits.argmax())}")
    return hs, logits, {k: v for k, v in captured.items() if not k.startswith("h")}


def official():
    from unlsvg.modeling_unlimitedsvg import UnlimitedSVGForCausalLM, UnlimitedSVGConfig
    UnlimitedSVGForCausalLM.disable_torch_init(None)
    cfg = UnlimitedSVGConfig.from_pretrained(HF_DIR)
    model = UnlimitedSVGForCausalLM(cfg)
    sd = load_file(os.path.join(HF_DIR, "model-00001-of-000001.safetensors"))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    del sd
    log(f"official load: missing={len(missing)} unexpected={len(unexpected)}")
    return model.to(device="cpu", dtype=torch.float32).eval()


def mine():
    from export_decoder import build_config, build_model, WEIGHTS
    return build_model(build_config(), WEIGHTS, torch.float32)


def describe(model):
    """Dump the config-bearing attributes that drive the math, to diff the two constructions."""
    def attrs(obj, keys):
        return {k: (getattr(obj, k) if not torch.is_tensor(getattr(obj, k, None)) else tuple(getattr(obj, k).shape)) for k in keys if hasattr(obj, k)}
    info = {}
    l0 = model.model.layers[0]
    l1 = model.model.layers[1]
    a = l0.self_attn
    info["attn_type"] = type(a).__name__
    info["attn"] = attrs(a, ["num_heads", "num_key_value_heads", "head_dim", "softmax_scale", "scaling", "use_mla"])
    r = a.rotary_emb
    info["attn_rotary"] = {"type": type(r).__name__, **attrs(r, ["dim", "base", "max_position_embeddings", "attention_scaling", "max_seq_len_cached"])}
    if hasattr(r, "inv_freq"):
        info["attn_rotary"]["inv_freq[:3]"] = r.inv_freq[:3].tolist()
    mr = getattr(model.model, "rotary_emb", None)
    if mr is not None:
        info["model_rotary"] = {"type": type(mr).__name__, **attrs(mr, ["dim", "base", "max_position_embeddings", "attention_scaling", "max_seq_len_cached"])}
        if hasattr(mr, "inv_freq"):
            info["model_rotary"]["inv_freq[:3]"] = mr.inv_freq[:3].tolist()
        with torch.no_grad():
            try:
                cs = mr(torch.zeros(1, 4, 1), torch.arange(4)[None])
                info["model_rotary"]["cos(0..3)[:2]"] = cs[0].flatten()[:2].tolist()
            except Exception as e:  # noqa: BLE001
                info["model_rotary"]["probe_error"] = str(e)[:120]
    m = l1.mlp
    info["moe"] = {k: getattr(m, k, "<absent>") for k in ["n_routed_experts", "num_experts_per_tok", "routed_scaling_factor", "scoring_func", "topk_method", "norm_topk_prob", "n_shared_experts"]}
    info["layer0_mlp"] = type(l0.mlp).__name__
    info["layer_types"] = [type(l.mlp).__name__ for l in model.model.layers]
    info["norm_eps"] = model.model.norm.variance_epsilon
    info["embed_std"] = model.model.embed_tokens.weight.std().item()
    info["lm_head_eq_embed"] = torch.equal(model.lm_head.weight, model.model.embed_tokens.weight)
    info["attn_impl"] = getattr(model.config, "_attn_implementation", "<absent>")
    info["use_mla"] = getattr(model.config, "use_mla", "<absent>")
    info["layer1_expert0_gate_w_mean"] = m.experts[0].gate_proj.weight.float().mean().item() if hasattr(m, "experts") else None
    info["layer1_gate_w_mean"] = m.gate.weight.float().mean().item() if hasattr(m, "gate") else None
    info["layer0_q_w_mean"] = a.q_proj.weight.float().mean().item()
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["official", "mine"], required=True)
    args = ap.parse_args()
    t = time.time()
    model = official() if args.mode == "official" else mine()
    log(f"built in {time.time()-t:.0f}s")
    info = describe(model)
    for k, v in info.items():
        log(f"  {k}: {v}")
    hs, logits, sub = run(model, args.mode)
    if args.mode == "official":
        np.savez(OUT, logits=logits, **{f"h{i}": h for i, h in enumerate(hs)}, **{f"sub_{k}": v for k, v in sub.items()})
        log(f"saved {OUT}")
    else:
        z = np.load(OUT)
        for k, v in sub.items():
            ref = z[f"sub_{k}"]
            d = np.abs(v - ref)
            log(f"  {k}: shape {v.shape} vs {ref.shape} | max|Δ| {d.max():.3e} mean|Δ| {d.mean():.3e}")
            if d.max() > 0:
                rows = d.reshape(v.shape[0], -1).max(-1) if v.ndim >= 2 else d
                bad = np.argsort(rows)[::-1][:5]
                log(f"    worst rows {bad.tolist()} | row max|Δ| {[f'{rows[i]:.3f}' for i in bad]} | text rows 0,274,275 Δ {rows[0]:.3f} {rows[274]:.3f} {rows[275]:.3f}")
        ref_logits = z["logits"]
        for i in range(len(hs)):
            d = np.abs(hs[i] - z[f"h{i}"])
            rel = d.max() / (np.abs(z[f"h{i}"]).max() + 1e-9)
            log(f"  hidden[{i}]: max|Δ| {d.max():.3e} (rel {rel:.2e}) mean|Δ| {d.mean():.3e}")
            if rel > 1e-3:
                break
        d = np.abs(logits - ref_logits)
        log(f"  logits: max|Δ| {d.max():.3e} | official argmax {int(ref_logits.argmax())} | mine argmax {int(logits.argmax())}")
        log(f"  official top5 {ref_logits.argsort()[-5:][::-1].tolist()} | mine top5 {logits.argsort()[-5:][::-1].tolist()}")
