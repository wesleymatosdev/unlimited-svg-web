#!/usr/bin/env python
"""Ground truth on the real checkpoint for the browser port.

Reproduces the official path from modeling_unlimitedsvg.infer() + the README demo (plain prompt
"<image> SVG:", global view only, ImageOps.pad with gray fill, (x-0.5)/0.5, pure greedy decoding)
on any device (MPS or CPU), then dumps every intermediate the ONNX/JS port has to reproduce:

  reference/<size>/prepared.png         the 1024x1024 (or 2048) letterboxed input image
                   pixels.npy          encoder input [1,3,S,S] fp32 (bf16-rounded, as the model sees it)
                   sam_out.npy         [1,1024,S/64,S/64]   SAM-ViT-B output
                   clip_out.npy        [1,257,1024]          CLIP-L output (CLS included)
                   projected.npy       [1,256,1280]          after the linear projector
                   vision_embeds.npy   [273,1280]            final sequence incl. newlines + separator
                   prompt.json         input_ids, images_seq_mask, text token ids
                   gen_ids.json        generated token ids (greedy, until EOS)
                   output.txt/.svg     raw generation + extracted SVG
                   timing.json         per-stage wall times

Usage: .venv/bin/python scripts/reference.py --image weights/hf/assets/logo.png --size 1024 [--device mps] [--max-new-tokens 8192]
"""
import argparse, json, re, sys, time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from unlsvg.modeling_unlimitedsvg import (  # noqa: E402
    UnlimitedSVGForCausalLM, UnlimitedSVGConfig, BasicImageTransform, format_messages,
)
from transformers import AutoTokenizer  # noqa: E402

HF_DIR = ROOT / "weights" / "hf"
IMAGE_TOKEN_ID = 128815
BOS_ID, EOS_ID = 0, 1


def flatten_alpha(image):
    """README: composite transparent pixels onto white so they do not turn black."""
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def build_model(device, dtype):
    UnlimitedSVGForCausalLM.disable_torch_init(None)  # skip random init of 3B params
    cfg = UnlimitedSVGConfig.from_pretrained(str(HF_DIR))
    model = UnlimitedSVGForCausalLM(cfg)
    t = time.time()
    sd = load_file(str(HF_DIR / "model-00001-of-000001.safetensors"))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    del sd
    print(f"[load] state dict loaded in {time.time()-t:.1f}s | missing={len(missing)} unexpected={len(unexpected)}")
    if missing:
        print("  missing (first 10):", missing[:10])
    if unexpected:
        print("  unexpected (first 10):", unexpected[:10])
    model = model.to(device=device, dtype=dtype).eval()
    return model


def prepare_prompt(tokenizer, size):
    """Exactly infer()'s tokenization for the plain prompt '<image> SVG:' in global-only mode."""
    prompt = format_messages(conversations=[
        {"role": "<|User|>", "content": "<image> SVG:", "images": ["x"]},
        {"role": "<|Assistant|>", "content": ""},
    ], sft_format="plain", system_prompt="")
    text_splits = prompt.split("<image>")
    ids, mask = [], []
    num_queries = (size // 16 + 3) // 4  # ceil((size // patch) / downsample_ratio)
    for i, text in enumerate(text_splits):
        t = tokenizer.encode(text, add_special_tokens=False)
        ids += t
        mask += [False] * len(t)
        if i < len(text_splits) - 1:
            block = ([IMAGE_TOKEN_ID] * num_queries + [IMAGE_TOKEN_ID]) * num_queries + [IMAGE_TOKEN_ID]
            ids += block
            mask += [True] * len(block)
    ids = [BOS_ID] + ids
    mask = [False] + mask
    return prompt, ids, mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=str(HF_DIR / "assets" / "logo.png"))
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--max-new-tokens", type=int, default=8192)
    ap.add_argument("--out", default=None, help="output dir (default reference/<size>)")
    args = ap.parse_args()
    size = args.size
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    dev = torch.device(args.device)
    out = ROOT / args.out if args.out else ROOT / "reference" / str(size)
    out.mkdir(parents=True, exist_ok=True)
    log = lambda *a: print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)

    # ---- preprocessing (README recipe) ------------------------------------------------------
    with Image.open(args.image) as im:
        rgb = flatten_alpha(ImageOps.exif_transpose(im))
        prepared = ImageOps.pad(rgb, (size, size), method=Image.Resampling.BICUBIC, color=(127, 127, 127))
    prepared.save(out / "prepared.png")
    tf = BasicImageTransform(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), normalize=True)
    pixels_bf16 = tf(prepared).to(torch.bfloat16).unsqueeze(0)   # [1,3,S,S], what the model sees
    pixels = pixels_bf16.to(dtype).to(dev)
    np.save(out / "pixels.npy", pixels_bf16.float().numpy())
    log(f"prepared {prepared.size} -> pixels {tuple(pixels.shape)}")

    tokenizer = AutoTokenizer.from_pretrained(str(HF_DIR), trust_remote_code=True)
    prompt, input_ids, seq_mask = prepare_prompt(tokenizer, size)
    log(f"prompt {prompt!r} -> {len(input_ids)} tokens, {sum(seq_mask)} image slots, "
        f"text ids {tokenizer.encode(' SVG:', add_special_tokens=False)}")

    model = build_model(dev, dtype)
    m = model.model

    # ---- encoder, exactly UnlimitedSVGModel.forward's no-crop branch --------------------------
    with torch.no_grad():
        t = time.time(); sam_out = m.sam_model(pixels);            log(f"sam   {tuple(sam_out.shape)} {time.time()-t:.2f}s")
        t = time.time(); clip_out = m.vision_model(pixels, sam_out); log(f"clip  {tuple(clip_out.shape)} {time.time()-t:.2f}s")
        feats = torch.cat((clip_out[:, 1:], sam_out.flatten(2).permute(0, 2, 1)), dim=-1)
        t = time.time(); proj = m.projector(feats);                log(f"proj  {tuple(proj.shape)} {time.time()-t:.2f}s")
        h = w = int(proj.shape[1] ** 0.5)
        n_dim = proj.shape[-1]
        g = proj.view(h, w, n_dim)
        g = torch.cat([g, m.image_newline[None, None, :].expand(h, 1, n_dim)], dim=1).view(-1, n_dim)
        vision_embeds = torch.cat([g, m.view_seperator[None, :]], dim=0)   # [273,1280]
        if dev.type == "mps":
            torch.mps.synchronize()
    for name, tensor in [("sam_out", sam_out), ("clip_out", clip_out), ("projected", proj), ("vision_embeds", vision_embeds)]:
        np.save(out / f"{name}.npy", tensor.float().cpu().numpy())
    log(f"vision_embeds {tuple(vision_embeds.shape)}")

    # ---- generation (README override: pure greedy, no ngram blocking) ---------------------------
    ids_t = torch.tensor([input_ids], device=dev)
    mask_t = torch.tensor([seq_mask], device=dev)
    crops = torch.zeros((1, 3, size, size), device=dev, dtype=dtype)
    spatial = torch.tensor([[1, 1]])
    # ---- prefill logits (ground truth for the browser decoder harness) --------------------------
    with torch.no_grad():
        pf = model(input_ids=ids_t, images=[(crops, pixels)], images_seq_mask=mask_t, images_spatial_crop=spatial, use_cache=False)
        pf_logits = pf.logits[0, -1].float().cpu().numpy()
    np.save(out / "prefill_logits.npy", pf_logits)
    log(f"prefill logits {pf_logits.shape} argmax={int(pf_logits.argmax())}")
    del pf
    t = time.time()
    with torch.no_grad():
        output = model.generate(
            input_ids=ids_t, images=[(crops, pixels)], images_seq_mask=mask_t, images_spatial_crop=spatial,
            do_sample=False, repetition_penalty=1.0, no_repeat_ngram_size=0,
            max_new_tokens=args.max_new_tokens, eos_token_id=EOS_ID, use_cache=True,
        )
    if dev.type == "mps":
        torch.mps.synchronize()
    gen_s = time.time() - t
    gen_ids = output[0, len(input_ids):].tolist()
    text = tokenizer.decode(gen_ids)
    stop = "<｜end▁of▁sentence｜>"
    if text.endswith(stop):
        text = text[: -len(stop)]
    text = text.strip()
    tok_s = len(gen_ids) / gen_s
    (out / "output.txt").write_text(text, encoding="utf-8")
    match = re.search(r"<svg\b.*?</svg>", text, re.DOTALL)
    svg_ok = match is not None
    if svg_ok:
        (out / "output.svg").write_text(match.group(), encoding="utf-8")
    json.dump({"input_ids": input_ids, "images_seq_mask": seq_mask, "prompt": prompt,
               "text_ids_svg": tokenizer.encode(" SVG:", add_special_tokens=False)}, open(out / "prompt.json", "w"))
    json.dump(gen_ids, open(out / "gen_ids.json", "w"))
    json.dump({"device": str(dev), "dtype": args.dtype, "size": size, "prompt_tokens": len(input_ids),
               "generated_tokens": len(gen_ids), "finished_with_eos": gen_ids[-1] == EOS_ID,
               "generate_seconds": gen_s, "tok_per_s": tok_s, "svg_found": svg_ok}, open(out / "timing.json", "w"), indent=1)
    log(f"generated {len(gen_ids)} tokens in {gen_s:.0f}s ({tok_s:.1f} tok/s) | eos={gen_ids[-1] == EOS_ID} | svg found={svg_ok}")
    print(text[:400] + (" ..." if len(text) > 400 else ""))


if __name__ == "__main__":
    main()
