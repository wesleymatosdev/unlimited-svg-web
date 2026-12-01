#!/usr/bin/env python
"""Ground truth for CROP MODE (infer()'s default: 1024 global view + 2-9 tiles of 640x640).

Mirrors UnlimitedSVGModel.infer() preprocessing (modeling_unlimitedsvg.py:743-909) but runs the
model on CPU/MPS like reference.py, so the only difference vs reference/logo-1024-fp32cpu is the
extra detail tiles. Decoding is identical (greedy, repetition_penalty=1.0, no_repeat_ngram_size=0).

Usage: .venv/bin/python scripts/reference_crop.py --image weights/hf/assets/logo.png --device cpu --dtype fp32 --max-new-tokens 3000
"""
import argparse, json, re, sys, time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from reference import HF_DIR, EOS_ID, flatten_alpha, build_model  # noqa: E402
from unlsvg.modeling_unlimitedsvg import (  # noqa: E402
    BasicImageTransform, dynamic_preprocess, text_encode,
)
from transformers import AutoTokenizer  # noqa: E402

IMAGE_TOKEN_ID = 128815


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=str(HF_DIR / "assets" / "logo.png"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="fp32", choices=["bf16", "fp32"])
    ap.add_argument("--max-new-tokens", type=int, default=3000)
    ap.add_argument("--base-size", type=int, default=1024)
    ap.add_argument("--crop-size", type=int, default=640)
    ap.add_argument("--out", default=str(ROOT / "reference" / "logo-crop-fp32cpu"))
    args = ap.parse_args()

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    dev = torch.device(args.device)
    out = ROOT / args.out
    (out / "tiles").mkdir(parents=True, exist_ok=True)
    log = lambda *a: print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)
    base_size, image_size = args.base_size, args.crop_size
    patch_size, downsample_ratio = 16, 4

    # ---- infer() preprocessing, crop_mode=True (modeling_unlimitedsvg.py:775-837) -----------------
    with Image.open(args.image) as im:
        image = flatten_alpha(ImageOps.exif_transpose(im))
    log(f"source {image.size}")
    image_transform = BasicImageTransform(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), normalize=True)
    fill = tuple(int(x * 255) for x in image_transform.mean)

    if image.size[0] <= 640 and image.size[1] <= 640:
        crops_raw, crop_ratio = [], [1, 1]
    else:
        crops_raw, crop_ratio = dynamic_preprocess(image)
    log(f"dynamic_preprocess -> {len(crops_raw)} tiles of {crops_raw[0].size if crops_raw else '-'} | crop_ratio (w,h)={crop_ratio}")

    global_view = ImageOps.pad(image, (base_size, base_size), color=fill)
    global_view.save(out / "global_view.png")
    images_list = [image_transform(global_view).to(torch.bfloat16)]
    images_crop_list = []
    for i, tile in enumerate(crops_raw):
        tile.save(out / "tiles" / f"tile{i}.png")
        images_crop_list.append(image_transform(tile).to(torch.bfloat16))

    width_crop_num, height_crop_num = crop_ratio
    num_queries = -(-((image_size // patch_size)) // downsample_ratio)      # ceil, as in infer()
    num_queries_base = -(-((base_size // patch_size)) // downsample_ratio)
    tokenized_image = ([IMAGE_TOKEN_ID] * num_queries_base + [IMAGE_TOKEN_ID]) * num_queries_base
    tokenized_image += [IMAGE_TOKEN_ID]
    if width_crop_num > 1 or height_crop_num > 1:
        tokenized_image += ([IMAGE_TOKEN_ID] * (num_queries * width_crop_num) + [IMAGE_TOKEN_ID]) * (num_queries * height_crop_num)
    tokenized_str = list(tokenized_image)
    images_seq_mask = [True] * len(tokenized_image)

    tokenizer = AutoTokenizer.from_pretrained(str(HF_DIR), trust_remote_code=True)
    text_ids = text_encode(tokenizer, " SVG:", bos=False, eos=False)
    input_ids = [0] + tokenized_str + text_ids
    seq_mask = [False] + images_seq_mask + [False] * len(text_ids)
    log(f"prompt -> {len(input_ids)} tokens, {sum(seq_mask)} image slots "
        f"(global {num_queries_base**2 + num_queries_base + 1} + crops grid {num_queries*height_crop_num}x{num_queries*width_crop_num})")

    images_ori = torch.stack(images_list, dim=0).to(dtype).to(dev)                   # [1,3,1024,1024]
    images_crop = torch.stack(images_crop_list, dim=0).to(dtype).to(dev) if images_crop_list \
        else torch.zeros((1, 3, base_size, base_size), device=dev, dtype=dtype)
    spatial = torch.tensor([[width_crop_num, height_crop_num]])
    json.dump({"input_ids": input_ids, "images_seq_mask": seq_mask, "text_ids_svg": text_ids,
               "crop_ratio": [width_crop_num, height_crop_num], "tiles": len(images_crop_list)},
              open(out / "prompt.json", "w"))
    np.save(out / "global_pixels.npy", images_list[0].float().numpy())
    if images_crop_list:
        np.save(out / "crop_pixels.npy", torch.stack(images_crop_list, dim=0).float().numpy())

    # ---- model (same generate call as reference.py) ---------------------------------------------
    model = build_model(dev, dtype)
    ids_t = torch.tensor([input_ids], device=dev)
    mask_t = torch.tensor([seq_mask], device=dev)
    t = time.time()
    with torch.no_grad():
        output = model.generate(
            input_ids=ids_t, images=[(images_crop, images_ori)], images_seq_mask=mask_t, images_spatial_crop=spatial,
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
    json.dump(gen_ids, open(out / "gen_ids.json", "w"))
    json.dump({"device": str(dev), "dtype": args.dtype, "mode": "crop", "crop_ratio": [width_crop_num, height_crop_num],
               "prompt_tokens": len(input_ids), "generated_tokens": len(gen_ids), "finished_with_eos": gen_ids[-1] == EOS_ID,
               "generate_seconds": gen_s, "tok_per_s": tok_s, "svg_found": svg_ok}, open(out / "timing.json", "w"), indent=1)
    log(f"generated {len(gen_ids)} tokens in {gen_s:.0f}s ({tok_s:.1f} tok/s) | eos={gen_ids[-1] == EOS_ID} | svg found={svg_ok}")
    print(text[:400] + (" ..." if len(text) > 400 else ""))


if __name__ == "__main__":
    main()
