#!/usr/bin/env python
"""Dump raw little-endian .bin fixtures + manifest.json for the decoder/encoder browser tests.

Writes into web/test/fixtures/decoder/ and web/test/fixtures/encoder/.

MANIFEST SCHEMA (another worker builds a page against this exact schema):

web/test/fixtures/decoder/manifest.json
{
  "version": 1,
  "source": "<the --decoder source dir, as given>",
  "prompt": { "input_ids": [276 ints] },                  # from reference/1024/prompt.json
  "n_layers": 12, "n_heads": 10, "head_dim": 128,
  "vision_embeds": { "file": "vision_embeds.bin", "dtype": "float32", "shape": [273, 1280] },
  "prefill_logits": {"file": "prefill_logits.bin", "dtype": "float32", "shape": [129280]} | null,
  "prefill_argmax": <int> | null,                         # == decode_ids[0] when present
  "decode_ids": [16 ints],                                # greedy ids, gen_ids.json
  "pixels": {"file": "pixels.bin", "dtype": "float32", "shape": [1, 3, 1024, 1024]} | null
}

web/test/fixtures/encoder/manifest.json
{
  "version": 1,
  "pixels": {"file": "pixels.bin", "dtype": "float32", "shape": [1, 3, 1024, 1024]},
  "vision_embeds_cpu": {"file": "vision_embeds_cpu.bin", "dtype": "float32", "shape": [1, 273, 1280]},
  "image": "logo.png"
}

All .bin files are raw little-endian ('<f4') C-order floats — no headers, no npy wrapper.

Usage:
  .venv/bin/python scripts/dump_fixtures.py --decoder reference/logo-1024-fp32cpu --encoder
"""
import argparse
import json
import os
import shutil

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROMPT_JSON = os.path.join(ROOT, "reference", "1024", "prompt.json")
LOGO = os.path.join(ROOT, "weights", "hf", "assets", "logo.png")
ENC_VISION_EMBEDS = os.path.join(ROOT, "web", "models", "encoder", "vision_embeds_onnx_cpu.npy")
ENC_PIXELS = os.path.join(ROOT, "reference", "1024", "pixels.npy")
OUT_DEC = os.path.join(ROOT, "web", "test", "fixtures", "decoder")
OUT_ENC = os.path.join(ROOT, "web", "test", "fixtures", "encoder")


def dump_npy(arr, out_dir, name, dtype=np.float32):
    """Write a raw little-endian C-order .bin and return the manifest entry."""
    arr = np.ascontiguousarray(arr, dtype=dtype).astype("<f4", copy=False)
    with open(os.path.join(out_dir, name), "wb") as f:
        f.write(arr.tobytes())
    return {"file": f"{name}", "dtype": "float32", "shape": list(arr.shape)}


def dump_decoder(src):
    os.makedirs(OUT_DEC, exist_ok=True)
    prompt_path = os.path.join(ROOT, src, "prompt.json")
    if not os.path.exists(prompt_path):
        prompt_path = PROMPT_JSON  # fp32cpu run dir has no prompt.json; the 1024 prompt is shared
    prompt = json.load(open(prompt_path))

    ve_entry = dump_npy(np.load(os.path.join(ROOT, src, "vision_embeds.npy")), OUT_DEC, "vision_embeds.bin")
    assert ve_entry["shape"] == [273, 1280], ve_entry["shape"]

    logits_path = os.path.join(ROOT, src, "prefill_logits.npy")
    logits_entry, argmax = None, None
    if os.path.exists(logits_path):
        logits_entry = dump_npy(np.load(logits_path), OUT_DEC, "prefill_logits.bin")
        argmax = int(np.asarray(np.load(logits_path)).reshape(-1).argmax())
    else:
        print(f"note: {logits_path} absent -> prefill_logits/prefill_argmax come from gen_ids")

    gen_ids_path = os.path.join(ROOT, src, "gen_ids.json")
    decode_ids = json.load(open(gen_ids_path)) if os.path.exists(gen_ids_path) else []
    if argmax is None and decode_ids:
        argmax = int(decode_ids[0])  # first gen id IS the prefill argmax

    pixels_entry = None
    pixels_path = os.path.join(ROOT, src, "pixels.npy")
    if os.path.exists(pixels_path):
        pixels_entry = dump_npy(np.load(pixels_path), OUT_DEC, "pixels.bin")

    manifest = {
        "version": 1,
        "source": src,
        "prompt": {"input_ids": [int(i) for i in prompt["input_ids"]]},
        "n_layers": 12, "n_heads": 10, "head_dim": 128,
        "vision_embeds": ve_entry,
        "prefill_logits": logits_entry,
        "prefill_argmax": argmax,
        "decode_ids": [int(i) for i in decode_ids],
        "pixels": pixels_entry,
    }
    with open(os.path.join(OUT_DEC, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def dump_encoder():
    os.makedirs(OUT_ENC, exist_ok=True)
    pixels_entry = dump_npy(np.load(ENC_PIXELS), OUT_ENC, "pixels.bin")
    ve_entry = dump_npy(np.load(ENC_VISION_EMBEDS), OUT_ENC, "vision_embeds_cpu.bin")
    shutil.copyfile(LOGO, os.path.join(OUT_ENC, "logo.png"))
    manifest = {
        "version": 1,
        "pixels": pixels_entry,
        "vision_embeds_cpu": ve_entry,
        "image": "logo.png",
    }
    with open(os.path.join(OUT_ENC, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--decoder", metavar="SRC_DIR", help="reference dir (e.g. reference/logo-1024-fp32cpu)")
    ap.add_argument("--encoder", action="store_true", help="dump encoder fixtures")
    args = ap.parse_args()
    if not (args.decoder or args.encoder):
        ap.error("nothing to do: pass --decoder SRC_DIR and/or --encoder")
    if args.decoder:
        m = dump_decoder(args.decoder)
        print(f"decoder fixtures -> {OUT_DEC}")
        print(json.dumps({k: v for k, v in m.items() if k != "prompt"}, indent=2))
        print(f"prompt.input_ids: {len(m['prompt']['input_ids'])} ints")
    if args.encoder:
        m = dump_encoder()
        print(f"encoder fixtures -> {OUT_ENC}")
        print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
