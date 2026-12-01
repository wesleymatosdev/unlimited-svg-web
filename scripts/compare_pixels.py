#!/usr/bin/env python
"""Compare a raw little-endian float32 pixel dump against a reference .npy.

Usage:
    .venv/bin/python scripts/compare_pixels.py <raw.f32> [<reference.npy>]

raw file: little-endian float32, length 3*S*S (CHW layout, S inferred as
round(sqrt(len / 3))). Reference defaults to reference/1024/pixels.npy
([1, 3, S, S] fp32, bf16-rounded encoder input).

Prints max abs diff, mean abs diff, fraction of exactly-equal elements, and
per-channel mean/std for both arrays.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def per_channel_stats(a):
    # a: [C, H, W]
    return [(float(c.mean()), float(c.std())) for c in a]


def main():
    raw_path = Path(sys.argv[1])
    ref_path = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "reference/1024/pixels.npy"

    raw = np.fromfile(raw_path, dtype="<f4")
    n = raw.size
    if n % 3 != 0:
        sys.exit(f"raw file has {n} floats, not divisible by 3")
    side = round((n / 3) ** 0.5)
    if 3 * side * side != n:
        sys.exit(f"raw file has {n} floats; no integer S with 3*S*S == 3*{side}^2")
    raw = raw.reshape(1, 3, side, side)

    ref = np.load(ref_path).astype(np.float32)
    if ref.shape != raw.shape:
        sys.exit(f"shape mismatch: raw {raw.shape} vs reference {ref.shape}")

    diff = np.abs(raw - ref)
    print(f"raw      : {raw_path}  shape={raw.shape}")
    print(f"reference: {ref_path}  shape={ref.shape}")
    print(f"max abs diff     : {diff.max():.10g}")
    print(f"mean abs diff    : {diff.mean():.10g}")
    print(f"fraction equal   : {(raw == ref).mean():.6f}")
    for name, arr in (("raw", raw), ("reference", ref)):
        stats = ", ".join(f"[{m:.6f} / s={s:.6f}]" for m, s in per_channel_stats(arr[0]))
        print(f"{name:9s} per-channel mean/std: {stats}")


if __name__ == "__main__":
    main()
