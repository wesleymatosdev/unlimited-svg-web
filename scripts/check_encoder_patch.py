"""Torch-only: patched (chunked global attention + baked tables) encoder at --size vs reference.py's unpatched vision_embeds."""
import sys, os, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import export_encoder as ee
size = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
ee.bake_position_tables()
t = time.time(); enc = ee.build(ee.WEIGHTS); n = ee.patch_global_attention(enc.sam, 2048)
print(f"[build] {time.time()-t:.0f}s, patched {n} global blocks", flush=True)
ref_dir = ee.REF_DIRS[size]
pixels = torch.from_numpy(np.load(os.path.join(ref_dir, "pixels.npy")))
with torch.no_grad():
    t = time.time(); out = enc(pixels)[0].float(); print(f"[torch] {time.time()-t:.1f}s {tuple(out.shape)}", flush=True)
ref = torch.from_numpy(np.load(os.path.join(ref_dir, "vision_embeds.npy"))).float()
cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
rowmin = torch.nn.functional.cosine_similarity(out, ref, dim=-1).min().item()
print(f"[check] patched vs official: cosine={cos:.6f} row-cos min={rowmin:.6f} max|d|={(out-ref).abs().max().item():.4f}", flush=True)
print("PATCH_OK" if cos > 0.9999 else "PATCH_MISMATCH")
