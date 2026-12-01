# PyTorch MPS bug: in-place `masked_scatter_` with an MPS-resident mask writes garbage

Observed with torch 2.8.0 on macOS 26.4.1 (Apple Silicon), while building a CPU/MPS reference for
baidu/Unlimited-SVG. The model splices 273 vision embeddings into a [1, 276, 1280] token-embedding
tensor with:

```python
inputs_embeds[idx].masked_scatter_(images_seq_mask[idx].unsqueeze(-1).to(inputs_embeds.device), image_embeds)
```

On CPU this is exact. On MPS the result is wrong (every image row uncorrelated with the expected
values, cosine 0.07), **silently** — no error, no warning. Downstream the model generated degenerate
text (`</text>.</text>` + EOS) in fp32 *and* bf16, which looked like a precision problem but was not:
the pure language model matched CPU to 5e-5 on MPS for prefill and the cached decode step.

## Minimal reproduction

```python
import torch
T, H, N = 276, 1280, 273
ids = torch.tensor([0] + [128815] * N + [125430, 28])
mask = ids == 128815                                   # [276] bool
src = torch.arange(N * H, dtype=torch.float32).view(N, H) / 1000.0
ref = torch.zeros(T, H); ref.masked_scatter_(mask.unsqueeze(-1), src)      # CPU: exact

emb = torch.zeros(T, H, device="mps")
emb.masked_scatter_(mask.to("mps").unsqueeze(-1), src.to("mps"))          # max|Δ| = 349.4  (garbage)
emb = torch.zeros(T, H, device="mps")
emb.masked_scatter_(mask.unsqueeze(-1), src.to("mps"))                    # max|Δ| = 0      (mask on CPU: fine)
emb = torch.zeros(1, T, H, device="mps")
out = emb.masked_scatter(mask.to("mps")[None, :, None], src.to("mps"))    # max|Δ| = 0      (non-in-place: fine)
emb = torch.zeros(T, H, device="mps")
emb[mask.to("mps")] = src.to("mps")                                        # max|Δ| = 0      (boolean indexing: fine)
```

Also wrong: expanding the mask explicitly to [T, H] on MPS before the in-place call (so it is not a
broadcasting issue).

## Workaround used in this repo

`unlsvg/modeling_unlimitedsvg.py:505` now uses boolean-index assignment, which is exact on every device.

## Status

Not yet filed upstream. Candidate: pytorch/pytorch issue "masked_scatter_ on MPS with MPS mask
produces wrong results" with the snippet above.
