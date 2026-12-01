"""Op probe: export a tiny module exercising every torch op used by
export_decoder.py, at opset 17 with the TorchScript (trace) exporter, then
print the emitted ONNX op types + model opset_import.

Ops covered (mirroring export_decoder.py):
- nn.Embedding, F.linear / nn.Linear
- torch.bmm, torch.matmul (batched), matmul with transpose(-1,-2)
- softmax (dim=-1), torch.topk (dim=-1), F.silu
- tensor indexing with a 1-D int64 index tensor (self.w13[idx] -> Gather axis 0)
- scatter (zeros_like().scatter(dim=1)) -> ScatterElements
- RMSNorm-style math: pow, mean, rsqrt, mul, add, div
- rotary embedding: cat, neg, mul, add
- torch.where, comparisons (<=), arange (Range), slicing h[:, -1:, :],
  reshape/view/transpose, squeeze/unsqueeze, dtype casts
Run: ./.venv/bin/python notes/op_probe.py
"""
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)          # cat + neg


class RMSNorm(nn.Module):
    """RMSNorm-style math: pow -> mean -> rsqrt -> mul (export emits the math ops)."""

    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        dtype = x.dtype
        x = x.to(torch.float32)                      # Cast
        var = x.pow(2).mean(-1, keepdim=True)        # Pow, ReduceMean
        x = x * torch.rsqrt(var + 1e-6)              # Add, Rsqrt, Mul
        return (x * self.weight).to(dtype)           # Cast


class Ops(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(64, 16)            # Gather
        self.q_proj = nn.Linear(16, 16, bias=False)  # MatMul + (no bias -> no Add)
        self.k_proj = nn.Linear(16, 16, bias=True)   # MatMul + Add
        self.gate_w = nn.Parameter(torch.randn(8, 16))   # [E, H]
        self.w13 = nn.Parameter(torch.randn(8, 12, 16))  # [E, 2I=12, H=16] -> I=6
        self.w2 = nn.Parameter(torch.randn(8, 16, 6))    # [E, H=16, I=6]
        self.norm = RMSNorm(16)

    def forward(self, input_ids, past_k, mask):
        # position_ids like DecoderExport.forward: arange(past_len, past_len+t)
        # from DYNAMIC shapes -> emits Range (not foldable)
        past_len = past_k.shape[2]
        t = input_ids.shape[1]
        position_ids = torch.arange(past_len, past_len + t, dtype=torch.int64).unsqueeze(0)
        # nn.Embedding -> Gather
        x = self.embed(input_ids)                    # [B, T, H]
        b, t, h = x.shape
        x = x.view(b * t, h)                         # Reshape
        xn = self.norm(x)

        # F.linear -> MatMul (+Transpose of weight folded / or Gemm)
        q = F.linear(x, self.q_proj.weight)
        q = q.view(b, t, 4, 4).transpose(1, 2)       # Reshape + Transpose

        # rotary embedding: slice, neg, cat, mul, add, unsqueeze
        cos = position_ids.to(torch.float32).unsqueeze(-1).expand(b, t, 4)  # Cast/Unsqueeze/Expand
        sin = cos * 0.5
        q = q * cos.unsqueeze(1) + rotate_half(q) * sin.unsqueeze(1)

        # KV concat: torch.cat([past_k, k], dim=2)
        k = self.k_proj(x).view(b, t, 4, 4).transpose(1, 2)
        k = torch.cat([past_k, k], dim=2)            # Concat
        v = x.view(b, t, 4, 4).transpose(1, 2)       # deterministic stand-in for v
        v = torch.cat([past_k, v], dim=2)            # Concat (past_v + v)

        # attention: matmul with transpose(-1,-2), add, softmax
        attn = torch.matmul(q, k.transpose(-1, -2)) * 0.25 + mask  # MatMul, Mul, Add
        attn = attn.softmax(dim=-1, dtype=torch.float32).to(v.dtype)  # Softmax + Cast
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, t, 16)  # MatMul+Transpose+Reshape

        # MoE routing
        scores = F.linear(x.float(), self.gate_w.float())  # Cast + MatMul
        probs = scores.softmax(dim=-1)
        tw, ti = torch.topk(probs, 6, dim=-1)        # TopK [N, K]
        gather_out = None
        for kk in range(6):
            idx = ti[:, kk]                          # Slice/Gather on TopK output
            w13 = self.w13[idx]                      # Gather (axis 0, 1-D int64 indices)
            h13 = torch.bmm(x.unsqueeze(1), w13.transpose(1, 2)).squeeze(1)  # BMM + Squeeze
            act = F.silu(h13[:, :6]) * h13[:, 6:]    # Slice + Sigmoid + Mul
            o = torch.bmm(act.unsqueeze(1), self.w2[idx].transpose(1, 2)).squeeze(1)
            wk = tw[:, kk : kk + 1].to(o.dtype)      # Slice + Cast
            gather_out = o * wk if gather_out is None else gather_out + o * wk

        # scatter path (prefill): zeros_like().scatter(1, ti, tw) -> ScatterElements
        w_sparse = torch.zeros_like(probs).scatter(1, ti, tw)  # ScatterElements
        # build_mask style: arange + comparison + where
        kq = torch.arange(2, 5, dtype=torch.float32)     # Range
        kk2 = torch.arange(5, dtype=torch.float32)       # Range
        allow = (kk2.unsqueeze(0) <= kq.unsqueeze(1)).to(torch.float32)  # LessOrEqual + Cast
        zero = torch.tensor(0.0)
        neg = torch.tensor(-30000.0)
        wm = torch.where(allow > 0, zero, neg)           # Greater + Where

        h3 = xn.view(b, t, h)                            # Reshape back to [B, T, H]
        logits = self.q_proj(h3[:, -1:, :])              # Slice h[:, -1:, :] + linear
        # return out/k/v so the attention path is not pruned as dead code
        return logits, gather_out, w_sparse, wm, out, k, v


def main():
    import io
    import onnx

    m = Ops().eval()
    ids = torch.ones([1, 7], dtype=torch.int64)
    past_k = torch.randn(1, 4, 3, 4)
    mask = torch.randn(1, 4, 7, 10)  # [B, heads, t, past+t] broadcasts with attn
    pos = torch.arange(7, dtype=torch.int64).unsqueeze(0)
    buf = io.BytesIO()
    with torch.no_grad():
        torch.onnx.export(
            m,
            (ids, past_k, mask),
            buf,
            input_names=["input_ids", "past_k", "mask"],
            output_names=["logits", "moe_out", "w_sparse", "wm", "attn_out", "new_k", "new_v"],
            dynamic_axes={
                "input_ids": {1: "seq"},
                "logits": {2: "vocab"},
                "past_k": {2: "past"},
                "moe_out": {0: "N"},
                "attn_out": {1: "seq"},
                "new_k": {2: "total"},
                "new_v": {2: "total"},
            },
            opset_version=17,
            do_constant_folding=True,
        )
    model = onnx.load_model_from_string(buf.getvalue())
    print("== opset_import ==")
    for imp in model.opset_import:
        print(f"domain='{imp.domain}' version={imp.version}")
    print("== emitted ONNX ops (opset 17 graph) ==")
    counts = {}
    for node in model.graph.node:
        counts[node.op_type] = counts.get(node.op_type, 0) + 1
    for op in sorted(counts):
        n = counts[op]
        domain = ""
        print(f"{op}: {n} node(s)")
    print("== per-node detail ==")
    for i, node in enumerate(model.graph.node):
        print(f"{i:3d} {node.op_type}  ({', '.join(node.input) or '[]'}) -> ({', '.join(node.output) or '[]'})")


if __name__ == "__main__":
    main()
