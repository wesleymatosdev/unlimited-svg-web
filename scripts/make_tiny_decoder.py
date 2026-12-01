#!/usr/bin/env python
"""Build a tiny synthetic ONNX decoder with the EXACT I/O contract of the real
Unlimited-SVG decoder (scripts/export_decoder.py) so harness plumbing can be
exercised without the 5.9 GB model.

Contract (opset 17):
  inputs:
    input_ids      int64   [1, 'seq']            (dynamic T)
    vision_embeds  float16 [1, 273, 1280]        (static)
    past_{i}_k/v   float16 [1, 10, 'past', 128]  i = 0..11 (dynamic P; P=0 valid)
  outputs:
    logits         float16 [1, 1, 129280]
    argmax         int64   [1, 1]                (ArgMax of logits over vocab)
    new_{i}_k/v    float16 [1, 10, 'total', 128] = concat(past_{i}_k/v, zeros[1,10,T,128])

Math is trivial but shape-correct: logits is a constant fp16 tensor of zeros with
1.0 at index 42 (so argmax must always be 42), added to a zero Expand of a [128]
float16 initializer stored as EXTERNAL data (exercises the externalData mechanism
the same way the real 5.9 GB model does). new_* = Concat(past_*, fp16 zeros of T
rows) where T = Gather(Shape(input_ids), 1).

--verify runs the tiny model in onnxruntime CPU for (a) T=276 P=0 and
(b) T=1 P=276 and asserts output shapes/dtypes, argmax == 42, and
new_k == concat(past_k, zeros) exactly.

Usage:
  .venv/bin/python scripts/make_tiny_decoder.py            # build
  .venv/bin/python scripts/make_tiny_decoder.py --verify   # build + verify
"""
import argparse
import json
import os

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.external_data_helper import set_external_data

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "web", "models", "decoder-tiny")

N_LAYERS = 12
N_HEADS = 10
HEAD_DIM = 128
VOCAB = 129280
VISION_TOKENS = 273
HIDDEN = 1280
MAGIC_INDEX = 42  # argmax of logits, by construction


def build(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(out_dir):
        os.remove(os.path.join(out_dir, f))

    # ---- initializers ----
    # [128] fp16 zeros, stored as EXTERNAL data -> exercises externalData loading.
    bias = numpy_helper.from_array(np.zeros([HEAD_DIM], dtype=np.float16), name="bias128")
    ext_name = "tiny_bias.bin"
    with open(os.path.join(out_dir, ext_name), "wb") as f:
        f.write(bias.raw_data)
    bias.data_location = TensorProto.EXTERNAL
    set_external_data(bias, location=ext_name)

    c_one = numpy_helper.from_array(np.array([1], dtype=np.int64), name="c_one")
    c_ten = numpy_helper.from_array(np.array([10], dtype=np.int64), name="c_ten")
    c_head = numpy_helper.from_array(np.array([HEAD_DIM], dtype=np.int64), name="c_head")
    c_resh = numpy_helper.from_array(np.array([1, 1, HEAD_DIM], dtype=np.int64), name="c_resh")
    gather_idx = numpy_helper.from_array(np.array([1], dtype=np.int64), name="gather_idx")
    zero_fp16 = helper.make_tensor("zero_fp16", TensorProto.FLOAT16, dims=[1], vals=[0])
    slice_starts0 = numpy_helper.from_array(np.array([0, 0, 0], dtype=np.int64), name="slice_starts0")
    slice_ends0 = numpy_helper.from_array(np.array([1, 1, HEAD_DIM], dtype=np.int64), name="slice_ends0")
    slice_starts1 = numpy_helper.from_array(np.array([0, 0, HEAD_DIM], dtype=np.int64), name="slice_starts1")
    slice_ends1 = numpy_helper.from_array(np.array([1, 1, VOCAB], dtype=np.int64), name="slice_ends1")
    slice_axes = numpy_helper.from_array(np.array([0, 1, 2], dtype=np.int64), name="slice_axes")

    # constant [1,1,VOCAB] fp16: zeros with 1.0 at flat index MAGIC_INDEX
    base = np.zeros([1, 1, VOCAB], dtype=np.float16)
    base.reshape(-1)[MAGIC_INDEX] = 1.0
    logits_const = numpy_helper.from_array(base, name="logits_const")

    inits = [bias, c_one, c_ten, c_head, c_resh, gather_idx, logits_const,
             slice_starts0, slice_ends0, slice_starts1, slice_ends1, slice_axes]

    # ---- graph nodes ----
    nodes = [
        # logits: the external-data [128] bias (zeros) is added to the first head_dim vocab
        # entries so the externalData mechanism is genuinely exercised end to end.
        helper.make_node("Slice", ["logits_const", "slice_starts0", "slice_ends0", "slice_axes"], ["logit_head"]),
        helper.make_node("Reshape", ["bias128", "c_resh"], ["bias_r"]),
        helper.make_node("Add", ["logit_head", "bias_r"], ["logit_head_b"]),
        helper.make_node("Slice", ["logits_const", "slice_starts1", "slice_ends1", "slice_axes"], ["logit_tail"]),
        helper.make_node("Concat", ["logit_head_b", "logit_tail"], ["logits"], axis=2),
        helper.make_node("ArgMax", ["logits"], ["argmax"], axis=2, keepdims=0),
        # T = Shape(input_ids)[1]  -> [1]
        helper.make_node("Shape", ["input_ids"], ["ids_shape"]),
        helper.make_node("Gather", ["ids_shape", "gather_idx"], ["t_row"], axis=0),
        # zeros [1,10,T,128] fp16
        helper.make_node("Concat", ["c_one", "c_ten", "t_row", "c_head"], ["new_shape"], axis=0),
        helper.make_node("ConstantOfShape", ["new_shape"], ["zeros"], value=zero_fp16),
    ]
    for i in range(N_LAYERS):
        for side in ("k", "v"):
            nodes.append(helper.make_node(
                "Concat", [f"past_{i}_{side}", "zeros"], [f"new_{i}_{side}"], axis=2))

    inputs = [
        helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch", "seq"]),
        helper.make_tensor_value_info("vision_embeds", TensorProto.FLOAT16, [1, VISION_TOKENS, HIDDEN]),
    ]
    for i in range(N_LAYERS):
        for side in ("k", "v"):
            inputs.append(helper.make_tensor_value_info(
                f"past_{i}_{side}", TensorProto.FLOAT16, [1, N_HEADS, "past", HEAD_DIM]))

    outputs = [
        helper.make_tensor_value_info("logits", TensorProto.FLOAT16, [1, 1, VOCAB]),
        helper.make_tensor_value_info("argmax", TensorProto.INT64, [1, 1]),
    ]
    for i in range(N_LAYERS):
        for side in ("k", "v"):
            outputs.append(helper.make_tensor_value_info(
                f"new_{i}_{side}", TensorProto.FLOAT16, [1, N_HEADS, "total", HEAD_DIM]))

    graph = helper.make_graph(nodes, "tiny_decoder", inputs, outputs, initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8  # ORT 1.19 / opset 17 compatible

    path = os.path.join(out_dir, "unlsvg-decoder-tiny.onnx")
    onnx.save(model, path)  # writes external data location-relative to out_dir
    onnx.checker.check_model(path, full_check=False)  # loads external data relative to the model
    locs = sorted({e.value for init in model.graph.initializer
                   for e in init.external_data if e.key == "location"})
    with open(os.path.join(out_dir, "external-data.json"), "w") as f:
        json.dump(locs, f)  # same format as scripts/export_decoder.py: JSON array of file names

    size = os.path.getsize(path) + sum(os.path.getsize(os.path.join(out_dir, l)) for l in locs)
    print(f"built {path} ({size} bytes, {len(model.graph.node)} nodes, "
          f"{len(locs)} external file(s): {locs})")
    return path


def verify(path):
    import onnxruntime as ort

    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    ve = np.zeros([1, VISION_TOKENS, HIDDEN], dtype=np.float16)

    for tag, t, p in [("prefill  T=276 P=0", 276, 0), ("decode   T=1   P=276", 1, 276)]:
        rng = np.random.default_rng(0)
        feeds = {
            "input_ids": rng.integers(0, 1000, size=[1, t]).astype(np.int64),
            "vision_embeds": ve,
        }
        past = {}
        for i in range(N_LAYERS):
            for side in ("k", "v"):
                past[f"past_{i}_{side}"] = rng.standard_normal(
                    [1, N_HEADS, p, HEAD_DIM]).astype(np.float16)
        feeds.update(past)

        out = sess.run(None, feeds)
        names = [o.name for o in sess.get_outputs()]
        got = dict(zip(names, out))
        assert got["logits"].dtype == np.float16 and got["logits"].shape == (1, 1, VOCAB), \
            f"logits {got['logits'].dtype} {got['logits'].shape}"
        assert got["argmax"].dtype == np.int64 and got["argmax"].shape == (1, 1), \
            f"argmax {got['argmax'].dtype} {got['argmax'].shape}"
        am = int(got["argmax"][0, 0])
        assert am == MAGIC_INDEX, f"argmax {am} != {MAGIC_INDEX}"
        for i in range(N_LAYERS):
            for side in ("k", "v"):
                new = got[f"new_{i}_{side}"]
                assert new.dtype == np.float16 and new.shape == (1, N_HEADS, p + t, HEAD_DIM), \
                    f"new_{i}_{side} {new.dtype} {new.shape}"
                expect = np.concatenate([past[f"past_{i}_{side}"],
                                         np.zeros([1, N_HEADS, t, HEAD_DIM], np.float16)], axis=2)
                assert new.shape == expect.shape
                assert np.array_equal(new, expect), f"new_{i}_{side} != concat(past, zeros)"
        print(f"verify [{tag}]: OK  (logits fp16 [1,1,{VOCAB}], argmax={am}, "
              f"new_* fp16 [1,{N_HEADS},{p + t},{HEAD_DIM}] == concat(past, zeros))")
    print("VERIFY PASS")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true", help="run the tiny model in ORT CPU and assert the contract")
    args = ap.parse_args()
    path = build(OUT_DIR)
    if args.verify:
        verify(path)


if __name__ == "__main__":
    main()
