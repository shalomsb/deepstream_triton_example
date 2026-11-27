#!/usr/bin/env python3
"""Make Apple Depth Pro ONNX graphs DeepStream/TensorRT-friendly — ONNX SURGERY.

Editing a model you did not export yourself. Two families:

  --version 1   Depth Pro       (onnx-community/DepthPro-ONNX, 1536x1536, opset 14)
  --version 2   Depth Pro 2 S/B (christianengel/DepthPro2-focal-ONNX "auto" graphs, opset 18)

Both end up with the SAME output contract, so lesson 08 treats them alike:
    depth     [B, 1, H, W]  metres
    focal_px  [B, 1]        estimated focal length, in pixels of the model input

Why reshape outputs at all? nvinfer treats the first dimension as the batch.
A [1] tensor (Depth Pro 2's f_px) would become a 0-dimensional layer, which
pyservicemaker's get_layers() cannot describe. [B, 1] keeps one real dimension.

VERSION 1 — three edits:

1. Fuse LayerNorm (the important one).
   The published graph is opset 14, which has no LayerNormalization op, so each
   of Depth Pro's 147 LayerNorms is spelled out as
       ReduceMean -> Sub -> Pow(2) -> ReduceMean -> Add(eps) -> Sqrt -> Div -> Mul(gamma) -> Add(beta)
   In FP16 the Pow/ReduceMean of large ViT activations can overflow — TensorRT
   warns about exactly this. We replace every chain with ONE opset-17
   LayerNormalization node, which TensorRT maps to its normalization layer.

2. Fix the input size to 1536x1536 (Depth Pro's native resolution; batch stays
   dynamic). Static shapes = simpler engine build, no infer-dims surprises.

3. Rename the outputs to the course convention:
       depth     [B, 1, 1536, 1536]  metres (predicted_depth + a channel dim)
       focal_px  [B, 1]              estimated focal length, in pixels of the 1536 input

The weights (model.onnx_data, 3.8 GB) are NOT rewritten: the new graph keeps
referencing them, so it must stay in the same folder.

VERSION 2 — outputs only: depth_meters [1,H,W] -> depth [1,1,H,W], f_px [1] -> focal_px [1,1].
The graph is already FP16 with its overflow-prone first attention block kept in
FP32 by the exporter; build it with `trtexec --stronglyTyped` (plain --fp16 -> NaN).

usage: depth_pro_onnx.py IN.onnx OUT.onnx [--version 1|2] [--verify IMAGE]
"""

import argparse
import sys
from collections import defaultdict

import numpy as np
import onnx
from onnx import helper, numpy_helper

SIZE = 1536


def _const_value(name, producers, inits):
    """Value of a scalar that is either an initializer or a Constant node."""
    if name in inits:
        return float(numpy_helper.to_array(inits[name]).reshape(-1)[0])
    node = producers.get(name)
    if node is not None and node.op_type == "Constant":
        return float(numpy_helper.to_array(node.attribute[0].t).reshape(-1)[0])
    return None


def _axes(node):
    for a in node.attribute:
        if a.name == "axes":
            return list(a.ints)
    return None


def fuse_layernorm(model: onnx.ModelProto) -> int:
    g = model.graph
    producers = {o: n for n in g.node for o in n.output}
    consumers = defaultdict(list)
    for n in g.node:
        for i in n.input:
            consumers[i].append(n)
    inits = {i.name: i for i in g.initializer}

    remove, add_after, fused = set(), {}, 0
    for div in g.node:
        if div.op_type != "Div":
            continue
        sub, sqrt = (producers.get(i) for i in div.input)
        if not (sub and sqrt and sub.op_type == "Sub" and sqrt.op_type == "Sqrt"):
            continue
        add_eps = producers.get(sqrt.input[0])
        rm2 = producers.get(add_eps.input[0]) if add_eps is not None else None
        pow_ = producers.get(rm2.input[0]) if rm2 is not None else None
        rm1 = producers.get(sub.input[1])
        if not (add_eps is not None and add_eps.op_type == "Add" and rm2 is not None
                and rm2.op_type == "ReduceMean" and pow_ is not None and pow_.op_type == "Pow"
                and rm1 is not None and rm1.op_type == "ReduceMean"):
            continue
        x = sub.input[0]
        if rm1.input[0] != x or pow_.input[0] != sub.output[0] or _axes(rm1) != [-1] or _axes(rm2) != [-1]:
            continue
        if _const_value(pow_.input[1], producers, inits) != 2.0:
            continue
        eps = _const_value(add_eps.input[1], producers, inits)
        # the affine part: Div -> Mul(gamma) -> Add(beta), each used only once
        uses = consumers[div.output[0]]
        if eps is None or len(uses) != 1 or uses[0].op_type != "Mul":
            continue
        mul = uses[0]
        gamma = mul.input[1] if mul.input[0] == div.output[0] else mul.input[0]
        if gamma not in inits or len(consumers[mul.output[0]]) != 1 or consumers[mul.output[0]][0].op_type != "Add":
            continue
        add_b = consumers[mul.output[0]][0]
        beta = add_b.input[1] if add_b.input[0] == mul.output[0] else add_b.input[0]
        if beta not in inits:
            continue
        if any(len(consumers[n.output[0]]) != k for n, k in ((sub, 2), (pow_, 1), (rm2, 1), (add_eps, 1), (sqrt, 1))):
            continue

        ln = helper.make_node("LayerNormalization", [x, gamma, beta], [add_b.output[0]],
                              name=f"{add_b.name or div.name}_fused_ln", axis=-1, epsilon=eps)
        add_after[id(add_b)] = ln
        remove.update(id(n) for n in (rm1, sub, pow_, rm2, add_eps, sqrt, div, mul, add_b))
        fused += 1

    # rebuild the node list in topological order: the fused node takes the place of its last node
    new_nodes = []
    for n in g.node:
        if id(n) in add_after:
            new_nodes.append(add_after[id(n)])
        elif id(n) not in remove:
            new_nodes.append(n)
    del g.node[:]
    g.node.extend(new_nodes)
    for op in model.opset_import:
        if op.domain in ("", "ai.onnx"):
            op.version = max(op.version, 17)       # LayerNormalization needs opset 17
    return fused


def fix_io(model: onnx.ModelProto):
    g = model.graph
    dims = g.input[0].type.tensor_type.shape.dim
    dims[0].dim_param = "batch"
    for d, v in zip(dims[1:], (3, SIZE, SIZE)):
        d.ClearField("dim_param")
        d.dim_value = v

    names = [o.name for o in g.output]
    if names != ["predicted_depth", "focallength_px"]:
        sys.exit(f"unexpected outputs {names}: did the onnx-community export change?")
    # depth: [B, H, W] -> [B, 1, H, W]
    axes = helper.make_tensor("depth_unsqueeze_axes", onnx.TensorProto.INT64, [1], [1])
    g.initializer.append(axes)
    g.node.append(helper.make_node("Unsqueeze", ["predicted_depth", "depth_unsqueeze_axes"], ["depth"]))
    g.node.append(helper.make_node("Identity", ["focallength_px"], ["focal_px"]))
    del g.output[:]
    g.output.extend([
        helper.make_tensor_value_info("depth", onnx.TensorProto.FLOAT, ["batch", 1, SIZE, SIZE]),
        helper.make_tensor_value_info("focal_px", onnx.TensorProto.FLOAT, ["batch", 1]),
    ])


def reshape_outputs_v2(model: onnx.ModelProto):
    g = model.graph
    names = [o.name for o in g.output]
    if names != ["depth_meters", "f_px"]:
        sys.exit(f"unexpected outputs {names}: expected a Depth Pro 2 'auto' graph")
    shape = lambda t: [d.dim_value for d in t.type.tensor_type.shape.dim]
    _, h, w = shape(g.output[0])
    axes = helper.make_tensor("contract_axes", onnx.TensorProto.INT64, [1], [1])
    g.initializer.append(axes)
    g.node.append(helper.make_node("Unsqueeze", ["depth_meters", "contract_axes"], ["depth"]))
    g.node.append(helper.make_node("Unsqueeze", ["f_px", "contract_axes"], ["focal_px"]))
    del g.output[:]
    g.output.extend([
        helper.make_tensor_value_info("depth", onnx.TensorProto.FLOAT, [1, 1, h, w]),
        helper.make_tensor_value_info("focal_px", onnx.TensorProto.FLOAT, [1, 1]),
    ])
    return h, w


def load_image(path):
    from PIL import Image
    img = Image.open(path).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
    x = np.asarray(img).astype(np.float32).transpose(2, 0, 1)[None]
    return (x - 127.5) / 127.5            # exactly what nvinfer does (see pgie_depth_pro.yml)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--version", type=int, choices=[1, 2], default=1)
    ap.add_argument("--verify", metavar="IMAGE", help="compare original vs edited graph with onnxruntime (CPU, slow)")
    a = ap.parse_args()

    if a.version == 2:
        model = onnx.load(a.src)                            # small single-file graph
        h, w = reshape_outputs_v2(model)
        onnx.save(model, a.dst)
        onnx.checker.check_model(a.dst)
        print(f"  outputs -> depth [1,1,{h},{w}] (m), focal_px [1,1]")
        return

    model = onnx.load(a.src, load_external_data=False)     # graph only; weights stay in model.onnx_data
    n = fuse_layernorm(model)
    fix_io(model)
    print(f"  fused {n} LayerNorm chains -> LayerNormalization (opset 17); input fixed to 3x{SIZE}x{SIZE}")
    onnx.save(model, a.dst)
    onnx.checker.check_model(a.dst)                         # path form: handles external data

    if a.verify:
        import onnxruntime as ort
        x = load_image(a.verify)
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        ref_d, ref_f = ort.InferenceSession(a.src, opts, providers=["CPUExecutionProvider"]).run(None, {"pixel_values": x})
        new_d, new_f = ort.InferenceSession(a.dst, opts, providers=["CPUExecutionProvider"]).run(None, {"pixel_values": x})
        err = float(np.abs(new_d[:, 0] - ref_d).max() / (np.abs(ref_d).max() + 1e-9))
        print(f"  verify: depth rel. error {err:.2e}, focal {float(ref_f.ravel()[0]):.1f} -> {float(new_f.ravel()[0]):.1f} px")
        print(f"  depth range {float(ref_d.min()):.2f} .. {float(ref_d.max()):.2f} (median {float(np.median(ref_d)):.2f})")
        if err > 1e-3:
            sys.exit("edited graph does not match the original")


if __name__ == "__main__":
    main()
