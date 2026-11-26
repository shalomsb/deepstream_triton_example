#!/usr/bin/env python3
"""Export Depth Anything V2 (Hugging Face) to a DeepStream-friendly ONNX.

    images [B, 3, H, W]  RGB float 0..1   (nvinfer: net-scale-factor 1/255)
      -> ImageNet normalisation           (baked into the graph: exact and free)
      -> Depth Anything V2 (ViT-S)
    depth  [B, 1, H, W]  float32
           relative variant: relative inverse depth (bigger = closer, no unit)
           metric variants:  depth in METRES

H and W must be multiples of 14 (ViT patch size). 518x924 ~ 16:9.

usage: export_depth_anything.py OUT.onnx [--variant relative|indoor|outdoor] [--size 518x924]
"""

import argparse
import sys

import torch

CHECKPOINTS = {
    # Apache-2.0 (Small). Base/Large are CC-BY-NC-4.0 — check the model card before using them.
    "relative": "depth-anything/Depth-Anything-V2-Small-hf",
    "indoor": "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",     # 0..20 m
    "outdoor": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",   # 0..80 m
}
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class DeepStreamDepth(torch.nn.Module):
    """Wrap the HF model so the ONNX takes what nvinfer gives and returns a plain tensor."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, images):
        x = (images - self.mean) / self.std
        depth = self.model(pixel_values=x).predicted_depth      # [B, H, W]
        return depth.unsqueeze(1)                                # [B, 1, H, W]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--variant", choices=sorted(CHECKPOINTS), default="relative")
    ap.add_argument("--size", default="518x924", help="HxW, multiples of 14")
    a = ap.parse_args()
    h, w = map(int, a.size.split("x"))
    if h % 14 or w % 14:
        sys.exit(f"--size {a.size}: both sides must be multiples of 14")

    from transformers import AutoModelForDepthEstimation
    model = AutoModelForDepthEstimation.from_pretrained(CHECKPOINTS[a.variant]).eval()
    wrapped = DeepStreamDepth(model).eval()
    dummy = torch.rand(1, 3, h, w)

    with torch.no_grad():
        torch.onnx.export(
            wrapped, (dummy,), a.out,
            input_names=["images"], output_names=["depth"],
            dynamic_axes={"images": {0: "batch"}, "depth": {0: "batch"}},
            opset_version=17,
            dynamo=False,        # classic TorchScript exporter: stable for HF ViTs
        )
        ref = wrapped(dummy).numpy()

    import numpy as np
    import onnxruntime as ort
    out = ort.InferenceSession(a.out, providers=["CPUExecutionProvider"]).run(None, {"images": dummy.numpy()})[0]
    err = float(np.abs(out - ref).max() / (np.abs(ref).max() + 1e-6))
    print(f"  exported {a.out}: images [B,3,{h},{w}] -> depth {list(out.shape)}, "
          f"onnxruntime vs torch rel. error {err:.2e}")
    if err > 1e-3:
        sys.exit("ONNX output does not match PyTorch")


if __name__ == "__main__":
    main()
