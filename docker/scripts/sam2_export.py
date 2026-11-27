#!/usr/bin/env python3
"""Run NVIDIA's sam2-onnx-tensorrt/export_sam2_onnx.py on a modern PyTorch.

That script was written for torch <= 2.8, where torch.onnx.export used the
classic TorchScript exporter by default. From torch 2.9 the default became the
dynamo exporter, which ignores `dynamic_axes` — and the SAM2 mask decoder NEEDS
its dynamic "number of boxes" axis. So we keep NVIDIA's script untouched and
just flip the default back for this one run.

usage (from inside sam2-onnx-tensorrt/):  python3 sam2_export.py <tiny|small|base_plus|large>
"""

import runpy
import sys

import torch

_export = torch.onnx.export


def _classic_export(*args, **kwargs):
    kwargs.setdefault("dynamo", False)
    return _export(*args, **kwargs)


torch.onnx.export = _classic_export
sys.argv = ["export_sam2_onnx.py", "--model", sys.argv[1]]
runpy.run_path("export_sam2_onnx.py", run_name="__main__")
