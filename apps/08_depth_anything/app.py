#!/usr/bin/env python3
"""Lesson 08 — Depth Anything V2: a dense model + direct GPU pixel access.

    streams ─▶ nvstreammux ─▶ nvinfer (depth, raw tensor) ─▶ nvvideoconvert ─▶ caps RGB
            ─▶ [DepthOverlay: BufferOperator]  ─▶ tiler ─▶ OSD ─▶ sink
                 │ depth tensor  : tensor meta   (GPU, zero-copy)
                 │ frame pixels  : buffer.extract(i)  (GPU, zero-copy, writable)
                 └ torch: resize depth -> colour LUT -> write into the frame, in place

Prepare once:   ./docker/launch.sh -m depth                       (relative depth)
                DEPTH_VARIANT=outdoor FORCE=1 ./docker/launch.sh -m depth   (metres)
Run:            ./docker/launch.sh -r apps/08_depth_anything/app.py --mode split
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from pyservicemaker import BufferOperator, Flow, Pipeline, Probe  # noqa: E402

from common.cli import build_parser, finalize, mux_kwargs  # noqa: E402
from common.colormap import colorize, turbo_lut  # noqa: E402
from common.draw import Overlay  # noqa: E402
from common.flow_ext import to_rgb  # noqa: E402
from common.outputs import add_output  # noqa: E402
from common.paths import MODELS, require  # noqa: E402
from common.runner import run  # noqa: E402
from common.tensors import output_layers, to_torch  # noqa: E402

CONFIG = Path(__file__).parent / "configs" / "pgie_depth.yml"
MODEL_DIR = MODELS / "depth_anything_v2"
METRIC_RANGE_M = {"indoor": 20.0, "outdoor": 80.0}     # max depth of the metric checkpoints


def paint_depth(rgb, depth, lut, mode="split", metric_max=None, alpha=0.6):
    """Colour a depth map and write it INTO rgb (in place). Pure torch -> testable on CPU.

    rgb   [H, W, 3] uint8   the frame (may be strided: rows padded to the surface pitch)
    depth [1, h, w] float   the model output
    returns the depth resized to [H, W] (metres for metric models)
    """
    H, W = rgb.shape[:2]
    d = F.interpolate(depth.float()[None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]

    # values -> 0..1, near = 1 (warm colours)
    if metric_max:                                 # metres: fixed scale, comparable over time
        v = 1.0 - d / metric_max
    else:                                          # relative: per-frame robust min/max
        lo, hi = torch.quantile(d[::8, ::8].flatten(), torch.tensor([0.02, 0.98], device=d.device))
        v = (d - lo) / (hi - lo + 1e-6)
    colour = colorize(v, lut)                      # [H, W, 3] uint8

    if mode == "depth":
        rgb.copy_(colour)
    elif mode == "blend":
        rgb.copy_((rgb.float() * (1 - alpha) + colour.float() * alpha).to(torch.uint8))
    else:                                          # split: original | depth
        rgb[:, W // 2:].copy_(colour[:, W // 2:])
    return d


class DepthOverlay(BufferOperator):
    """A BufferOperator sees the whole Buffer: metadata AND pixels.

    (A BatchMetadataOperator only sees metadata.) handle_buffer must return
    True, otherwise the buffer is dropped.
    """

    def __init__(self, mode: str, metric_max: float | None, alpha: float = 0.6):
        super().__init__()
        self.mode, self.metric_max, self.alpha = mode, metric_max, alpha
        self.lut = None

    def handle_buffer(self, buffer):
        batch_meta = buffer.batch_meta
        for frame in batch_meta.frame_items:
            layers = output_layers(frame)
            if not layers:
                continue
            # 1) the frame's pixels: HWC uint8 on the GPU — the very memory the OSD draws on
            rgb = to_torch(buffer.extract(frame.batch_id))
            H, W = rgb.shape[:2]
            if self.lut is None:
                self.lut = turbo_lut(rgb.device)

            # 2) the model output [1, h, w] (GPU tensor meta) -> colours -> into the frame
            depth = layers["depth"].to(rgb.device)
            d = paint_depth(rgb, depth, self.lut, self.mode, self.metric_max, self.alpha)

            ov = Overlay(batch_meta, frame)
            if self.metric_max:
                ov.text(f"centre: {d[H // 2, W // 2].item():.1f} m", W // 2 - 60, H // 2, size=18)
            ov.text(f"[src {frame.source_id}] depth ({'metric' if self.metric_max else 'relative'})",
                    16, 16, size=20)
            ov.commit()

        # DeepStream's next element uses its own CUDA stream: finish our writes first.
        torch.cuda.current_stream().synchronize()
        return True


def build(args):
    require(MODEL_DIR / "depth_anything_v2.onnx", "export it:  ./docker/launch.sh -m depth")
    variant = (MODEL_DIR / "variant.txt").read_text().split()[0] if (MODEL_DIR / "variant.txt").exists() else "relative"

    flow = Flow(Pipeline("lesson08-depth"))
    flow = flow.batch_capture(args.input, **mux_kwargs(args))
    flow = flow.infer(str(CONFIG))
    flow = to_rgb(flow)                     # NV12 -> RGB on the GPU: extract() needs RGB
    flow = flow.attach(what=Probe("depth-overlay", DepthOverlay(args.mode, METRIC_RANGE_M.get(variant))))
    flow = flow.attach(what="measure_fps_probe", name="fps")
    return add_output(flow, args, batch_size=len(args.input))


if __name__ == "__main__":
    p = build_parser(__doc__)
    p.add_argument("--mode", choices=["split", "blend", "depth"], default="split")
    run(build, finalize(p.parse_args(), "08_depth_anything"))
