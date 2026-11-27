#!/usr/bin/env python3
"""Lesson 08 — monocular depth: a dense model + direct GPU pixel access.

Three model families, same pipeline:
    --model dav2       Depth Anything V2 Small   (fast; relative, or metres with the metric checkpoints)
    --model depthpro   Apple Depth Pro           (heavy, 1536x1536; metres + focal-length estimate)
    --model depthpro2  Apple Depth Pro 2 S / B   (fast; metres + focal length; --size s|b --res 384x672|480x640)

    streams ─▶ nvstreammux ─▶ nvinfer (depth, raw tensor) ─▶ nvvideoconvert ─▶ caps RGB
            ─▶ [DepthOverlay: BufferOperator]  ─▶ tiler ─▶ OSD ─▶ sink
                 │ depth tensor  : tensor meta   (GPU, zero-copy)
                 │ frame pixels  : buffer.extract(i)  (GPU, zero-copy, writable)
                 └ torch: resize depth -> colour LUT -> write into the frame, in place

Prepare once:   ./docker/launch.sh -m depth          (Depth Anything V2, relative)
                ./docker/launch.sh -m depthpro       (Depth Pro: 3.8 GB download + ONNX surgery)
                ./docker/launch.sh -m depthpro2      (Depth Pro 2: S+B x 2 resolutions, trtexec --stronglyTyped)
Run:            ./docker/launch.sh -r apps/08_depth_anything/app.py --mode split
                ./docker/launch.sh -r apps/08_depth_anything/app.py --model depthpro --interval 2
                ./docker/launch.sh -r apps/08_depth_anything/app.py --model depthpro2 --size b
Test a model alone (no DeepStream):  python3 apps/08_depth_anything/test_depth_model.py --help
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from pyservicemaker import BufferOperator, Flow, Pipeline, Probe  # noqa: E402

from common.cli import build_parser, finalize, mux_kwargs  # noqa: E402
from common.colormap import turbo_lut  # noqa: E402
from common.depth import fov_degrees, paint_depth  # noqa: E402
from common.draw import Overlay  # noqa: E402
from common.flow_ext import to_rgb  # noqa: E402
from common.outputs import add_output  # noqa: E402
from common.paths import MODELS, require  # noqa: E402
from common.runner import run  # noqa: E402
from common.tensors import output_layers, to_torch  # noqa: E402

CONFIGS = Path(__file__).parent / "configs"
DAV2_DIR = MODELS / "depth_anything_v2"
DEPTH_PRO_ONNX = MODELS / "depth_pro" / "onnx" / "depth_pro.onnx"
DEPTH_PRO2_DIR = MODELS / "depth_pro2"                   # <size>_<HxW>/depth_pro2.engine
DAV2_METRIC_RANGE_M = {"indoor": 20.0, "outdoor": 80.0}   # max depth of the DAV2 metric checkpoints
DEPTH_PRO_NET = 1536                                     # Depth Pro input size (focal_px is in these pixels)


def depth_pro2_engine(size: str, res: str) -> Path:
    return DEPTH_PRO2_DIR / f"{size}_{res}" / "depth_pro2.engine"


class DepthOverlay(BufferOperator):
    """A BufferOperator sees the whole Buffer: metadata AND pixels.

    (A BatchMetadataOperator only sees metadata.) handle_buffer must return
    True, otherwise the buffer is dropped.
    """

    def __init__(self, title: str, mode: str, metric_max: float | None, alpha: float = 0.6,
                 net_width: int = DEPTH_PRO_NET):
        super().__init__()
        self.title, self.mode, self.metric_max, self.alpha = title, mode, metric_max, alpha
        self.net_width = net_width          # focal_px is measured in pixels of the MODEL input
        self.lut = None
        self.last = {}      # source_id -> (depth, focal): reused on frames nvinfer skipped (interval > 0)

    def handle_buffer(self, buffer):
        batch_meta = buffer.batch_meta
        for frame in batch_meta.frame_items:
            layers = output_layers(frame)
            if layers:                                       # fresh inference on this frame
                focal = layers.get("focal_px")
                # clone(): the tensor-meta memory is recycled once this buffer moves on
                self.last[frame.source_id] = (layers["depth"].clone(),
                                              float(focal.reshape(-1)[0]) if focal is not None else None)
            if frame.source_id not in self.last:
                continue
            depth, focal = self.last[frame.source_id]

            # 1) the frame's pixels: HWC uint8 on the GPU — the very memory the OSD draws on
            rgb = to_torch(buffer.extract(frame.batch_id))
            H, W = rgb.shape[:2]
            if self.lut is None:
                self.lut = turbo_lut(rgb.device)

            # 2) the model output [1, h, w] (GPU tensor meta) -> colours -> into the frame
            d = paint_depth(rgb, depth.to(rgb.device), self.lut, self.mode, self.metric_max, self.alpha)

            ov = Overlay(batch_meta, frame)
            if self.metric_max:
                ov.text(f"centre: {d[H // 2, W // 2].item():.1f} m", W // 2 - 60, H // 2, size=18)
            hud = f"[src {frame.source_id}] {self.title}"
            if focal:
                hud += f"   estimated FOV {fov_degrees(focal, self.net_width):.0f} deg"
            ov.text(hud, 16, 16, size=20)
            ov.commit()

        # DeepStream's next element uses its own CUDA stream: finish our writes first.
        torch.cuda.current_stream().synchronize()
        return True


def build(args):
    extra = {}                                   # nvinfer element properties that override the config
    net_width = DEPTH_PRO_NET
    if args.model == "depthpro":
        require(DEPTH_PRO_ONNX, "prepare it:  ./docker/launch.sh -m depthpro")
        config, title, metric_max = CONFIGS / "pgie_depth_pro.yml", "Depth Pro (metres)", args.max_depth
    elif args.model == "depthpro2":
        engine = require(depth_pro2_engine(args.size, args.res), "build it:  ./docker/launch.sh -m depthpro2")
        config, metric_max = CONFIGS / "pgie_depth_pro2.yml", args.max_depth
        title = f"Depth Pro 2-{args.size.upper()} {args.res} (metres)"
        # one config, many engines: model-engine-file is an nvinfer PROPERTY, so pick it here.
        # batch-size 1: the graphs are static batch 1 (nvinfer then infers stream by stream).
        extra = {"model_engine_file": str(engine), "batch_size": 1}
        net_width = int(args.res.split("x")[1])
    else:
        require(DAV2_DIR / "depth_anything_v2.onnx", "export it:  ./docker/launch.sh -m depth")
        variant_file = DAV2_DIR / "variant.txt"
        variant = variant_file.read_text().split()[0] if variant_file.exists() else "relative"
        metric_max = DAV2_METRIC_RANGE_M.get(variant)
        config, title = CONFIGS / "pgie_depth.yml", f"Depth Anything V2 ({variant})"

    flow = Flow(Pipeline("lesson08-depth"))
    flow = flow.batch_capture(args.input, **mux_kwargs(args))
    flow = flow.infer(str(config), interval=args.interval, **extra)
    flow = to_rgb(flow)                     # NV12 -> RGB on the GPU: extract() needs RGB
    overlay = DepthOverlay(title, args.mode, metric_max, net_width=net_width)
    flow = flow.attach(what=Probe("depth-overlay", overlay))
    flow = flow.attach(what="measure_fps_probe", name="fps")
    return add_output(flow, args, batch_size=len(args.input))


if __name__ == "__main__":
    p = build_parser(__doc__)
    p.add_argument("--model", choices=["dav2", "depthpro", "depthpro2"], default="dav2")
    p.add_argument("--size", choices=["s", "b"], default="s", help="Depth Pro 2 size")
    p.add_argument("--res", choices=["384x672", "480x640"], default="384x672",
                   help="Depth Pro 2 input: 384x672 for 16:9 video, 480x640 for 4:3 cameras")
    p.add_argument("--mode", choices=["split", "blend", "depth"], default="split")
    p.add_argument("--interval", type=int, default=0,
                   help="frames to skip between inferences (the last depth map is reused)")
    p.add_argument("--max-depth", type=float, default=20.0,
                   help="Depth Pro / Depth Pro 2: metres mapped to the far end of the colour scale")
    run(build, finalize(p.parse_args(), "08_depth_anything"))
