#!/usr/bin/env python3
"""Lesson 06 — the same YOLO26, served by Triton Inference Server (nvinferserver).

    streams ─▶ nvstreammux ─▶ nvinferserver ─▶ nvtracker ─▶ [LabelTracks] ─▶ OSD ─▶ sink
                              │ preprocess (letterbox, 1/255) — same as nvinfer
                              │ Triton: model "yolo26" (TensorRT plan) — in-process C API
                              │         or a remote server over gRPC (--grpc)
                              └ NvDsInferParseDet6 — the SAME parser as lesson 05

Prepare once:   ./docker/launch.sh -m parsers yolo26
Run:            ./docker/launch.sh -r apps/06_yolo26_triton/app.py
gRPC mode:      ./docker/launch.sh -s yolo26        (terminal 1: standalone Triton)
                ./docker/launch.sh -r apps/06_yolo26_triton/app.py --grpc   (terminal 2)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pyservicemaker import Flow, Pipeline, Probe  # noqa: E402

from common.cli import build_parser, finalize, mux_kwargs  # noqa: E402
from common.labels import COCO80  # noqa: E402
from common.outputs import add_output  # noqa: E402
from common.paths import PARSER_LIB, TRACKER_CONFIGS, TRACKER_LIB, TRITON_REPO, require  # noqa: E402
from common.probes import LabelTracks  # noqa: E402
from common.runner import run  # noqa: E402

CONFIGS = Path(__file__).parent / "configs"


def build(args):
    require(PARSER_LIB, "build it:  ./docker/launch.sh -m parsers")
    require(TRITON_REPO / "yolo26" / "1" / "model.plan", "build it:  ./docker/launch.sh -m yolo26")
    config = CONFIGS / ("infer_yolo26_grpc.txt" if args.grpc else "infer_yolo26.txt")

    flow = Flow(Pipeline("lesson06-yolo26-triton"))
    flow = flow.batch_capture(args.input, **mux_kwargs(args))
    # with_triton=True -> nvinferserver instead of nvinfer. That's the only code change.
    flow = flow.infer(str(config), with_triton=True)
    flow = flow.track(ll_lib_file=str(TRACKER_LIB), ll_config_file=str(TRACKER_CONFIGS["nvdcf"]),
                      tracker_width=640, tracker_height=384)
    title = "YOLO26 / Triton " + ("gRPC" if args.grpc else "C-API")
    flow = flow.attach(what=Probe("labels", LabelTracks(COCO80, title)))
    flow = flow.attach(what="measure_fps_probe", name="fps")
    return add_output(flow, args, batch_size=len(args.input))


if __name__ == "__main__":
    p = build_parser(__doc__)
    p.add_argument("--grpc", action="store_true", help="use a standalone Triton (./docker/launch.sh -s yolo26)")
    run(build, finalize(p.parse_args(), "06_yolo26_triton"))
