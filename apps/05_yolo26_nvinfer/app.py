#!/usr/bin/env python3
"""Lesson 05 — YOLO26 with nvinfer + a C++ bbox parser + tracker.

    .pt ──(docker/scripts/export_yolo26.sh)──▶ ONNX [B,300,6] ──(nvinfer, 1st run)──▶ TensorRT engine

    streams ─▶ nvstreammux ─▶ nvinfer ─▶ nvtracker ─▶ [LabelTracks] ─▶ OSD ─▶ sink
                              │ letterbox 640, 1/255
                              │ TensorRT FP16
                              │ NvDsInferParseDet6 (parsers/) -> objects + bInferDone
                              └ undo letterbox -> frame coordinates

Prepare once:   ./docker/launch.sh -m parsers yolo26
Run:            ./docker/launch.sh -r apps/05_yolo26_nvinfer/app.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pyservicemaker import Flow, Pipeline, Probe  # noqa: E402

from common.cli import build_parser, finalize, mux_kwargs  # noqa: E402
from common.labels import COCO80  # noqa: E402
from common.outputs import add_output  # noqa: E402
from common.paths import MODELS, PARSER_LIB, TRACKER_CONFIGS, TRACKER_LIB, require  # noqa: E402
from common.probes import LabelTracks  # noqa: E402
from common.runner import run  # noqa: E402

CONFIG = Path(__file__).parent / "configs" / "pgie_yolo26.yml"


def build(args):
    require(PARSER_LIB, "build it:  ./docker/launch.sh -m parsers")
    require(MODELS / "yolo26" / "yolo26s.onnx", "export it:  ./docker/launch.sh -m yolo26")

    flow = Flow(Pipeline("lesson05-yolo26-nvinfer"))
    flow = flow.batch_capture(args.input, **mux_kwargs(args))
    flow = flow.infer(str(CONFIG))
    if not args.no_track:
        flow = flow.track(ll_lib_file=str(TRACKER_LIB), ll_config_file=str(TRACKER_CONFIGS["nvdcf"]),
                          tracker_width=640, tracker_height=384)
    flow = flow.attach(what=Probe("labels", LabelTracks(COCO80, "YOLO26 / nvinfer")))
    flow = flow.attach(what="measure_fps_probe", name="fps")
    return add_output(flow, args, batch_size=len(args.input))


if __name__ == "__main__":
    p = build_parser(__doc__)
    p.add_argument("--no-track", action="store_true", help="detector only")
    run(build, finalize(p.parse_args(), "05_yolo26_nvinfer"))
