#!/usr/bin/env python3
"""Lesson 07 — RF-DETR (a transformer detector) through a Triton ensemble.

    streams ─▶ nvstreammux ─▶ nvinferserver ─▶ nvtracker ─▶ [LabelTracks] ─▶ OSD ─▶ sink
                              │ resize 576x576, 1/255
                              │ Triton ensemble "rfdetr_ensemble":
                              │   rfdetr_preprocess  (Python, GPU)  ImageNet mean/std
                              │   rfdetr             (TensorRT)     dets + class logits
                              │   rfdetr_postprocess (Python, GPU)  sigmoid, top-300 -> det6
                              └ NvDsInferParseDet6 — the SAME parser as YOLO26

Prepare once:   ./docker/launch.sh -m parsers rfdetr
Run:            ./docker/launch.sh -r apps/07_rfdetr_triton_ensemble/app.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pyservicemaker import Flow, Pipeline, Probe  # noqa: E402

from common.cli import build_parser, finalize, mux_kwargs  # noqa: E402
from common.labels import COCO91  # noqa: E402
from common.outputs import add_output  # noqa: E402
from common.paths import PARSER_LIB, TRACKER_CONFIGS, TRACKER_LIB, TRITON_REPO, require  # noqa: E402
from common.probes import LabelTracks  # noqa: E402
from common.runner import run  # noqa: E402

CONFIG = Path(__file__).parent / "configs" / "infer_rfdetr_ensemble.txt"


def build(args):
    require(PARSER_LIB, "build it:  ./docker/launch.sh -m parsers")
    require(TRITON_REPO / "rfdetr" / "1" / "model.plan", "build it:  ./docker/launch.sh -m rfdetr")

    flow = Flow(Pipeline("lesson07-rfdetr-ensemble"))
    flow = flow.batch_capture(args.input, **mux_kwargs(args))
    flow = flow.infer(str(CONFIG), with_triton=True)
    flow = flow.track(ll_lib_file=str(TRACKER_LIB), ll_config_file=str(TRACKER_CONFIGS["nvdcf"]),
                      tracker_width=640, tracker_height=384)
    flow = flow.attach(what=Probe("labels", LabelTracks(COCO91, "RF-DETR / Triton ensemble")))
    flow = flow.attach(what="measure_fps_probe", name="fps")
    return add_output(flow, args, batch_size=len(args.input))


if __name__ == "__main__":
    run(build, finalize(build_parser(__doc__).parse_args(), "07_rfdetr_triton_ensemble"))
