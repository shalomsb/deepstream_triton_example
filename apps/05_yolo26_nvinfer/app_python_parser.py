#!/usr/bin/env python3
"""Lesson 05 — experiment: parse YOLO26 in Python instead of C++.

It works... until you add a tracker. Run it and watch every label stay
WITHOUT an ID: nvtracker ignores objects on frames where bInferDone is False,
and only nvinfer/nvinferserver's own parsers set that flag.

    nvinfer (raw tensor meta) ─▶ [TensorToObjects] ─▶ nvtracker ─▶ [LabelTracks] ─▶ OSD

Run:   ./docker/launch.sh -r apps/05_yolo26_nvinfer/app_python_parser.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pyservicemaker import BatchMetadataOperator, Flow, Pipeline, Probe  # noqa: E402

from common.cli import build_parser, finalize, mux_kwargs  # noqa: E402
from common.labels import COCO80  # noqa: E402
from common.outputs import add_output  # noqa: E402
from common.paths import TRACKER_CONFIGS, TRACKER_LIB  # noqa: E402
from common.probes import LabelTracks  # noqa: E402
from common.runner import run  # noqa: E402
from common.tensors import output_layers  # noqa: E402

CONFIG = Path(__file__).parent / "configs" / "pgie_yolo26_tensor.yml"
NET = 640
CONF = 0.25


class TensorToObjects(BatchMetadataOperator):
    """What the C++ parser + DeepStream do for you, written by hand."""

    def handle_metadata(self, batch_meta):
        for frame in batch_meta.frame_items:
            layers = output_layers(frame)
            if not layers:
                continue
            det = layers["output0"].float().cpu()            # [300, 6] (GPU tensor -> host)
            det = det[det[:, 4] > CONF]

            # Undo the letterbox ourselves (the C++ path gets this for free):
            # nvinfer scaled the frame by s and centred it with padding (ox, oy).
            W, H = frame.pipeline_width, frame.pipeline_height
            s = min(NET / W, NET / H)
            ox, oy = (NET - W * s) / 2, (NET - H * s) / 2

            for x1, y1, x2, y2, score, cls in det.tolist():
                obj = batch_meta.acquire_object_meta()
                obj.class_id = int(cls)
                obj.confidence = float(score)
                obj.label = COCO80[int(cls)]
                rp = obj.rect_params
                rp.left, rp.top = (x1 - ox) / s, (y1 - oy) / s
                rp.width, rp.height = (x2 - x1) / s, (y2 - y1) / s
                obj.rect_params = rp
                frame.append(obj)
            # The missing line: pyds could do `frame.bInferDone = True` here.
            # pyservicemaker's FrameMetadata has no such setter -> the tracker below ignores us.


def build(args):
    flow = Flow(Pipeline("lesson05-python-parser"))
    flow = flow.batch_capture(args.input, **mux_kwargs(args))
    flow = flow.infer(str(CONFIG))
    flow = flow.attach(what=Probe("tensor-to-objects", TensorToObjects()))
    flow = flow.track(ll_lib_file=str(TRACKER_LIB), ll_config_file=str(TRACKER_CONFIGS["nvdcf"]),
                      tracker_width=640, tracker_height=384)
    flow = flow.attach(what=Probe("labels", LabelTracks(COCO80, "YOLO26 / python parser")))
    return add_output(flow, args, batch_size=len(args.input))


if __name__ == "__main__":
    run(build, finalize(build_parser(__doc__).parse_args(), "05_yolo26_python_parser"))
