#!/usr/bin/env python3
"""Lesson 03 — your first detector (nvinfer + TrafficCamNet).

    nvurisrcbin ─▶ nvstreammux ─▶ nvinfer (TensorRT) ─▶ [probe: count + style] ─▶ OSD ─▶ sink
                                   └─ attaches one ObjectMetadata per detected box

TrafficCamNet ships inside the DeepStream image: no download, no export.

Run:
    ./docker/launch.sh -r apps/03_first_detector/app.py
    ./docker/launch.sh -r apps/03_first_detector/app.py -i a.mp4 b.mp4 c.mp4
"""

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pyservicemaker import BatchMetadataOperator, Flow, Pipeline, Probe  # noqa: E402

from common.cli import build_parser, finalize, mux_kwargs  # noqa: E402
from common.draw import Overlay, set_label, style_box  # noqa: E402
from common.labels import load_labels, name_of  # noqa: E402
from common.outputs import add_output  # noqa: E402
from common.paths import ensure_trafficcamnet  # noqa: E402
from common.runner import run  # noqa: E402

CONFIG = Path(__file__).parent / "configs" / "pgie_trafficcamnet.yml"


class CountAndStyle(BatchMetadataOperator):
    """Read what nvinfer found, restyle it and draw a per-frame summary."""

    def __init__(self, labels):
        super().__init__()
        self.labels = labels

    def handle_metadata(self, batch_meta):
        for frame in batch_meta.frame_items:
            counts = Counter()
            for obj in frame.object_items:
                name = name_of(self.labels, obj.class_id)
                counts[name] += 1
                # nvinfer already filled obj.rect_params / obj.label / obj.confidence.
                # We only change how it LOOKS: colour per class + confidence in the label.
                style_box(obj, obj.class_id)
                set_label(obj, f"{name} {obj.confidence:.2f}", obj.class_id)

            ov = Overlay(batch_meta, frame)
            summary = "  ".join(f"{k}: {v}" for k, v in sorted(counts.items())) or "nothing"
            ov.text(f"[src {frame.source_id}] {summary}", 16, 16, size=20)
            ov.commit()


def build(args):
    model_dir = ensure_trafficcamnet()                  # copy ONNX to models/ (engine cache)
    labels = load_labels(model_dir / "labels.txt")

    flow = Flow(Pipeline("lesson03-first-detector"))
    flow = flow.batch_capture(args.input, **mux_kwargs(args))
    # infer(config) -> nvinfer. with_triton=True would create nvinferserver (lesson 06).
    flow = flow.infer(str(CONFIG))
    flow = flow.attach(what=Probe("count-and-style", CountAndStyle(labels)))
    flow = flow.attach(what="measure_fps_probe", name="fps")
    return add_output(flow, args, batch_size=len(args.input))


if __name__ == "__main__":
    run(build, finalize(build_parser(__doc__).parse_args(), "03_first_detector"))
