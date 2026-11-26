#!/usr/bin/env python3
"""Lesson 04 — tracking: the same object keeps the same ID across frames.

    ... ─▶ nvinfer ─▶ nvtracker ─▶ [probe: IDs + trails] ─▶ OSD ─▶ sink
                      object_id, tracker_confidence; also fills frames nvinfer skipped

Run:
    ./docker/launch.sh -r apps/04_tracking/app.py
    ./docker/launch.sh -r apps/04_tracking/app.py --tracker iou        # simplest tracker
    ./docker/launch.sh -r apps/04_tracking/app.py --interval 3         # infer 1 of 4 frames
"""

import sys
from collections import defaultdict, deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pyservicemaker import BatchMetadataOperator, Flow, Pipeline, Probe  # noqa: E402

from common.cli import build_parser, finalize, mux_kwargs  # noqa: E402
from common.draw import Overlay, color_for, set_label, style_box  # noqa: E402
from common.labels import load_labels, name_of  # noqa: E402
from common.outputs import add_output  # noqa: E402
from common.paths import TRACKER_CONFIGS, TRACKER_LIB, ensure_trafficcamnet, require  # noqa: E402
from common.runner import run  # noqa: E402

PGIE_CONFIG = Path(__file__).parents[1] / "03_first_detector" / "configs" / "pgie_trafficcamnet.yml"
UNTRACKED = 0xFFFFFFFFFFFFFFFF          # object_id of an object the tracker did not (yet) adopt


class Trails(BatchMetadataOperator):
    """Remember where each (source, track id) has been and draw it as a polyline."""

    def __init__(self, labels, length=30, forget_after=60):
        super().__init__()
        self.labels = labels
        self.length = length                       # points kept per trail
        self.forget_after = forget_after           # frames without a sighting -> drop the trail
        self.trails = defaultdict(lambda: deque(maxlen=self.length))
        self.last_seen = {}

    def handle_metadata(self, batch_meta):
        for frame in batch_meta.frame_items:
            src, now = frame.source_id, frame.frame_number
            ov = Overlay(batch_meta, frame)
            active = 0
            for obj in frame.object_items:
                tid = obj.object_id
                name = name_of(self.labels, obj.class_id)
                if tid == UNTRACKED:
                    set_label(obj, f"{name} (new)", obj.class_id)
                    continue
                active += 1
                style_box(obj, tid)                         # colour by IDENTITY, not by class
                set_label(obj, f"{name} #{tid}", tid)
                r = obj.rect_params
                key = (src, tid)
                self.trails[key].append((r.left + r.width / 2, r.top + r.height))   # bottom-centre
                self.last_seen[key] = now

            # draw every live trail of this source, forget the old ones
            for key in list(self.trails):
                if key[0] != src:
                    continue
                if now - self.last_seen[key] > self.forget_after:
                    del self.trails[key], self.last_seen[key]
                    continue
                pts = self.trails[key]
                for p, q in zip(pts, list(pts)[1:]):
                    ov.line(p, q, color_for(key[1]), width=3)

            ov.text(f"[src {src}] tracked: {active}", 16, 16, size=20)
            ov.commit()


def build(args):
    model_dir = ensure_trafficcamnet()
    labels = load_labels(model_dir / "labels.txt")
    tracker_cfg = require(TRACKER_CONFIGS[args.tracker], "tracker sample configs ship with DeepStream")

    flow = Flow(Pipeline("lesson04-tracking"))
    flow = flow.batch_capture(args.input, **mux_kwargs(args))
    # kwargs override the config file: interval=N -> nvinfer runs on 1 of every N+1 frames
    flow = flow.infer(str(PGIE_CONFIG), interval=args.interval)
    # track() -> nvtrackerbin. One library, the algorithm is chosen by the YAML config.
    flow = flow.track(ll_lib_file=str(TRACKER_LIB), ll_config_file=str(tracker_cfg),
                      tracker_width=640, tracker_height=384)
    flow = flow.attach(what=Probe("trails", Trails(labels)))
    flow = flow.attach(what="measure_fps_probe", name="fps")
    return add_output(flow, args, batch_size=len(args.input))


if __name__ == "__main__":
    p = build_parser(__doc__)
    p.add_argument("--tracker", choices=sorted(TRACKER_CONFIGS), default="nvdcf")
    p.add_argument("--interval", type=int, default=0, help="nvinfer frames to skip between inferences")
    run(build, finalize(p.parse_args(), "04_tracking"))
