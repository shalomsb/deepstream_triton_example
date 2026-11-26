#!/usr/bin/env python3
"""Lesson 02 — many streams, one batch.

    N x nvurisrcbin ──▶ nvstreammux ──▶ [probe: batch inspector] ──▶ tiler ──▶ OSD ──▶ sink
                        (batch of N)                                (grid)

Run:
    ./docker/launch.sh -r apps/02_multi_stream/app.py                       # 4 x sample video
    ./docker/launch.sh -r apps/02_multi_stream/app.py -i a.mp4 rtsp://cam/1 # any mix
    ./docker/launch.sh -r apps/02_multi_stream/app.py --sources apps/02_multi_stream/sources.yaml
    ./docker/launch.sh -r apps/02_multi_stream/app.py -n 8 -o none          # pure throughput
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pyservicemaker import BatchMetadataOperator, Flow, Pipeline, Probe  # noqa: E402

from common.cli import build_parser, finalize, mux_kwargs  # noqa: E402
from common.draw import Overlay  # noqa: E402
from common.outputs import add_output  # noqa: E402
from common.paths import SAMPLE_1080P  # noqa: E402
from common.runner import run  # noqa: E402


class BatchInspector(BatchMetadataOperator):
    """Shows what a *batch* really is: one buffer carrying N frames + their metadata."""

    def __init__(self, every_s: float = 2.0):
        super().__init__()
        self._every, self._last, self._batches = every_s, 0.0, 0

    def handle_metadata(self, batch_meta):
        self._batches += 1
        frames = []
        for frame in batch_meta.frame_items:            # an ITERATOR: loop it once
            frames.append((frame.source_id, frame.frame_number))
            ov = Overlay(batch_meta, frame)
            ov.text(f"source {frame.source_id}   frame {frame.frame_number}"
                    f"   {frame.source_width}x{frame.source_height}", 16, 16, size=20)
            ov.commit()

        now = time.time()
        if now - self._last >= self._every:
            self._last = now
            inside = "  ".join(f"[src{s} #{n}]" for s, n in sorted(frames))
            print(f"batch {self._batches:6d}: {len(frames)} frame(s) {inside}", flush=True)


def build(args):
    flow = Flow(Pipeline("lesson02-multi-stream"))

    # batch_capture() = one nvurisrcbin per source + ONE nvstreammux.
    # It accepts a list of URIs or a YAML source list. Keyword args are routed:
    #   width/height/batched_push_timeout/live_source -> nvstreammux
    #   file_loop                                      -> every nvurisrcbin
    # batch-size defaults to the number of sources.
    #   mux_kwargs(args) = width/height (+ live_source for RTSP, file_loop for --loop)
    flow = flow.batch_capture(args.sources or args.input, **mux_kwargs(args))

    # Built-in probe (C++/Python module shipped with DeepStream): prints FPS per stream.
    # Attach it to a processing element's src pad — never to a sink.
    flow = flow.attach(what="measure_fps_probe", name="fps")
    flow = flow.attach(what=Probe("batch-inspector", BatchInspector()))

    return add_output(flow, args, batch_size=args.batch)


if __name__ == "__main__":
    p = build_parser(__doc__, default_inputs=[SAMPLE_1080P] * 4)
    p.add_argument("-n", "--num", type=int, default=None,
                   help="repeat the first input N times (quick load test)")
    p.add_argument("--sources", default=None, help="YAML source list (see sources.yaml)")
    args = finalize(p.parse_args(), "02_multi_stream")
    if args.num:
        args.input = [args.input[0]] * args.num
    if args.sources:
        import yaml
        args.batch = len(yaml.safe_load(open(args.sources))["source-list"])
    else:
        args.batch = len(args.input)
    run(build, args)
