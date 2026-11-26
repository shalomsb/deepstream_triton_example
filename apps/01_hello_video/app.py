#!/usr/bin/env python3
"""Lesson 01 — Hello DeepStream (Flow API).

Decode one video on the GPU and show it. Three lines of pipeline:

    Flow(Pipeline(name))      an empty GStreamer pipeline, wrapped in the Flow API
      .capture([uri])         nvurisrcbin: demux + NVDEC hardware decode -> NVMM frames
      .render()               nvvideoconvert -> nvdsosd -> nveglglessink (nv3dsink on Jetson)

Run:
    ./docker/launch.sh -r apps/01_hello_video/app.py
    ./docker/launch.sh -r apps/01_hello_video/app.py -i rtsp://user:pass@camera/stream
    ./docker/launch.sh -r apps/01_hello_video/app.py -o file      # -> out/01_hello_video.mp4
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # make `common` importable

from pyservicemaker import Flow, Pipeline  # noqa: E402

from common.cli import build_parser, finalize  # noqa: E402
from common.outputs import add_output  # noqa: E402
from common.runner import run  # noqa: E402


def build(args):
    flow = Flow(Pipeline("lesson01-hello"))

    # capture() creates ONE nvurisrcbin per URI. Keyword arguments become element
    # properties (underscores -> dashes): file_loop=True sets "file-loop".
    flow = flow.capture(args.input[:1], **({"file_loop": True} if args.loop else {}))

    # render()/encode() finish the flow. Returning it WITHOUT calling it ("()")
    # lets common.runner start it in a child process with a clean Ctrl-C.
    return add_output(flow, args)


if __name__ == "__main__":
    run(build, finalize(build_parser(__doc__).parse_args(), "01_hello_video"))
