#!/usr/bin/env python3
"""Lesson 01 — the SAME pipeline with the low-level Pipeline API.

Flow.capture().render() is a convenience. Underneath, it adds named elements and
links them. Doing it by hand once shows you exactly what is running:

    nvurisrcbin ──vsrc_0──▶ nvvideoconvert ──▶ nvdsosd ──▶ nveglglessink
      "src"                    "convert"        "osd"        "sink"

Run:
    ./docker/launch.sh -r apps/01_hello_video/app_pipeline.py
    ./docker/launch.sh -r apps/01_hello_video/app_pipeline.py -o none   # no window
"""

import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pyservicemaker import Pipeline  # noqa: E402

from common.cli import build_parser, finalize  # noqa: E402
from common.runner import run  # noqa: E402


def build(args):
    if args.output not in ("display", "none"):
        print(f"[note] app_pipeline.py shows display/none only (asked: {args.output}) -> using none."
              " app.py does file and rtsp.")
        args.output = "none"

    on_jetson = platform.machine() == "aarch64"
    sink = "fakesink" if args.output == "none" else ("nv3dsink" if on_jetson else "nveglglessink")

    pipeline = Pipeline("lesson01-pipeline-api")

    # add(factory, name, properties) — factory = the GStreamer element type,
    # name = YOUR handle for linking / probes, properties = element properties.
    pipeline.add("nvurisrcbin", "src", {"uri": args.input[0], "file-loop": args.loop})
    pipeline.add("nvvideoconvert", "convert")
    pipeline.add("nvdsosd", "osd")
    pipeline.add(sink, "sink", {"sync": args.output == "display"})

    # nvurisrcbin creates its output pad only after it has looked at the stream
    # (a "dynamic" / "sometimes" pad named vsrc_0, vsrc_1, ...). Link through the
    # pad TEMPLATE "vsrc_%u" and pyservicemaker connects it when it appears.
    pipeline.link(("src", "convert"), ("vsrc_%u", ""))
    pipeline.link("convert", "osd", "sink")
    return pipeline


if __name__ == "__main__":
    run(build, finalize(build_parser(__doc__).parse_args(), "01_hello_video"))
