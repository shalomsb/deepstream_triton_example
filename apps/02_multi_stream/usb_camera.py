#!/usr/bin/env python3
"""Lesson 02 (bonus) — a USB camera: Pipeline API for the source, Flow API for the rest.

Flow.capture() expects a URI. A V4L2 camera needs control over format, size and
frame rate, so we build the source by hand and hand the result to Flow:

  v4l2src ─▶ caps(YUYV|MJPG, WxH, fps) ─▶ [jpegparse ─▶ jpegdec] ─▶ videorate(drop-only)
         ─▶ videoconvert ─▶ nvvideoconvert ─▶ caps(NVMM, NV12) ─▶ nvstreammux ─▶ Flow...

Run (list your camera's modes first:  v4l2-ctl -d /dev/video0 --list-formats-ext):
    ./docker/launch.sh -r apps/02_multi_stream/usb_camera.py --device /dev/video0
    ./docker/launch.sh -r apps/02_multi_stream/usb_camera.py --format mjpg --size 1920x1080 --fps 30
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pyservicemaker import Flow, Pipeline  # noqa: E402

from common.outputs import add_output  # noqa: E402
from common.runner import run  # noqa: E402


def build(args):
    w, h = map(int, args.size.split("x"))
    p = Pipeline("lesson02-usb-camera")

    # ---- 1. camera, in the format the camera actually offers (CPU memory) ----
    p.add("v4l2src", "cam", {"device": args.device})
    if args.format == "mjpg":
        # MJPG lets cheap webcams reach 1080p30 over USB2. Decode it first.
        p.add("capsfilter", "cam_caps",
              {"caps": f"image/jpeg, width={w}, height={h}, framerate={args.fps}/1"})
        p.add("jpegparse", "jpeg_parse")
        p.add("jpegdec", "jpeg_dec")           # CPU decoder; exercise: try nvjpegdec
        p.link("cam", "cam_caps", "jpeg_parse", "jpeg_dec")
        last = "jpeg_dec"
    else:
        p.add("capsfilter", "cam_caps",
              {"caps": f"video/x-raw, format=YUY2, width={w}, height={h}, framerate={args.fps}/1"})
        p.link("cam", "cam_caps")
        last = "cam_caps"

    # ---- 2. enforce the frame rate: caps alone don't stop a camera from changing it ----
    p.add("videorate", "rate", {"drop-only": True, "max-rate": args.fps})

    # ---- 3. upload to GPU memory (NVMM) — from here on, everything is DeepStream ----
    p.add("videoconvert", "cpu_convert")
    p.add("nvvideoconvert", "gpu_upload")
    p.add("capsfilter", "nvmm_caps", {"caps": "video/x-raw(memory:NVMM), format=NV12"})
    p.link(last, "rate", "cpu_convert", "gpu_upload", "nvmm_caps")

    # ---- 4. batch (size 1). live-source=1: frames come in real time ----
    p.add("nvstreammux", "mux", {"batch-size": 1, "width": w, "height": h,
                                 "live-source": True, "batched-push-timeout": 33000})
    p.link(("nvmm_caps", "mux"), ("", "sink_%u"))     # request pad -> use the TEMPLATE

    # ---- 5. hand over to the Flow API: a Flow whose upstream is our mux ----
    # A Flow built this way does not know its batch size (batch_capture() normally
    # records it). render() is fine; for inference pass it yourself:
    #     flow.infer("config.yml", batch_size=1)
    flow = Flow(p, streams=["mux"])
    flow = flow.attach(what="measure_fps_probe", name="fps")
    return add_output(flow, args)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="/dev/video0")
    ap.add_argument("--format", choices=["yuyv", "mjpg"], default="yuyv")
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("-o", "--output", choices=["display", "file", "rtsp", "none"], default="display")
    ap.add_argument("--out-file", default="/workspace/out/02_usb_camera.mp4")
    a = ap.parse_args()
    a.live, a.width, a.height = True, *map(int, a.size.split("x"))
    run(build, a)
