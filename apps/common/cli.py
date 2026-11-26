"""One command line for every lesson.

    python3 apps/<lesson>/app.py [-i URI [URI ...]] [-o auto|display|file|rtsp|none]

    -i / --input   one or more sources: file paths, file://, rtsp://, http(s)://
    -o / --output  where the result goes:
                     auto     display if $DISPLAY is set, otherwise an MP4 in out/
                     display  on-screen window (nveglglessink / nv3dsink)
                     file     MP4 in out/<lesson>.mp4 (H.264, hardware encoder)
                     rtsp     rtsp://<this-host>:8554/ds   (open it in VLC / ffplay)
                     none     fakesink — measure pure pipeline speed
"""

import argparse
import os
from pathlib import Path

from .paths import OUT, SAMPLE_1080P


def to_uri(src: str) -> str:
    """Turn whatever the user typed into a URI nvurisrcbin understands."""
    if "://" in src:
        return src
    if src.startswith("/dev/video"):
        raise SystemExit(
            f"'{src}' is a V4L2 camera. Cameras need a custom source bin — "
            "see apps/02_multi_stream/usb_camera.py")
    path = Path(src).expanduser().resolve()
    if not path.exists():
        raise SystemExit(f"input file not found: {path}")
    return f"file://{path}"


def is_live(uri: str) -> bool:
    return uri.startswith(("rtsp://", "rtsps://", "http://", "https://", "udp://"))


def build_parser(description: str, default_inputs=None) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-i", "--input", nargs="+", default=default_inputs or [SAMPLE_1080P],
                   metavar="URI", help="video file(s) / URI(s) (default: DeepStream sample video)")
    p.add_argument("-o", "--output", default="auto",
                   choices=["auto", "display", "file", "rtsp", "none"],
                   help="where to send the result (default: auto)")
    p.add_argument("--out-file", default=None,
                   help="MP4 path for -o file (default: out/<lesson>.mp4)")
    p.add_argument("--width", type=int, default=1280, help="streammux / output width")
    p.add_argument("--height", type=int, default=720, help="streammux / output height")
    p.add_argument("--loop", action="store_true", help="loop file sources forever")
    return p


def finalize(args, lesson: str):
    """Resolve defaults that depend on other arguments."""
    args.input = [to_uri(s) for s in args.input]
    args.live = any(is_live(u) for u in args.input)
    if args.output == "auto":
        args.output = "display" if os.environ.get("DISPLAY") else "file"
    if args.output == "file" and args.out_file is None:
        OUT.mkdir(parents=True, exist_ok=True)
        args.out_file = str(OUT / f"{lesson}.mp4")
    return args


def mux_kwargs(args) -> dict:
    """Keyword args for Flow.batch_capture().

    width/height always; live_source / file_loop only when they differ from the
    defaults (False) — we verified their routing in the DeepStream 9.2 flow.py,
    so we only rely on it when the user actually asks for it.
    """
    kw = {"width": args.width, "height": args.height}
    if args.live:
        kw["live_source"] = True      # -> nvstreammux live-source
    if args.loop:
        kw["file_loop"] = True        # -> every nvurisrcbin file-loop
    return kw

