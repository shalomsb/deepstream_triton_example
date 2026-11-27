#!/usr/bin/env python3
"""Lesson 10 — segment every detection: RF-DETR Large -> tracker -> SAM2 (secondary inference).

    streams ─▶ nvstreammux ─▶ nvinferserver #1 ─▶ nvtracker ─▶ nvinferserver #2 ─▶ RGB ─▶ [SegmentOverlay] ─▶ OSD
                              RF-DETR Large                    SAM2 (tiny..large)          paint masks by track id
                              (lesson 07, det6)                 ▲
                                                               │ libnvds_sam2_boxes.so packs the objects of
                                                               │ #1 into SAM2's box-prompt input, per frame

Prepare once:  ./docker/launch.sh -m parsers rfdetr sam2      (all four SAM2 sizes)
Run:           ./docker/launch.sh -r apps/10_rfdetr_sam2/app.py --sam2 large
               ./docker/launch.sh -r apps/10_rfdetr_sam2/app.py --sam2 tiny --classes person car
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from pyservicemaker import BufferOperator, Flow, Pipeline, Probe  # noqa: E402

from common.cli import build_parser, finalize, mux_kwargs  # noqa: E402
from common.draw import Overlay, set_label, style_box  # noqa: E402
from common.flow_ext import to_rgb  # noqa: E402
from common.labels import COCO91, name_of  # noqa: E402
from common.masks import paint_masks, palette_rgb  # noqa: E402
from common.outputs import add_output  # noqa: E402
from common.paths import MODELS, PARSER_LIB, ROOT, TRACKER_CONFIGS, TRACKER_LIB, TRITON_REPO, require  # noqa: E402
from common.runner import run  # noqa: E402
from common.tensors import output_layers, to_torch  # noqa: E402

RFDETR_CONFIG = ROOT / "apps" / "07_rfdetr_triton_ensemble" / "configs" / "infer_rfdetr_ensemble.txt"
SAM2_CONFIG = Path(__file__).parent / "configs" / "infer_sam2.txt"
SAM2_BOXES_LIB = PARSER_LIB.parent / "libnvds_sam2_boxes.so"
SAM2_SIZES = ("tiny", "small", "base_plus", "large")
SAM2_UNIQUE_ID = 2
UNTRACKED = 0xFFFFFFFFFFFFFFFF


def select_sam2_size(size: str):
    """Point the Triton models at the engines of one SAM2 size (relative symlinks).

    All four sizes live in models/sam2/<size>/; Triton always loads version 1/,
    so switching size = re-pointing two links. No config edits, nothing copied.
    """
    for model, plan in (("sam2_image_encoder", "image_encoder.plan"), ("sam2_mask_decoder", "mask_decoder.plan")):
        target = require(MODELS / "sam2" / size / plan, f"build it:  SAM2_SIZES={size} ./docker/launch.sh -m sam2")
        link = TRITON_REPO / model / "1" / "model.plan"
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(os.path.relpath(target, link.parent))
    print(f"[sam2] using SAM2.1 {size}")


class SegmentOverlay(BufferOperator):
    """Masks from SAM2 (tensor meta, unique_id 2) -> painted into the frame, coloured by track id."""

    def __init__(self, title: str):
        super().__init__()
        self.title = title

    def handle_buffer(self, buffer):
        batch_meta = buffer.batch_meta
        for frame in batch_meta.frame_items:
            # boxes + labels: same colour as the mask (both keyed by the tracker id)
            n_obj = 0
            for obj in frame.object_items:
                n_obj += 1
                tid = obj.object_id
                name = name_of(COCO91, obj.class_id)
                style_box(obj, 0 if tid == UNTRACKED else tid, width=1)
                set_label(obj, name if tid == UNTRACKED else f"{name} #{tid}", 0 if tid == UNTRACKED else tid)

            n_masks = 0
            layers = output_layers(frame, unique_id=SAM2_UNIQUE_ID)
            if layers:
                ids = layers["object_ids"].reshape(-1)
                keep = ids >= 0                                  # drop the "no boxes" dummy row
                n_masks = int(keep.sum())
                if n_masks:
                    rgb = to_torch(buffer.extract(frame.batch_id))
                    masks = layers["masks"].reshape(-1, *layers["masks"].shape[-2:])[keep].to(rgb.device)
                    paint_masks(rgb, masks, colors=palette_rgb(ids[keep], rgb.device), alpha=0.45)

            ov = Overlay(batch_meta, frame)
            ov.text(f"[src {frame.source_id}] {self.title}: {n_obj} objects, {n_masks} masks", 16, 16, size=20)
            ov.commit()
        torch.cuda.current_stream().synchronize()
        return True


def build(args):
    require(PARSER_LIB, "build it:  ./docker/launch.sh -m parsers")
    require(SAM2_BOXES_LIB, "build it:  ./docker/launch.sh -m parsers")
    require(TRITON_REPO / "rfdetr" / "1" / "model.plan", "build it:  ./docker/launch.sh -m rfdetr")

    flow = Flow(Pipeline("lesson10-rfdetr-sam2"))
    # the SAM2 ensemble input is fixed at 1280x720 -> the mux must produce exactly that
    args.width, args.height = 1280, 720
    flow = flow.batch_capture(args.input, **mux_kwargs(args))
    # 1) primary: RF-DETR Large (unique_id 1) -> objects via the det6 parser
    flow = flow.infer(str(RFDETR_CONFIG), with_triton=True)
    # 2) tracker: stable ids, so a person keeps the same mask colour
    flow = flow.track(ll_lib_file=str(TRACKER_LIB), ll_config_file=str(TRACKER_CONFIGS["nvdcf"]),
                      tracker_width=640, tracker_height=384)
    # 3) secondary: SAM2 on the full frame, prompted with the boxes above (one frame per request)
    flow = flow.infer(str(SAM2_CONFIG), with_triton=True, batch_size=1, interval=args.sam2_interval)
    flow = to_rgb(flow)
    flow = flow.attach(what=Probe("segment-overlay", SegmentOverlay(f"RF-DETR L + SAM2 {args.sam2}")))
    flow = flow.attach(what="measure_fps_probe", name="fps")
    return add_output(flow, args, batch_size=len(args.input))


if __name__ == "__main__":
    p = build_parser(__doc__)
    p.add_argument("--sam2", choices=SAM2_SIZES, default="large", help="SAM2.1 model size")
    p.add_argument("--classes", nargs="*", default=[], metavar="NAME",
                   help="segment only these classes (COCO names, e.g. person car); default: all")
    p.add_argument("--min-size", type=int, default=16, help="skip boxes smaller than this (pixels)")
    p.add_argument("--sam2-interval", type=int, default=0, help="run SAM2 on 1 of every N+1 frames")
    a = finalize(p.parse_args(), "10_rfdetr_sam2")

    unknown = [c for c in a.classes if c not in COCO91]
    if unknown:
        raise SystemExit(f"unknown class names {unknown}; see apps/common/labels.py (COCO91)")
    # read by the C++ box packer (parsers/nvdsinferserver_sam2_boxes.cpp) when nvinferserver loads it
    os.environ["SAM2_CLASS_IDS"] = ",".join(str(COCO91.index(c)) for c in a.classes)
    os.environ["SAM2_MIN_SIZE"] = str(a.min_size)
    os.environ["SAM2_GIE_ID"] = "1"
    select_sam2_size(a.sam2)
    run(build, a)
