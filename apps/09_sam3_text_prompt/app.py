#!/usr/bin/env python3
"""Lesson 09 — SAM3: segment anything you can NAME, live, by text prompt.

    stream ─▶ nvstreammux 1280x720 ─▶ nvinferserver ─▶ nvvideoconvert ─▶ RGB
           ─▶ [SamOverlay: BufferOperator] ─▶ OSD ─▶ sink
                │ masks [K,288,288] · boxes [K,4] · scores [K]  (tensor meta)
                │ masks -> frame size -> coloured, blended INTO the frame (GPU)
                └ boxes -> ObjectMetadata (OSD draws box + "prompt 0.87")

    Triton "sam3_ensemble" (1008x1008):
      sam3_preprocess (Python)  resize + [-1,1]; text encoder ONLY when the prompt changes
      sam3_vision_encoder (TRT) -> sam3_decoder (TRT) -> sam3_postprocess (Python)

Prepare once:  HF_TOKEN=hf_... ./docker/launch.sh -m sam3
Run:           ./docker/launch.sh -r apps/09_sam3_text_prompt/app.py --prompt "person"
While running: type a new prompt + Enter (e.g. "car", "red umbrella"), or a number
               like 0.5 to change the score threshold.
"""

import json
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from pyservicemaker import BufferOperator, Flow, Pipeline, Probe  # noqa: E402

from common.cli import build_parser, finalize, mux_kwargs  # noqa: E402
from common.draw import Overlay, set_label, style_box  # noqa: E402
from common.flow_ext import to_rgb  # noqa: E402
from common.outputs import add_output  # noqa: E402
from common.paths import OUT, TRITON_REPO, require  # noqa: E402
from common.runner import run  # noqa: E402
from common.tensors import output_layers, to_torch  # noqa: E402

CONFIG = Path(__file__).parent / "configs" / "infer_sam3.txt"
CONTROL = OUT / "sam3_control.json"     # read by the Triton Python steps (default path there too)

# 12 vivid colours for instances (uint8 RGB)
PALETTE = torch.tensor([[230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200], [245, 130, 48],
                        [145, 30, 180], [70, 240, 240], [240, 50, 230], [210, 245, 60], [250, 190, 212],
                        [0, 128, 128], [220, 190, 255]], dtype=torch.float32)


def write_control(prompt: str, threshold: float):
    CONTROL.parent.mkdir(parents=True, exist_ok=True)
    tmp = CONTROL.with_suffix(".tmp")
    tmp.write_text(json.dumps({"prompt": prompt, "threshold": threshold}))
    tmp.replace(CONTROL)                 # atomic: readers never see half a file


def read_control() -> dict:
    try:
        return json.loads(CONTROL.read_text())
    except (OSError, ValueError):
        return {}


def paint_masks(rgb, mask_logits, alpha=0.5):
    """Blend K instance masks into rgb [H,W,3] uint8, in place. Pure torch -> testable on CPU.

    mask_logits [K, h, w] cover the whole (squashed) model input, so a plain
    resize maps them onto the frame. logit > 0  <=>  probability > 0.5.
    """
    H, W = rgb.shape[:2]
    K = mask_logits.shape[0]
    m = F.interpolate(mask_logits[None].float(), size=(H, W), mode="bilinear", align_corners=False)[0] > 0
    covered = m.any(0)                                                     # [H, W]
    owner = (m.float() * torch.arange(1, K + 1, device=m.device).view(K, 1, 1)).argmax(0)
    colour = PALETTE.to(rgb.device)[owner % len(PALETTE)]                   # [H, W, 3]
    blended = (rgb.float() * (1 - alpha) + colour * alpha).to(torch.uint8)
    rgb.copy_(torch.where(covered[..., None], blended, rgb))
    return m


class SamOverlay(BufferOperator):
    def __init__(self):
        super().__init__()
        self.prompt = read_control().get("prompt", "?")
        self._frames = 0

    def handle_buffer(self, buffer):
        self._frames += 1
        if self._frames % 15 == 0:                       # pick up prompt changes for the labels
            self.prompt = read_control().get("prompt", self.prompt)
        batch_meta = buffer.batch_meta
        for frame in batch_meta.frame_items:
            layers = output_layers(frame)
            if not layers:
                continue
            scores = layers["scores"].float().reshape(-1)
            keep = scores > 0                            # drop the zero-score "nothing found" row
            n = int(keep.sum())
            rgb = to_torch(buffer.extract(frame.batch_id))
            H, W = rgb.shape[:2]
            if n:
                masks = layers["masks"].reshape(-1, *layers["masks"].shape[-2:])[keep].to(rgb.device)
                paint_masks(rgb, masks)
                boxes = layers["boxes"].float().reshape(-1, 4)[keep].tolist()
                for k, ((x1, y1, x2, y2), s) in enumerate(zip(boxes, scores[keep].tolist())):
                    obj = batch_meta.acquire_object_meta()          # boxes + labels for nvdsosd
                    obj.class_id, obj.confidence, obj.label = 0, s, self.prompt[:60]
                    rp = obj.rect_params
                    rp.left, rp.top = x1 * W, y1 * H
                    rp.width, rp.height = (x2 - x1) * W, (y2 - y1) * H
                    obj.rect_params = rp
                    style_box(obj, k, width=2)
                    set_label(obj, f"{self.prompt[:30]} {s:.2f}", k)
                    frame.append(obj)
            ov = Overlay(batch_meta, frame)
            ov.text(f'SAM3  "{self.prompt}"  ->  {n} found', 16, 16, size=22)
            ov.text("type a new prompt + Enter (or 0.0-1.0 = threshold)", 16, H - 40, size=14)
            ov.commit()
        torch.cuda.current_stream().synchronize()
        return True


def build(args):
    for model in ("sam3_vision_encoder", "sam3_decoder"):
        require(TRITON_REPO / model / "1" / "model.plan", "build it:  HF_TOKEN=hf_... ./docker/launch.sh -m sam3")
    if len(args.input) > 1:
        print("[note] SAM3 engines are batch-1: using the first input only")

    flow = Flow(Pipeline("lesson09-sam3"))
    # the ensemble input is fixed at 1280x720 (config.pbtxt) -> the mux must produce exactly that
    args.width, args.height = 1280, 720
    flow = flow.batch_capture(args.input[:1], **mux_kwargs(args))
    flow = flow.infer(str(CONFIG), with_triton=True)
    flow = to_rgb(flow)
    flow = flow.attach(what=Probe("sam3-overlay", SamOverlay()))
    flow = flow.attach(what="measure_fps_probe", name="fps")
    return add_output(flow, args, batch_size=1)


def prompt_console(proc, _stop_event):
    """Runs in the PARENT process: keyboard -> control file -> Triton Python steps."""
    if not sys.stdin.isatty():
        return

    def loop():
        state = read_control()
        for line in sys.stdin:
            text = line.strip()
            if not text or not proc.is_alive():
                continue
            try:
                value = float(text)
                if 0.0 <= value <= 1.0:
                    state["threshold"] = value
                    print(f"[sam3] threshold -> {value}", flush=True)
            except ValueError:
                state["prompt"] = text
                print(f"[sam3] prompt -> '{text}'  (text encoder runs once)", flush=True)
            write_control(state.get("prompt", "person"), state.get("threshold", 0.3))

    threading.Thread(target=loop, daemon=True).start()


if __name__ == "__main__":
    p = build_parser(__doc__)
    p.add_argument("--prompt", default="person", help="what to segment (free text)")
    p.add_argument("--threshold", type=float, default=0.3, help="score threshold 0..1")
    a = finalize(p.parse_args(), "09_sam3_text_prompt")
    write_control(a.prompt, a.threshold)               # BEFORE the pipeline starts
    run(build, a, on_start=prompt_console)
