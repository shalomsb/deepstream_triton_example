"""sam3_postprocess — Triton Python backend (ported from sam3-deepstream-app).

    in : pred_masks      [1, 200, 288, 288]  mask logits over the WHOLE 1008x1008 image
         pred_boxes      [1, 200, 4]         x1, y1, x2, y2 normalised 0..1
         pred_logits     [1, 200]            "does this instance match the prompt?"
         presence_logits [1, 1]              "is the prompt present in the image at all?"
    out: masks  [1, K, 288, 288]   logits of the K kept instances (probe: logit > 0 == p > 0.5)
         boxes  [1, K, 4]          normalised
         scores [1, K]             sigmoid(logit) * sigmoid(presence)

SAM3's presence head is what makes text prompting robust: if "giraffe" is not
in the image, presence ~ 0 suppresses every candidate at once.

Masks are NOT resized here: 200 x 288 x 288 -> frame size happens in the
DeepStream probe, only for the K survivors, directly into the frame (lesson 09).
"""

import json
import os
from pathlib import Path

import torch

CONTROL = Path(os.environ.get("SAM3_CONTROL", "/workspace/out/sam3_control.json"))
DEFAULT_THRESHOLD = 0.3


def select(pred_masks, pred_boxes, pred_logits, presence_logits, threshold: float):
    """Pure function (testable without Triton). Inputs WITHOUT the batch dim."""
    scores = torch.sigmoid(pred_logits.float()) * torch.sigmoid(presence_logits.float().reshape(()))
    keep = scores > threshold
    if not bool(keep.any()):                      # Triton needs >= 1 row: return one zero-score row
        h, w = pred_masks.shape[-2:]
        dev = pred_masks.device
        return (torch.zeros((1, h, w), device=dev), torch.zeros((1, 4), device=dev),
                torch.zeros((1,), device=dev))
    order = torch.argsort(scores[keep], descending=True)
    return (pred_masks[keep][order].float().contiguous(),
            pred_boxes[keep][order].float().contiguous(),
            scores[keep][order].contiguous())


try:
    import triton_python_backend_utils as pb_utils
    from torch.utils.dlpack import from_dlpack
except ImportError:
    pb_utils = None


class TritonPythonModel:
    def initialize(self, args):
        self.threshold, self._mtime = DEFAULT_THRESHOLD, None

    def _refresh_threshold(self):
        try:
            mtime = CONTROL.stat().st_mtime
        except OSError:
            return
        if mtime != self._mtime:
            self._mtime = mtime
            try:
                self.threshold = float(json.loads(CONTROL.read_text()).get("threshold", self.threshold))
            except (OSError, ValueError):
                pass

    def execute(self, requests):
        self._refresh_threshold()
        responses = []
        for request in requests:
            get = lambda n: from_dlpack(pb_utils.get_input_tensor_by_name(request, n).to_dlpack())[0]  # noqa: E731
            masks, boxes, scores = select(get("pred_masks"), get("pred_boxes"),
                                          get("pred_logits"), get("presence_logits"), self.threshold)
            responses.append(pb_utils.InferenceResponse(output_tensors=[
                pb_utils.Tensor.from_dlpack("masks", masks.unsqueeze(0)),
                pb_utils.Tensor.from_dlpack("boxes", boxes.unsqueeze(0)),
                pb_utils.Tensor.from_dlpack("scores", scores.unsqueeze(0)),
            ]))
        return responses
