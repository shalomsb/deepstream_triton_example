"""rfdetr_postprocess — Triton Python backend: raw RF-DETR outputs -> det6.

    in : dets    [B, 300, 4]   boxes as (cx, cy, w, h), normalised 0..1
         labels  [B, 300, 91]  class LOGITS (COCO-91 ids, sigmoid-based, not softmax)
    out: det6    [B, 300, 6]   (x1, y1, x2, y2, score, class) in network pixels

The algorithm is RF-DETR's own PostProcess: sigmoid over every (query, class)
pair, keep the global top-300, so one query MAY yield two classes.

Everything stays on the GPU: Triton hands us its buffer via DLPack, torch
computes in place, and we hand the result back via DLPack. Zero copies.
(On Jetson the Python backend only receives CPU tensors; the same code runs
on CPU there — torch follows the tensor's device.)
"""

import torch

NET_SIZE = 576        # RF-DETR Medium input; boxes come back normalised to this canvas
NUM_SELECT = 300


def decode(dets: torch.Tensor, logits: torch.Tensor, net_size: int = NET_SIZE,
           num_select: int = NUM_SELECT) -> torch.Tensor:
    """Pure function (testable without Triton): RF-DETR raw outputs -> det6."""
    b, q, c = logits.shape
    prob = logits.float().sigmoid().view(b, q * c)
    scores, idx = torch.topk(prob, num_select, dim=1)          # [B, K]
    query = torch.div(idx, c, rounding_mode="floor")             # which query
    label = idx % c                                              # which class

    cx, cy, w, h = dets.float().unbind(-1)                       # [B, Q] each
    xyxy = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1) * net_size
    xyxy = torch.gather(xyxy, 1, query.unsqueeze(-1).expand(-1, -1, 4))

    return torch.cat([xyxy, scores.unsqueeze(-1), label.unsqueeze(-1).float()], dim=-1).contiguous()


try:
    import triton_python_backend_utils as pb_utils
    from torch.utils.dlpack import from_dlpack, to_dlpack
except ImportError:   # imported by a unit test outside Triton
    pb_utils = None


class TritonPythonModel:
    def initialize(self, args):
        pb_utils.Logger.log_info("rfdetr_postprocess ready (sigmoid + top-300 -> det6)")

    def execute(self, requests):
        responses = []
        for request in requests:                                   # one request = one batch
            dets = from_dlpack(pb_utils.get_input_tensor_by_name(request, "dets").to_dlpack())
            logits = from_dlpack(pb_utils.get_input_tensor_by_name(request, "labels").to_dlpack())
            det6 = decode(dets, logits)
            out = pb_utils.Tensor.from_dlpack("det6", to_dlpack(det6))
            responses.append(pb_utils.InferenceResponse(output_tensors=[out]))
        return responses
