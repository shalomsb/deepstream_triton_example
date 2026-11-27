"""sam2_preprocess — Triton Python backend (ported from ds-yolo-sam2).

    in : original_image [3, H, W] uint8 RGB     the frame (nvinferserver, scale 1.0, NCHW)
         input_box      [256, 6] float          filled by parsers/nvdsinferserver_sam2_boxes.cpp:
                                                (x1, y1, x2, y2, object_id, class_id) in frame pixels, -1 = empty
    out: image_1024     [1, 3, 1024, 1024]      squash-resized, ImageNet-normalised  -> image encoder
         point_coords   [N, 2, 2]               each box as 2 corner points in 1024-space
         point_labels   [N, 2]                  2 = top-left corner, 3 = bottom-right corner (SAM's box encoding)
         num_boxes      [1]                     N (>= 1: a dummy box when the frame has none)
         object_ids     [N, 1]                  tracker ids (-1 for the dummy) -> lets the probe colour per track
"""

import torch
import torch.nn.functional as F

TARGET = 1024
MAX_OBJS = 64                       # the TensorRT decoder profile goes up to 64 boxes
MEAN = (123.675, 116.28, 103.53)    # SAM2 / ImageNet, in 0..255 units
STD = (58.395, 57.12, 57.375)


def preprocess_image(img_chw: torch.Tensor) -> torch.Tensor:
    """[3, H, W] uint8 -> [1, 3, 1024, 1024] float (plain resize, like SAM2 itself)."""
    x = F.interpolate(img_chw[None].float(), size=(TARGET, TARGET), mode="bilinear", align_corners=False)
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return ((x - mean) / std).contiguous()


def boxes_to_prompts(boxes: torch.Tensor, height: int, width: int):
    """[256, 6] packed boxes -> SAM2 box prompts in 1024x1024 space (pure torch, testable)."""
    valid = (boxes[:, 0] >= 0) & (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    b = boxes[valid][:MAX_OBJS]
    dev = boxes.device
    if b.shape[0] == 0:                                   # Triton needs N >= 1: one ignored dummy box
        coords = torch.tensor([[[0.0, 0.0], [1.0, 1.0]]], device=dev)
        ids = torch.full((1, 1), -1.0, device=dev)
    else:
        scale = torch.tensor([TARGET / width, TARGET / height], device=dev)
        coords = torch.stack([b[:, 0:2] * scale, b[:, 2:4] * scale], dim=1)    # [N, 2, 2]
        ids = b[:, 4:5]
    labels = torch.tensor([2.0, 3.0], device=dev).repeat(coords.shape[0], 1)  # [N, 2]
    num = torch.tensor([coords.shape[0]], dtype=torch.int32, device=dev)
    return coords.contiguous(), labels.contiguous(), num, ids.contiguous()


try:
    import triton_python_backend_utils as pb_utils
    from torch.utils.dlpack import from_dlpack
except ImportError:
    pb_utils = None


class TritonPythonModel:
    def initialize(self, args):
        self.device = torch.device("cuda")

    def execute(self, requests):
        responses = []
        for request in requests:
            img = from_dlpack(pb_utils.get_input_tensor_by_name(request, "original_image").to_dlpack()).to(self.device)
            boxes = from_dlpack(pb_utils.get_input_tensor_by_name(request, "input_box").to_dlpack()).to(self.device)
            img = img.reshape(3, img.shape[-2], img.shape[-1])          # tolerate a leading batch dim
            coords, labels, num, ids = boxes_to_prompts(boxes.reshape(-1, 6).float(), img.shape[1], img.shape[2])
            responses.append(pb_utils.InferenceResponse(output_tensors=[
                pb_utils.Tensor.from_dlpack("image_1024", preprocess_image(img)),
                pb_utils.Tensor.from_dlpack("point_coords", coords),
                pb_utils.Tensor.from_dlpack("point_labels", labels),
                pb_utils.Tensor.from_dlpack("num_boxes", num),
                pb_utils.Tensor.from_dlpack("object_ids", ids),
            ]))
        return responses
