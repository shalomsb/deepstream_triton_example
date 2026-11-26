"""rfdetr_preprocess — Triton Python backend: ImageNet normalisation on the GPU.

    in : images  [B, 3, 576, 576]  RGB float in 0..1
         (nvinferserver already resized the frame and multiplied by 1/255 —
          see apps/07_rfdetr_triton_ensemble/configs/infer_rfdetr_ensemble.txt)
    out: input   [B, 3, 576, 576]  (x - mean) / std, per channel

Why is this step here and not in nvinferserver? nvinferserver normalises as
    y = scale_factor * (x - channel_offsets)
with ONE scale for all channels. ImageNet needs a different std per channel,
which that formula cannot express. (Baking the normalisation into the ONNX
graph is the faster alternative — lesson 07 README, exercise 3.)
"""

import torch

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def normalize(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(MEAN, device=x.device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device, dtype=torch.float32).view(1, 3, 1, 1)
    return ((x.float() - mean) / std).contiguous()


try:
    import triton_python_backend_utils as pb_utils
    from torch.utils.dlpack import from_dlpack, to_dlpack
except ImportError:
    pb_utils = None


class TritonPythonModel:
    def initialize(self, args):
        pb_utils.Logger.log_info("rfdetr_preprocess ready (ImageNet mean/std)")

    def execute(self, requests):
        responses = []
        for request in requests:
            x = from_dlpack(pb_utils.get_input_tensor_by_name(request, "images").to_dlpack())
            y = normalize(x)
            out = pb_utils.Tensor.from_dlpack("input", to_dlpack(y))
            responses.append(pb_utils.InferenceResponse(output_tensors=[out]))
        return responses
