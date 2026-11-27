"""sam2_embedding_replicator — Triton Python backend (ported from ds-yolo-sam2).

The image encoder ran ONCE: pix_feat [1, 256, 64, 64].
The mask decoder wants one embedding per box:  image_embed [N, 256, 64, 64].
This tiny step repeats it N times (on the GPU, no copies to the host).

Small "glue" steps like this are normal in ensembles: they adapt one model's
output contract to the next model's input contract.
"""

import torch

try:
    import triton_python_backend_utils as pb_utils
    from torch.utils.dlpack import from_dlpack
except ImportError:
    pb_utils = None


def replicate(pix_feat: torch.Tensor, n: int) -> torch.Tensor:
    return pix_feat.repeat(max(1, n), 1, 1, 1).contiguous()


class TritonPythonModel:
    def execute(self, requests):
        responses = []
        for request in requests:
            pix = from_dlpack(pb_utils.get_input_tensor_by_name(request, "pix_feat").to_dlpack())
            n = int(from_dlpack(pb_utils.get_input_tensor_by_name(request, "num_boxes").to_dlpack()).item())
            responses.append(pb_utils.InferenceResponse(output_tensors=[
                pb_utils.Tensor.from_dlpack("image_embed", replicate(pix, n))]))
        return responses
