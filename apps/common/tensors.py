"""pyservicemaker Tensor <-> torch, zero-copy.

pyservicemaker.Tensor implements the DLPack protocol (__dlpack__ /
__dlpack_device__), so torch.from_dlpack() wraps the SAME memory — no copy.

Where tensors come from:
  * model outputs:  frame_meta.tensor_items -> .as_tensor_output().get_layers()
      - needs `output-tensor-meta: 1` (nvinfer) / `output_tensor_meta: true` (nvinferserver)
      - returns the GPU buffer when DeepStream has one, else the host buffer
      - dtypes: FP32/FP16/INT8/INT32/INT64 only -> make models output float, not uint8/bool
  * pixels:         buffer.extract(batch_id) inside a BufferOperator probe
      - only for RGB NVMM surfaces (see flow_ext.to_rgb)
      - HWC uint8, row stride = surface pitch (may be wider than W*3)

Rules that keep you out of trouble:
  1. Never keep these tensors after the probe returns: the buffer goes downstream
     and its memory is recycled. Copy (.clone()) anything you want to keep.
  2. DeepStream and torch use different CUDA streams. After writing pixels with
     torch, call torch.cuda.current_stream().synchronize() before returning, so
     the next element (OSD, encoder) sees finished pixels.
"""

import torch


def to_torch(t) -> torch.Tensor:
    """Wrap a pyservicemaker Tensor as a torch.Tensor (zero-copy)."""
    return torch.from_dlpack(t)


def output_layers(frame_meta, unique_id: int | None = None) -> dict[str, torch.Tensor] | None:
    """Return {layer_name: torch.Tensor} for the first tensor meta of a frame.

    unique_id selects one inference element when several attach tensor meta
    (matches gie-unique-id / unique_id in the inference config).
    """
    for user_meta in frame_meta.tensor_items:          # UserMetadata items
        tout = user_meta.as_tensor_output()            # -> TensorOutputUserMetadata
        if unique_id is not None and getattr(tout, "unique_id", unique_id) != unique_id:
            continue
        return {name: to_torch(t) for name, t in tout.get_layers().items()}
    return None
