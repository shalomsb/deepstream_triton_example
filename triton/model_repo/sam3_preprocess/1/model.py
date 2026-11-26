"""sam3_preprocess — Triton Python backend (ported from sam3-deepstream-app).

    in : original_image [1, H, W, 3] uint8 RGB   (nvinferserver, tensor_order NHWC)
    out: pixel_values   [1, 3, 1008, 1008] float  squash-resized, scaled to [-1, 1]
         text_features  [1, 32, 256]  float      } the encoded PROMPT, cached:
         text_mask      [1, 32]       bool       } recomputed only when it changes
         input_boxes    [1, 1, 4] + input_boxes_labels [1, 1]   dummy (text-only prompting)

HOW THE PROMPT GETS HERE
    Triton Python models run in separate "stub" PROCESSES — they cannot see the
    DeepStream app's Python variables. The app writes a tiny JSON control file
    (default /workspace/out/sam3_control.json, override with $SAM3_CONTROL):
        {"prompt": "person", "threshold": 0.3}
    We re-read it only when its modification time changes (one stat() per frame).

WHY THE TEXT ENCODER RUNS HERE AND NOT AS AN ENSEMBLE STEP
    The prompt changes rarely; frames arrive 30 times a second. Running the text
    encoder per frame would waste ~1/3 of the work. So this step deserializes
    text_encoder.plan with the TensorRT Python API and runs it ONLY when the prompt
    changes, serving cached GPU tensors otherwise.
"""

import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).parent
TARGET_H, TARGET_W = 1008, 1008   # SAM3 native resolution
SEQ_LEN, PAD_ID = 32, 49407
CONTROL = Path(os.environ.get("SAM3_CONTROL", "/workspace/out/sam3_control.json"))


def preprocess_image(img_hwc: torch.Tensor) -> torch.Tensor:
    """[H, W, 3] uint8 -> [1, 3, 1008, 1008] float in [-1, 1]. Pure torch (testable).

    A plain (squash) resize, no letterbox: masks and boxes come back normalised
    to the whole image, so mapping them to the frame is a plain resize too.
    """
    x = img_hwc.permute(2, 0, 1).unsqueeze(0).float()
    x = F.interpolate(x, size=(TARGET_H, TARGET_W), mode="bilinear", align_corners=False)
    return (x / 127.5 - 1.0).contiguous()


def read_control(path: Path = CONTROL) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


try:
    import triton_python_backend_utils as pb_utils
    from torch.utils.dlpack import from_dlpack
except ImportError:
    pb_utils = None


class TritonPythonModel:
    def initialize(self, args):
        from tokenizers import Tokenizer
        self.log = pb_utils.Logger
        self.device = torch.device("cuda")
        self.tokenizer = Tokenizer.from_file(str(HERE / "tokenizer.json"))
        self.tokenizer.enable_padding(length=SEQ_LEN, pad_id=PAD_ID)
        self.tokenizer.enable_truncation(max_length=SEQ_LEN)
        self._mtime = None
        self.prompt = os.environ.get("SAM3_PROMPT", "person")
        self._features = self._mask = None
        self._trt_ctx = None
        # text-only prompting: the decoder still wants a box input -> one ignored dummy box
        self.boxes = torch.zeros((1, 1, 4), dtype=torch.float32, device=self.device)
        self.box_labels = torch.full((1, 1), -10, dtype=torch.int64, device=self.device)

    # ---- prompt -> text features (only on change) ---------------------------------
    def _load_text_encoder(self):
        import tensorrt as trt
        runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        engine = runtime.deserialize_cuda_engine((HERE / "text_encoder.plan").read_bytes())
        if engine is None:
            raise RuntimeError("text_encoder.plan failed to load (built with another TensorRT?)")
        self._engine = engine
        self._trt_ctx = engine.create_execution_context()

    def _encode(self, prompt: str):
        if self._trt_ctx is None:
            self._load_text_encoder()
        enc = self.tokenizer.encode(prompt)
        ids = torch.tensor([enc.ids], dtype=torch.int64, device=self.device)
        mask = torch.tensor([enc.attention_mask], dtype=torch.int64, device=self.device)
        feats = torch.empty((1, SEQ_LEN, 256), dtype=torch.float32, device=self.device)
        tmask = torch.empty((1, SEQ_LEN), dtype=torch.bool, device=self.device)
        ctx = self._trt_ctx
        for name, t in (("input_ids", ids), ("attention_mask", mask)):
            ctx.set_input_shape(name, tuple(t.shape))
            ctx.set_tensor_address(name, t.data_ptr())
        ctx.set_tensor_address("text_features", feats.data_ptr())
        ctx.set_tensor_address("text_mask", tmask.data_ptr())
        stream = torch.cuda.current_stream()
        if not ctx.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("text encoder execution failed")
        stream.synchronize()
        self._features, self._mask, self.prompt = feats, tmask, prompt
        self.log.log_info(f"sam3: prompt is now '{prompt}'")

    def _refresh_prompt(self):
        try:
            mtime = CONTROL.stat().st_mtime
        except OSError:
            mtime = None
        if mtime != self._mtime:
            self._mtime = mtime
            prompt = read_control().get("prompt") or self.prompt
            if prompt != self.prompt or self._features is None:
                self._encode(prompt)
        if self._features is None:
            self._encode(self.prompt)

    # ---- per frame ----------------------------------------------------------------
    def execute(self, requests):
        self._refresh_prompt()
        responses = []
        for request in requests:
            img = from_dlpack(pb_utils.get_input_tensor_by_name(request, "original_image").to_dlpack())
            img = img.to(self.device)[0]                        # [H, W, 3] (batch is 1)
            outs = [
                pb_utils.Tensor.from_dlpack("pixel_values", preprocess_image(img)),
                pb_utils.Tensor.from_dlpack("text_features", self._features),
                pb_utils.Tensor.from_dlpack("text_mask", self._mask),
                pb_utils.Tensor.from_dlpack("input_boxes", self.boxes),
                pb_utils.Tensor.from_dlpack("input_boxes_labels", self.box_labels),
            ]
            responses.append(pb_utils.InferenceResponse(output_tensors=outs))
        return responses
