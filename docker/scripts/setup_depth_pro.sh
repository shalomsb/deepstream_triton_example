#!/usr/bin/env bash
# =============================================================================
#  Apple Depth Pro  (onnx-community/DepthPro-ONNX) -> DeepStream-ready ONNX   (lesson 08)
# =============================================================================
#   models/depth_pro/onnx/model.onnx        original graph   (1.4 MB)
#   models/depth_pro/onnx/model.onnx_data   FP32 weights     (3.8 GB, shared by both graphs)
#   models/depth_pro/onnx/depth_pro.onnx    our edited graph -> nvinfer builds + caches the engine
#
#  No PyTorch export here: the model is already ONNX. We EDIT it instead
#  (docker/scripts/depth_pro_onnx.py): fuse 147 LayerNorms for FP16 safety,
#  fix the input to 1536x1536, rename outputs to depth (metres) + focal_px.
#
#  Licence: Apple Sample Code License (apple-ascl) — read it on the model page
#  before redistributing: https://huggingface.co/apple/DepthPro
#  FORCE=1 to redo the surgery (the download is kept).
# =============================================================================
source "$(dirname "$0")/_common.sh"

OUT="${MODELS}/depth_pro"
ONNX="${OUT}/onnx/depth_pro.onnx"
mkdir -p "${OUT}"

if need_build "${ONNX}"; then
    log "downloading onnx-community/DepthPro-ONNX (FP32 graph + 3.8 GB weights; resumable)"
    python3 - "${OUT}" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download("onnx-community/DepthPro-ONNX", local_dir=sys.argv[1],
                  allow_patterns=["onnx/model.onnx", "onnx/model.onnx_data", "*.json", "README.md"])
PY
    log "ONNX surgery: fuse LayerNorm, fix input 1536x1536, rename outputs"
    python3 "$(dirname "$0")/depth_pro_onnx.py" "${OUT}/onnx/model.onnx" "${ONNX}"
    rm -f "${OUT}"/onnx/*.engine
fi
log "done. lesson 08:  ./docker/launch.sh -r apps/08_depth_anything/app.py --model depthpro"
