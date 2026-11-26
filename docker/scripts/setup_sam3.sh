#!/usr/bin/env bash
# =============================================================================
#  SAM3 (Segment Anything 3)  HF checkpoint -> 3 ONNX -> 3 TensorRT plans   (lesson 09)
# =============================================================================
#  facebook/sam3 is a GATED model: accept the licence on huggingface.co, then
#      HF_TOKEN=hf_xxx ./docker/launch.sh -m sam3
#
#  Produces (resolution 1008x1008, SAM3's native size):
#    triton/model_repo/sam3_vision_encoder/1/model.plan    image  -> FPN features (per frame)
#    triton/model_repo/sam3_decoder/1/model.plan           features + text -> masks, boxes, scores
#    triton/model_repo/sam3_preprocess/1/text_encoder.plan text -> features (only when the prompt changes)
#    triton/model_repo/sam3_preprocess/1/tokenizer.json    CLIP BPE tokenizer
#
#  ONNX export uses jamjamjon/usls (scripts/sam3-image/export_v2.py), pinned below.
#  Ported from the sam3-deepstream-app project.
# =============================================================================
source "$(dirname "$0")/_common.sh"

USLS_COMMIT=c15ad77c1879dbf1117376d34d3022a325cd9cdc
H=1008; W=1008
VISION="${REPO}/sam3_vision_encoder/1/model.plan"
DECODER="${REPO}/sam3_decoder/1/model.plan"
TEXT="${REPO}/sam3_preprocess/1/text_encoder.plan"
TOKENIZER="${REPO}/sam3_preprocess/1/tokenizer.json"

if [[ -f "${VISION}" && -f "${DECODER}" && -f "${TEXT}" && -f "${TOKENIZER}" && "${FORCE:-0}" != "1" ]]; then
    log "up to date (FORCE=1 to rebuild)"; exit 0
fi
[[ -n "${HF_TOKEN:-}" ]] || die "HF_TOKEN is not set. facebook/sam3 is gated:
   1) accept the licence at https://huggingface.co/facebook/sam3
   2) HF_TOKEN=hf_... ./docker/launch.sh -m sam3"

S="${WORK}/sam3"; mkdir -p "${S}"; cd "${S}" || die "cannot cd ${S}"

log "downloading facebook/sam3 checkpoint"
python3 - <<'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download("facebook/sam3", local_dir="sam3_model", token=os.environ["HF_TOKEN"])
PY
TOK_SRC=$(find sam3_model -name tokenizer.json | head -1)
[[ -n "${TOK_SRC}" ]] || die "tokenizer.json not found in the facebook/sam3 snapshot"

log "fetching usls exporter @ ${USLS_COMMIT:0:7}"
rm -rf usls && git init -q usls && git -C usls fetch -q --depth 1 https://github.com/jamjamjon/usls.git "${USLS_COMMIT}" \
    && git -C usls checkout -q FETCH_HEAD
cd usls/scripts/sam3-image || die "usls checkout incomplete"
sed -i '/"onnxruntime-gpu"/d' pyproject.toml && rm -f uv.lock   # not needed for export
log "installing exporter environment (uv, isolated from the container's Python)"
pip3 install --quiet uv
uv sync --quiet

log "exporting ONNX at ${W}x${H} (vision encoder, text encoder, decoder)"
uv run export_v2.py --all --model-path "${S}/sam3_model" --image-height ${H} --image-width ${W} \
    --output-dir "${S}/onnx"
cd "${S}/onnx" || die "ONNX export produced nothing"

# Batch is fixed at 1 for SAM3 (one stream). Shapes below are the 1008x1008 feature maps.
F0="256x288x288"; F1="256x144x144"; F2="256x72x72"
mkdir -p "$(dirname "${VISION}")" "$(dirname "${DECODER}")" "$(dirname "${TEXT}")"

log "trtexec: text encoder"
trtexec --onnx=text-encoder.onnx --saveEngine="${TEXT}" --fp16 --tacticSources=+CUDNN \
    --shapes=input_ids:1x32,attention_mask:1x32 > "${WORK}/trtexec_sam3_text.log" 2>&1 \
    || { tail -20 "${WORK}/trtexec_sam3_text.log"; die "text encoder build failed"; }

log "trtexec: vision encoder (the heavy one, several minutes)"
trtexec --onnx=vision-encoder.onnx --saveEngine="${VISION}" --fp16 --tacticSources=+CUDNN \
    --shapes=images:1x3x${H}x${W} > "${WORK}/trtexec_sam3_vision.log" 2>&1 \
    || { tail -20 "${WORK}/trtexec_sam3_vision.log"; die "vision encoder build failed"; }

log "trtexec: decoder (box prompts 1..20; we use text prompts -> 1 dummy box)"
trtexec --onnx=decoder.onnx --saveEngine="${DECODER}" --fp16 --tacticSources=+CUDNN \
    --minShapes=fpn_feat_0:1x${F0},fpn_feat_1:1x${F1},fpn_feat_2:1x${F2},fpn_pos_2:1x${F2},text_features:1x32x256,text_mask:1x32,input_boxes:1x1x4,input_boxes_labels:1x1 \
    --optShapes=fpn_feat_0:1x${F0},fpn_feat_1:1x${F1},fpn_feat_2:1x${F2},fpn_pos_2:1x${F2},text_features:1x32x256,text_mask:1x32,input_boxes:1x1x4,input_boxes_labels:1x1 \
    --maxShapes=fpn_feat_0:1x${F0},fpn_feat_1:1x${F1},fpn_feat_2:1x${F2},fpn_pos_2:1x${F2},text_features:1x32x256,text_mask:1x32,input_boxes:1x20x4,input_boxes_labels:1x20 \
    > "${WORK}/trtexec_sam3_decoder.log" 2>&1 \
    || { tail -20 "${WORK}/trtexec_sam3_decoder.log"; die "decoder build failed"; }

cp "${S}/${TOK_SRC}" "${TOKENIZER}"
rm -rf "${S}"
log "SAM3 ready: ./docker/launch.sh -r apps/09_sam3_text_prompt/app.py --prompt \"person\""
