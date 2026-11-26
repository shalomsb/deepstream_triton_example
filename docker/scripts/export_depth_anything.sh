#!/usr/bin/env bash
# =============================================================================
#  Depth Anything V2 (Small)  Hugging Face -> ONNX        (lesson 08)
# =============================================================================
#   models/depth_anything_v2/depth_anything_v2.onnx    nvinfer builds + caches the engine
#   models/depth_anything_v2/variant.txt               relative | indoor | outdoor
#
#   DEPTH_VARIANT=relative (default) | indoor (0..20 m) | outdoor (0..80 m)
#   DEPTH_SIZE=518x924 (default, ~16:9) | 392x700 (faster, Jetson)   multiples of 14
#   FORCE=1 to re-export (e.g. after changing the variant)
# =============================================================================
source "$(dirname "$0")/_common.sh"

VARIANT="${DEPTH_VARIANT:-relative}"
SIZE="${DEPTH_SIZE:-518x924}"
OUT="${MODELS}/depth_anything_v2"
ONNX="${OUT}/depth_anything_v2.onnx"
mkdir -p "${OUT}"

if need_build "${ONNX}"; then
    log "installing export tools (transformers) — only inside this throw-away container"
    pip3 install --quiet "transformers>=4.45" onnx
    log "exporting Depth Anything V2 Small (${VARIANT}) at ${SIZE}"
    ( cd "${WORK}" && python3 "$(dirname "$0")/export_depth_anything.py" "${ONNX}" \
          --variant "${VARIANT}" --size "${SIZE}" )
    echo "${VARIANT} ${SIZE}" > "${OUT}/variant.txt"
    rm -f "${OUT}"/*.engine
fi
log "done. lesson 08 reads ${ONNX#"${ROOT}/"} ($(cat "${OUT}/variant.txt"))"
