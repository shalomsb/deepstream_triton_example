# shellcheck shell=bash
# shellcheck disable=SC2034  # ROOT/MODELS/REPO/WORK are used by the scripts that source this file
# Shared helpers for docker/scripts/*.sh  (sourced, not executed)
#
#   ROOT / MODELS / REPO      where things go
#   log / die                 readable output
#   need_build <file>         false if the file exists (unless FORCE=1)
#   build_plan ...            ONNX -> TensorRT plan with a dynamic batch profile

set -euo pipefail

ROOT=/workspace
MODELS="${ROOT}/models"            # ONNX for nvinfer (+ the engines nvinfer caches next to them)
REPO="${ROOT}/triton/model_repo"   # Triton model repository (model.plan files)
WORK=/tmp/academy-export           # scratch space inside the throw-away container
export PATH="/usr/src/tensorrt/bin:${PATH}"   # trtexec lives here in DeepStream images
mkdir -p "${MODELS}" "${WORK}"

log() { echo -e "\033[1;36m[$(basename "${0%.sh}")]\033[0m $*"; }
die() { echo -e "\033[1;31m[$(basename "${0%.sh}")] ERROR:\033[0m $*" >&2; exit 1; }

# need_build FILE -> returns 0 ("yes, build it") when FILE is missing or FORCE=1
need_build() {
    if [[ -f "$1" && "${FORCE:-0}" != "1" ]]; then
        log "up to date: ${1#"${ROOT}/"}   (FORCE=1 to rebuild)"
        return 1
    fi
    return 0
}

# build_plan ONNX PLAN INPUT_NAME CHW [MAX_BATCH] [extra trtexec args...]
#   A TensorRT engine is compiled for ONE GPU model + ONE TensorRT version.
#   The optimization profile below lets the same plan serve batch 1..MAX_BATCH.
build_plan() {
    local onnx="$1" plan="$2" input="$3" chw="$4" max="${5:-8}"
    shift 5 || shift $#
    local opt=$(( max < 4 ? max : 4 ))
    mkdir -p "$(dirname "${plan}")"
    log "trtexec: ${onnx##*/} -> ${plan#"${ROOT}/"}  (FP16, batch 1..${max})"
    trtexec --onnx="${onnx}" --saveEngine="${plan}" --fp16 \
        --minShapes="${input}:1x${chw}" \
        --optShapes="${input}:${opt}x${chw}" \
        --maxShapes="${input}:${max}x${chw}" \
        "$@" > "${WORK}/trtexec_$(basename "$(dirname "$(dirname "${plan}")")").log" 2>&1 \
        || { tail -30 "${WORK}"/trtexec_*.log; die "trtexec failed (full log in ${WORK})"; }
    log "built ${plan#"${ROOT}/"} ($(du -h "${plan}" | cut -f1))"
}
