#!/usr/bin/env bash
# =============================================================================
#  RF-DETR Medium  .pth -> ONNX -> TensorRT    (lesson 07, Triton ensemble)
# =============================================================================
#   triton/model_repo/rfdetr/1/model.plan    the network only (raw DETR outputs)
#
#  The ensemble around it lives in git (triton/model_repo/rfdetr_*):
#    rfdetr_preprocess   (Python)  ImageNet mean/std normalisation
#    rfdetr              (TRT)     -> dets [B,300,4] cxcywh 0..1, labels [B,300,91] logits
#    rfdetr_postprocess  (Python)  sigmoid + top-300 + box decode -> det6 [B,300,6]
#
#  Input is 576x576 (RF-DETR Medium). Another size means editing the dims in
#  the four config.pbtxt files and in apps/07_*/configs — see lesson 07 README.
# =============================================================================
source "$(dirname "$0")/_common.sh"

ONNX="${MODELS}/rfdetr/rfdetr_medium.onnx"
PLAN="${REPO}/rfdetr/1/model.plan"
mkdir -p "$(dirname "${ONNX}")"

if need_build "${ONNX}"; then
    log "installing export tools (rfdetr) — only inside this throw-away container"
    pip3 install --quiet "rfdetr>=1.3" onnx onnxsim
    log "exporting RF-DETR Medium -> ONNX (dynamic batch)"
    ( cd "${WORK}" && python3 - "${ONNX}" <<'PY'
import glob, os, shutil, sys
import onnx
from rfdetr import RFDETRMedium

dst = sys.argv[1]
RFDETRMedium().export(output_dir=".", dynamic_batch=True, opset_version=17, verbose=False)
src = max(glob.glob("*.onnx"), key=os.path.getmtime)   # file name varies across rfdetr versions
g = onnx.load(src).graph
shape = lambda t: [d.dim_value or d.dim_param for d in t.type.tensor_type.shape.dim]
ins = {t.name: shape(t) for t in g.input}
outs = {t.name: shape(t) for t in g.output}
print("  inputs ", ins, "\n  outputs", outs)
assert list(ins) == ["input"] and ins["input"][1:] == [3, 576, 576], "unexpected input"
assert set(outs) == {"dets", "labels"} and outs["labels"][-1] == 91, "unexpected outputs"
shutil.move(src, dst)
PY
    )
    export FORCE=1              # a new ONNX invalidates the plan too (need_build reads it)
fi

if need_build "${PLAN}"; then
    build_plan "${ONNX}" "${PLAN}" input 3x576x576 8
fi
log "done. lesson 07 loads the ensemble 'rfdetr_ensemble'"
