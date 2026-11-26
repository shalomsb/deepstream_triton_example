#!/usr/bin/env bash
# =============================================================================
#  YOLO26  .pt -> ONNX -> TensorRT            (lessons 05 and 06)
# =============================================================================
#   models/yolo26/yolo26<size>.onnx      nvinfer builds + caches its own engine from this
#   models/yolo26/labels.txt             80 COCO names, in the model's class order
#   triton/model_repo/yolo26/1/model.plan    Triton serves this (lesson 06)
#
#   YOLO26_SIZE=n|s|m|l|x   (default s)    FORCE=1 to rebuild
#
#  THE ONE FLAG THAT MATTERS: nms=False
#   YOLO26 has two heads. Ultralytics >= 8.4 exports the "one-to-many" head by
#   default (nms=None -> raw [B,84,8400], needs NMS). nms=False selects the
#   NMS-free "one-to-one" head: [B,300,6] = (x1,y1,x2,y2,score,class) — exactly
#   the det6 contract our parser reads. The script verifies the shape.
# =============================================================================
source "$(dirname "$0")/_common.sh"

SIZE="${YOLO26_SIZE:-s}"
[[ "${SIZE}" =~ ^[nsmlx]$ ]] || die "YOLO26_SIZE must be one of n s m l x (got '${SIZE}')"
NAME="yolo26${SIZE}"
OUT="${MODELS}/yolo26"
ONNX="${OUT}/${NAME}.onnx"
PLAN="${REPO}/yolo26/1/model.plan"
mkdir -p "${OUT}"

if need_build "${ONNX}"; then
    log "installing export tools (ultralytics) — only inside this throw-away container"
    pip3 install --quiet "ultralytics>=8.4" onnx onnxslim
    log "exporting ${NAME}.pt -> ONNX (dynamic batch, 640x640, NMS-free head)"
    ( cd "${WORK}" && python3 - "${NAME}" "${ONNX}" "${OUT}/labels.txt" <<'PY'
import shutil, sys
import onnx
from ultralytics import YOLO

name, dst, labels_txt = sys.argv[1:4]
model = YOLO(f"{name}.pt")                      # downloads the checkpoint on first use
path = model.export(format="onnx", imgsz=640, dynamic=True, opset=17,
                    simplify=True, nms=False)   # nms=False -> one-to-one head, [B,300,6]

out = onnx.load(path).graph.output[0]
dims = [d.dim_value or d.dim_param for d in out.type.tensor_type.shape.dim]
if dims[1:] != [300, 6]:
    sys.exit(f"unexpected output {out.name}{dims}; expected [batch,300,6]. "
             "Did the Ultralytics export API change? Check the nms/end2end export args.")
print(f"  output {out.name} {dims}  OK (det6 contract)")
shutil.move(path, dst)
with open(labels_txt, "w") as f:                # nvinfer labelfile: one name per line
    f.write("\n".join(model.names[i] for i in range(len(model.names))) + "\n")
PY
    )
    rm -f "${OUT}"/*.engine     # engines built from an older ONNX are now stale
    export FORCE=1              # a new ONNX invalidates the Triton plan too (need_build reads it)
fi

if need_build "${PLAN}"; then
    build_plan "${ONNX}" "${PLAN}" images 3x640x640 8
fi
log "done. lesson 05 uses ${ONNX#"${ROOT}/"}, lesson 06 uses ${PLAN#"${ROOT}/"}"
