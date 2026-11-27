#!/usr/bin/env bash
# =============================================================================
#  Depth Pro 2 (S and B)  ONNX -> TensorRT, every size and resolution     (lesson 08)
# =============================================================================
#  Source: christianengel/DepthPro2-focal-ONNX "auto" graphs (unofficial export of
#  Apple's Depth Pro 2 + its focal-length network; https://github.com/protortyp/depthpro2-onnx).
#  Photo in -> depth in METRES + estimated focal length out. No calibration needed.
#
#   models/depth_pro2/<size>_<HxW>/auto_fp16.onnx      downloaded graph
#   models/depth_pro2/<size>_<HxW>/depth_pro2.onnx     after output surgery (depth_pro_onnx.py --version 2)
#   models/depth_pro2/<size>_<HxW>/depth_pro2.engine   trtexec --stronglyTyped  (nvinfer loads it)
#
#   DEPTH_PRO2_SIZES="s b"               (default: both)
#   DEPTH_PRO2_RES="384x672 480x640"     (default: both; 384x672 ~ 16:9, 480x640 = 4:3)
#   FORCE=1                              rebuild
#
#  WHY trtexec AND NOT nvinfer? These graphs need --stronglyTyped: the exporter
#  keeps the first attention block in FP32 (its logits overflow FP16). Plain
#  --fp16, which is what nvinfer's own engine builder does, returns all-NaN depth.
#  So we build the engine here and give nvinfer only `model-engine-file`.
#
#  LICENCE: the weights are under the Apple Machine Learning Research Model
#  License — NON-COMMERCIAL RESEARCH USE ONLY. Read it before you use them:
#  https://huggingface.co/christianengel/DepthPro2-focal-ONNX/blob/main/LICENSE
# =============================================================================
source "$(dirname "$0")/_common.sh"

REPO_ID="christianengel/DepthPro2-focal-ONNX"
SIZES="${DEPTH_PRO2_SIZES:-s b}"
RESOLUTIONS="${DEPTH_PRO2_RES:-384x672 480x640}"

echo -e "\033[1;33m"
echo "  Depth Pro 2 weights: Apple ML Research Model License — non-commercial research use only."
echo -e "\033[0m"

for size in ${SIZES}; do
    [[ "${size}" =~ ^[sb]$ ]] || die "DEPTH_PRO2_SIZES: use s and/or b (got '${size}')"
    for res in ${RESOLUTIONS}; do
        case "${res}" in
            384x672) remote="onnx/384x672/auto_${size}_fp16.onnx" ;;
            480x640) remote="onnx/auto_${size}_fp16.onnx" ;;
            *) die "DEPTH_PRO2_RES: use 384x672 and/or 480x640 (got '${res}')" ;;
        esac
        dir="${MODELS}/depth_pro2/${size}_${res}"
        engine="${dir}/depth_pro2.engine"
        need_build "${engine}" || continue
        mkdir -p "${dir}"

        log "[${size} ${res}] download ${remote}"
        python3 - "${REPO_ID}" "${remote}" "${dir}/auto_fp16.onnx" <<'PY'
import shutil, sys
from huggingface_hub import hf_hub_download
repo, remote, dst = sys.argv[1:4]
shutil.copy(hf_hub_download(repo, remote), dst)
PY
        log "[${size} ${res}] output surgery -> depth [1,1,H,W] + focal_px [1,1]"
        python3 "$(dirname "$0")/depth_pro_onnx.py" "${dir}/auto_fp16.onnx" "${dir}/depth_pro2.onnx" --version 2

        log "[${size} ${res}] trtexec --stronglyTyped (a few minutes)"
        trtexec --onnx="${dir}/depth_pro2.onnx" --saveEngine="${engine}" --stronglyTyped \
            --memPoolSize=workspace:2048M --builderOptimizationLevel=3 --skipInference \
            > "${WORK}/trtexec_depth_pro2_${size}_${res}.log" 2>&1 \
            || { tail -20 "${WORK}/trtexec_depth_pro2_${size}_${res}.log"; die "engine build failed"; }
        log "[${size} ${res}] built ${engine#"${ROOT}/"} ($(du -h "${engine}" | cut -f1))"
    done
done
log "done. test one:  python3 apps/08_depth_anything/test_depth_model.py --model depthpro2 --size s --res 384x672"
log "      run it:    ./docker/launch.sh -r apps/08_depth_anything/app.py --model depthpro2 --size s"
