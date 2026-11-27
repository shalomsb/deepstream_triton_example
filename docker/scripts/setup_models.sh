#!/usr/bin/env bash
# =============================================================================
#  setup_models.sh — turn PyTorch checkpoints into DeepStream-ready models
# =============================================================================
#  Called by:  ./docker/launch.sh -m [target ...]      (runs inside the container)
#
#  targets     what it produces                                        lessons
#  -------     ----------------------------------------------------    -------
#  parsers     parsers/libnvds_det6_parser.so (C++ bbox parser)         05 06 07
#  yolo26      models/yolo26/yolo26.onnx (26x) + triton/.../yolo26 plan 05 06
#  rfdetr      triton/.../rfdetr plan (+ ensemble Python steps in git)  07
#  depth       models/depth_anything_v2/depth_anything_v2.onnx          08
#  depthpro    models/depth_pro/onnx/depth_pro.onnx (3.8 GB, opt-in)    08
#  depthpro2   models/depth_pro2/{s,b}_{384x672,480x640}/*.engine (opt-in, non-commercial licence) 08
#  sam3        triton/.../sam3_* plans  (needs HF_TOKEN, gated model)   09
#  sam2        models/sam2/{tiny,small,base_plus,large}/*.plan (opt-in) 10
#  all         parsers yolo26 rfdetr depth   (depthpro, depthpro2, sam2, sam3 are opt-in)
#
#  Every step is idempotent: existing outputs are kept. FORCE=1 rebuilds.
#  TensorRT plans are tied to YOUR GPU + TensorRT version: build them on the
#  machine that runs them (never copy model.plan between machines).
# =============================================================================
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"

TARGETS=("$@")
[[ ${#TARGETS[@]} -eq 0 ]] && TARGETS=(all)
[[ "${TARGETS[0]}" == "all" ]] && TARGETS=(parsers yolo26 rfdetr depth)

for t in "${TARGETS[@]}"; do
    case "${t}" in
        parsers) bash "${HERE}/build_parsers.sh" ;;
        yolo26)  bash "${HERE}/export_yolo26.sh" ;;
        rfdetr)  bash "${HERE}/export_rfdetr.sh" ;;
        depth)   bash "${HERE}/export_depth_anything.sh" ;;
        depthpro) bash "${HERE}/setup_depth_pro.sh" ;;
        depthpro2) bash "${HERE}/setup_depth_pro2.sh" ;;
        sam3)    bash "${HERE}/setup_sam3.sh" ;;
        sam2)    bash "${HERE}/setup_sam2.sh" ;;
        *) echo "unknown target '${t}' (parsers yolo26 rfdetr depth depthpro depthpro2 sam2 sam3 all)"; exit 1 ;;
    esac
done
echo ""
echo "Models ready. Check with:  ./docker/launch.sh -r apps/00_check_env/check_env.py"
