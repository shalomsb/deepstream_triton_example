#!/usr/bin/env bash
# =============================================================================
#  setup_models.sh — turn PyTorch checkpoints into DeepStream-ready models
# =============================================================================
#  Called by:  ./docker/launch.sh -m [target ...]      (runs inside the container)
#
#  targets     what it produces                                        lessons
#  -------     ----------------------------------------------------    -------
#  parsers     parsers/libnvds_det6_parser.so (C++ bbox parser)         05 06 07
#  yolo26      models/yolo26/yolo26s.onnx + triton/.../yolo26 plan      05 06
#  rfdetr      triton/.../rfdetr plan (+ ensemble Python steps in git)  07
#  depth       models/depth_anything_v2/depth_anything_v2.onnx          08
#  sam3        triton/.../sam3_* plans  (needs HF_TOKEN, gated model)   09
#  all         parsers yolo26 rfdetr depth   (sam3 is opt-in: big + gated)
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
        sam3)    bash "${HERE}/setup_sam3.sh" ;;
        *) echo "unknown target '${t}' (parsers yolo26 rfdetr depth sam3 all)"; exit 1 ;;
    esac
done
echo ""
echo "Models ready. Check with:  ./docker/launch.sh -r apps/00_check_env/check_env.py"
