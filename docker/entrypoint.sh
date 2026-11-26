#!/usr/bin/env bash
# =============================================================================
#  entrypoint.sh — runs INSIDE the container (launch.sh calls it for you)
# =============================================================================
#   -d                      bash shell
#   -r <app.py> [args ...]  run a lesson app (path relative to /workspace)
#   -m [target ...]         prepare models (see docker/scripts/setup_models.sh)
#   -s [model ...]          standalone Triton server on /workspace/triton/model_repo
# =============================================================================
set -euo pipefail

ACTION="${1:--d}"
shift || true
cd /workspace

case "${ACTION}" in
    -d)
        echo "DeepStream Academy dev shell  (repo mounted at /workspace)"
        echo "  run a lesson:   python3 apps/01_hello_video/app.py"
        echo "  check setup:    python3 apps/00_check_env/check_env.py"
        exec /bin/bash
        ;;
    -r)
        [[ $# -lt 1 ]] && { echo "error: -r needs a script, e.g. -r apps/01_hello_video/app.py"; exit 1; }
        exec python3 "$@"
        ;;
    -m)
        # Scripts are read from the bind mount -> edit them on the host, no rebuild.
        exec bash /workspace/docker/scripts/setup_models.sh "$@"
        ;;
    -s)
        # Standalone Triton: the SAME model_repo the DeepStream apps load in-process.
        # Useful to debug a model with curl / perf_analyzer before wiring it into
        # a pipeline. Explicit mode loads only what you ask for (models without a
        # built model.plan would otherwise fail the whole server).
        LOAD=()
        if [[ $# -eq 0 ]]; then
            echo "usage: -s <model> [model ...]   e.g. -s yolo26 rfdetr_ensemble"
            echo "available models:"; ls /workspace/triton/model_repo
            exit 1
        fi
        for m in "$@"; do LOAD+=(--load-model="${m}"); done
        exec tritonserver \
            --model-repository=/workspace/triton/model_repo \
            --model-control-mode=explicit "${LOAD[@]}" \
            --http-port=8000 --grpc-port=8001 --metrics-port=8002
        ;;
    *)
        echo "unknown action '${ACTION}' (use -d, -r, -m or -s)"; exit 1
        ;;
esac
