#!/usr/bin/env bash
# =============================================================================
#  launch.sh — the single front door of the academy (runs on the HOST)
# =============================================================================
#
#   ./docker/launch.sh -b                       build the Docker image
#   ./docker/launch.sh -m [target ...]          prepare models: .pt -> ONNX -> engine
#                                               targets: all parsers yolo26 rfdetr depth depthpro depthpro2 sam2 sam3
#   ./docker/launch.sh -r <app.py> [args ...]   run a lesson app
#   ./docker/launch.sh -d                       interactive dev shell in the container
#   ./docker/launch.sh -s [model ...]           standalone Triton server (HTTP 8000 / gRPC 8001)
#
#  Environment knobs:
#   DS_VERSION=9.1|9.2   DeepStream release (default 9.1)
#   BASE_IMAGE=...       override the base image completely
#   HF_TOKEN=...         Hugging Face token (lesson 09 / SAM3 is a gated model)
#   YOLO26_SIZE=n|s|m|l|x  DEPTH_VARIANT=...  DEPTH_SIZE=HxW  FORCE=1   see docker/scripts/
#
#  The repo is bind-mounted at /workspace, so everything you edit on the host
#  (apps, configs, scripts, models) is live inside the container.
# =============================================================================
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."   # always run from the repo root

DS_VERSION="${DS_VERSION:-9.1}"
case "${DS_VERSION}" in
    9.1) DEFAULT_BASE="nvcr.io/nvidia/deepstream:9.1-triton-multiarch" ;;
    9.2) DEFAULT_BASE="ghcr.io/nvidia/deepstream:9.2-triton-multiarch" ;;  # 9.2+ images live on GHCR
    *)   echo "Unsupported DS_VERSION='${DS_VERSION}' (use 9.1 or 9.2, or set BASE_IMAGE)"; exit 1 ;;
esac
BASE_IMAGE="${BASE_IMAGE:-${DEFAULT_BASE}}"
IMAGE="ds-academy:ds${DS_VERSION}"

usage() {
    sed -n '3,20p' "$0" | sed 's/^# \{0,1\}//'
}

ACTION="${1:-}"
[[ -z "${ACTION}" ]] && { usage; exit 1; }
shift

# -----------------------------------------------------------------------------
# docker run with everything a DeepStream dev box needs.
#   --runtime=nvidia      GPU access (required on Jetson; --gpus is extra on x86)
#   --net=host            RTSP out (8554), Triton ports, no port mapping hassle
#   --ipc=host / shm      Triton Python backend talks to its stubs via shared memory
#   --privileged + /dev   USB cameras (lesson 02)
#   X11 socket + DISPLAY  on-screen rendering (falls back to headless when unset)
# -----------------------------------------------------------------------------
run_container() {
    local name="$1"; shift
    local tty=(-i); [[ -t 0 && -t 1 ]] && tty=(-it)
    local gpu=(--runtime=nvidia)
    [[ "$(uname -m)" == "x86_64" ]] && gpu+=(--gpus all)
    mkdir -p out/graphs   # pipeline graphs (.dot) land here — see docs/troubleshooting.md

    docker run --rm "${tty[@]}" --name "${name}" \
        "${gpu[@]}" \
        --net=host --ipc=host --shm-size=4g --privileged \
        -e DISPLAY="${DISPLAY:-}" \
        -e GST_DEBUG_DUMP_DOT_DIR=/workspace/out/graphs \
        -e HF_TOKEN="${HF_TOKEN:-}" \
        -e YOLO26_SIZE="${YOLO26_SIZE:-}" \
        -e DEPTH_VARIANT="${DEPTH_VARIANT:-}" \
        -e DEPTH_SIZE="${DEPTH_SIZE:-}" \
        -e DEPTH_PRO2_SIZES="${DEPTH_PRO2_SIZES:-}" \
        -e DEPTH_PRO2_RES="${DEPTH_PRO2_RES:-}" \
        -e SAM2_SIZES="${SAM2_SIZES:-}" \
        -e FORCE="${FORCE:-}" \
        -v /tmp/.X11-unix:/tmp/.X11-unix \
        -v /dev:/dev \
        -v "$(pwd)":/workspace \
        -w /workspace \
        "${IMAGE}" "$@"
}

ensure_image() {
    if ! docker image inspect "${IMAGE}" >/dev/null 2>&1; then
        echo "Image ${IMAGE} not found. Build it first:  ./docker/launch.sh -b"
        exit 1
    fi
}

allow_x11() {
    # Let the container draw on the host display. Never fail the launch on it:
    # headless machines and SSH sessions simply run without a window.
    if [[ -n "${DISPLAY:-}" ]] && command -v xhost >/dev/null 2>&1; then
        xhost +local:root >/dev/null 2>&1 || true
    fi
}

case "${ACTION}" in
    -b)
        echo ">> Building ${IMAGE} from ${BASE_IMAGE}"
        time docker build -f docker/Dockerfile -t "${IMAGE}" \
            --build-arg BASE_IMAGE="${BASE_IMAGE}" \
            ${TORCH_INDEX_URL:+--build-arg TORCH_INDEX_URL=${TORCH_INDEX_URL}} .
        echo ""
        echo ">> Done. Next steps:"
        echo "     ./docker/launch.sh -r apps/00_check_env/check_env.py"
        echo "     ./docker/launch.sh -m all"
        ;;
    -m)
        ensure_image
        run_container ds-academy-models -m "$@"
        ;;
    -r)
        [[ $# -lt 1 ]] && { echo "usage: ./docker/launch.sh -r apps/<lesson>/app.py [args]"; exit 1; }
        ensure_image; allow_x11
        run_container ds-academy-run -r "$@"
        ;;
    -d)
        ensure_image; allow_x11
        run_container ds-academy-dev -d
        ;;
    -s)
        ensure_image
        run_container ds-academy-triton -s "$@"
        ;;
    -h|--help)
        usage
        ;;
    *)
        echo "Unknown action '${ACTION}'"; usage; exit 1
        ;;
esac
