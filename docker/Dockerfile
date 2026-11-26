# =============================================================================
#  DeepStream + Triton Academy — development image
# =============================================================================
#  One image for every lesson. It adds only what the lessons need on top of
#  NVIDIA's official DeepStream + Triton image:
#
#    base image ── DeepStream SDK + Triton Inference Server + TensorRT + CUDA
#       + build tools   (compile the C++ bbox parser in parsers/)
#       + codecs        (NVIDIA's user_additional_install.sh)
#       + PyTorch       (Triton Python backends + GPU pixel probes, zero-copy DLPack)
#       + small pip set (docker/requirements.txt)
#
#  pyservicemaker ships *inside* the base image (system Python 3.12), so we do
#  NOT create a virtualenv: one interpreter means pyservicemaker, the Triton
#  Python backend and our scripts all see the same packages.
#
#  Build it with:   ./docker/launch.sh -b             (DeepStream 9.1, default)
#                   DS_VERSION=9.2 ./docker/launch.sh -b
# =============================================================================

ARG BASE_IMAGE=nvcr.io/nvidia/deepstream:9.1-triton-multiarch
FROM ${BASE_IMAGE}

# Ubuntu 24.04 marks the system Python as "externally managed" (PEP 668).
# Inside a throw-away container that protection only gets in the way.
ENV DEBIAN_FRONTEND=noninteractive \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_ROOT_USER_ACTION=ignore \
    PYTHONUNBUFFERED=1

# -----------------------------------------------------------------------------
# 1) OS tools
#    build-essential -> compile parsers/*.cpp against the DeepStream headers
#    git/wget/curl   -> model downloads in docker/scripts/
#    graphviz        -> render GStreamer .dot pipeline graphs (docs/troubleshooting.md)
# -----------------------------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential git wget curl unzip graphviz && \
    rm -rf /var/lib/apt/lists/*

# -----------------------------------------------------------------------------
# 2) NVIDIA's optional installers (shipped inside the base image)
#    user_additional_install.sh -> software codecs (libav, x264, ...)
#    update_rtpmanager.sh       -> patched rtpmanager (RTSP EOS handling, DS 9.1)
#    Neither is needed for the NVDEC/NVENC paths the lessons use, so a failure
#    here is reported but does not stop the build.
# -----------------------------------------------------------------------------
RUN DS=/opt/nvidia/deepstream/deepstream && \
    ( bash ${DS}/user_additional_install.sh || echo "WARNING: user_additional_install.sh failed (software codecs missing)" ) && \
    if [ -f ${DS}/update_rtpmanager.sh ]; then \
        ( apt-get update && bash ${DS}/update_rtpmanager.sh ) || echo "WARNING: update_rtpmanager.sh failed"; \
    fi && \
    rm -rf /var/lib/apt/lists/*

# -----------------------------------------------------------------------------
# 3) pyservicemaker — preinstalled in DS 9.x; install the bundled wheel only if
#    a stripped image does not have it.
# -----------------------------------------------------------------------------
RUN python3 -c "import pyservicemaker" 2>/dev/null || \
    pip3 install /opt/nvidia/deepstream/deepstream/service-maker/python/pyservicemaker*.whl pyyaml

# -----------------------------------------------------------------------------
# 4) PyTorch built for CUDA 13.2 (matches DS 9.1 / 9.2). x86_64 and aarch64
#    wheels both exist on this index. Big layer -> keep it above requirements.txt
#    so editing requirements does not re-download torch.
#    Jetson: if these wheels do not run on your JetPack, rebuild with
#      TORCH_INDEX_URL=<jetson-ai-lab index for your JetPack> ./docker/launch.sh -b
# -----------------------------------------------------------------------------
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu132
RUN pip3 install torch torchvision --index-url ${TORCH_INDEX_URL}

# -----------------------------------------------------------------------------
# 5) Lesson dependencies (small, changes most often -> last)
# -----------------------------------------------------------------------------
COPY docker/requirements.txt /opt/academy/requirements.txt
RUN pip3 install -r /opt/academy/requirements.txt

# -----------------------------------------------------------------------------
# 6) Entrypoint. Everything else (apps/, docker/scripts/, models/, triton/) is
#    bind-mounted at /workspace by launch.sh, so edits on the host are live —
#    no rebuild needed when you change code, configs or scripts.
# -----------------------------------------------------------------------------
COPY docker/entrypoint.sh /opt/academy/entrypoint.sh
RUN chmod +x /opt/academy/entrypoint.sh

# Remember which base this image was built from (printed by apps/00_check_env).
ARG BASE_IMAGE
ENV ACADEMY_BASE_IMAGE=${BASE_IMAGE}

WORKDIR /workspace
ENTRYPOINT ["/opt/academy/entrypoint.sh"]
CMD ["-d"]
