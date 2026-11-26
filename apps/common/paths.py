"""Well-known paths, in one place.

Inside the container the repo is mounted at /workspace (see docker/launch.sh),
and DeepStream lives at /opt/nvidia/deepstream/deepstream (a symlink to the
versioned install, e.g. deepstream-9.1). Every lesson imports from here instead
of hard-coding paths.
"""

import os
import shutil
from pathlib import Path

# --- this repository --------------------------------------------------------
ROOT = Path(os.environ.get("ACADEMY_ROOT", Path(__file__).resolve().parents[2]))
APPS = ROOT / "apps"
MODELS = ROOT / "models"                       # ONNX + nvinfer engine cache (gitignored)
TRITON_REPO = ROOT / "triton" / "model_repo"   # Triton model repository
OUT = ROOT / "out"                             # videos written with -o file (gitignored)
PARSER_LIB = ROOT / "parsers" / "libnvds_det6_parser.so"   # built by: ./docker/launch.sh -m parsers

# --- DeepStream install -----------------------------------------------------
DS_ROOT = Path("/opt/nvidia/deepstream/deepstream")
DS_SAMPLES = DS_ROOT / "samples"
SAMPLE_1080P = f"file://{DS_SAMPLES}/streams/sample_1080p_h264.mp4"
SAMPLE_720P = f"file://{DS_SAMPLES}/streams/sample_720p.mp4"

# nvtracker: one library, several algorithms selected by the YAML config
TRACKER_LIB = DS_ROOT / "lib" / "libnvds_nvmultiobjecttracker.so"
TRACKER_CONFIGS = {
    "nvdcf": DS_SAMPLES / "configs" / "deepstream-app" / "config_tracker_NvDCF_perf.yml",
    "nvdcf_accuracy": DS_SAMPLES / "configs" / "deepstream-app" / "config_tracker_NvDCF_accuracy.yml",
    "nvsort": DS_SAMPLES / "configs" / "deepstream-app" / "config_tracker_NvSORT.yml",
    "iou": DS_SAMPLES / "configs" / "deepstream-app" / "config_tracker_IOU.yml",
}

# TrafficCamNet — the detector that ships inside every DeepStream image (lesson 03/04)
TRAFFICCAMNET_SRC = DS_SAMPLES / "models" / "Primary_Detector"
TRAFFICCAMNET = MODELS / "trafficcamnet"


def ensure_trafficcamnet() -> Path:
    """Copy the bundled TrafficCamNet ONNX into models/ (once).

    Why? nvinfer writes the TensorRT engine it builds NEXT TO the ONNX file
    (<onnx>_b<batch>_gpu<id>_<precision>.engine). /opt/... lives inside the
    throw-away container, so the engine would be rebuilt on every launch.
    models/ is bind-mounted from the host, so the engine survives.
    """
    TRAFFICCAMNET.mkdir(parents=True, exist_ok=True)
    for name in ("resnet18_trafficcamnet_pruned.onnx", "labels.txt"):
        dst = TRAFFICCAMNET / name
        if not dst.exists():
            src = TRAFFICCAMNET_SRC / name
            if not src.exists():
                raise FileNotFoundError(
                    f"{src} not found — is this a DeepStream 'triton-multiarch' image?")
            shutil.copy(src, dst)
            print(f"[setup] copied {src.name} -> {dst}")
    return TRAFFICCAMNET


def require(path: Path, hint: str) -> Path:
    """Fail early with a helpful message instead of a cryptic GStreamer error."""
    if not Path(path).exists():
        raise SystemExit(f"\n[missing] {path}\n  -> {hint}\n")
    return Path(path)
