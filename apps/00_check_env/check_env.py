#!/usr/bin/env python3
"""Lesson 00 — is my environment ready?

Not a pipeline: a checklist that prints what you have and what is missing.

    ./docker/launch.sh -r apps/00_check_env/check_env.py
"""

import os
import platform
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import paths  # noqa: E402

OK, BAD, WARN = "\033[32m✔\033[0m", "\033[31m✘\033[0m", "\033[33m!\033[0m"
results = []


def check(name, fn, required=True):
    try:
        detail = fn()
        results.append((OK, name, detail or ""))
    except Exception as exc:  # noqa: BLE001 — a checklist reports, it never crashes
        results.append((BAD if required else WARN, name, str(exc).splitlines()[0][:110]))


def sh(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()


# ---------------------------------------------------------------- platform ---
def gpu():
    if platform.machine() == "aarch64" and Path("/etc/nv_tegra_release").exists():
        return "Jetson: " + Path("/etc/nv_tegra_release").read_text().split(",")[0]
    return sh("nvidia-smi", "--query-gpu=name,driver_version,memory.total",
              "--format=csv,noheader")


def deepstream():
    ver = (paths.DS_ROOT / "version").read_text().strip().replace("\n", " ")
    base = os.environ.get("ACADEMY_BASE_IMAGE", "?")
    return f"{ver}   (image: {base})"


def pyservicemaker():
    import pyservicemaker as psm
    return f"{Path(psm.__file__).parent}"


def tensorrt():
    import tensorrt as trt  # noqa: PLC0415
    return trt.__version__


def torch_cuda():
    import torch  # noqa: PLC0415
    if not torch.cuda.is_available():
        raise RuntimeError(f"torch {torch.__version__} installed but CUDA is NOT available")
    return f"torch {torch.__version__}, CUDA {torch.version.cuda}, {torch.cuda.get_device_name(0)}"


def triton():
    if not Path("/opt/tritonserver/bin/tritonserver").exists():
        raise RuntimeError("/opt/tritonserver not found (use a *-triton-* image)")
    backends = sorted(p.name for p in Path("/opt/tritonserver/backends").iterdir())
    return "backends: " + ", ".join(backends)


def plugin(name):
    def _check():
        out = subprocess.run(["gst-inspect-1.0", name], capture_output=True, text=True)
        if out.returncode != 0:
            raise RuntimeError("not found (try: rm -rf ~/.cache/gstreamer-1.0)")
        return ""
    return _check


def display():
    d = os.environ.get("DISPLAY")
    if not d:
        raise RuntimeError("DISPLAY not set -> lessons default to '-o file' (MP4 in out/)")
    return d


def exists(path, hint):
    def _check():
        if not Path(path).exists():
            raise RuntimeError(f"missing -> {hint}")
        return str(path)
    return _check


check("GPU", gpu)
check("DeepStream", deepstream)
check("pyservicemaker", pyservicemaker)
check("TensorRT (python)", tensorrt)
check("PyTorch + CUDA", torch_cuda)
check("Triton server", triton)
for el in ["nvurisrcbin", "nvstreammux", "nvinfer", "nvinferserver", "nvtracker",
           "nvmultistreamtiler", "nvdsosd", "nvvideoconvert", "nvv4l2h264enc",
           "nvrtspoutsinkbin", "nv3dsink" if platform.machine() == "aarch64" else "nveglglessink"]:
    check(f"plugin {el}", plugin(el))
check("DISPLAY (on-screen output)", display, required=False)
check("sample video", exists(paths.SAMPLE_1080P.removeprefix("file://"), "use a triton-multiarch image"))

# models are optional until you reach the lesson that needs them
models = [
    ("det6 parser   (05-07)", paths.PARSER_LIB, "./docker/launch.sh -m parsers"),
    ("YOLO26 ONNX   (05)", paths.MODELS / "yolo26/yolo26.onnx", "./docker/launch.sh -m yolo26"),
    ("YOLO26 plan   (06)", paths.TRITON_REPO / "yolo26/1/model.plan", "./docker/launch.sh -m yolo26"),
    ("RF-DETR plan  (07)", paths.TRITON_REPO / "rfdetr/1/model.plan", "./docker/launch.sh -m rfdetr"),
    ("Depth ONNX    (08)", paths.MODELS / "depth_anything_v2/depth_anything_v2.onnx", "./docker/launch.sh -m depth"),
    ("Depth Pro     (08)", paths.MODELS / "depth_pro/onnx/depth_pro.onnx", "./docker/launch.sh -m depthpro"),
    ("Depth Pro 2 S (08)", paths.MODELS / "depth_pro2/s_384x672/depth_pro2.engine", "./docker/launch.sh -m depthpro2"),
    ("Depth Pro 2 B (08)", paths.MODELS / "depth_pro2/b_384x672/depth_pro2.engine", "./docker/launch.sh -m depthpro2"),
    ("SAM2 large    (10)", paths.MODELS / "sam2/large/image_encoder.plan", "./docker/launch.sh -m sam2"),
    ("SAM3 plans    (09)", paths.TRITON_REPO / "sam3_decoder/1/model.plan", "HF_TOKEN=... ./docker/launch.sh -m sam3"),
]
for label, p, hint in models:
    check(f"model {label}", exists(p, hint), required=False)

width = max(len(n) for _, n, _ in results)
print("\nDeepStream Academy — environment check\n")
for mark, name, detail in results:
    print(f"  {mark} {name:<{width}}  {detail}")
failed = [n for m, n, _ in results if m == BAD]
print()
if failed:
    print(f"{len(failed)} required check(s) failed: {', '.join(failed)}")
    sys.exit(1)
print("Ready. Start with:  ./docker/launch.sh -r apps/01_hello_video/app.py")
