# Host setup

Everything runs in Docker, so the host only needs a driver, Docker and the NVIDIA container runtime.

## x86 + NVIDIA GPU (Ubuntu)

1. **Driver ≥ 595** (DeepStream 9.1/9.2, CUDA 13.2): `nvidia-smi` shows the version.
   RTX 50-series (Blackwell) needs DeepStream ≥ 8.0, which both defaults satisfy.
2. **Docker**: https://docs.docker.com/engine/install/ubuntu/, then `sudo usermod -aG docker $USER` and log in again.
3. **NVIDIA Container Toolkit**: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html, then
   `sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker`
4. Check: `docker run --rm --gpus all ubuntu nvidia-smi`
5. **Display** (optional): from a desktop session `launch.sh` runs `xhost +local:root` for you. On a headless server the lessons write MP4s to `out/` (`-o file`) or stream RTSP (`-o rtsp`).

## Jetson (Orin / Thor, JetPack 7.2)

- DeepStream 9.1+ supports both Orin and Thor on JetPack 7.2 (9.0 was Thor-only).
- Docker + NVIDIA runtime come with JetPack. `launch.sh` uses `--runtime=nvidia` only on aarch64 (`--gpus` doesn't apply on Jetson).
- The same `triton-multiarch` image tag is multi-arch. Build the image **on the Jetson** (`./docker/launch.sh -b`).
- PyTorch: the Dockerfile installs `cu132` wheels (aarch64 builds exist). If they don't run on your JetPack, rebuild with `TORCH_INDEX_URL=<Jetson AI Lab index for your JetPack> ./docker/launch.sh -b`.
- Build engines on the device: TensorRT engines are not portable between GPUs.
- Hardware limits worth knowing: Orin Nano has **no NVENC**, so `-o file` / `-o rtsp` (hardware H.264) won't work there; use `-o display` or `-o none`. Thor has no DLA. The Triton Python backend only gets **CPU tensors** on Jetson.

| | Orin Nano | Orin NX | AGX Orin | Thor |
|---|---|---|---|---|
| Hardware decode (H.265) | 1×4K60 / 5×1080p60 | 1×8K30 / 9×1080p60 | up to 11×1080p60 | 2× NVDEC (T5000) |
| Hardware encode | none | yes | yes | yes (no AV1) |
| Suggested starting models | YOLO26n, depth 392×700 | YOLO26s | YOLO26m, RF-DETR | everything incl. SAM3, Depth Pro |

## Choosing the DeepStream version

```bash
./docker/launch.sh -b                    # 9.1 (default): nvcr.io/nvidia/deepstream:9.1-triton-multiarch
DS_VERSION=9.2 ./docker/launch.sh -b     # 9.2: ghcr.io/nvidia/deepstream:9.2-triton-multiarch
DS_VERSION=9.2 ./docker/launch.sh -r ...  # use the same DS_VERSION for every command
```

Images are tagged `ds-academy:ds9.1` / `ds-academy:ds9.2`, so both can live side by side. Engines are **not** shared between them (different TensorRT builds may differ), so rebuild with `FORCE=1 ./docker/launch.sh -m all` after switching.
