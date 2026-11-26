# 00 · Check your setup

```bash
./docker/launch.sh -b                                   # build the image first
./docker/launch.sh -r apps/00_check_env/check_env.py
```

A checklist, not a pipeline. It prints ✔ / ✘ / ! for:

- GPU + driver (or the Jetson L4T release), DeepStream version, the base image
- pyservicemaker, TensorRT (Python), PyTorch + CUDA, Triton server + backends
- the GStreamer plugins every lesson uses (`gst-inspect-1.0`)
- `DISPLAY` (optional: without it lessons write MP4s to `out/`)
- the models of lessons 05–09 (optional until you get there, with the command that builds each one)

Required checks failing → see [docs/setup_host.md](../../docs/setup_host.md) and [docs/troubleshooting.md](../../docs/troubleshooting.md).

**Next →** [01 · Hello DeepStream](../01_hello_video/README.md)
