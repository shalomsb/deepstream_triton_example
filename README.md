# DeepStream + Triton Academy

**Build real-time video AI pipelines on NVIDIA GPUs: from "hello video" to text-prompted segmentation. Simple, and deep.**

Every lesson is one small, heavily-commented `app.py`, written in **pyservicemaker**, DeepStream's modern Python API (pyds is deprecated). Each comes with a README that explains *what* runs, *why* it is built that way, and *how it works underneath*. Everything runs in one Docker image, and every model goes from a PyTorch checkpoint to a TensorRT engine with one command.

```
./docker/launch.sh -b            # build the image (once)
./docker/launch.sh -m all        # .pt -> ONNX -> TensorRT for every model (once)
./docker/launch.sh -r apps/05_yolo26_nvinfer/app.py
```

---

## The course

### Phase 1: foundations → real models

| # | Lesson | You'll build | Key ideas |
|---|---|---|---|
| 00 | [Check your setup](apps/00_check_env/) | a ✔/✘ checklist | GPU, DeepStream, Triton, plugins, models |
| 01 | [Hello DeepStream](apps/01_hello_video/README.md) | decode → display | GStreamer elements & pads, **NVMM** zero-copy, Flow vs Pipeline API, clean Ctrl-C |
| 02 | [Many streams, one batch](apps/02_multi_stream/README.md) | 4–16 streams in a grid, USB camera | `nvstreammux`, batching, first probe, FPS, YAML sources, mixing APIs |
| 03 | [Your first detector](apps/03_first_detector/README.md) | TrafficCamNet + counters | `nvinfer`, config file, ONNX → engine cache, metadata tree, OSD |
| 04 | [Tracking](apps/04_tracking/README.md) | IDs + motion trails | `nvtracker` (IOU/NvSORT/NvDCF), `interval`, **the `bInferDone` rule** |
| 05 | [YOLO26 with nvinfer](apps/05_yolo26_nvinfer/README.md) | your own detector | `.pt → ONNX → TRT`, letterbox, **C++ bbox parser**, NMS-free heads |
| 06 | [YOLO26 through Triton](apps/06_yolo26_triton/README.md) | same model, served | `nvinferserver`, model repo, **C API vs gRPC**, `curl` Triton |
| 07 | [RF-DETR ensemble](apps/07_rfdetr_triton_ensemble/README.md) | transformer detector | **Triton ensembles**, Python backend + **DLPack**, COCO-80 vs 91 |
| 08 | [Depth: Depth Anything V2 · Depth Pro · Depth Pro 2](apps/08_depth_anything/README.md) | live depth map, in metres | dense outputs, **GPU pixel access** (`BufferOperator`), **ONNX surgery**, `--stronglyTyped` engines, a standalone model tester |
| 09 | [SAM3 by text prompt](apps/09_sam3_text_prompt/README.md) | "segment the red car" | 5-step ensemble, cached text encoder, runtime control, instance masks |
| 10 | [RF-DETR Large → SAM2](apps/10_rfdetr_sam2/README.md) | a mask for every tracked object | **two-stage pipeline**, C++ `IInferCustomProcessor` feeds boxes to SAM2, all 4 SAM2 sizes |

Lessons 01–04 need nothing but the image. 05–10 need `./docker/launch.sh -m <model>` once (`all` covers 05–08; `depthpro`, `depthpro2`, `sam2`, `sam3` are opt-in downloads).

### Phase 2 and beyond

See **[docs/roadmap.md](docs/roadmap.md)**: secondary classifiers, analytics (lines, zones), Kafka/MQTT events, distance-to-object (detector + metric depth), tracking SAM3, smart recording, Jetson deployment, profiling with Nsight. **Requests welcome**: open an issue, or follow [docs/lesson_template.md](docs/lesson_template.md) to add one yourself.

---

## Quick start

**Host requirements:** NVIDIA GPU + driver ≥ 595, Docker, [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html). Details: [docs/setup_host.md](docs/setup_host.md).

```bash
git clone <this repo> && cd deepstream-triton-academy

./docker/launch.sh -b                                  # 1. build the image (DeepStream 9.1 + Triton + PyTorch)
./docker/launch.sh -r apps/00_check_env/check_env.py   # 2. verify
./docker/launch.sh -r apps/01_hello_video/app.py       # 3. first pipeline
./docker/launch.sh -m all                              # 4. export + build the models for lessons 05-08
```

### `launch.sh`: one front door

| Command | What it does |
|---|---|
| `./docker/launch.sh -b` | build the image (`DS_VERSION=9.2` for DeepStream 9.2) |
| `./docker/launch.sh -m [all\|parsers\|yolo26\|rfdetr\|depth\|depthpro\|depthpro2\|sam2\|sam3]` | prepare models: `.pt` → ONNX → TensorRT, each into the right folder |
| `./docker/launch.sh -r <app.py> [args]` | run a lesson |
| `./docker/launch.sh -d` | dev shell inside the container (repo at `/workspace`) |
| `./docker/launch.sh -s <model ...>` | standalone Triton server on the same model repo (HTTP 8000, gRPC 8001, metrics 8002) |

### Every app takes the same arguments

```bash
-i FILE|URI [...]        inputs: files, file://, rtsp://, http(s)://   (default: DeepStream sample video)
-o auto|display|file|rtsp|none
                         auto = window if $DISPLAY is set, else MP4 in out/<lesson>.mp4
--width/--height         streammux resolution        --loop   loop files forever
```

---

## Repository layout

```
deepstream-triton-academy/
├── docker/
│   ├── Dockerfile          DeepStream+Triton base + PyTorch + build tools (no pyds, no venv)
│   ├── launch.sh           host side: -b -m -r -d -s
│   ├── entrypoint.sh       container side
│   ├── requirements.txt
│   └── scripts/            model factory: .pt -> ONNX -> TensorRT, into models/ and triton/
├── apps/
│   ├── common/             small shared helpers (runner, cli, outputs, draw, tensors, ...)
│   └── NN_lesson/          app.py + configs/ + README.md
├── parsers/                C++ bbox parser (det6) shared by all detectors + unit test
├── triton/
│   ├── model_repo/         Triton models: config.pbtxt in git, model.plan built locally
│   └── tests/              unit tests for Triton Python steps (no GPU needed)
├── models/                 ONNX + nvinfer engine caches (gitignored)
├── out/                    MP4 outputs, pipeline graphs (gitignored)
└── docs/                   concepts, cheat sheets, troubleshooting, roadmap
```

## Learn the concepts

| Doc | Read it when |
|---|---|
| [mental_model.md](docs/mental_model.md) | before lesson 01: GStreamer, DeepStream, Triton and TensorRT on one page |
| [pyservicemaker_cheatsheet.md](docs/pyservicemaker_cheatsheet.md) | while coding: every Flow verb, probe types, metadata, OSD, gotchas |
| [pyds_to_pyservicemaker.md](docs/pyds_to_pyservicemaker.md) | if you know pyds: what maps to what, what's still missing |
| [models_pt_to_engine.md](docs/models_pt_to_engine.md) | before lesson 05: export, ONNX, TensorRT, precision, portability |
| [nvinfer_cheatsheet.md](docs/nvinfer_cheatsheet.md) | writing nvinfer / nvinferserver configs |
| [troubleshooting.md](docs/troubleshooting.md) | something doesn't work |
| [verification.md](docs/verification.md) | what has been tested and how, and the first-run checklist |

## Versions

| | Default | Alternative |
|---|---|---|
| DeepStream | **9.1** `nvcr.io/nvidia/deepstream:9.1-triton-multiarch` | **9.2** `DS_VERSION=9.2` → `ghcr.io/nvidia/deepstream:9.2-triton-multiarch` |
| CUDA / TensorRT / Triton | 13.2 / 10.16 / 26.03 | same in 9.2 |
| Python API | pyservicemaker (ships in the image) | |
| Default models | YOLO26**x**, RF-DETR **Large** (704²), Depth Anything V2 Small, **Depth Pro** (1536²), **Depth Pro 2** S/B, SAM3 (1008²), **SAM2.1** tiny→large | `YOLO26_SIZE=n\|s\|m\|l`, see each lesson |
| Platforms | x86 dGPU (Turing → Blackwell) | Jetson Orin / Thor with JetPack 7.2 (per-lesson notes) |

The code uses only pyservicemaker APIs present in both 9.1 and 9.2. API details were checked against NVIDIA's open-source DeepStream 9.2 tree; see [docs/verification.md](docs/verification.md).

## Conventions

- **One concept per lesson.** Each lesson changes as little as possible from the previous one.
- **No magic.** Helpers in `apps/common/` are short and meant to be read.
- **Verify, then claim.** Every model export asserts its output contract. Every Triton Python step and pixel routine has a CPU unit test.
- **Engines are local.** ONNX is portable, TensorRT engines are not: they're built on the machine that runs them and never committed.
