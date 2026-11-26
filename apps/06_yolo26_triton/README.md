# 06 · The same model, served by Triton

> Lesson 05's model, now behind **Triton Inference Server**. The Python change is one argument (`with_triton=True`), but the deployment options change a lot: in-process or remote, ensembles, model versioning, metrics, other frameworks.

**You will learn**
- `nvinferserver` vs `nvinfer`: what's the same and what changes
- the **Triton model repository**: folders, versions, `config.pbtxt`
- the nvinferserver **protobuf config** (`infer_config { ... }`)
- **C API** (Triton inside your process) vs **gRPC** (Triton as a separate server)
- poking a running Triton with `curl` (health, model config, Prometheus metrics)

## Run it

```bash
./docker/launch.sh -m parsers yolo26                     # once (same as lesson 05)
./docker/launch.sh -r apps/06_yolo26_triton/app.py       # Triton in-process

# gRPC: two terminals
./docker/launch.sh -s yolo26                             # 1) standalone Triton on :8000/:8001/:8002
./docker/launch.sh -r apps/06_yolo26_triton/app.py --grpc  # 2) DeepStream as a client
```

## nvinfer vs nvinferserver: side by side

| | lesson 05: `nvinfer` | lesson 06: `nvinferserver` |
|---|---|---|
| Python | `flow.infer(cfg)` | `flow.infer(cfg, with_triton=True)` |
| config format | YAML / INI (`property:`) | protobuf text (`infer_config { }`) |
| model | ONNX → engine built by nvinfer | `model_repo/yolo26/1/model.plan` built by `trtexec` |
| preprocessing | `net-scale-factor`, `maintain-aspect-ratio` | `normalize { scale_factor }`, `maintain_aspect_ratio` |
| parser | `parse-bbox-func-name` + `custom-lib-path` | `custom_parse_bbox_func` + `custom_lib { path }` |
| clustering | `cluster-mode: 4` | `simple_cluster { threshold }` |
| frameworks | TensorRT only | TensorRT, ONNX Runtime, PyTorch, Python, **ensembles** |
| where | always in-process | in-process (C API) **or** remote (gRPC) |
| speed | fastest | about the same in C API mode (NVIDIA lists 5–15% overhead for some models) |

**Rule of thumb:** a single TensorRT model → `nvinfer`. Several models chained, Python pre/post steps, non-TensorRT backends, or a shared inference server → `nvinferserver`.

## The model repository

```
triton/model_repo/
└── yolo26/                  <- model name (what infer_config.backend.triton.model_name says)
    ├── config.pbtxt         <- inputs/outputs/dims/batching — Triton's contract with the model
    └── 1/                   <- version folder ("version: -1" = newest)
        └── model.plan       <- TensorRT engine (built by: ./docker/launch.sh -m yolo26)
```

`strict_model_config: true` makes Triton check that `config.pbtxt` matches the plan exactly (names, dims, types). A mismatch fails at load time with a clear message, which beats wrong results later.

## C API or gRPC?

```
  C API (default)                              gRPC (--grpc)
┌──────────────────────────────┐            ┌──────────────────────┐       ┌───────────────────┐
│ python3 app.py               │            │ python3 app.py       │ gRPC  │ tritonserver      │
│  nvinferserver ─▶ libtriton  │            │  nvinferserver ──────┼──────▶│  yolo26 (TRT)     │
│               (same process) │            │                      │ :8001 │  (other process / │
└──────────────────────────────┘            └──────────────────────┘       │   machine)        │
                                                                           └───────────────────┘
```

| | C API | gRPC |
|---|---|---|
| latency | lowest (pointers, no network) | + serialization (on the same machine `enable_cuda_buffer_sharing` passes GPU buffers by handle) |
| one model, many apps | each app loads its own copy | **one** server shared by all apps |
| crash isolation | a model crash kills the app | separate processes |
| scaling | one machine | inference server on a different GPU or host |

## Talk to Triton directly

With `./docker/launch.sh -s yolo26` running:

```bash
curl -s localhost:8000/v2/health/ready -o /dev/null -w "%{http_code}\n"   # 200 = ready
curl -s localhost:8000/v2/models/yolo26/config | python3 -m json.tool     # what Triton loaded
curl -s localhost:8002/metrics | grep nv_inference_count                   # Prometheus counters
```

## Deep dive

**1. Two batchers.** `nvstreammux` forms the batch before the model sees it. Triton's `dynamic_batching` merges requests from *different clients*. In C API mode with one pipeline, the mux does all the work. With a shared gRPC server and many pipelines, Triton's batcher is what keeps the GPU busy.

**2. `max_batch_size` (three of them).** The trtexec profile (1..8) ≥ `config.pbtxt max_batch_size: 8` ≥ the nvinferserver `max_batch_size` ≥ the number of streams. Break that chain and loading fails.

**3. Same parser, same tracker.** nvinferserver's detection path also sets `bInferDone`, so `NvDsInferParseDet6` and NvDCF work unchanged. Lesson 07 uses this to swap in a completely different detector.

**4. One repository, many models.** `triton/model_repo/` holds every model of the course, but nvinferserver starts Triton in **explicit** model-control mode by default (`infer_trtis_server.cpp`): it loads only `model_name` and, for an ensemble, its steps. So a missing SAM3 plan never breaks this lesson. (`./docker/launch.sh -s` uses explicit mode for the same reason.)

**5. Shutdown matters.** Triton Python backends (lesson 07) run in separate *stub* processes. [`common/runner.py`](../common/runner.py) stops the pipeline (NULL state) on Ctrl-C so nvinferserver unloads the models cleanly.

## Try it yourself

1. Run both modes with `-o none` on 4 streams (`-i` the sample four times). Compare FPS.
2. With the server up, run **two** gRPC clients at once. Watch `nv_inference_exec_count` vs `nv_inference_request_count` in `/metrics`: is Triton batching across clients?
3. Change `strict_model_config` to `false` and remove the `output` block from `config.pbtxt`. What does `/v2/models/yolo26/config` show? (Triton auto-completes TensorRT configs.)
4. Add `instance_group [ { count: 2 ... } ]`. When does a second instance help?

## Jetson notes

- `enable_cuda_buffer_sharing` is x86-only, so on Jetson gRPC copies through system memory. Prefer C API.
- The Triton inside the DeepStream image is the supported Triton on Jetson (standalone `-igpu` containers stop at 26.02).

**Next →** [07 · RF-DETR through a Triton ensemble](../07_rfdetr_triton_ensemble/README.md)
