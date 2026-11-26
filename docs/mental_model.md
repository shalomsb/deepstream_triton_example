# The mental model: one page, four layers

```
┌───────────────────────────────────────────────────────────────────────────────┐
│ your app.py  (pyservicemaker: Flow / Pipeline, probes)                         │
├───────────────────────────────────────────────────────────────────────────────┤
│ DeepStream: NVIDIA's GStreamer plugins + metadata                              │
│   nvurisrcbin · nvstreammux · nvinfer · nvinferserver · nvtracker · nvdsosd ... │
├──────────────────────────────────────┬────────────────────────────────────────┤
│ GStreamer: elements, pads, caps,     │ Triton Inference Server                │
│ buffers flowing through a graph      │ model repo, ensembles, Python backend  │
├──────────────────────────────────────┴────────────────────────────────────────┤
│ TensorRT (optimized engines) · CUDA · NVDEC/NVENC · VIC  — the GPU hardware    │
└───────────────────────────────────────────────────────────────────────────────┘
```

## 1. GStreamer: the plumbing

- **Element**: one job (decode, scale, infer, draw, display). Created from a *factory* name: `"nvinfer"`, `"nvvideoconvert"`.
- **Pad**: an element's input (*sink* pad) or output (*src* pad). Links connect a src pad to a sink pad.
  - *Always* pads exist from the start. *Sometimes* pads appear when data arrives (`nvurisrcbin`'s `vsrc_%u`). *Request* pads are created on demand (`nvstreammux`'s `sink_%u`). Link the last two by **template** (`"vsrc_%u"`, `"sink_%u"`).
- **Caps**: the format negotiated on a link, e.g. `video/x-raw(memory:NVMM), format=NV12, width=1920, height=1080`.
- **Buffer**: one unit of data (here: one batch of frames) plus attached **metadata**.
- **States**: NULL → READY → PAUSED → PLAYING. Stopping cleanly = going back to NULL (that's what `pipeline.stop()` does).
- **Bins**: an element made of elements (`nvurisrcbin` = source + demuxer + parser + decoder + converter).

## 2. DeepStream: GStreamer for GPUs + structured results

**NVMM**: frames live in GPU memory (`memory:NVMM` in the caps), and buffers carry *pointers*. Decode → batch → infer → track → draw → encode, without a single CPU copy. Rule one of DeepStream performance: keep frames in NVMM.

**Batching**: `nvstreammux` packs one frame from each of N streams into one buffer, so every model runs once per batch.

**Metadata** travels with each buffer. Elements *add* to it, and your probes *read and edit* it:

```
BatchMetadata
 └─ FrameMetadata  (per stream: source_id, frame_number, pts, ...)
     ├─ ObjectMetadata  (class_id, confidence, rect_params, object_id, label, text_params ...)
     │    └─ classifier / user / tensor meta
     ├─ tensor meta     (raw model outputs, if output-tensor-meta is on)
     └─ display meta    (extra text / lines / circles for nvdsosd)
```

**Probes**: your Python code, called for every buffer at a chosen point in the pipeline.

## 3. Triton: models as a service (in or out of your process)

- **Model repository**: `model_repo/<name>/config.pbtxt` + `model_repo/<name>/<version>/model.*`
- **Backends**: TensorRT (`model.plan`), ONNX Runtime, PyTorch, **Python** (`model.py`), and **ensemble** (a graph of other models).
- `nvinferserver` embeds Triton (C API) or talks to a remote Triton (gRPC). Either way, DeepStream does the preprocessing and turns outputs into metadata.

## 4. TensorRT: where the speed comes from

ONNX describes *what* to compute. TensorRT compiles it into an **engine** for one GPU and one TensorRT version: layer fusion, kernel auto-tuning, FP16/INT8. That's why engines are built on the target machine and never committed. `nvinfer` builds engines itself from ONNX; Triton loads engines that `trtexec` built.

## One frame's journey (lesson 05)

```
RTSP/H.264 ─▶ NVDEC (GPU decoder) ─▶ NV12 frame in GPU memory
  ─▶ nvstreammux: scale to 1280x720, batch with other cameras
  ─▶ nvinfer: letterbox to 640x640, x/255, TensorRT FP16, C++ parser -> ObjectMetadata
  ─▶ nvtracker: match boxes to tracks -> object_id
  ─▶ your probe: read objects, add labels / counters
  ─▶ nvmultistreamtiler -> nvdsosd draws boxes+text on the GPU -> display / NVENC -> MP4 / RTSP
```

The frame's pixels never leave GPU memory. Only small metadata structs reach Python.
