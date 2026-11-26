# 07 · RF-DETR through a Triton ensemble

> A transformer detector whose pre- and postprocessing can't be expressed in a DeepStream config. A **Triton ensemble** chains Python steps and a TensorRT engine into one "model". It speaks det6, so the parser and tracker from lesson 05 work unchanged.

**You will learn**
- when you need an ensemble (and when you don't)
- writing Triton **Python backend** models that stay on the GPU (**DLPack** zero-copy)
- wiring steps with `input_map` / `output_map`
- DETR-style outputs: queries, sigmoid class logits, top-k, `cxcywh`
- **COCO-80 vs COCO-91** class ids
- unit-testing ensemble steps without Triton

## Run it

```bash
./docker/launch.sh -m parsers rfdetr                         # once: export RF-DETR Large + build plan
./docker/launch.sh -r apps/07_rfdetr_triton_ensemble/app.py
python3 triton/tests/test_python_models.py                   # unit tests (CPU, no Triton)
```

## What is running

```
nvinferserver: resize 1280x720 -> 704x704 (plain resize), x/255, NCHW
     │ images [B,3,704,704]
     ▼
┌───────────────────────────────── Triton: rfdetr_ensemble ─────────────────────────────────┐
│  rfdetr_preprocess (Python, GPU)   (x - mean) / std   per channel   ─▶ input              │
│  rfdetr (TensorRT FP16)            ─▶ dets [B,300,4] cxcywh 0..1, labels [B,300,91] logits │
│  rfdetr_postprocess (Python, GPU)  sigmoid · top-300 over 300x91 · cxcywh -> xyxy * 704   │
└───────────────────────────────────────────────────────────────────────────────── det6 ────┘
     ▼
NvDsInferParseDet6 (same .so as YOLO26) ─▶ objects + bInferDone ─▶ nvtracker ─▶ OSD
```

## Do I need an ensemble?

| Need | Where it belongs |
|---|---|
| resize, letterbox, `x/255`, per-channel offset | the nvinfer / nvinferserver **config** (free, on GPU/VIC) |
| per-channel **std** (ImageNet), odd colour transforms | Python ensemble step, **or bake it into the ONNX** |
| decode / top-k / NMS on raw outputs | Python ensemble step, **or bake it into the ONNX**, or the C++ parser |
| several models in sequence (encoder → decoder) | **ensemble** (lesson 09: SAM3) |
| state across frames (a cached text prompt) | Python step (lesson 09) |

This lesson uses Python steps on purpose, to teach the mechanism. Exercise 3 removes them for speed.

## The Python backend, the zero-copy way

```python
x = from_dlpack(pb_utils.get_input_tensor_by_name(request, "images").to_dlpack())  # Triton -> torch, no copy
y = normalize(x)                                                                     # pure torch, on the GPU
out = pb_utils.Tensor.from_dlpack("input", to_dlpack(y))                             # torch -> Triton, no copy
```

Two lines in each `config.pbtxt` keep tensors on the GPU between steps:

```
parameters: [ { key: "FORCE_CPU_ONLY_INPUT_TENSORS"  value: { string_value: "no" } },
              { key: "FORCE_CPU_ONLY_OUTPUT_TENSORS" value: { string_value: "no" } } ]
```

Without them every step round-trips through CPU memory. That's the most common "my ensemble is slow" bug.

**Testable by design:** each `model.py` keeps its maths in a pure function (`decode()`, `normalize()`). Only the `TritonPythonModel` class touches `pb_utils`. [`triton/tests/test_python_models.py`](../../triton/tests/test_python_models.py) imports those functions directly. While building this lesson, the same functions were checked against `RFDETRLarge().predict()` through onnxruntime: identical classes and scores, boxes within 4 px.

## Deep dive

**1. DETR outputs, in one paragraph.** DETR-family models predict a fixed set of 300 "queries". Each query has one box and a score per class. RF-DETR uses **sigmoid** (not softmax) per class, so the official postprocess takes the global **top-300 over all 300×91 (query, class) pairs**: one query can produce two labels. Boxes are `(cx, cy, w, h)` normalised to the input. No NMS is needed: the model learned not to duplicate.

**2. COCO-91.** RF-DETR predicts original COCO category ids (1 = person, 3 = car, with "N/A" gaps). YOLO uses 0..79 (0 = person). Using the wrong table makes everyone a bicycle. [`common/labels.py`](../common/labels.py) has both.

**3. Plain resize vs letterbox.** RF-DETR was trained on square-resized images (`maintain_aspect_ratio: 0`); YOLO on letterboxed ones. Match the training geometry, not habit.

**4. Why normalise in Python?** nvinferserver computes `y = scale * (x - offset)` with **one** scale for all channels. ImageNet needs three different stds. Passing `scale = 1/(255·0.226)` with per-channel offsets is a popular ~1% approximation. A Python step is exact. Baking it into the ONNX graph is exact *and* free.

## Try it yourself

1. Compare RF-DETR and YOLO26 (lessons 05/06) on the same video: FPS, small objects, crowded scenes.
2. Change `simple_cluster.threshold` to `0.3` and `0.7`. RF-DETR scores are calibrated differently from YOLO's; find the sweet spot.
3. **Bake it in:** wrap the RF-DETR torch model in an `nn.Module` that applies normalise → model → decode, export *that* to ONNX, and serve it like lesson 06 (no ensemble). Measure the FPS gain. (That's how you deploy on Jetson, see below.)
4. Add a fourth ensemble step that drops every class except `person` and `car`.

## Jetson notes

- **The Triton Python backend on Jetson only receives CPU tensors** (no GPU tensors; field-verified on Orin). This ensemble still runs there because the code follows the tensor's device, but every step copies. For Jetson, do exercise 3.
- RF-DETR Large (704²) is heavy for Orin Nano/NX: use `RFDETRNano`/`Small` there (then update the dims, see [`export_rfdetr.sh`](../../docker/scripts/export_rfdetr.sh)).

**Next →** [08 · Depth Anything V2](../08_depth_anything/README.md)
