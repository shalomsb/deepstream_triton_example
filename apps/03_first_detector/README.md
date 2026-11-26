# 03 · Your first detector

> Add **one line**, `.infer(config)`, and every frame gets bounding boxes. Then write a probe that reads them, counts them and restyles them.

**You will learn**
- `nvinfer`: how DeepStream runs a TensorRT model on a batch
- the nvinfer **config file**: model, preprocessing, postprocessing
- ONNX → TensorRT **engine**, built automatically on first run and cached
- the metadata tree **Batch → Frame → Object**, and how to read and modify it
- how `nvdsosd` draws: you change *metadata*, never pixels

## Run it

```bash
./docker/launch.sh -r apps/03_first_detector/app.py
./docker/launch.sh -r apps/03_first_detector/app.py -i a.mp4 b.mp4      # batch of 2 -> new engine b2
```

The first run prints TensorRT build logs for about a minute and then saves
`models/trafficcamnet/resnet18_trafficcamnet_pruned.onnx_b1_gpu0_fp16.engine`. Later runs start in seconds.

## What is running

```
nvurisrcbin ─▶ nvstreammux ─▶ ┌────────────────────────────────────────┐ ─▶ CountAndStyle ─▶ OSD ─▶ sink
                              │ nvinfer                                │      (probe)
                              │  1. scale+convert frame -> 3x544x960   │
                              │  2. y = 1/255 * x        (preprocess)  │
                              │  3. TensorRT FP16 engine (batch N)     │
                              │  4. parse output tensors -> boxes      │
                              │  5. NMS (cluster-mode 2)               │
                              │  6. attach ObjectMetadata per box      │
                              └────────────────────────────────────────┘
```

## The metadata tree

```
BatchMetadata                          (one per buffer)
 └─ frame_items ─▶ FrameMetadata       (one per stream in the batch: source_id, frame_number, ...)
                    ├─ object_items ─▶ ObjectMetadata   (class_id, confidence, rect_params, label, object_id, ...)
                    ├─ tensor_items ─▶ raw model outputs (lesson 05+)
                    └─ (display meta you append: text, lines, circles)
```

Your probe walks this tree:

```python
for frame in batch_meta.frame_items:
    for obj in frame.object_items:
        style_box(obj, obj.class_id)                                # obj.rect_params.border_color
        set_label(obj, f"{name} {obj.confidence:.2f}", obj.class_id) # obj.text_params
```

**Where you attach decides what you see.** A probe attached right after `.infer()` sees fresh detections. Attached after `.track()` (lesson 04), it also sees tracking IDs.

## The config file, the important lines

| Key | Why it matters |
|---|---|
| `onnx-file` / `model-engine-file` | ONNX is portable; the engine is tied to your exact GPU and TensorRT version, so never copy engines between machines |
| `network-mode: 2` | FP16: about 2× faster than FP32 with negligible accuracy loss |
| `net-scale-factor`, `offsets`, `model-color-format` | must match **exactly** how the model was trained (the #1 cause of "it detects nothing") |
| `cluster-mode` | how raw candidate boxes become final boxes. Use `4` (none) for models that already ran NMS (YOLO26, RF-DETR) |
| `pre-cluster-threshold` | confidence cut-off |
| `interval` | skip frames: `interval: 2` runs the model on 1 of every 3 frames. The tracker (lesson 04) fills the gaps |

Full reference: [docs/nvinfer_cheatsheet.md](../../docs/nvinfer_cheatsheet.md).

## Deep dive

**1. Engine names encode the build.** `..._b1_gpu0_fp16.engine` = max batch 1, GPU 0, FP16. Run with 2 inputs and `Flow.infer()` sets `batch-size=2`, so nvinfer can't use the b1 engine and builds `_b2_`. In production you build once for your maximum batch.

**2. Why copy the model into `models/`?** nvinfer writes the engine **next to the ONNX**. `/opt/nvidia/...` lives inside a throw-away container, so the engine would be lost each time. `models/` is mounted from your disk ([common/paths.py → `ensure_trafficcamnet()`](../common/paths.py)).

**3. Preprocessing is free.** Scaling 1080p → 960×544, colour conversion and normalization run on the GPU (or VIC on Jetson) inside nvinfer. Don't preprocess in Python.

**4. Restyle, don't redraw.** You never touch pixels here: you edit `rect_params` and `text_params`, and `nvdsosd` draws them in one GPU pass at the end. That's why a probe on 30 streams stays cheap.

**5. `obj.text_params` vs `osd.Text`.** The per-object label is a raw `osd.TextParams` (`font_params`, `set_bg_clr`, `text_bg_clr`). The per-frame HUD uses the friendly `osd.Text` (`font`, `set_bg_color`, `bg_color`). Mixing up the names raises `AttributeError`. [common/draw.py](../common/draw.py) hides the difference.

## Try it yourself

1. Set `interval: 4` in the config. What happens to the boxes between inferences? (Lesson 04 fixes it.)
2. Change `pre-cluster-threshold` to `0.6`. Which class disappears first?
3. Set `network-mode: 0` (FP32), delete the engine, and compare the FPS (`-o none`).
4. Count only people that are larger than 100 px in height. Print the count per source.

## Jetson notes

- Same config. On Orin with JetPack 7.2 the engine build takes longer; be patient on first run.
- `scaling-compute-hw: 1` (GPU) vs default (VIC) is worth benchmarking on Jetson.

**Next →** [04 · Tracking](../04_tracking/README.md)
