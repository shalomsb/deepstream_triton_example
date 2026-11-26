# 05 · YOLO26 with nvinfer

> Bring your own model: a PyTorch `.pt` checkpoint becomes a TensorRT engine inside DeepStream, with a **C++ parser** that turns its output into objects the tracker can follow.

**You will learn**
- the model path **`.pt → ONNX → TensorRT engine`**, and which step happens where
- dynamic ONNX shapes and `infer-dims`
- letterboxing (`maintain-aspect-ratio`, `symmetric-padding`), and why DeepStream undoes it for you
- writing a **custom bbox parser** in C++ ([parsers/nvdsparsebbox_det6.cpp](../../parsers/nvdsparsebbox_det6.cpp))
- `cluster-mode: 4` for NMS-free models
- **the experiment**: parse in Python and watch the tracker give up (`app_python_parser.py`)

## Run it

```bash
./docker/launch.sh -m parsers yolo26                       # once: build parser + export YOLO26x
./docker/launch.sh -r apps/05_yolo26_nvinfer/app.py        # detector + NvDCF tracker
./docker/launch.sh -r apps/05_yolo26_nvinfer/app_python_parser.py   # the experiment
YOLO26_SIZE=s FORCE=1 ./docker/launch.sh -m yolo26         # a smaller, faster model (no config edit)
```

## From `.pt` to boxes

```
 yolo26x.pt ──[export_yolo26.sh: Ultralytics export(nms=False)]──▶ yolo26.onnx
   (PyTorch)                                                         [B,3,H,W] -> output0 [B,300,6]
                                                                            │
                 first run of the app: nvinfer + TensorRT builder ◀─────────┘
                                                                            ▼
                                               yolo26.onnx_b1_gpu0_fp16.engine  (cached in models/)

 frame 1280x720 ─▶ nvinfer: letterbox to 640x640 (scale 0.5, pad 140 top+bottom), x/255
               ─▶ TensorRT engine ─▶ output0 [300,6] in 640x640 pixels
               ─▶ NvDsInferParseDet6 (C++) ─▶ boxes in 640-space, threshold 0.25
               ─▶ DeepStream undoes padding + scale ─▶ ObjectMetadata in 1280x720 + bInferDone
```

**The `nms=False` story (verified with Ultralytics 8.4.219).** YOLO26 has two detection heads. A plain `export(format="onnx")` now gives the *one-to-many* head, `[B,84,8400]` raw candidates that still need NMS. `nms=False` selects the **NMS-free one-to-one head**, `[B,300,6]`: the final boxes, sorted by score. [`export_yolo26.sh`](../../docker/scripts/export_yolo26.sh) asserts that shape, so an upstream change fails loudly at export time instead of quietly at inference time.

## The det6 contract

Every detector in this course outputs one tensor per frame:

```
[N, 6] float32 = (x1, y1, x2, y2, score, class)   in network-input pixels
```

One parser ([`NvDsInferParseDet6`](../../parsers/nvdsparsebbox_det6.cpp), about 60 lines) then serves YOLO26 and RF-DETR, under both nvinfer and nvinferserver. It:
1. finds the `[N,6]` layer **by shape**, not by name
2. drops padding rows, class ids ≥ `num-detected-classes`, and scores below the per-class threshold
3. clips to the network canvas and returns boxes in **network space**. DeepStream maps them back to the frame.

It has a host unit test that runs without a GPU: `make -C parsers test`.

## The experiment: Python parsing + tracker

`app_python_parser.py` uses `network-type: 100` + `output-tensor-meta: 1`, so nvinfer runs the model and attaches the raw tensor. A probe then turns it into objects, including undoing the letterbox by hand. Boxes appear… but every label says *"no track IDs"*.

The reason is `bInferDone` ([lesson 04](../04_tracking/README.md#deep-dive)): only inference elements set it, and pyservicemaker can't. **Python parsing is fine for display and analytics. Tracking needs the C++ parser.** That trade-off is the main reason this course writes parsers in C++.

## Deep dive

**1. Why `infer-dims`?** Ultralytics `dynamic=True` makes batch *and* height/width symbolic. TensorRT needs concrete sizes for its optimization profile; `infer-dims: 3;640;640` provides them. Without it the build fails with `setDimensions ... negative dims`.

**2. Letterbox, or squash?** YOLO is trained on letterboxed images, so squashing 16:9 into a square distorts objects and costs accuracy. `maintain-aspect-ratio: 1` + `symmetric-padding: 1` reproduces the training geometry. (Ultralytics pads with grey 114, DeepStream pads with black; the difference is negligible.)

**3. Who undoes the letterbox?** `gstnvinfer_meta_utils.cpp` does `left = (left - offset_left) / scale_ratio_x`. The parser stays geometry-free, which is why it works for any input size.

**4. `cluster-mode: 4`.** The one-to-one head was trained so that each object gets exactly one query, so there's nothing to cluster. Running NMS again (mode 2) costs time and can delete true overlapping objects.

## Try it yourself

1. Compare FPS with and without the tracker (`--no-track`, `-o none`).
2. Lower `pre-cluster-threshold` to `0.1`. What appears? Raise it to `0.5`.
3. Export `YOLO26_SIZE=n` (with `FORCE=1`) and compare it with the default `x`: FPS, and how many small objects each finds.
4. In `app_python_parser.py`, print the time `handle_metadata` takes per batch. Compare with the C++ path.
5. Read the 60 lines of the parser. What happens if you set `num-detected-classes: 10`?

## Jetson notes

- Build the engine **on the Jetson** (engines aren't portable). Export the ONNX anywhere, but run nvinfer on the device.
- YOLO26x is the default for desktop GPUs. On Orin start smaller: `YOLO26_SIZE=n FORCE=1 ./docker/launch.sh -m yolo26` (Nano) or `s` (NX).

**Next →** [06 · The same model through Triton](../06_yolo26_triton/README.md)
