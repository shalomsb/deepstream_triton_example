# From `.pt` to TensorRT: the model factory

```
PyTorch checkpoint ──export──▶ ONNX ──TensorRT builder──▶ engine (.engine / .plan)
  portable, framework          portable graph        tied to ONE GPU model + ONE TensorRT version
```

`./docker/launch.sh -m <target>` runs [`docker/scripts/`](../docker/scripts/) inside a throw-away container. Export tools (ultralytics, rfdetr, transformers) are pip-installed there and disappear afterwards, so they never pollute the runtime image.

## Where each artifact goes

| Model | Export script | ONNX | Engine | Who builds the engine |
|---|---|---|---|---|
| YOLO26 | `export_yolo26.sh` | `models/yolo26/yolo26.onnx` (26x) | `models/yolo26/*.engine` (05) / `triton/model_repo/yolo26/1/model.plan` (06) | nvinfer on first run / `trtexec` |
| RF-DETR | `export_rfdetr.sh` | `models/rfdetr/rfdetr_large.onnx` | `triton/model_repo/rfdetr/1/model.plan` | `trtexec` |
| Depth Anything V2 | `export_depth_anything.sh` | `models/depth_anything_v2/depth_anything_v2.onnx` | `models/depth_anything_v2/*.engine` | nvinfer on first run |
| Depth Pro | `setup_depth_pro.sh` (download + **ONNX surgery**, no export) | `models/depth_pro/onnx/depth_pro.onnx` (+ `model.onnx_data`) | `models/depth_pro/onnx/*.engine` | nvinfer on first run |
| Depth Pro 2 S/B | `setup_depth_pro2.sh` (download + output surgery) | `models/depth_pro2/<size>_<res>/depth_pro2.onnx` | `.../depth_pro2.engine` | **`trtexec --stronglyTyped`** |
| SAM3 | `setup_sam3.sh` | (temporary) | `triton/model_repo/sam3_*/1/*.plan` | `trtexec` |
| SAM2.1 ×4 sizes | `setup_sam2.sh` (+ `sam2_export.py`) | (temporary) | `models/sam2/<size>/{image_encoder,mask_decoder}.plan` | `trtexec` |

## Export checklist (for any new model)

1. **Know the contract.** Write down input name/shape/dtype/range/colour order and output names/shapes/meaning *before* exporting. Then make the script **assert** them (every script here does).
2. **Dynamic batch, static image size** is the sweet spot: TensorRT tunes kernels for one resolution, and the batch varies with stream count.
3. **Bake preprocessing in** when the DeepStream config can't express it (per-channel std, odd colour transforms): wrap the model in an `nn.Module` (lesson 08).
4. **Bake postprocessing in** when it's simple tensor maths (sigmoid, top-k, box decode). This is the "det6" idea: make every detector speak one output format.
5. **Opset 17**, and for PyTorch ≥ 2.6 consider `dynamo=False` (the classic exporter) for transformer models.
6. **Check numerically**: run the ONNX in onnxruntime against the PyTorch model on a real image.

## TensorRT knobs that matter

| Knob | `trtexec` | nvinfer config | Effect |
|---|---|---|---|
| precision | `--fp16` / `--int8` / `--best` | `network-mode: 2/1/0` | FP16 ≈ 2× FP32 with tiny accuracy cost; INT8 needs calibration |
| batch profile | `--minShapes/--optShapes/--maxShapes` | `batch-size`, `infer-dims` | kernels tuned for `opt`; anything in [min, max] works |
| workspace | `--memPoolSize=workspace:4096` | `workspace-size` | more room for faster tactics |
| timing cache | `--timingCacheFile` | — | rebuilds in seconds instead of minutes |

## Portability rules

- **ONNX**: copy anywhere.
- **Engine/plan**: same GPU architecture (compute capability) **and** same TensorRT version only. RTX 50 (sm_120) ≠ Thor (sm_110) ≠ Orin (sm_87) ≠ DGX Spark (sm_121). Upgrading DeepStream (e.g. 9.0 → 9.1, TensorRT 10.14 → 10.16) invalidates every engine: rebuild with `FORCE=1 ./docker/launch.sh -m all`.
- **Engines are never committed** (`.gitignore`).

## Troubleshooting exports

| Symptom | Cause / fix |
|---|---|
| YOLO26 output `[B,84,8400]` | exported the one-to-many head → `nms=False` |
| `setDimensions ... negative` in nvinfer | dynamic H/W → set `infer-dims` |
| engine builds every run | `model-engine-file` name doesn't match (batch/precision) or `models/` not writable |
| FP16 output garbage / NaN | decomposed LayerNorm (opset < 17) overflows in FP16 → fuse it into `LayerNormalization` (see `depth_pro_onnx.py`); graphs with hand-placed FP32 blocks → `trtexec --stronglyTyped` (Depth Pro 2); else `network-mode: 0` |
| export ignores `dynamic_axes` on new torch | torch ≥ 2.9 defaults to the dynamo exporter → pass `dynamo=False` (see `sam2_export.py`) |
| Triton: "model expects shape X but config says Y" | `config.pbtxt` dims ≠ plan; read the error, fix the config |
