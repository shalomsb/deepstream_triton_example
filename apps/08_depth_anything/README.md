# 08 · Depth: dense models and GPU pixels (Depth Anything V2 + Depth Pro)

> Not every model outputs boxes. A depth model outputs **one number per pixel**. You'll read that tensor, colorize it with torch on the GPU, and paint it **directly into the video frame**. No CPU copy, no OpenCV, no pyds.
>
> Three model families, same pipeline: **Depth Anything V2 Small** (fast, relative), **Apple Depth Pro** (heavy, 1536², metres) and **Apple Depth Pro 2 S / B** (fast, metres). Both Depth Pro models also estimate the camera's focal length from a single image.

`--mode split` shows the original frame on the left and the depth map on the right: warm = near, cool = far.

**You will learn**
- dense outputs: `network-type: 100` + `output-tensor-meta: 1`
- **baking preprocessing into the ONNX** (ImageNet mean/std inside the graph)
- **pixel access in pyservicemaker**: a `BufferOperator` + `buffer.extract(i)`, zero-copy GPU tensor, writable
- the rules of zero-copy: RGB surfaces, strided rows, CUDA stream sync
- relative vs **metric** depth
- **ONNX surgery**: editing a model you didn't export (Depth Pro), fusing LayerNorm for FP16
- running a heavy model on some frames only (`--interval`) and reusing its last result
- building an engine **outside** nvinfer (`trtexec --stronglyTyped`) when nvinfer's builder gets it wrong
- **testing a model alone** before it goes into a pipeline (`test_depth_model.py`)

## Run it

```bash
./docker/launch.sh -m depth                                       # export (relative depth)
./docker/launch.sh -r apps/08_depth_anything/app.py               # split view
./docker/launch.sh -r apps/08_depth_anything/app.py --mode blend  # or: depth
DEPTH_VARIANT=outdoor FORCE=1 ./docker/launch.sh -m depth         # metric model (metres, 0..80 m)

./docker/launch.sh -m depthpro                                    # Depth Pro: 3.8 GB download + ONNX surgery
./docker/launch.sh -r apps/08_depth_anything/app.py --model depthpro --interval 2

./docker/launch.sh -m depthpro2                                   # Depth Pro 2: S+B x 384x672+480x640
./docker/launch.sh -r apps/08_depth_anything/app.py --model depthpro2 --size b --res 384x672
```

> ⚠️ **Depth Pro 2 weights are for non-commercial research use only** (Apple Machine Learning Research Model License). Depth Pro (v1) uses the Apple Sample Code License. Depth Anything V2 Small is Apache-2.0. Check the licence before using a model at work.

| | Depth Anything V2 Small | Depth Pro | Depth Pro 2 S / B |
|---|---|---|---|
| output | relative inverse depth (or metres with the *Metric* checkpoints) | **metres** + **focal length** | **metres** + **focal length** |
| input | 518×924 (any multiple of 14) | 1536×1536 (fixed) | 384×672 (≈16:9) or 480×640 (4:3) |
| size | ~25 M params | ~950 M params, 3.8 GB FP32 | 24 M (S) / ~100 M (B) + 23.5 M focal net |
| speed (TRT FP16) | fast | heavy: use `--interval` | very fast (exporter: 3.6 / 7.1 ms on an RTX 3090) |
| where it comes from | we export it from PyTorch | ONNX ([onnx-community](https://huggingface.co/onnx-community/DepthPro-ONNX)): we **edit** it | ONNX ([protortyp/depthpro2-onnx](https://github.com/protortyp/depthpro2-onnx)): we edit the outputs |
| who builds the engine | nvinfer | nvinfer | **trtexec `--stronglyTyped`** (nvinfer's FP16 → NaN) |
| licence | Apache-2.0 | Apple Sample Code License | **non-commercial research only** |

## What is running

```
nvstreammux ─▶ nvinfer ──────────────▶ nvvideoconvert ─▶ capsfilter ─▶ DepthOverlay ─▶ tiler ─▶ OSD ─▶ sink
               │ 1280x720 -> 924x518     NV12 -> RGB      RGB/NVMM     (BufferOperator)
               │ x/255 -> ONNX           (GPU or VIC)                    │
               │ (mean/std inside)                                       │ depth = tensor meta  [1,518,924]  GPU
               └ tensor meta "depth"                                     │ rgb   = extract(i)   [720,1280,3] GPU
                                                                         └ torch: resize · LUT · write in place
```

## Pixel access, the pyservicemaker way

pyds users know `get_nvds_buf_surface()`. In pyservicemaker the equivalent is a **`BufferOperator`** probe:

```python
class DepthOverlay(BufferOperator):
    def handle_buffer(self, buffer):                         # the whole Buffer: metadata AND pixels
        for frame in buffer.batch_meta.frame_items:
            rgb = to_torch(buffer.extract(frame.batch_id))   # [H, W, 3] uint8, GPU, zero-copy, writable
            depth = output_layers(frame)["depth"]            # [1, h, w] float, GPU
            paint_depth(rgb, depth, ...)                     # pure torch, in place
        torch.cuda.current_stream().synchronize()            # finish writes before the OSD reads
        return True                                          # False would DROP the buffer
```

| Rule | Why |
|---|---|
| Convert to **RGB** first ([`flow_ext.to_rgb`](../common/flow_ext.py)) | `Buffer::extract()` only exposes RGB surfaces (`service-maker/sources/core/src/buffer.cpp`); NV12 prints *"Only RGB format is supported"* |
| Respect the **stride** | rows are padded to the surface pitch. torch keeps the stride, so slice and `copy_` normally; never `.view()` |
| **Sync** before returning | DeepStream elements use their own CUDA streams; unsynced writes can tear |
| Don't keep tensors | the memory belongs to the buffer and is recycled after the probe |
| Model outputs: float/int only | `get_layers()` maps FP32/FP16/INT8/INT32/INT64. A UINT8 or BOOL output comes back unusable |

`paint_depth()` is a pure function, so it was tested on CPU with a deliberately strided tensor (pitch padding left untouched, left half unchanged). That's the same test-without-DeepStream trick as lesson 07.

## Deep dive

**1. Bake preprocessing into the model.** [`export_depth_anything.py`](../../docker/scripts/export_depth_anything.py) wraps the Hugging Face model in a tiny `nn.Module` that does `(x - mean) / std` before the network. nvinfer only scales by 1/255, and TensorRT fuses the normalisation into the first convolution, so it's exact **and** free. Compare with lesson 07's Python step.

**2. `network-type: 100`.** "Other": nvinfer runs the model and attaches the tensors, but no detector, classifier or segmentation logic runs. `bInferDone` stays false, which is fine because a depth map has nothing to track.

**3. Relative vs metric.** The default checkpoint predicts **relative inverse depth**: bigger = closer, no unit, and the scale changes per frame. That's why the probe normalises each frame by its 2nd–98th percentile. The *Metric* checkpoints predict **metres** (indoor 0–20 m, outdoor 0–80 m) on a fixed colour scale. That's useful for "how far is that person?" (Phase 2: combine with lesson 05's detector).

**4. Why 518×924?** The ViT patch size is 14, so every side must be a multiple of 14. 518×924 keeps 16:9 so the plain resize doesn't distort. `DEPTH_SIZE=392x700` is about 1.8× faster.

**5. Why not `osd.Mask`?** pyservicemaker can attach a Python array as an object mask (`osd.Mask.mask_array = ...`), but DeepStream later frees `mask_params.data` with `g_free()` (`nvdsmeta_pool.c`), i.e. memory that numpy owns. Painting pixels yourself avoids that trap. Lesson 09 uses the same technique for SAM3 masks.

## Depth Pro: editing an ONNX you didn't export

[`setup_depth_pro.sh`](../../docker/scripts/setup_depth_pro.sh) downloads the published ONNX and runs [`depth_pro_onnx.py`](../../docker/scripts/depth_pro_onnx.py), about 150 lines of `onnx.helper` code:

1. **Fuse 147 LayerNorms.** The graph is opset 14, which has no LayerNorm op, so each one is spelled out as `ReduceMean → Sub → Pow → ReduceMean → Add → Sqrt → Div → Mul → Add`. In FP16 the squared activations of a big ViT can overflow (TensorRT warns about exactly this). Each chain becomes one opset-17 `LayerNormalization`, which TensorRT runs as a single normalization layer. 4104 → 2930 nodes.
2. **Fix the input** to `1536×1536` (dynamic batch). Depth Pro squashes any image to that size anyway.
3. **Rename the outputs** to the course contract: `depth [B,1,H,W]` (metres) + `focal_px [B,1]`.

Checked on CPU with onnxruntime: the edited graph returns **bit-identical** depth (relative error 0.0) and focal length. The output is already in metres (2.1–17.7 m on a street photo). The 3.8 GB of weights are never rewritten: the new graph points at the same `model.onnx_data`.

## Depth Pro 2: when nvinfer must not build the engine

The exporter of these graphs found that **Depth Pro 2's first attention block overflows FP16** (logits up to 2·10⁵), so their FP16 graphs keep that block in FP32. TensorRT only respects those precisions with **`--stronglyTyped`**. Plain `--fp16`, which is what nvinfer's builder does, returns all-NaN depth. So:

- [`setup_depth_pro2.sh`](../../docker/scripts/setup_depth_pro2.sh) builds every size × resolution with `trtexec --stronglyTyped`.
- [`pgie_depth_pro2.yml`](configs/pgie_depth_pro2.yml) has **no `onnx-file`**, only `model-engine-file`, so nvinfer loads and never builds.
- `app.py` chooses the engine through the element property: `flow.infer(cfg, model_engine_file=..., batch_size=1)`.

Outputs get the same reshape as Depth Pro (`[1]` → `[1,1]`). nvinfer strips the first dimension as "batch", and a 0-dimensional layer is something pyservicemaker's `get_layers()` can't describe. Pick the resolution that matches your camera's shape: the frame is squash-resized, and a wrong aspect ratio skews the focal estimate.

## Test a model alone: `test_depth_model.py`

Before blaming DeepStream, test the model by itself, with the **same preprocessing nvinfer uses**:

```bash
./docker/launch.sh -d
python3 apps/08_depth_anything/test_depth_model.py --model depthpro2 --size s --res 384x672
python3 apps/08_depth_anything/test_depth_model.py --model depthpro2 --size b --bench 200     # ms/frame
python3 apps/08_depth_anything/test_depth_model.py --model depthpro2 --compare                # engine vs ONNX
python3 apps/08_depth_anything/test_depth_model.py --all --image my_photo.jpg                 # every prepared model
```

```
== depthpro2-s-384x672   input 384x672
  backend   TensorRT engine
  output    depth (384, 672), 0.00% non-finite
  values    min 1.2  median 6.8  max 80.4 m
  focal     590 px of 672 -> horizontal FOV 59.4 deg
  png       out/depth_test_depthpro2-s-384x672.png          <- original | depth
  compare   engine vs ONNX: AbsRel 0.0012  delta1 0.9999  -> OK
```

*(Illustrative numbers. Your image and GPU decide the real ones.)* `--compare` is the check that catches the FP16 trap: a NaN-producing engine prints `MISMATCH` and flags the non-finite pixels. It uses `paint_depth()` from [common/depth.py](../common/depth.py), the same function the DeepStream probe uses, so the PNG shows exactly what the pipeline will draw.

## Try it yourself

1. Add a `--mode contour` that draws iso-depth lines (hint: `torch.diff` of quantised depth).
2. With the **outdoor** model, print the median distance of the bottom-centre 50×50 px region every second.
3. Feed two streams. Each frame is normalised separately: what does that mean when you compare them?
4. Profile `handle_buffer` (time it, with and without the `synchronize()`). Where does the time go?
5. Run `test_depth_model.py --all --bench 100` and make a table: model, resolution, ms/frame, centre depth on the same photo.
6. Build a Depth Pro 2 engine with plain `trtexec --fp16` and run `--compare` against it. You should see the NaN problem for yourself.

## Jetson notes

- `extract()` works on Jetson too: DeepStream maps the surface-array memory through EGL into a CUDA pointer (`buffer.cpp`, aarch64 branch).
- Use `DEPTH_SIZE=392x700` on Orin. The engine build is slow the first time.
- The Depth Pro 2 exporter ships a Jetson recipe: the same `--stronglyTyped` build `setup_depth_pro2.sh` runs. Depth Pro (v1) at 1536² is too heavy for most Orins.

**Next →** [09 · SAM3: segment anything by text prompt](../09_sam3_text_prompt/README.md)
