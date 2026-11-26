# 08 · Depth Anything V2: dense models and GPU pixels

> Not every model outputs boxes. A depth model outputs **one number per pixel**. You'll read that tensor, colorize it with torch on the GPU, and paint it **directly into the video frame**. No CPU copy, no OpenCV, no pyds.

`--mode split` shows the original frame on the left and the depth map on the right: warm = near, cool = far.

**You will learn**
- dense outputs: `network-type: 100` + `output-tensor-meta: 1`
- **baking preprocessing into the ONNX** (ImageNet mean/std inside the graph)
- **pixel access in pyservicemaker**: a `BufferOperator` + `buffer.extract(i)`, zero-copy GPU tensor, writable
- the rules of zero-copy: RGB surfaces, strided rows, CUDA stream sync
- relative vs **metric** depth

## Run it

```bash
./docker/launch.sh -m depth                                       # export (relative depth)
./docker/launch.sh -r apps/08_depth_anything/app.py               # split view
./docker/launch.sh -r apps/08_depth_anything/app.py --mode blend  # or: depth
DEPTH_VARIANT=outdoor FORCE=1 ./docker/launch.sh -m depth         # metric model (metres, 0..80 m)
```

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

## Try it yourself

1. Add a `--mode contour` that draws iso-depth lines (hint: `torch.diff` of quantised depth).
2. With the **outdoor** model, print the median distance of the bottom-centre 50×50 px region every second.
3. Feed two streams. Each frame is normalised separately: what does that mean when you compare them?
4. Profile `handle_buffer` (time it, with and without the `synchronize()`). Where does the time go?

## Jetson notes

- `extract()` works on Jetson too: DeepStream maps the surface-array memory through EGL into a CUDA pointer (`buffer.cpp`, aarch64 branch).
- Use `DEPTH_SIZE=392x700` on Orin. The engine build is slow the first time.

**Next →** [09 · SAM3: segment anything by text prompt](../09_sam3_text_prompt/README.md)
