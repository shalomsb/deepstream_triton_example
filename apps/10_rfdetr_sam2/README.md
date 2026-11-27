# 10 · Segment every detection: RF-DETR Large → SAM2

> A detector says *where* objects are. SAM2 turns each box into a **pixel-accurate mask**. This lesson chains two Triton models in one pipeline: RF-DETR Large finds and tracks objects, and **SAM2 (tiny / small / base_plus / large)** segments every one of them, coloured by track ID.

**You will learn**
- a **two-stage pipeline**: primary detector → tracker → secondary model
- how a secondary model reads the primary's results: an nvinferserver **`IInferCustomProcessor`** in C++
- SAM2's "**encode once, prompt many**" design, and why it beats a per-object SGIE here
- running several nvinferserver stages against one Triton model repository
- switching model size without touching a config (symlinked plans)

## Run it

```bash
./docker/launch.sh -m parsers rfdetr sam2                    # once: all four SAM2 sizes (SAM2_SIZES="tiny large" for fewer)
./docker/launch.sh -r apps/10_rfdetr_sam2/app.py --sam2 large
./docker/launch.sh -r apps/10_rfdetr_sam2/app.py --sam2 tiny --classes person car
./docker/launch.sh -r apps/10_rfdetr_sam2/app.py --sam2 base_plus --sam2-interval 1   # segment every other frame
```

## What is running

```
nvstreammux 1280x720
   ▼
nvinferserver #1  RF-DETR Large ensemble (lesson 07) ── det6 parser ──▶ ObjectMetadata (unique_id 1)
   ▼
nvtracker (NvDCF) ─────────────────────────────────────────────────────▶ object_id
   ▼
nvinferserver #2  SAM2 ensemble (unique_id 2, full frame)
   │  ┌─ libnvds_sam2_boxes.so  (C++, before every request) ─────────────────────────────┐
   │  │  for obj in frame.obj_meta_list:  input_box[i] = (x1, y1, x2, y2, object_id, class) │
   │  └────────────────────────────────────────────────────────────────────────────────┘
   │  Triton: sam2_preprocess ─▶ image_encoder (ONCE) ─▶ replicate ×N ─▶ mask_decoder (N boxes, ONE call)
   ▼  tensor meta: masks [N,1,256,256] · iou [N,1] · object_ids [N,1]
nvvideoconvert ─▶ RGB ─▶ SegmentOverlay (BufferOperator: paint masks by track id) ─▶ OSD ─▶ sink
```

| SAM2.1 size | Encoder | Good for |
|---|---|---|
| `tiny` | Hiera-T | real time on most GPUs, Jetson |
| `small` | Hiera-S | balanced |
| `base_plus` | Hiera-B+ | better edges |
| `large` | Hiera-L | best quality (default) |

All four engines live in `models/sam2/<size>/`. `--sam2 <size>` re-points `triton/model_repo/sam2_{image_encoder,mask_decoder}/1/model.plan`, which are two relative symlinks, before the pipeline starts.

## The key idea: how does a second model see the first model's boxes?

nvinferserver turns a **frame** into the model's image input by itself. SAM2 has a second input, the box prompts, and those boxes live in DeepStream **metadata**. The bridge is a C++ hook nvinferserver calls before every request:

```cpp
NvDsInferStatus extraInputProcess(primaryInputs,   // the preprocessed frame (done for us)
                                  extraInputs,     // every other model input: WE fill them
                                  options)         // NvDsBatchMeta, frame metas, stream ids...
{
    for (obj in frameMeta->obj_meta_list)          // RF-DETR's objects, after the tracker
        input_box[row++] = {left, top, right, bottom, obj->object_id, obj->class_id};
}
```

It's wired up in the config with two lines ([configs/infer_sam2.txt](configs/infer_sam2.txt)):

```
extra { custom_process_funcion: "CreateInferServerCustomProcess" }   # NVIDIA's spelling
custom_lib { path: "/workspace/parsers/libnvds_sam2_boxes.so" }
```

Source: [parsers/nvdsinferserver_sam2_boxes.cpp](../../parsers/nvdsinferserver_sam2_boxes.cpp), ported from `ds-yolo-sam2`. The `--classes` and `--min-size` filters reach it through environment variables (`SAM2_CLASS_IDS`, `SAM2_MIN_SIZE`).

## Deep dive

**1. "Secondary": two ways to build it.**

| | Classic SGIE (`PROCESS_MODE_CLIP_OBJECTS`) | This lesson (full frame + box prompts) |
|---|---|---|
| what the model sees | one crop per object | the whole frame, once |
| SAM2 encoder runs | **N times** per frame | **once** per frame |
| decoder | N times (batch of crops) | once, with N prompts |
| context around the object | lost at the crop edge | full image |
| extra code | none | a small C++ custom processor |

SAM2's image encoder is by far its heavier half, and it was designed to be shared across prompts. So the full-frame design saves about N−1 encoder runs per frame. A classic SGIE fits classifiers (colour, make, attributes) whose input *is* the crop. Phase 2 has one.

**2. Why not let the tracker run after SAM2?** SAM2 consumes the tracker's `object_id`, so masks keep a stable colour across frames. In the other order, IDs wouldn't exist yet. Box packing happens in C++ at request time, so it always sees the current tracker state.

**3. Two nvinferserver elements, one Triton.** Both stages use the same `model_repo` root, and in-process Triton is shared: it loads `rfdetr_ensemble` and `sam2_ensemble` (plus their steps) once. Explicit model-control mode (lesson 06) means nothing else in the repo is touched.

**4. Masks are full-image, low-res.** The decoder returns 256×256 logits covering the whole squash-resized 1024×1024 input, so a plain resize maps them onto the 1280×720 frame. `logit > 0` is `p > 0.5`. Painting is shared with lesson 09 ([common/masks.py](../common/masks.py)). Mask colours use the same palette as the box colours ([common/draw.py](../common/draw.py)), so box and mask always match.

**5. Verified without a GPU.** While writing this lesson, the whole chain was run on CPU with onnxruntime on a test photo. RF-DETR Large boxes → the same packing → `boxes_to_prompts` → SAM2-tiny encoder → replicator → decoder → `paint_masks`: 94–99% of each mask falls inside its box, with IoU predictions of 0.80–0.96. The pure functions have unit tests in [triton/tests](../../triton/tests/test_python_models.py).

## Try it yourself

1. Compare `--sam2 tiny` and `--sam2 large` on the same video: FPS and the edges of people's hair and hands.
2. Use `--classes person` and watch the cost drop: the decoder batch shrinks to the number of people.
3. Show each mask's `iou` (its predicted quality) next to the label, and hide masks with iou < 0.7.
4. Compute each person's **mask area** and print it per track id. That's a better "how big / how close" signal than the box.
5. Build the classic SGIE version (`PROCESS_MODE_CLIP_OBJECTS`, one crop per object) and measure the difference from deep dive 1.

## Jetson notes

- `tiny` or `small` on Orin. The two Python steps receive CPU tensors on Jetson (lesson 07 notes).
- The C++ custom processor is plain CPU code and builds unchanged on aarch64.

**Next →** [Phase 2: roadmap](../../docs/roadmap.md)
