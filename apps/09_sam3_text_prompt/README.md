# 09 · SAM3: segment anything by text prompt

> Type `"person"`, `"red car"` or `"dog on a leash"` and get pixel masks of every match, live. SAM3 is an **open-vocabulary** segmenter: a five-step Triton ensemble with a text encoder that only runs when the prompt changes. It's the most advanced pipeline in Phase 1, and it reuses everything from lessons 06–08.

**You will learn**
- multi-model ensembles (preprocess → vision encoder → decoder → postprocess)
- **caching expensive work** (the text encoder) inside a Triton Python step
- talking to Triton Python steps from your app (they're separate processes)
- instance masks in pyservicemaker, the safe way (GPU painting, not `osd.Mask`)
- changing the model's behaviour **at runtime** without restarting the pipeline

## Run it

```bash
# once: accept the licence at https://huggingface.co/facebook/sam3, then
HF_TOKEN=hf_xxx ./docker/launch.sh -m sam3          # export + 3 TensorRT builds (takes a while)

./docker/launch.sh -r apps/09_sam3_text_prompt/app.py --prompt "person"
#   then type in the terminal:   car            -> segments cars
#                                red umbrella   -> segments red umbrellas
#                                0.5            -> stricter score threshold
```

## What is running

```
nvstreammux (1280x720) ─▶ nvinferserver (NHWC uint8, no scaling) ─▶ nvvideoconvert ─▶ RGB ─▶ SamOverlay ─▶ OSD
                               │                                                                    │
                               ▼                                                       paint masks (GPU)
┌──────────────────────── Triton: sam3_ensemble ─────────────────────────────┐        + boxes/labels as
│ sam3_preprocess (Python)                                                   │          ObjectMetadata
│   frame -> 1008x1008, x/127.5-1          prompt file ─▶ tokenizer ─▶       │
│   text_encoder.plan  (TensorRT, runs ONLY when the prompt changes)         │
│ sam3_vision_encoder (TRT)  -> FPN features 288² / 144² / 72²               │
│ sam3_decoder (TRT)         -> 200 candidates: masks 288², boxes, logits,   │
│                               presence ("is the prompt in this image?")    │
│ sam3_postprocess (Python)  score = σ(logit)·σ(presence) > threshold        │
└──────────────────── masks [K,288,288] · boxes [K,4] · scores [K] ─────────┘
```

## Three ideas worth stealing

**1. Cache what doesn't change.** The prompt changes maybe once a minute; frames arrive 30 times a second. So the text encoder is not an ensemble step. `sam3_preprocess` loads `text_encoder.plan` with the TensorRT Python API and runs it only when the prompt changes, serving cached GPU tensors otherwise. (This idea comes from the original `sam3-deepstream-app`.)

**2. Control Triton steps through a file.** Triton Python models run in separate **stub processes**, so a Python variable in your app is invisible to them. The app writes `out/sam3_control.json` atomically (write a temp file, then rename), and both Python steps re-read it only when its mtime changes:

```json
{"prompt": "red umbrella", "threshold": 0.3}
```

Typing in the terminal updates that file. The parent process reads the keyboard (see `prompt_console`), the child process runs the pipeline, and Triton's stubs read the file.

**3. Paint masks, don't attach them.** `paint_masks()` upsamples the K masks (288² → 1280×720), thresholds them (logit > 0 ⇔ p > 0.5), picks a colour per instance and blends **into the frame on the GPU**, exactly like lesson 08. Boxes and labels become normal `ObjectMetadata` that `nvdsosd` draws. Why not `obj.mask_params`? DeepStream `g_free()`s mask memory when metadata is recycled (`nvdsmeta_pool.c`), and a Python array doesn't belong to glib.

## Deep dive

**Why 1008×1008?** It's SAM3's native training resolution, so masks and boxes are the most accurate there. The 1280×720 frame is squashed into the square (`maintain_aspect_ratio: 0`). Because masks and boxes come back **normalised to the whole image**, mapping them onto the frame is a plain resize. Undoing the squash is free.

**The presence head.** Besides per-instance logits, SAM3 predicts whether the concept appears in the image at all. Multiplying both suppresses hallucinations: prompt "giraffe" on a street and presence ≈ 0 kills every candidate at once.

**No tracker here.** These objects come from a Python probe, so `bInferDone` is false and nvtracker would ignore them (lesson 04). Phase 2 shows how to track SAM3 detections.

**Batch 1.** The engines are built for one stream (`max_batch_size: 1`). SAM3 is heavy: on smaller GPUs try `interval: 1` in [`configs/infer_sam3.txt`](configs/infer_sam3.txt) to segment every other frame.

## Try it yourself

1. Try `"person wearing a backpack"` vs `"backpack"`. How specific can a prompt get?
2. Lower the threshold to `0.1`. What false positives appear, and does the presence head stop them?
3. Time `handle_buffer` with 1 vs 10 instances. Where does `paint_masks` spend its time?
4. Show only the largest instance (hint: `masks.sum((1, 2))`).
5. Add a second prompt slot: two control files, two colours.

## Jetson notes

- SAM3 at 1008² is a big model: measure first, and use `interval` to segment every N-th frame on Orin. The Python steps receive CPU tensors on Jetson (lesson 07 notes).

**Next →** [10 · Segment every detection: RF-DETR → SAM2](../10_rfdetr_sam2/README.md)
