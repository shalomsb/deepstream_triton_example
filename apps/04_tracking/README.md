# 04 · Tracking

> Detection tells you *what* is in a frame. Tracking tells you that the car in frame 120 is **the same car** as in frame 119. Once objects have identities you can count, measure dwell time, and draw where they have been.

**You will learn**
- `nvtracker`: one library, several algorithms (IOU, NvSORT, NvDCF, NvDeepSORT)
- `object_id`, the identity that makes analytics possible
- running the detector on only some frames (`interval`) and letting the tracker fill the gaps
- keeping state across frames in a probe (trails)
- **the `bInferDone` rule**: why a tracker sometimes ignores your detections

## Run it

```bash
./docker/launch.sh -r apps/04_tracking/app.py                    # NvDCF (default)
./docker/launch.sh -r apps/04_tracking/app.py --tracker iou      # compare: simplest tracker
./docker/launch.sh -r apps/04_tracking/app.py --interval 3       # detector on 1 of 4 frames
```

## What is running

```
... ─▶ nvinfer ─▶ ┌─────────────────────────────────────────┐ ─▶ Trails (probe) ─▶ OSD ─▶ sink
                  │ nvtracker (libnvds_nvmultiobjecttracker) │
                  │  match detections to existing tracks     │
                  │  predict tracks on frames w/o detections │
                  │  assign object_id, tracker_confidence    │
                  └─────────────────────────────────────────┘
```

| `--tracker` | How it matches | Cost | Good for |
|---|---|---|---|
| `iou` | box overlap only | ~0 | high-FPS detector, slow motion |
| `nvsort` | Kalman filter + IOU | low | general use, crowded scenes |
| `nvdcf` | + visual correlation filter (follows appearance) | medium | `interval > 0`, occlusions |
| `nvdcf_accuracy` | + more features | higher | when quality matters most |

## The code, explained

```python
flow = flow.infer(PGIE_CONFIG, interval=args.interval)        # kwargs override the config
flow = flow.track(ll_lib_file=TRACKER_LIB, ll_config_file=tracker_cfg,
                  tracker_width=640, tracker_height=384)        # -> nvtrackerbin
flow = flow.attach(what=Probe("trails", Trails(labels)))        # AFTER track() -> IDs exist
```

The probe keeps a `deque` of points per `(source_id, object_id)`. **Always key state by source too**: track IDs are only unique per stream. It draws the history with `osd.Line`s; [`Overlay`](../common/draw.py) splits them across several display metas automatically, because one meta holds at most 16 lines.

## Deep dive

**1. `interval` + tracker = cheap FPS.** With `--interval 3` the detector runs on 25% of frames. On the other 75%, NvDCF predicts every box from its appearance model. On a busy GPU this is the single biggest speed knob you have. Watch the boxes between detections: they still move.

**2. `tracker-width/height`.** NvDCF works on a downscaled copy of the frame. 640×384 is a good default; bigger is more accurate but slower. The value must be a multiple of 32.

**3. The `bInferDone` rule (read this twice).** nvtracker only *associates* detections on frames where `frame_meta.bInferDone == True`. On other frames it just predicts.

- nvinfer/nvinferserver set the flag when **they** create the objects (detector, classifier or segmentation postprocess).
- If you create objects yourself in a Python probe from raw tensors, the flag stays `False`, and **every object keeps `object_id = UNTRACKED`**.
- pyds could set `frame.bInferDone = True`. pyservicemaker's `FrameMetadata` has **no setter**. That's still true in DeepStream 9.2 (checked in the open-source `service-maker/sources/python/src/bindings/metadata.h`).

So the rule for pyservicemaker: **if you want tracking, let the inference element create the objects**, with a custom C++ bbox parser. Lessons 05–07 do exactly that with one shared parser, [`parsers/nvdsparsebbox_det6.cpp`](../../parsers/nvdsparsebbox_det6.cpp).

**4. The tracker changes your boxes.** NvDCF smooths and predicts boxes, so `rect_params` after the tracker is the tracker's estimate, not the raw detector box. For raw detections, attach your probe *before* `.track()`.

## Try it yourself

1. Run `--tracker iou --interval 3`, then `--tracker nvdcf --interval 3`. Describe the difference in one sentence.
2. Count **unique** cars per source (a `set` of IDs) and show it in the HUD.
3. Print how many frames each ID lived when it disappears. That's dwell time, the base of most retail analytics.
4. Make the trail fade: shorter lines for older points, or colour by age.

## Jetson notes

- NvDCF's visual tracker costs GPU time. On Orin Nano prefer `nvsort` or `iou` with a small `interval`.

**Next →** [05 · YOLO26 with nvinfer](../05_yolo26_nvinfer/README.md)
