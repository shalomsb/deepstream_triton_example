# 02 · Many streams, one batch

> Feed 4 (or 8, or 30) videos through one pipeline. The key element is `nvstreammux`, which turns N independent streams into **one batch**, so the GPU runs each model once per batch instead of once per camera.

**You will learn**
- what a **batch** is: one buffer carrying N frames plus their metadata
- `nvstreammux` properties that matter: `batch-size`, `width/height`, `batched-push-timeout`, `live-source`
- per-stream identity: `source_id`, `pad_index`, `frame_number`
- reading metadata in a probe (`BatchMetadataOperator`) and drawing on each frame
- mixing files, RTSP and **USB cameras**, plus YAML source lists
- measuring FPS with the built-in `measure_fps_probe`

## Run it

```bash
./docker/launch.sh -r apps/02_multi_stream/app.py                       # 4 x sample video, 2x2 grid
./docker/launch.sh -r apps/02_multi_stream/app.py -n 8                  # 8 streams, 3x3 grid
./docker/launch.sh -r apps/02_multi_stream/app.py -i a.mp4 rtsp://cam/1 # any mix
./docker/launch.sh -r apps/02_multi_stream/app.py --sources apps/02_multi_stream/sources.yaml
./docker/launch.sh -r apps/02_multi_stream/app.py -n 16 -o none         # how many can you decode?
./docker/launch.sh -r apps/02_multi_stream/usb_camera.py --device /dev/video0
```

## What is running

```
 src0 ─┐
 src1 ─┤   ┌──────────────┐   one buffer   ┌──────────────┐   ┌───────────────┐   ┌─────┐   ┌──────┐
 src2 ─┼──▶│ nvstreammux  │══ [f0 f1 f2 f3] ═▶│ BatchInspector│──▶│ nvmultistream │──▶│ OSD │──▶│ sink │
 src3 ─┘   │ batch-size=4 │   + metadata   │   (probe)    │   │ tiler (2x2)   │   └─────┘   └──────┘
           └──────────────┘                └──────────────┘   └───────────────┘
```

The probe prints the content of a batch every 2 seconds:

```
batch   1210: 4 frame(s) [src0 #1210]  [src1 #1210]  [src2 #1209]  [src3 #1210]
**FPS:  30.01 (29.98)	30.00 (29.99)	29.98 (29.97)	30.01 (29.98)
```

`measure_fps_probe` prints one column per stream every 5 s: *current FPS (average since start)*.

## The code, explained

```python
flow = flow.batch_capture(args.input, width=1280, height=720)   # common.cli.mux_kwargs(args) builds these
#   + live_source=True for RTSP/cameras, file_loop=True with --loop
flow = flow.attach(what="measure_fps_probe", name="fps")                # built-in probe, by name
flow = flow.attach(what=Probe("batch-inspector", BatchInspector()))     # our probe
```

Your first probe:

```python
class BatchInspector(BatchMetadataOperator):
    def handle_metadata(self, batch_meta):
        for frame in batch_meta.frame_items:          # ITERATOR: loop it once, no len()
            ov = Overlay(batch_meta, frame)           # common/draw.py
            ov.text(f"source {frame.source_id} frame {frame.frame_number}", 16, 16)
            ov.commit()                               # -> frame.append(display_meta)
```

- `handle_metadata` runs **once per batch**, on the streaming thread, so keep it fast.
- `frame_items`, `object_items` and `tensor_items` are **iterators**. Calling `len()` on one fails, and a second loop over it sees nothing. If you need the items twice, use `list(...)`.

## Deep dive

**1. Why batch at all?** A GPU is a throughput machine. One `[4,3,H,W]` inference costs far less than four `[1,3,H,W]` ones: fewer kernel launches, bigger matrix multiplies, one TensorRT context. Batching is how DeepStream reaches hundreds of streams per GPU.

**2. `nvstreammux` properties**

| Property | Meaning | Rule of thumb |
|---|---|---|
| `batch-size` | frames per batch | = number of sources (Flow sets it) |
| `width`, `height` | every frame is **scaled** to this | use the resolution your models need; smaller = faster |
| `batched-push-timeout` (µs) | push a partial batch after this wait | ≈ 1/fps (33000 for 30 FPS) |
| `live-source` | sources run in real time | `True` for RTSP/USB, so the mux never waits for a dead camera |

If one RTSP camera stalls, the timeout lets the batch go out without it. Its slot simply isn't in that batch, so **never assume `batch[i]` is camera `i`**. Always read `frame.source_id`.

**3. The new streammux.** DeepStream also has a second muxer (`export USE_NEW_NVSTREAMMUX=yes`). It doesn't scale and it supports mixed resolutions, which saves a resize when your model wants a different size per stream anyway. The classic one is the default and what these lessons use.

**4. The tiler is display-only.** `nvmultistreamtiler` composes the batch into a grid for viewing. Put probes and inference **before** it. After the tiler there is one big frame and per-stream identity is gone.

**5. Mixing APIs: the USB camera.** [`usb_camera.py`](usb_camera.py) builds `v4l2src → caps → videorate → videoconvert → nvvideoconvert → NVMM caps → nvstreammux` with the Pipeline API, then continues with `Flow(pipeline, streams=["mux"])`. The `videorate drop-only=true` is there because some UVC cameras quietly lower their frame rate in low light, and caps alone don't prevent that.

## Try it yourself

1. Run `-n 16 -o none` and watch the FPS. Then add `--width 640 --height 360`. Why does FPS change even though decoding didn't?
2. Point one input at an RTSP URL that doesn't exist. What happens to the other streams with and without `live_source=True`?
3. Change `BatchInspector` to print `frame.pad_index` next to `frame.source_id`. When could they differ?
4. Add a third camera to `sources.yaml`. Which name shows up in the `.dot` graph in `out/graphs/`?

## Jetson notes

- Decoder capacity is a hardware number: check your module's NVDEC limits in [docs/setup_host.md](../../docs/setup_host.md#jetson-orin--thor-jetpack-72). Orin Nano decodes about 1×4K60 or 5×1080p60.
- USB cameras behave the same, but keep `--size` modest on Orin Nano (CPU `videoconvert`).

**Next →** [03 · Your first detector](../03_first_detector/README.md)
