# pyservicemaker cheat sheet

Checked against the open-source DeepStream 9.2 tree (`src/service-maker/sources/python/`). `flow.py` is plain Python (~1300 lines) and well worth reading once.

## Flow API: verbs

Every verb adds elements, links them to the previous step, and returns a **new** Flow. Keyword arguments become element properties (`file_loop=True` → `file-loop`).

| Verb | Builds | Notes |
|---|---|---|
| `capture([uri], **src_props)` | 1× `nvurisrcbin` per URI | no muxer: single stream, raw |
| `batch_capture(uris \| "sources.yaml", width, height, live_source, file_loop, batched_push_timeout, ...)` | N× `nvurisrcbin` + `nvstreammux` | batch-size = number of sources; `compute-hw=1` (GPU) on the mux |
| `inject([BufferProvider])` | `appsrc` (+ convert to NVMM) | feed your own frames |
| `batch(**mux_props)` | `nvstreammux` | after `capture()`/`inject()` |
| `infer(config, with_triton=False, **props)` | `nvinfer` / `nvinferserver` | sets `batch-size` to the flow's batch size |
| `track(ll_lib_file=, ll_config_file=, tracker_width=, tracker_height=)` | `nvtrackerbin` | |
| `analyze(config)` | `nvdsanalytics` | lines, ROIs, crowding |
| `preprocess(config, tensor_generator=None)` | `nvdspreprocess` | custom ROI / tensor prep |
| `apply(template_config, template_lib)` | `nvdsvideotemplate` | custom C++ video lib |
| `attach(what, name="", properties=None)` | a probe on the current element's src pad | `what` = `Probe(...)` or a built-in name (`"measure_fps_probe"`) |
| `fork()` | `tee` | then call verbs on the fork for parallel branches |
| `render(mode=DISPLAY\|DISCARD\|STREAM, enable_osd=True, **sink_props)` | [tiler] → convert → `nvdsosd` → sink | tiler only if batch > 1 (`width`/`height` go to the tiler) |
| `encode("file:///x.mp4" \| "rtsp://:8554" \| "udp://...", codec_type="h264", bitrate=...)` | convert → OSD → encoder → mux → sink | **no tiler**: tile first for batch > 1 ([`flow_ext.tile`](../apps/common/flow_ext.py)) |
| `retrieve(BufferRetriever)` | convert → RGB → `appsink` | pull frames out of the pipeline |
| `publish(msg_conv_config=, msg_broker_proto_lib=, msg_broker_conn_str=, topic=)` | `nvmsgbrokersinkbin` | Kafka / MQTT / ... |
| `flow()` | start + wait | blocks; use [`common/runner.py`](../apps/common/runner.py) for Ctrl-C |

Need an element Flow has no verb for? [`flow_ext.insert(flow, "factory", props)`](../apps/common/flow_ext.py).

## Pipeline API

```python
p = Pipeline("name")
p.add("nvurisrcbin", "src", {"uri": uri})           # factory, name, properties
p.link(("src", "conv"), ("vsrc_%u", ""))            # (from, to), (src pad template, sink pad template)
p.link(("conv", "mux"), ("", "sink_%u"))            # request pad on the muxer
p.link("mux", "infer", "osd", "sink")               # simple chain
p.attach("infer", Probe("x", MyOperator()))         # probe on infer's src pad
p.attach("infer", "measure_fps_probe", "fps")       # built-in probe by name
p["infer"].set({"interval": 2}); p["infer"].get("interval")
p.start().wait();  p.stop()
Flow(p, streams=["mux"])                            # continue with the Flow API
```

## Three kinds of probe

| Base class | Method | Sees | Use for |
|---|---|---|---|
| `BatchMetadataOperator` | `handle_metadata(batch_meta)` | metadata (read/write) | counting, labels, HUD, creating objects |
| `BufferOperator` | `handle_buffer(buffer) -> bool` | **metadata + pixels** | painting, pixel analysis. **Return True** or the buffer is dropped |
| `BufferObserver` | `handle_buffer(buffer)` | read-only | measuring |

Wrap any of them: `Probe("name", instance)`. DeepStream 9.2 can also register Python probes by name (`@pyservicemaker.probe(...)`); this course doesn't use that, to stay 9.1-compatible.

## Metadata

```python
for frame in batch_meta.frame_items:        # ITERATOR: once, no len()
    frame.source_id, frame.batch_id, frame.frame_number, frame.buffer_pts
    frame.source_width, frame.pipeline_width ...
    for obj in frame.object_items:          # ITERATOR
        obj.class_id, obj.confidence, obj.object_id, obj.label, obj.tracker_confidence
        obj.rect_params.left/top/width/height/border_width/border_color
    for um in frame.tensor_items:           # raw model outputs
        layers = um.as_tensor_output().get_layers()   # {name: Tensor} (DLPack)
obj = batch_meta.acquire_object_meta(); ...; frame.append(obj)
dm = batch_meta.acquire_display_meta(); dm.add_text(osd.Text()); frame.append(dm)
```

## Pixels and tensors

| | How | Details |
|---|---|---|
| frame pixels | `buffer.extract(frame.batch_id)` in a `BufferOperator` | **RGB NVMM only** (convert first), HWC uint8, strided, GPU, writable |
| model outputs | `get_layers()` | GPU pointer if present, else host; FP32/FP16/INT8/INT32/INT64 only |
| → torch | `torch.from_dlpack(t)` | zero-copy; `.clone()` to keep beyond the probe |
| after writing | `torch.cuda.current_stream().synchronize()` | before returning from the probe |

## OSD names: the classic trap

| `osd.Text()` (HUD) | `obj.text_params` (`osd.TextParams`) |
|---|---|
| `.font` | `.font_params` |
| `.set_bg_color` | `.set_bg_clr` |
| `.bg_color` | `.text_bg_clr` |

- Both `display_text` setters take a `str`.
- Raw struct members: read → modify → assign back.
- One display meta holds **16** of each element type; `add_*` silently drops the 17th ([`draw.Overlay`](../apps/common/draw.py) chunks for you).
- Don't set `osd.Mask.mask_array` from numpy: DeepStream `g_free()`s mask memory.

## Gotchas (each cost someone an afternoon)

1. `flow()` ignores Ctrl-C → run in a child process; stop with `pipeline.stop()` ([runner.py](../apps/common/runner.py)).
2. Python-created objects are **never tracked**: `FrameMetadata` has no `bInferDone` setter (still true in 9.2). Use a C++ parser.
3. `measure_fps_probe` on a **sink** → `RuntimeError: Probe failure`. Attach it before `render()`.
4. `pipeline[name]` is a service-maker node, not a `Gst.Element`. No `gi` pad probes.
5. Tee branches / dynamic sources → set `async=False` on **every** sink, or the pipeline stays PAUSED.
6. Inside a venv, pyservicemaker isn't visible → install its wheel in the venv (this image uses no venv).
