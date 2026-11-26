# 01 · Hello DeepStream

> Decode a video on the GPU and put it on the screen, first with the Flow API (3 lines), then with the Pipeline API (every element by hand).

**You will learn**
- what a GStreamer pipeline is: elements, pads, links
- why DeepStream frames live in **NVMM** (GPU memory) and never touch the CPU
- the two pyservicemaker styles, **Flow** (declarative) and **Pipeline** (explicit), and when to use each
- how to make Ctrl-C stop a pipeline cleanly

## Run it

```bash
./docker/launch.sh -r apps/01_hello_video/app.py                 # Flow API
./docker/launch.sh -r apps/01_hello_video/app_pipeline.py        # Pipeline API, same result
./docker/launch.sh -r apps/01_hello_video/app.py -o file         # headless -> out/01_hello_video.mp4
./docker/launch.sh -r apps/01_hello_video/app.py -i rtsp://<camera>/stream
```

## What is running

```
 file://...mp4                        GPU memory (NVMM) from here on
     │                   ┌──────────────────────────────────────────────────────────┐
     ▼                   │                                                          │
┌─────────────┐  vsrc_0  │ ┌────────────────┐    ┌─────────┐    ┌─────────────────┐ │
│ nvurisrcbin │─────────▶│ │ nvvideoconvert │───▶│ nvdsosd │───▶│  nveglglessink  │ │
│ demux+NVDEC │          │ │  NV12 → RGBA   │    │ (draws) │    │ (nv3dsink/Jetson)│ │
└─────────────┘          │ └────────────────┘    └─────────┘    └─────────────────┘ │
                         └──────────────────────────────────────────────────────────┘
```

| Element | Job |
|---|---|
| `nvurisrcbin` | A *bin* (a box of elements): reads `file://`, `rtsp://` or `http://`, demuxes it and decodes on **NVDEC**, the GPU's hardware video decoder. Its output is a GPU frame. |
| `nvvideoconvert` | Converts colour format and size on the GPU (or on **VIC**, a separate scaling chip, on Jetson). |
| `nvdsosd` | Draws boxes and text from DeepStream metadata. Nothing to draw yet; lesson 03 adds detections. |
| `nveglglessink` | Shows the frame in a window (on Jetson, `nv3dsink`). |

## The code, explained

**Flow API** ([app.py](app.py)):

```python
flow = Flow(Pipeline("lesson01-hello"))
flow = flow.capture(args.input[:1])                         # -> nvurisrcbin  (--loop adds file_loop=True)
return add_output(flow, args)                              # -> render() / encode()
```

Every Flow verb **adds elements, links them to the previous step and returns a new Flow**. Keyword arguments become element properties, with `_` turned into `-` (`file_loop=True` sets `file-loop`).

**Pipeline API** ([app_pipeline.py](app_pipeline.py)):

```python
pipeline.add("nvurisrcbin", "src", {"uri": uri})
pipeline.add("nvvideoconvert", "convert")
pipeline.add("nvdsosd", "osd")
pipeline.add("nveglglessink", "sink", {"sync": True})
pipeline.link(("src", "convert"), ("vsrc_%u", ""))   # dynamic pad -> link via its TEMPLATE
pipeline.link("convert", "osd", "sink")
```

| Use **Flow** when… | Use **Pipeline** when… |
|---|---|
| the pipeline is a standard chain (source → infer → track → render) | you need an element Flow has no verb for (USB camera caps, `tee` tricks, `valve`) |
| you are prototyping | you want exact control of every property and every link |

You can mix them: build part of the graph with Pipeline, then continue with Flow. [`apps/common/flow_ext.py`](../common/flow_ext.py) does exactly that, and lesson 02 uses it for a USB camera.

## Deep dive

**1. Why `file://`?** `nvurisrcbin` takes a URI, not a path. The URI scheme picks the plumbing: `rtsp://` builds an RTSP client with a jitter buffer and reconnection, `file://` builds a demuxer. `common/cli.py` turns plain paths into `file://` URIs for you.

**2. Dynamic pads.** A file can hold video, audio, subtitles… so `nvurisrcbin` only knows which output pads to create after it has read the stream. It creates them later ("sometimes pads": `vsrc_0`, `asrc_0`). Linking by template name (`"vsrc_%u"`) tells pyservicemaker to connect the pad when it appears. Linking to a literal `"vsrc_0"` fails, because that pad doesn't exist yet. The same rule applies to `nvstreammux` request pads (`sink_%u`) in lesson 02.

**3. NVMM: zero-copy.** Caps such as `video/x-raw(memory:NVMM), format=NV12` mean "this buffer holds a pointer to GPU memory". NVDEC writes the frame into GPU memory, and every element after it works on that same memory, so a 1080p frame is never copied to the CPU. Keeping frames in NVMM is the most important performance habit in DeepStream.

**4. Ctrl-C.** `flow()` blocks inside C++, so Python never gets a chance to handle SIGINT. [`common/runner.py`](../common/runner.py) runs the pipeline in a child process. On Ctrl-C it calls `pipeline.stop()` (PLAYING → NULL) instead of killing the process. This matters from lesson 06 on: Triton models unload cleanly instead of printing *"Non-graceful termination detected"*.

**5. See what you built.** `launch.sh` sets `GST_DEBUG_DUMP_DOT_DIR=/workspace/out/graphs`, and pyservicemaker writes a `.dot` graph of the pipeline when it starts:

```bash
./docker/launch.sh -d
dot -Tpng out/graphs/*ds_cpp_app_running.dot -o out/graphs/lesson01.png
```

Compare the Flow graph with the Pipeline graph: they should match.

## Try it yourself

1. Run `app.py` with `--loop`. Which property did that set, on which element?
2. In `app_pipeline.py`, change the `sink` to `fakesink` and add `{"sync": False}`. How fast does the file finish now? (Lesson 02 measures FPS.)
3. Insert a `nvvideoconvert` + `capsfilter` with caps `video/x-raw(memory:NVMM), width=640, height=360` before `nvdsosd`. What happens to the window?
4. Open the `.dot` graph. Find the elements *inside* `nvurisrcbin`.

## Jetson notes

- The sink is `nv3dsink` (`Flow.render()` and `app_pipeline.py` pick it automatically from `platform.machine()`).
- `nvvideoconvert` uses the VIC engine by default, which frees the GPU for inference.

**Next →** [02 · Multi-stream](../02_multi_stream/README.md)
