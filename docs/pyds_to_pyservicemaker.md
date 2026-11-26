# From pyds to pyservicemaker

NVIDIA deprecated **pyds** (the `gi` + `pyds` bindings) in DeepStream 9.x. The release notes say "usage of pyservicemaker is recommended instead". No prebuilt pyds wheels exist for 9.x. This page maps one to the other, including what is genuinely still missing.

## Concept map

| pyds | pyservicemaker | Lesson |
|---|---|---|
| `Gst.ElementFactory.make` + `pipeline.add` + `link` | `Pipeline.add(factory, name, props)` + `.link(...)`, or Flow verbs | 01 |
| `uridecodebin` source bin + `pad-added` callback | `nvurisrcbin` + link by template `("vsrc_%u", "")`, or `Flow.capture/batch_capture` | 01–02 |
| `streammux.get_request_pad("sink_%u")` | `link((src, "mux"), ("", "sink_%u"))` | 02 |
| `GLib.MainLoop` + bus callback | `pipeline.start(on_message).wait()` | 01 |
| `pad.add_probe(BUFFER, cb)` + `pyds.gst_buffer_get_nvds_batch_meta(hash(buf))` | `Probe("name", BatchMetadataOperator())` + `attach()` | 02 |
| `l_frame = batch_meta.frame_meta_list; while l_frame: ... .cast()` | `for frame in batch_meta.frame_items` | 02 |
| `NvDsObjectMeta.cast(l_obj.data)` | `for obj in frame.object_items` | 03 |
| `nvds_acquire_obj_meta_from_pool` + `nvds_add_obj_meta_to_frame` | `batch_meta.acquire_object_meta()` + `frame.append(obj)` | 05 |
| `nvds_acquire_display_meta_from_pool` + `NvOSD_TextParams` | `acquire_display_meta()` + `osd.Text()` + `add_text` | 02 |
| `pyds.get_nvds_LayerInfo` + `ctypes` cast | `um.as_tensor_output().get_layers()` → DLPack → `torch.from_dlpack` | 05, 08 |
| `pyds.get_nvds_buf_surface` / `_gpu` (RGBA) | **`BufferOperator` + `buffer.extract(i)`** (RGB, GPU, zero-copy, also on Jetson) | 08 |
| `GstFPSCounter` / `PERF_DATA` | `attach(what="measure_fps_probe", name="fps")` | 02 |
| `appsink` + `new-sample` | `Flow.retrieve(BufferRetriever)` | — |
| `appsrc` + `need-data` | `Flow.inject([BufferProvider])` | — |
| `frame_meta.bInferDone = True` | **not possible** → C++ parser path | 04–05 |

## What's genuinely still missing (9.2)

| Need | Status | Workaround |
|---|---|---|
| Set `bInferDone` on Python-created objects (so nvtracker uses them) | no setter (`metadata.h` binds it read-only for audio only) | C++ bbox parser: inference elements set it themselves (lesson 05) |
| Attach a **mask** to an object from Python | `osd.Mask.mask_array` stores a numpy pointer that DeepStream later `g_free()`s | paint pixels in a `BufferOperator` (lessons 08, 09) |
| `gi` pad probes on a specific element pad | `pipeline[name]` isn't a `Gst.Element` | attach probes per element; add elements with `flow_ext.insert` |
| `valve`, `nvdsmetamux` branch switching | no Flow verbs | Pipeline API: add the elements and link them yourself |

## A correction to older notes

Older pyservicemaker write-ups (including our own ladder notes) say "no pixel access". **That's not true:** a `BufferOperator` probe receives the `Buffer`, and `buffer.extract(batch_id)` returns the frame as a DLPack tensor on the GPU. It's writable and zero-copy, and it works on Jetson too (via EGL), as long as the surface is RGB. See [`service-maker/sources/core/src/buffer.cpp`](https://github.com/NVIDIA/DeepStream) → `Buffer::extract`.

## Migration recipe

1. Replace the pipeline construction with Flow verbs. Keep the Pipeline API for odd bits (USB camera caps, `valve`).
2. Port each pad probe to a `BatchMetadataOperator` attached at the same place.
3. Tensor parsing + tracker → move the parsing into a C++ parser (`parsers/` shows how).
4. Surface access → `BufferOperator` after an RGB conversion.
5. Wrap `start/wait` with [`runner.py`](../apps/common/runner.py) for clean shutdown.
