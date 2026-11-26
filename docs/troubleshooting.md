# Troubleshooting

## First: look at the graph

`launch.sh` sets `GST_DEBUG_DUMP_DOT_DIR=/workspace/out/graphs`, and pyservicemaker writes the pipeline graph there when it starts:

```bash
./docker/launch.sh -d
dot -Tpng out/graphs/$(ls -t out/graphs | head -1) -o out/graphs/latest.png
```

More logging: `GST_DEBUG=3` (warnings), `GST_DEBUG=nvinfer:5`, `GST_DEBUG=*:4` (noisy).

## Symptoms → causes

| Symptom | Likely cause | Fix |
|---|---|---|
| Ctrl-C does nothing | `flow()` blocks in C++ | run through `common/runner.py` |
| *Non-graceful termination detected* (Triton) | process killed, not stopped | `runner.py` calls `pipeline.stop()` |
| window never opens, no error | no `DISPLAY` / `xhost` | `-o file`, or `xhost +local:root` on the host |
| `nveglglessink` / EGL errors in Docker | X11 socket not mounted, or NVIDIA graphics capability missing | use `launch.sh` (mounts `/tmp/.X11-unix`) |
| stuck in PAUSED | a `tee` branch / dynamic source + sink with `async=True` | set `async=False` on every sink |
| `pad template not found` / link failed | literal pad name (`sink_0`) | link by template: `"sink_%u"`, `"vsrc_%u"` |
| `object of type 'iterator' has no len()` | `len(frame.object_items)` | loop and count, or `list(...)` |
| second loop over objects is empty | iterators are single-use | `objs = list(frame.object_items)` |
| `AttributeError ... font_params` / `set_bg_color` | `osd.Text` vs `osd.TextParams` names | see [cheat sheet](pyservicemaker_cheatsheet.md#osd-names-the-classic-trap) |
| only 16 lines/labels drawn | display meta limit | `common/draw.Overlay` (auto-chunks) |
| `RuntimeError: Probe failure` | `measure_fps_probe` on a sink | attach before `render()` |
| all objects `ID` = untracked | objects created in Python → `bInferDone` false | C++ parser (lesson 05) |
| detects nothing | wrong preprocessing (scale, colour, letterbox) or threshold | compare with how the model was trained |
| boxes shifted / squashed | letterbox mismatch between config and model | `maintain-aspect-ratio` + `symmetric-padding` |
| everyone is a "bicycle" | COCO-80 vs COCO-91 labels | `common/labels.py` |
| `[det6] no float output layer of shape [N,6]` | model doesn't speak det6 | export with the contract (`nms=False` for YOLO26) |
| `Only RGB format is supported for being extracted` | `extract()` on NV12 | `flow_ext.to_rgb()` before the probe |
| engine rebuilt on every start | ONNX outside `models/`, or batch/precision mismatch | keep models in `models/`; check the `_bN_gpu0_fp16` name |
| Triton: *unexpected shape* / *dims mismatch* | `config.pbtxt` ≠ plan | fix dims; `strict_model_config` tells you exactly |
| Triton Python step: *No module named torch* | wrong interpreter / venv | this image installs into the system Python on purpose |
| slow ensemble | Python steps copying through CPU | `FORCE_CPU_ONLY_*_TENSORS: "no"` + DLPack |
| `ModuleNotFoundError: pyservicemaker` | running inside a venv | `pip install /opt/nvidia/deepstream/deepstream/service-maker/python/pyservicemaker*.whl` |
| plugin missing after install | stale GStreamer registry | `rm -rf ~/.cache/gstreamer-1.0` |

## Still stuck?

1. `./docker/launch.sh -r apps/00_check_env/check_env.py`
2. Shrink the pipeline: remove elements until it works, then add them back one by one.
3. Run the model alone: `./docker/launch.sh -s <model>` + `curl localhost:8000/v2/models/<model>/config`.
