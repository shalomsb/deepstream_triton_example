# What has been verified and how

This course was written on a machine **without an NVIDIA GPU**. Everything that could be checked without one was checked, against real code and real models. The rest is listed honestly below, as a checklist for the first GPU run.

## Verified while writing

| What | How |
|---|---|
| Every pyservicemaker call (Flow verbs, kwargs routing, probes, `extract`, `get_layers`, OSD bindings) | read against NVIDIA's open-source DeepStream **9.2.0** tree (`src/service-maker/sources/python/` + `core/`) |
| Same calls exist in **9.1** | 9.1.0 public headers (`buffer.hpp`, `buffer_probe.hpp`, `metadata.hpp`) define the same interfaces; 9.1 → 9.2 header changes are additive |
| `bInferDone` has no Python setter (9.2) | `bindings/metadata.h`, `gstnvinferserver_meta_utils.cpp`, `gstnvinfer_meta_utils.cpp` |
| nvinfer / nvinferserver undo letterbox for parser output | `gstnvinfer_meta_utils.cpp:76`, `gstnvinferserver_meta_utils.cpp:121` |
| every nvinferserver config field name | `includes/nvdsinferserver_*.proto` (9.2) |
| **YOLO26x** (default; also checked 26s) export → `[B,300,6]` with `nms=False` (and `[B,84,8400]` without!) | Ultralytics 8.4.219, CPU export; ONNX vs PyTorch on a test image: same detections within a few px; dynamic batch OK |
| **det6 parser** | compiled against the 9.2 DeepStream headers; host unit test (thresholds, clipping, padding rows, class range, layer lookup by shape) |
| **RF-DETR Large** export + ensemble maths | rfdetr 1.12.1 CPU export (`input [B,3,704,704]`, `dets [B,300,4]`, `labels [B,300,91]`); our `normalize()` + onnxruntime + our `decode()` vs `RFDETRLarge().predict()`: same classes/scores, boxes ±3 px (Medium 576 checked too) |
| **Depth Anything V2** export | transformers 5.24, CPU; ONNX vs torch rel. error 1.5e-5; dynamic batch; near > far semantics |
| `paint_depth()` / `paint_masks()` | CPU tests with **strided** frames (pitch padding untouched) |
| Triton Python steps (RF-DETR, SAM3) | `triton/tests/test_python_models.py` |
| **Depth Pro** (v1) ONNX surgery | 147 LayerNorm chains fused, input fixed, outputs renamed; onnxruntime CPU: edited vs original graph **bit-identical** (rel. error 0.0); output is metres (2.1–17.7 m on a street photo) |
| **Depth Pro 2** S | `auto_s_fp16` 384×672: output surgery identical (`array_equal`); FP16 graph vs FP32 focal + S graph AbsRel 6e-4; preprocessing = RGB/255 confirmed from the exporter's runtime |
| `test_depth_model.py` | ran end-to-end on CPU (onnxruntime backend) for Depth Anything V2 and Depth Pro 2 S: stats, focal/FOV, PNG, bench. The TensorRT backend needs a GPU |
| **SAM2** chain (lesson 10) | SAM2.1-tiny exported on CPU with torch 2.15 via `sam2_export.py` (dynamic box axis kept); RF-DETR Large → packed boxes → `boxes_to_prompts` → encoder → replicator → decoder → `paint_masks`: 94–99% of each mask inside its box, IoU 0.80–0.96 |
| SAM2 box packer (C++) | compiled against the 9.2 `nvdsinferserver` headers, exports `CreateInferServerCustomProcess` |
| SAM3 exporter | `jamjamjon/usls` pinned commit, arguments and tensor names read from source; configs match the 1008 pipeline of `sam3-deepstream-app` |
| Python syntax / shell scripts | `py_compile` on every file, `bash -n` + `shellcheck` on every script |

## First GPU run: please tick these off

- [ ] `./docker/launch.sh -b` builds on 9.1, then `DS_VERSION=9.2`
- [ ] `00_check_env` all green
- [ ] 01 `app.py` and `app_pipeline.py` show video; `-o file` writes a playable MP4; `-o rtsp` plays in VLC
- [ ] 02 with 4 and 16 streams; `--sources sources.yaml`; `usb_camera.py` with a webcam
- [ ] 03 TrafficCamNet engine is cached in `models/trafficcamnet/` (second start is fast)
- [ ] 04 IDs persist; `--interval 3` keeps boxes moving; trails draw >16 segments
- [ ] 05 `app.py` shows IDs; `app_python_parser.py` shows the red "no track IDs" banner
- [ ] 06 C API and `--grpc` both work; `curl` endpoints answer
- [ ] 07 ensemble loads (`strict_model_config`: dims `[300,4]`/`[300,91]` match the plan)
- [ ] 08 split/blend/depth modes; FP16 depth looks sane (else `network-mode: 0`)
- [ ] 08 `-m depthpro` engine build in FP16 gives sane depth (`test_depth_model.py --model depthpro --compare`)
- [ ] 08 `-m depthpro2` builds all 4 engines; `--compare` says OK for each; app runs `--size s` and `--size b`
- [ ] 09 SAM3 builds at 1008; typing a prompt changes masks within a second
- [ ] 10 `-m sam2` builds all 4 sizes; `--sam2 tiny` and `--sam2 large` both run; mask colours match box colours; `--classes person` limits masks
- [ ] Ctrl-C on 06/07/09 exits cleanly (no *Non-graceful termination*)
- [ ] Jetson: 01–05 on Orin and Thor

Found a difference? Fix it in the lesson and note it here: this page is the course's memory.
