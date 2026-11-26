# nvinfer / nvinferserver config cheat sheet

`nvinfer` reads **YAML** (`property:` section, `key: value`) or **INI** (`[property]`, `key=value`).
`nvinferserver` reads **protobuf text** (`infer_config { ... }`). Same ideas, different names:

| Concept | nvinfer (YAML) | nvinferserver (protobuf) |
|---|---|---|
| model | `onnx-file`, `model-engine-file` | `backend.triton.model_name` + `model_repo.root` |
| precision | `network-mode: 0/1/2` (FP32/INT8/FP16) | decided when the plan is built (`trtexec --fp16`) |
| batch | `batch-size` | `max_batch_size` |
| id | `gie-unique-id` | `unique_id` |
| scale | `net-scale-factor` | `preprocess.normalize.scale_factor` |
| mean | `offsets: 123.7;116.3;103.5` | `normalize.channel_offsets: [..]` |
| colour | `model-color-format: 0/1/2` (RGB/BGR/GRAY) | `network_format: IMAGE_FORMAT_RGB/BGR/GRAY` |
| layout | (NCHW) | `tensor_order: TENSOR_ORDER_LINEAR/NHWC` |
| letterbox | `maintain-aspect-ratio: 1`, `symmetric-padding: 1` | `maintain_aspect_ratio: 1`, `symmetric_padding: 1` |
| dynamic dims | `infer-dims: 3;640;640` | (from `config.pbtxt`) |
| task | `network-type: 0/1/2/3/100` (det/cls/seg/inst-seg/other) | `postprocess { detection / classification / segmentation / other }` |
| custom parser | `parse-bbox-func-name` + `custom-lib-path` | `detection.custom_parse_bbox_func` + `custom_lib.path` |
| classes | `num-detected-classes` | `detection.num_detected_classes` |
| clustering | `cluster-mode: 1/2/3/4` (DBSCAN/NMS/both/none) | `simple_cluster / dbscan / nms` |
| threshold | `[class-attrs-all] pre-cluster-threshold` | `simple_cluster.threshold` (or `per_class_params`) |
| raw tensors | `output-tensor-meta: 1` | `output_control.output_tensor_meta: true` |
| skip frames | `interval` | `input_control.interval` |
| primary/secondary | `process-mode: 1/2` | `input_control.process_mode: PROCESS_MODE_FULL_FRAME/CLIP_OBJECTS` |

**Preprocessing formula (both):** `y = scale × (x − offset)` per pixel. That's *one* scale for all channels, so ImageNet's per-channel std needs a Python/ONNX step (lessons 07, 08).

**Config values vs element properties:** some keys are also element properties (`batch-size`, `interval`, `gpu-id`, `unique-id`, `model-engine-file`). Properties win over the file, which is how `flow.infer(cfg, interval=2)` and `Flow`'s automatic `batch-size` work.

Full reference: DeepStream docs → *Gst-nvinfer* and *Gst-nvinferserver* plugin pages, and `includes/nvdsinferserver_config.proto` in the DeepStream tree.
