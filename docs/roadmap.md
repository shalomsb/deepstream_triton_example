# Roadmap

Phase 1 (lessons 00–09) covers the core loop: **sources → batch → infer → track → draw → output**, with nvinfer, Triton, ensembles, dense outputs and promptable segmentation.

## Phase 2: analytics and composition (proposed)

| # | Lesson | New ideas |
|---|---|---|
| 10 | Secondary classifier (vehicle make / colour) | SGIE, `process-mode: 2`, `operate-on-gie-id`, classifier meta |
| 11 | Lines and zones | `Flow.analyze()` / nvdsanalytics: line crossing, ROI counts, direction |
| 12 | How far is it? (YOLO26 + metric depth) | two PGIEs on one frame, combining object + dense meta |
| 13 | Events to Kafka / MQTT | `Flow.publish()`, nvmsgconv schemas, event metadata |
| 14 | Track anything SAM3 finds | SAM3 boxes → C++ parser path → NvDCF; mask tracking |
| 15 | Smart recording | record N seconds around an event |
| 16 | Pose / segmentation models | instance masks via nvinfer `network-type: 3` |

## Phase 3: production

- Jetson end-to-end (Orin Nano → Thor): power modes, DLA (Orin), VIC vs GPU scaling
- Dynamic sources: add/remove cameras at runtime (`nvmultiurisrcbin` REST API)
- Performance engineering: Nsight Systems, NVTX in probes, `interval`, batch sizes, INT8 / FP8
- Triton at scale: one server, many pipelines, metrics in Prometheus/Grafana
- A web UI: FastAPI + WebSocket stream (as in `metric_deapth` / `sam3-deepstream-app`)
- Testing pipelines in CI

**Have a pipeline you want?** Open an issue describing the input, the model(s) and the output you need, or write it yourself using [lesson_template.md](lesson_template.md).
