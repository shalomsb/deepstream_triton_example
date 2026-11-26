# models/

Filled by `./docker/launch.sh -m <target>` — **not in git** (see `.gitignore`).

```
models/
├── trafficcamnet/        copied from the DeepStream samples on first run of lesson 03/04
├── yolo26/               yolo26s.onnx + labels.txt (+ the nvinfer engine cache)
├── rfdetr/               rfdetr_medium.onnx (the plan goes to triton/model_repo/rfdetr/1/)
└── depth_anything_v2/    depth_anything_v2.onnx + variant.txt (+ engine cache)
```

nvinfer saves the TensorRT engine it builds **next to the ONNX** (`<onnx>_b<batch>_gpu<id>_<precision>.engine`).
That's why models live here, on the host, and not inside the container.
