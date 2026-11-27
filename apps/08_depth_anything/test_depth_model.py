#!/usr/bin/env python3
"""Test a depth model ALONE — before (or instead of) putting it in a pipeline.

Runs exactly the preprocessing the nvinfer config feeds (size, scale, colour order),
then prints what the model returned, saves  original | depth  as a PNG, and
optionally benchmarks or compares the TensorRT engine against the ONNX graph.

    # inside the container (./docker/launch.sh -d):
    python3 apps/08_depth_anything/test_depth_model.py --model depthpro2 --size s --res 384x672
    python3 apps/08_depth_anything/test_depth_model.py --model depthpro2 --size b --bench 100
    python3 apps/08_depth_anything/test_depth_model.py --model depthpro2 --compare     # engine vs ONNX
    python3 apps/08_depth_anything/test_depth_model.py --model dav2 --image my_photo.jpg
    python3 apps/08_depth_anything/test_depth_model.py --all                           # every model you have

Backends: "trt" = the TensorRT engine DeepStream will load (GPU),
          "onnx" = the ONNX graph in onnxruntime (CPU in this image: slow but exact),
          "auto" = trt if the engine exists, else onnx.
"""

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.colormap import turbo_lut  # noqa: E402
from common.depth import fov_degrees, paint_depth  # noqa: E402
from common.paths import DS_SAMPLES, MODELS, OUT  # noqa: E402


@dataclass
class Spec:
    name: str
    onnx: Path | None
    engine: Path | None
    height: int
    width: int
    scale: float          # nvinfer net-scale-factor
    offset: float         # nvinfer offsets (same for R, G, B)
    metric: bool          # output in metres?


def spec_for(model: str, size: str = "s", res: str = "384x672") -> Spec:
    if model == "dav2":
        d = MODELS / "depth_anything_v2"
        h, w = map(int, (d / "variant.txt").read_text().split()[1].split("x")) if (d / "variant.txt").exists() else (518, 924)
        metric = (d / "variant.txt").exists() and (d / "variant.txt").read_text().split()[0] != "relative"
        return Spec("dav2", d / "depth_anything_v2.onnx", d / "depth_anything_v2.onnx_b1_gpu0_fp16.engine",
                    h, w, 1 / 255, 0.0, metric)
    if model == "depthpro":
        d = MODELS / "depth_pro" / "onnx"
        return Spec("depthpro", d / "depth_pro.onnx", d / "depth_pro.onnx_b1_gpu0_fp16.engine",
                    1536, 1536, 1 / 127.5, 127.5, True)
    h, w = map(int, res.split("x"))
    d = MODELS / "depth_pro2" / f"{size}_{res}"
    return Spec(f"depthpro2-{size}-{res}", d / "depth_pro2.onnx", d / "depth_pro2.engine", h, w, 1 / 255, 0.0, True)


def preprocess(img: Image.Image, spec: Spec) -> np.ndarray:
    """What nvinfer does: squash-resize (maintain-aspect-ratio 0), RGB, y = scale * (x - offset), NCHW."""
    x = np.asarray(img.resize((spec.width, spec.height), Image.BILINEAR)).astype(np.float32)
    return (spec.scale * (x - spec.offset)).transpose(2, 0, 1)[None].copy()


# ---------------------------------------------------------------- backends ---
class OnnxRunner:
    def __init__(self, path: Path):
        import onnxruntime as ort
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
        self.session = ort.InferenceSession(str(path), providers=providers)
        self.input = self.session.get_inputs()[0].name
        self.outputs = [o.name for o in self.session.get_outputs()]
        self.label = f"onnxruntime ({providers[0]})"

    def __call__(self, x):
        return dict(zip(self.outputs, self.session.run(None, {self.input: x})))


class TrtRunner:
    """Minimal TensorRT 10 runner: torch owns the GPU buffers (same API the SAM3 step uses)."""

    def __init__(self, path: Path):
        import tensorrt as trt
        self.trt = trt
        self.engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(path.read_bytes())
        if self.engine is None:
            raise SystemExit(f"{path}: failed to load (built with another TensorRT version or GPU?)")
        self.ctx = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        self.outputs = [n for n in names if n not in self.inputs]
        self.dtypes = {trt.float32: torch.float32, trt.float16: torch.float16, trt.int32: torch.int32,
                       trt.int64: torch.int64, trt.int8: torch.int8, trt.uint8: torch.uint8, trt.bool: torch.bool}
        self.label = "TensorRT engine"

    def __call__(self, x):
        name = self.inputs[0]
        if -1 in tuple(self.engine.get_tensor_shape(name)):      # nvinfer engines: dynamic batch
            self.ctx.set_input_shape(name, x.shape)
        xin = torch.from_numpy(x).to("cuda", self.dtypes[self.engine.get_tensor_dtype(name)]).contiguous()
        self.ctx.set_tensor_address(name, xin.data_ptr())
        outs = {}
        for n in self.outputs:
            t = torch.empty(tuple(self.ctx.get_tensor_shape(n)),
                            dtype=self.dtypes[self.engine.get_tensor_dtype(n)], device="cuda")
            self.ctx.set_tensor_address(n, t.data_ptr())
            outs[n] = t
        stream = torch.cuda.current_stream()
        if not self.ctx.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        stream.synchronize()
        return {k: v.float().cpu().numpy() for k, v in outs.items()}


def make_runner(spec: Spec, backend: str):
    if backend in ("trt", "auto") and spec.engine and spec.engine.exists():
        return TrtRunner(spec.engine)
    if backend == "trt":
        raise SystemExit(f"no engine at {spec.engine} (nvinfer builds dav2/depthpro engines on the first app run;"
                         " depthpro2 engines come from ./docker/launch.sh -m depthpro2)")
    if not (spec.onnx and spec.onnx.exists()):
        raise SystemExit(f"no model at {spec.onnx} — prepare it with ./docker/launch.sh -m <target>")
    return OnnxRunner(spec.onnx)


# ------------------------------------------------------------------ report ---
def split_outputs(out: dict):
    depth = out["depth"].reshape(-1, *out["depth"].shape[-2:])[0]          # [H, W]
    focal = out.get("focal_px")
    return depth, (float(focal.reshape(-1)[0]) if focal is not None else None)


def describe(spec: Spec, depth: np.ndarray, focal: float | None) -> str:
    finite = np.isfinite(depth)
    lines = [f"  output    depth {depth.shape}, {100 * (1 - finite.mean()):.2f}% non-finite"
             + ("   <-- NaN: FP16 overflow? see README" if np.isnan(depth).any() else "")]
    if finite.any():
        v = depth[finite]
        unit = "m" if spec.metric else "(relative, bigger = closer)"
        lines.append(f"  values    min {v.min():.2f}  median {np.median(v):.2f}  max {v.max():.2f} {unit}")
        h, w = depth.shape
        lines.append(f"  centre    {depth[h // 2, w // 2]:.2f}   bottom rows median {np.median(depth[-h // 8:]):.2f}"
                     f"   top rows median {np.median(depth[: h // 8]):.2f}")
    if focal:
        lines.append(f"  focal     {focal:.0f} px of {spec.width} -> horizontal FOV {fov_degrees(focal, spec.width):.1f} deg")
    return "\n".join(lines)


def save_png(img: Image.Image, depth: np.ndarray, spec: Spec, max_depth: float) -> Path:
    frame = torch.from_numpy(np.asarray(img.convert("RGB")).copy())
    paint_depth(frame, torch.from_numpy(depth)[None], turbo_lut("cpu"), mode="split",
                metric_max=max_depth if spec.metric else None)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"depth_test_{spec.name}.png"
    Image.fromarray(frame.numpy()).save(path)
    return path


def compare(a: np.ndarray, b: np.ndarray) -> str:
    m = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
    if not m.any():
        return "  compare   nothing comparable (all NaN/inf?)"
    abs_rel = float(np.mean(np.abs(a[m] - b[m]) / b[m]))
    delta1 = float(np.mean(np.maximum(a[m] / b[m], b[m] / a[m]) < 1.25))
    verdict = "OK" if abs_rel < 0.01 and delta1 > 0.99 else "MISMATCH"
    return f"  compare   engine vs ONNX: AbsRel {abs_rel:.4f}  delta1 {delta1:.4f}  -> {verdict}"


def test_one(spec: Spec, args, img: Image.Image):
    print(f"\n== {spec.name}   input {spec.height}x{spec.width}")
    x = preprocess(img, spec)
    runner = make_runner(spec, args.backend)
    t0 = time.time()
    depth, focal = split_outputs(runner(x))
    print(f"  backend   {runner.label}, first run {1000 * (time.time() - t0):.0f} ms (includes warm-up)")
    print(describe(spec, depth, focal))
    print(f"  png       {save_png(img, depth, spec, args.max_depth)}")

    if args.bench:
        t0 = time.time()
        for _ in range(args.bench):
            runner(x)
        ms = 1000 * (time.time() - t0) / args.bench
        print(f"  bench     {ms:.1f} ms/frame ({1000 / ms:.0f} FPS) over {args.bench} runs, incl. host<->device copies")

    if args.compare and isinstance(runner, TrtRunner) and spec.onnx and spec.onnx.exists():
        ref, _ = split_outputs(OnnxRunner(spec.onnx)(x))
        print(compare(depth, ref))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["dav2", "depthpro", "depthpro2"], default="depthpro2")
    ap.add_argument("--size", choices=["s", "b"], default="s", help="Depth Pro 2 size")
    ap.add_argument("--res", choices=["384x672", "480x640"], default="384x672", help="Depth Pro 2 resolution")
    ap.add_argument("--all", action="store_true", help="test every model that is prepared")
    ap.add_argument("--image", default=str(DS_SAMPLES / "streams" / "sample_720p.jpg"))
    ap.add_argument("--backend", choices=["auto", "trt", "onnx"], default="auto")
    ap.add_argument("--bench", type=int, default=0, metavar="N", help="time N runs")
    ap.add_argument("--compare", action="store_true", help="engine vs ONNX parity (catches FP16 NaN)")
    ap.add_argument("--max-depth", type=float, default=20.0, help="metres at the far end of the colour scale")
    args = ap.parse_args()

    img = Image.open(args.image).convert("RGB")
    print(f"image {args.image} {img.size[0]}x{img.size[1]}")
    if args.all:
        specs = [spec_for("dav2"), spec_for("depthpro")] + [spec_for("depthpro2", s, r)
                                                            for s in ("s", "b") for r in ("384x672", "480x640")]
        specs = [s for s in specs if (s.engine and s.engine.exists()) or (s.onnx and s.onnx.exists())]
        if not specs:
            raise SystemExit("no depth model prepared yet: ./docker/launch.sh -m depth | depthpro | depthpro2")
    else:
        specs = [spec_for(args.model, args.size, args.res)]
    for spec in specs:
        test_one(spec, args, img)


if __name__ == "__main__":
    main()
