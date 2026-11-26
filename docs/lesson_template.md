# Adding a lesson

## Folder

```
apps/NN_short_name/
├── app.py          the pipeline (≤ ~120 lines; one new concept)
├── configs/        nvinfer / nvinferserver / tracker configs
└── README.md       the lesson (template below)
```

Model export → `docker/scripts/export_<model>.sh` (idempotent, `FORCE=1`, **asserts the output contract**), registered in `setup_models.sh`. Triton models → `triton/model_repo/<name>/config.pbtxt` (+ `1/model.py` for Python steps, maths in a pure function with a test in `triton/tests/`).

## `app.py` skeleton

```python
#!/usr/bin/env python3
"""Lesson NN — <title>.

    <ASCII diagram of the pipeline>

Prepare:  ./docker/launch.sh -m <target>
Run:      ./docker/launch.sh -r apps/NN_short_name/app.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pyservicemaker import Flow, Pipeline, Probe              # noqa: E402
from common.cli import build_parser, finalize, mux_kwargs     # noqa: E402
from common.outputs import add_output                         # noqa: E402
from common.runner import run                                 # noqa: E402


def build(args):
    flow = Flow(Pipeline("lessonNN"))
    flow = flow.batch_capture(args.input, **mux_kwargs(args))
    # ... the one new thing ...
    return add_output(flow, args, batch_size=len(args.input))


if __name__ == "__main__":
    run(build, finalize(build_parser(__doc__).parse_args(), "NN_short_name"))
```

## README template

```markdown
# NN · Title

> One sentence: what you build and why it matters.

**You will learn**
- 3–6 bullets

## Run it
commands (prepare + run + 1-2 variations)

## What is running
ASCII diagram + table of the elements that matter

## The code, explained
the 5-10 lines that are new, with comments

## Deep dive
2-5 numbered "why" sections: the internals, the trade-offs, the traps

## Try it yourself
3-5 exercises, from easy to "make it yours"

## Jetson notes
what differs on Orin / Thor

**Next →** link
```

## Rules

1. **One concept per lesson**: change as little as possible from the previous lesson.
2. **Verify, then claim**: test what you can (CPU tests for maths; assertions in exports). Note anything unverified in [verification.md](verification.md).
3. **Keep frames in NVMM**; touch pixels only in a `BufferOperator`, on the GPU.
4. **No engines or weights in git.**
