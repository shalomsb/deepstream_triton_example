"""Small extensions to the pyservicemaker Flow API.

Flow (pyservicemaker/flow.py, ~1300 lines of plain Python) gives you verbs:
capture, batch_capture, infer, track, attach, fork, render, encode, retrieve ...
It does not (yet) have a verb for "put THIS element here". These helpers add
one, using the same mechanism the built-in verbs use internally:

    every Flow remembers its upstream "stream" = (originator element, pad template)
    a verb adds element(s), links them to that stream, and returns a NEW Flow
    whose stream is the last element it added.

So mixing the low-level Pipeline API with the high-level Flow API is easy:
add + link with the Pipeline, then wrap the result in a new Flow.
"""

from itertools import count

from pyservicemaker import Flow

_ids = count()


def _upstream(flow: Flow):
    # Flow keeps its streams in a private list of StreamInfo(originator, template, media_type).
    # There is no public accessor yet, so we read it here — in ONE place.
    streams = flow._streams  # noqa: SLF001
    if len(streams) != 1:
        raise RuntimeError("insert() needs exactly one upstream stream — batch the flow first")
    return streams[0]


def insert(flow: Flow, factory: str, properties: dict | None = None, name: str | None = None) -> Flow:
    """Append any GStreamer/DeepStream element to a flow and continue the flow after it."""
    name = name or f"{factory}-{next(_ids)}"
    stream = _upstream(flow)
    pipeline = flow.pipeline
    pipeline.add(factory, name, properties or {})
    if stream.template:                      # e.g. nvurisrcbin's dynamic "vsrc_%u" pad
        pipeline.link((stream.originator, name), (stream.template, ""))
    else:
        pipeline.link(stream.originator, name)
    # The new Flow inherits the parent's batch size (render() uses it to decide on tiling).
    return Flow(pipeline, streams=[name], parent=flow)


def to_rgb(flow: Flow) -> Flow:
    """Convert the (batched) frames to packed RGB in GPU memory.

    Why: Buffer.extract(i) — pyservicemaker's zero-copy pixel access — only
    exposes RGB surfaces (see lessons 08/09). nvvideoconvert does the NV12->RGB
    conversion on the GPU (or VIC on Jetson); the frames never leave device memory.
    """
    flow = insert(flow, "nvvideoconvert")
    return insert(flow, "capsfilter", {"caps": "video/x-raw(memory:NVMM), format=RGB"})


def tile(flow: Flow, batch_size: int, width: int, height: int) -> Flow:
    """Compose a batch of N frames into one grid frame (needed before encoding to a file)."""
    cols = 1
    while cols * cols < batch_size:
        cols += 1
    rows = (batch_size + cols - 1) // cols
    return insert(flow, "nvmultistreamtiler",
                  {"rows": rows, "columns": cols, "width": width, "height": height})
