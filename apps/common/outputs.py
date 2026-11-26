"""Finish a flow with the output the user asked for (-o display|file|rtsp|none).

    display -> Flow.render(DISPLAY)  : [tiler] -> nvvideoconvert -> nvdsosd -> nveglglessink / nv3dsink
    rtsp    -> Flow.render(STREAM)   : [tiler] -> nvvideoconvert -> nvdsosd -> nvrtspoutsinkbin
    file    -> tile + Flow.encode()  : nvvideoconvert -> nvdsosd -> nvv4l2h264enc -> mp4mux -> filesink
    none    -> Flow.render(DISCARD)  : fakesink (no OSD, no tiler: pure pipeline throughput)
"""

import socket

from pyservicemaker import Flow, RenderMode

from .flow_ext import tile

RTSP_PORT = 8554
RTSP_MOUNT = "ds"


def add_output(flow: Flow, args, batch_size: int = 1) -> Flow:
    kind = args.output
    # render() only builds a tiler when batch_size > 1 and takes width/height for
    # it; otherwise every extra kwarg is set on the sink element, so keep them out.
    tiler_size = {"width": args.width, "height": args.height} if batch_size > 1 else {}
    if kind == "display":
        # sync=True plays files at their natural speed; live sources must not wait on the clock.
        return flow.render(RenderMode.DISPLAY, sync=not args.live, qos=False, **tiler_size)
    if kind == "rtsp":
        host = socket.gethostname()
        print(f"\n[output] RTSP stream: rtsp://{host}:{RTSP_PORT}/{RTSP_MOUNT}"
              f"   (e.g. ffplay rtsp://localhost:{RTSP_PORT}/{RTSP_MOUNT})\n", flush=True)
        return flow.render(RenderMode.STREAM, rtsp_port=RTSP_PORT, rtsp_mount_point=RTSP_MOUNT,
                           **tiler_size)
    if kind == "file":
        # The encoder wants ONE picture per buffer -> compose the batch into a grid first.
        if batch_size > 1:
            flow = tile(flow, batch_size, args.width, args.height)
        print(f"\n[output] writing {args.out_file}\n", flush=True)
        return flow.encode(f"file://{args.out_file}", sync=False)
    if kind == "none":
        return flow.render(RenderMode.DISCARD, sync=False)
    raise ValueError(f"unknown output '{kind}'")
