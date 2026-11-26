"""Shared helpers for every lesson. Each module is small and worth reading:

    paths.py     where things live (models/, triton/, DeepStream samples, trackers)
    cli.py       the common command line (-i inputs, -o output)
    runner.py    run a pipeline with a graceful Ctrl-C (clean Triton unload)
    outputs.py   display / file / rtsp / none
    flow_ext.py  insert any element into a Flow, convert to RGB, tile a batch
    draw.py      OSD: labels, colours, HUD text, lines (auto-chunked display meta)
    labels.py    COCO80 vs COCO91 class names
    tensors.py   pyservicemaker Tensor <-> torch, zero-copy via DLPack
"""
