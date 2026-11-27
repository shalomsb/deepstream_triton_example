#!/usr/bin/env python3
"""Unit-test Triton Python-backend steps WITHOUT Triton (CPU is fine).

Each model.py keeps its math in a pure function (decode / normalize) and only
the TritonPythonModel class touches pb_utils. That split lets you test the
interesting part with plain torch:

    python3 triton/tests/test_python_models.py
"""

import importlib.util
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1] / "model_repo"


def load(model: str):
    spec = importlib.util.spec_from_file_location(model, REPO / model / "1" / "model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_rfdetr_postprocess():
    post = load("rfdetr_postprocess")
    dets = torch.zeros(2, 300, 4)
    logits = torch.full((2, 300, 91), -20.0)              # sigmoid ~ 0 everywhere
    dets[0, 7] = torch.tensor([0.5, 0.5, 0.2, 0.4])       # query 7: centred box
    logits[0, 7, 1] = 4.0                                 # ... is a confident "person" (COCO-91 id 1)
    det6 = post.decode(dets, logits)
    assert det6.shape == (2, 300, 6)
    x1, y1, x2, y2, score, cls = det6[0, 0].tolist()      # top-1 row
    s = post.NET_SIZE
    assert cls == 1 and score > 0.98
    assert abs(x1 - 0.4 * s) < 1e-3 and abs(y1 - 0.3 * s) < 1e-3
    assert abs(x2 - 0.6 * s) < 1e-3 and abs(y2 - 0.7 * s) < 1e-3
    assert (det6[..., 4][:, 1:] <= det6[..., 4][:, :-1]).all(), "rows must be sorted by score"
    print("rfdetr_postprocess: ok")


def test_rfdetr_preprocess():
    pre = load("rfdetr_preprocess")
    x = torch.ones(1, 3, 4, 4) * torch.tensor(pre.MEAN).view(1, 3, 1, 1)
    assert pre.normalize(x).abs().max() < 1e-6, "mean image must normalise to 0"
    print("rfdetr_preprocess: ok")


def test_sam3_preprocess():
    pre = load("sam3_preprocess")
    img = torch.full((720, 1280, 3), 255, dtype=torch.uint8)
    x = pre.preprocess_image(img)
    assert x.shape == (1, 3, 1008, 1008) and torch.allclose(x, torch.ones_like(x)), "255 -> +1"
    print("sam3_preprocess: ok")


def test_sam3_postprocess():
    post = load("sam3_postprocess")
    masks = torch.randn(200, 288, 288)
    boxes = torch.rand(200, 4)
    logits = torch.full((200,), -10.0)
    logits[[3, 42]] = torch.tensor([2.0, 5.0])
    m, b, s = post.select(masks, boxes, logits, torch.tensor([6.0]), threshold=0.3)
    assert m.shape == (2, 288, 288) and b.shape == (2, 4) and s.shape == (2,)
    assert s[0] > s[1] and torch.equal(m[0], masks[42]), "sorted by score, best first"
    # prompt absent from the image -> presence head suppresses everything
    m, b, s = post.select(masks, boxes, logits, torch.tensor([-8.0]), threshold=0.3)
    assert m.shape == (1, 288, 288) and float(s[0]) == 0.0, "empty -> one zero-score row"
    print("sam3_postprocess: ok")


def test_sam2_preprocess():
    pre = load("sam2_preprocess")
    boxes = torch.full((256, 6), -1.0)                          # what the C++ packer sends
    boxes[0] = torch.tensor([640.0, 360.0, 1280.0, 720.0, 7.0, 1.0])   # bottom-right quarter, track 7
    coords, labels, num, ids = pre.boxes_to_prompts(boxes, 720, 1280)
    assert coords.shape == (1, 2, 2) and int(num) == 1 and float(ids[0, 0]) == 7.0
    assert torch.allclose(coords[0], torch.tensor([[512.0, 512.0], [1024.0, 1024.0]])), "frame -> 1024 space"
    assert labels.tolist() == [[2.0, 3.0]], "SAM box = corner points labelled 2 and 3"
    coords, labels, num, ids = pre.boxes_to_prompts(torch.full((256, 6), -1.0), 720, 1280)
    assert int(num) == 1 and float(ids[0, 0]) == -1.0, "no boxes -> one dummy prompt with id -1"
    img = pre.preprocess_image(torch.zeros(3, 720, 1280, dtype=torch.uint8))
    assert img.shape == (1, 3, 1024, 1024)
    print("sam2_preprocess: ok")


def test_sam2_replicator():
    rep = load("sam2_embedding_replicator")
    assert rep.replicate(torch.rand(1, 256, 64, 64), 5).shape == (5, 256, 64, 64)
    print("sam2_embedding_replicator: ok")


if __name__ == "__main__":
    test_rfdetr_postprocess()
    test_rfdetr_preprocess()
    test_sam3_preprocess()
    test_sam3_postprocess()
    test_sam2_preprocess()
    test_sam2_replicator()
