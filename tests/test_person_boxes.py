"""Batched post-processing for the direct TensorRT path, on CPU tensors (no GPU needed)."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from turnstile.gpu.cuda_ingest import person_boxes  # noqa: E402


def _pred(images: list[list[tuple]], classes: int = 3, anchors: int = 8):
    """Each anchor: (cx, cy, w, h, class index, score) -> (B, 4 + classes, anchors) like YOLO's detect head."""
    p = torch.zeros(len(images), 4 + classes, anchors)
    for i, boxes in enumerate(images):
        for a, (cx, cy, w, h, cls, s) in enumerate(boxes):
            p[i, :4, a] = torch.tensor([cx, cy, w, h])
            p[i, 4 + cls, a] = s
    return p


def test_one_nms_for_the_batch_keeps_people_per_image():
    pred = _pred(
        [
            [(50, 50, 20, 40, 0, 0.9), (52, 51, 20, 40, 0, 0.8), (200, 50, 20, 40, 1, 0.95)],  # dup person, a car
            [(50, 50, 20, 40, 0, 0.6), (300, 100, 10, 30, 0, 0.1)],  # same place, other image; one too weak
            [],
        ]
    )
    out = person_boxes(pred)
    assert [len(b) for b in out] == [1, 1, 0]
    assert torch.allclose(out[0][0], torch.tensor([40.0, 30.0, 60.0, 70.0]))  # the 0.9 box, as xyxy
    assert torch.allclose(out[1][0], torch.tensor([40.0, 30.0, 60.0, 70.0]))  # NMS does not cross images


def test_a_box_whose_best_class_is_not_person_is_dropped():
    pred = _pred([[(50, 50, 20, 40, 0, 0.5)]])
    pred[0, 4 + 2, 0] = 0.7  # the same anchor scores higher as another class
    assert len(person_boxes(pred)[0]) == 0
