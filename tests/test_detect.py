import numpy as np
import pytest

from turnstile.pipeline.detect import result_boxes, to_list

ultralytics_results = pytest.importorskip("ultralytics.engine.results")
torch = pytest.importorskip("torch")


def _result(boxes):
    image = np.zeros((360, 640, 3), np.uint8)
    tensor = None if boxes is None else torch.tensor(boxes)
    return ultralytics_results.Results(image, path="", names={0: "person"}, boxes=tensor)


def test_result_boxes_returns_xyxy_per_image():
    out = result_boxes([_result([[10.0, 20.0, 50.0, 120.0, 0.9, 0.0]]), _result(np.zeros((0, 6), np.float32))])
    assert to_list(out[0]) == [[10.0, 20.0, 50.0, 120.0]]
    assert to_list(out[1]) == []


def test_result_boxes_rejects_non_detection_output():
    with pytest.raises(TypeError):
        result_boxes([_result(None)])
    with pytest.raises(TypeError):
        result_boxes([torch.zeros(3)])


def test_to_list_accepts_arrays_and_tensors():
    assert to_list(np.array([[1.0, 2.0, 3.0, 4.0]])) == [[1.0, 2.0, 3.0, 4.0]]
    assert to_list(torch.tensor([[1.0, 2.0, 3.0, 4.0]])) == [[1.0, 2.0, 3.0, 4.0]]
