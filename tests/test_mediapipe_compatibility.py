import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

MODULE_PATH = (
    Path(__file__).parents[1]
    / "src"
    / "controlnet_aux"
    / "mediapipe_face"
    / "mediapipe_face_common.py"
)


@dataclass
class Landmark:
    x: float
    y: float


@dataclass
class Connection:
    start: int
    end: int

    __hash__ = None


def tasks_mediapipe():
    connection_groups = {
        name: [Connection(0, 1)]
        for name in (
            "FACE_LANDMARKS_FACE_OVAL",
            "FACE_LANDMARKS_LEFT_EYE",
            "FACE_LANDMARKS_LEFT_EYEBROW",
            "FACE_LANDMARKS_RIGHT_EYE",
            "FACE_LANDMARKS_RIGHT_EYEBROW",
            "FACE_LANDMARKS_LIPS",
        )
    }
    connections = SimpleNamespace(**connection_groups)
    vision = SimpleNamespace(FaceLandmarksConnections=connections)
    return SimpleNamespace(tasks=SimpleNamespace(vision=vision))


def fake_cv2():
    def line(image, start, end, color, thickness):
        image[start[1], start[0]] = color
        image[end[1], end[0]] = color

    def circle(image, point, radius, color, thickness):
        image[point[1], point[0]] = color

    return SimpleNamespace(line=line, circle=circle)


def load_module():
    spec = importlib.util.spec_from_file_location("mediapipe_face_common", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"cv2": fake_cv2(), "mediapipe": tasks_mediapipe()}):
        spec.loader.exec_module(module)
    return module


def test_tasks_api_imports_without_legacy_solutions():
    module = load_module()

    assert not hasattr(module.mp, "solutions")
    assert module.task_connection_specs


def test_tasks_connections_do_not_need_to_be_hashable():
    module = load_module()
    module.task_connection_specs = [([Connection(0, 1)], (1, 2, 3))]
    module.task_iris_specs = {}
    image = np.zeros((20, 20, 3), dtype=np.uint8)

    module._draw_task_landmarks(
        image,
        [Landmark(0.25, 0.25), Landmark(0.75, 0.75)],
    )

    assert np.any(image)


def test_current_mediapipe_uses_tasks_fallback(monkeypatch):
    module = load_module()
    expected = np.ones((2, 2, 3), dtype=np.uint8)
    monkeypatch.setattr(module, "_generate_annotation_tasks", lambda *_: expected)

    result = module.generate_annotation(np.zeros_like(expected), 1, 0.5)

    assert result is expected
