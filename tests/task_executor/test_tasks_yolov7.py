"""taskExecutor YOLOv7 task + BaseTask contract + remaining initTask branches.

``ObjectDetectionYoloV7`` wraps the vendored ``yolov7`` package, which needs
torch and is not installed in this environment.  We pre-inject a fake
``yolov7`` module into ``sys.modules`` *before* importing the task so the
constructor and ``exec()`` run against the stub — the vendored model is the
external boundary, not the logic under test.

``BaseTask`` is a plain-abstractmethod base (no ABCMeta metaclass), so a
direct instance exercises the ``exec`` pass-body contract and the concrete
``updateProcessingTime`` helper.
"""

from __future__ import annotations

import sys
import types


class _FakeYolo:
    """Stand-in for the vendored ``yolov7.Yolov7`` detector."""

    def __init__(self, path):
        self.path = path

    def detect(self, image):
        return ["person", "car"]


def _stub_yolov7():
    """Seed ``sys.modules['yolov7']`` so ``from yolov7 import Yolov7`` works."""
    sys.modules["yolov7"] = types.SimpleNamespace(Yolov7=_FakeYolo)


def test_object_detection_yolov7_exec(fake_env, utils_importer):
    """ObjectDetectionYoloV7 exec returns
    objects/frame_count/computation_time."""
    utils_importer("taskExecutor")
    _stub_yolov7()
    from utils.taskExecutor.tasks.object_detection_yolov7 import (
        ObjectDetectionYoloV7,
    )

    task = ObjectDetectionYoloV7()
    assert task.taskID == 201
    assert task.taskName == "ObjectDetectionYolov7"
    assert task.yolov7.path.endswith("yolov7-tiny.pt")

    result = task.exec({"image": "frame.jpg", "frame_count": 3})
    assert result["objects"] == ["person", "car"]
    assert result["frame_count"] == 3
    assert result["computation_time"] >= 0


def test_base_task_abstract_contract(fake_env, utils_importer):
    """BaseTask exec is an abstract pass-body; updateProcessingTime is real."""
    utils_importer("taskExecutor")
    from utils.taskExecutor.tasks.base import BaseTask

    task = BaseTask(taskID=1, taskName="X")
    assert task.exec({"any": "data"}) is None  # abstract body returns None
    assert task.taskCalls == 0
    assert task.processedCount == 0

    task.updateProcessingTime(0.5)
    assert task.processingTime.median() == 0.5
    assert task.medianProcessingTime.processingTime == 0.5


def test_init_task_object_detection_yolov7(fake_env, utils_importer):
    """initTask dispatches the ObjectDetectionYolov7* prefix to the yolo
    task."""
    utils_importer("taskExecutor")
    _stub_yolov7()
    from utils.taskExecutor.tools.initTask import initTask

    task = initTask("ObjectDetectionYolov7-my-model")
    assert task is not None
    assert task.taskName == "ObjectDetectionYolov7"


def test_init_task_traffic_light_status(fake_env, utils_importer):
    """initTask dispatches the TrafficLightStatus prefix (no network at
    build)."""
    utils_importer("taskExecutor")
    from utils.taskExecutor.tools.initTask import initTask

    task = initTask("TrafficLightStatus")
    assert task is not None
    assert task.taskName == "TrafficLightStatus"
    assert len(task.traffic_lights) == 4
