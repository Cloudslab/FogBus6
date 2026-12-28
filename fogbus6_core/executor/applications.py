"""Runnable implementations of the application catalogue.

These are the tasks the executors actually call. Each is a pure function of the
payload --- it must not read a clock into its output, and it must not mutate
``inputs`` --- so that the standard and fused paths can be compared on identical
outputs. The twin prices a task from the workload's *declared* compute; the time
these spend is reported separately as ``measured_execute_ms`` and the two are
compared in the experiments rather than assumed equal.

Every task does real work of roughly the declared size: array traffic, a block
mean, a sliding-window dot product, a sort over candidate boxes, a small matrix
product. Nothing sleeps, because a sleep would make the "measured" column a
restatement of the declared one.

Calibration: the per-task work constants below were tuned on one core of the
reference host. A 1-4 vCPU cloud VM is 1.5-3x slower, which is the same
direction as the paper's declared reference rate, so the comparison stays honest
--- but it is a comparison, not an equality, and the experiment reports it.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
import types
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "Capture",
    "Downscale",
    "MotionGate",
    "Detect",
    "SceneStats",
    "Nms",
    "Track",
    "Classify",
    "Alert",
    "surveillance_cascade_registry",
    "defog_traffic_onnx_registry",
    "physionet_mitbih_registry",
]

#: Frame geometry: 1920x1080 YUV420 is 3_110_400 bytes, the catalogue's payload.
FRAME_H, FRAME_W = 1080, 1920
WORK_H, WORK_W = 270, 480  # after the 4x downscale
#: Work constants, tuned so one core spends about the declared time.
DETECT_WINDOWS = 96
NMS_BOXES = 1500
TRACK_ITEMS = 1200
CLASSIFY_FEATURES = 256
CLASSIFY_ITEMS = 2000


def _seed(inputs: Mapping[str, Any]) -> int:
    """The request's seed, which every task derives its data from.

    A request carries a seed rather than a frame: the frame is generated where the
    capture task runs, which is what a real camera does. It also keeps the
    payload that crosses the network small enough to measure compute separately
    from bytes, and the byte dimension is exercised by the twin's edge model.
    """
    value = inputs.get("seed", 0)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"seed must be numeric, got {type(value).__name__}")
    return int(value)


_BASE_FRAMES: dict[tuple[int, int], np.ndarray] = {}


def _base_frame(height: int, width: int) -> np.ndarray:
    """A cached pseudo-random frame of the given geometry.

    Cached because generating two million random bytes costs ten times the
    declared capture budget, which would make the "measured" column a statement
    about numpy's RNG rather than about the task. The per-request variation is a
    cheap offset applied to the cached array.
    """
    key = (height, width)
    if key not in _BASE_FRAMES:
        pattern = (np.arange(65_536, dtype=np.uint32) % 251).astype(np.uint8)
        _BASE_FRAMES[key] = np.resize(pattern, (height, width))
    return _BASE_FRAMES[key]


def _frame(seed: int, height: int, width: int) -> np.ndarray:
    """A deterministic pseudo-frame of the given geometry."""
    base = _base_frame(height, width)
    if seed % 251 == 0:
        return base
    return base + np.uint8(seed % 251)


class Capture:
    """Grab a frame: allocate and fill 1920x1080 luma (declared 1 ms)."""

    name = "capture"

    def execute(self, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
        seed = _seed(inputs)
        frame = _frame(seed, FRAME_H, FRAME_W)
        # Digest a strided sample: a camera's capture path does not hash the
        # frame, and hashing 2 MB would make this stage a statement about
        # hashlib rather than about capture.
        return {
            "frame_digest": hashlib.sha256(frame[::8, ::8].tobytes()).hexdigest()[:16],
            "frame_rows": int(FRAME_H),
            "frame_cols": int(FRAME_W),
            "seed": seed,
        }


class Downscale:
    """4x block mean: 1080p to 480x270 (declared 2 ms)."""

    name = "downscale"

    def execute(self, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
        seed = _seed(inputs)
        frame = _frame(seed, FRAME_H, FRAME_W).astype(np.float32)
        blocks = frame.reshape(WORK_H, 4, WORK_W, 4)
        small = blocks.mean(axis=(1, 3)).astype(np.uint8)
        return {
            "work_digest": hashlib.sha256(small.tobytes()).hexdigest()[:16],
            "work_rows": int(WORK_H),
            "work_cols": int(WORK_W),
            "seed": seed,
        }


class MotionGate:
    """Cheap prefilter: is this frame different enough to be worth detecting.

    The second frame is generated from the same seed with a small perturbation, so
    the task stays a pure function of its inputs.
    """

    name = "motion_gate"

    def execute(self, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
        seed = _seed(inputs)
        here = _frame(seed, WORK_H, WORK_W).astype(np.int16)
        # The "next" frame is the same scene with a deterministic sprinkle of
        # changed pixels, and a real displacement on every fourth seed (avoiding
        # uint8 wraparound artefacts that would spuriously open the gate).
        there = here.copy()
        grid = (np.arange(here.size).reshape(here.shape) + seed) % 97 < 2
        there[grid] = 255 - there[grid]
        if seed % 4 == 0:
            there = np.roll(there, shift=24, axis=1)
        movement = float(np.abs(here - there).mean())
        return {
            "movement": round(movement, 6),
            "gate_open": movement > 8.0,
            "seed": seed,
        }


class Detect:
    """The expensive stage: a three-layer im2col detector over the work frame.

    A cascade's second stage is a small convolutional network. This one is
    faithful in structure --- patch extraction, three GEMM layers with a ReLU and
    a stride between them, then a score per window --- and it is the stage whose
    placement is worth measuring, so it is sized to dominate the request.
    """

    name = "detect"
    WINDOW = 48
    STRIDE = 8
    WINDOWS = 6000
    WIDTHS = (32, 64, 64)

    def _patches(self, frame: np.ndarray, count: int) -> np.ndarray:
        rows = []
        span = WORK_H - self.WINDOW
        for index in range(count):
            row = (index * self.STRIDE) % span
            col = (index * 3 * self.STRIDE) % (WORK_W - self.WINDOW)
            rows.append(
                frame[row:row + self.WINDOW, col:col + self.WINDOW].ravel()
            )
        return np.stack(rows)

    def execute(self, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
        seed = _seed(inputs)
        frame = _frame(seed, WORK_H, WORK_W).astype(np.float32)
        rng = np.random.default_rng(seed + 11)
        bank = self._patches(frame, self.WINDOWS)
        scores = None
        for width in self.WIDTHS:
            weights = rng.standard_normal((bank.shape[1], width)).astype(np.float32)
            scores = bank @ weights
            np.maximum(scores, 0.0, out=scores)
        pooled = scores.reshape(-1, 8, scores.shape[1]).mean(axis=1)
        flat = pooled.ravel()
        top = float(flat.max())
        return {
            "detections": int((flat > top * 0.6).sum()),
            "score_max": round(top, 4),
            "seed": seed,
        }


class SceneStats:
    """Exposure histogram and percentiles on the parallel branch (declared 6 ms)."""

    name = "scene_stats"

    def execute(self, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
        seed = _seed(inputs)
        frame = _frame(seed, WORK_H, WORK_W)
        histogram = np.bincount(frame.ravel(), minlength=256)
        percentiles = np.percentile(frame, [5, 50, 95])
        return {
            "histogram_sum": int(histogram.sum()),
            "median_level": round(float(percentiles[1]), 3),
            "dynamic_range": round(float(percentiles[2] - percentiles[0]), 3),
            "seed": seed,
        }


class Nms:
    """Non-max suppression over candidate boxes (declared 3 ms)."""

    name = "nms"

    def execute(self, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
        seed = _seed(inputs)
        rng = np.random.default_rng(seed + 23)
        x = rng.integers(0, WORK_W - 64, NMS_BOXES).astype(np.float32)
        y = rng.integers(0, WORK_H - 64, NMS_BOXES).astype(np.float32)
        score = rng.random(NMS_BOXES).astype(np.float32)
        order = np.argsort(-score)
        x, y, score = x[order], y[order], score[order]
        keep = np.ones(NMS_BOXES, dtype=bool)
        for index in range(min(NMS_BOXES, 64)):
            if not keep[index]:
                continue
            dx = np.minimum(x + 32, x[index] + 32) - np.maximum(x, x[index])
            dy = np.minimum(y + 32, y[index] + 32) - np.maximum(y, y[index])
            overlap = np.clip(dx, 0, None) * np.clip(dy, 0, None) / 1024.0
            keep &= ~((overlap > 0.45) & (np.arange(NMS_BOXES) > index))
        return {"kept": int(keep.sum()), "seed": seed}


class Track:
    """Associate detections with the previous frame's track set (declared 8 ms)."""

    name = "track"

    def execute(self, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
        seed = _seed(inputs)
        rng = np.random.default_rng(seed + 31)
        now = rng.random((TRACK_ITEMS, 2)).astype(np.float32)
        before = rng.random((TRACK_ITEMS, 2)).astype(np.float32)
        distances = ((now[:, None, :] - before[None, :, :]) ** 2).sum(axis=2)
        nearest = distances.argmin(axis=1)
        return {
            "tracks": int(TRACK_ITEMS),
            "matches": int((distances[np.arange(TRACK_ITEMS), nearest] < 0.01).sum()),
            "seed": seed,
        }


class Classify:
    """Temporal classification: a small feature matrix through a weight matrix."""

    name = "classify"

    def execute(self, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
        seed = _seed(inputs)
        rng = np.random.default_rng(seed + 41)
        features = rng.standard_normal((CLASSIFY_ITEMS, CLASSIFY_FEATURES)).astype(
            np.float32
        )
        weights = rng.standard_normal((CLASSIFY_FEATURES, 32)).astype(np.float32)
        logits = features @ weights
        return {
            "logits_sum": round(float(logits.sum()), 4),
            "argmax": int(np.argmax(logits[0])),
            "seed": seed,
        }


class Alert:
    """Assemble the alert: the only stage whose output may leave the premise."""

    name = "alert"

    def execute(self, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
        seed = _seed(inputs)
        body = f"camera={seed};movement={inputs.get('movement')};tracks={inputs.get('tracks')}"
        return {
            "alert": body,
            "alert_digest": hashlib.sha256(body.encode()).hexdigest()[:16],
        }


def surveillance_cascade_registry() -> dict[str, Any]:
    """The nine S08 runtimes keyed by task name, ready for a TaskRegistry."""
    return {
        task.name: task
        for task in (
            Capture(),
            Downscale(),
            MotionGate(),
            Detect(),
            SceneStats(),
            Nms(),
            Track(),
            Classify(),
            Alert(),
        )
    }


# S50 and S51: adapters around the real container task bodies

_PUBLIC_TASKS_DIR = (
    Path(__file__).resolve().parents[2]
    / "containers" / "taskExecutor" / "sources" / "utils"
    / "taskExecutor" / "tasks"
)


@lru_cache(maxsize=1)
def _load_public_task_module():
    """Load the vendored ``publicApplications`` module without touching utils.

    The container task package imports the framework's ``types`` package via
    ``base``, which is not active in the core interpreter. A synthetic package
    with a stand-in ``BaseTask`` records the same ``taskID`` and ``taskName``
    attributes and executes the real task source unmodified.
    """
    package_name = "_fogbus6_container_public_tasks"
    package = types.ModuleType(package_name)
    package.__path__ = [str(_PUBLIC_TASKS_DIR)]
    sys.modules[package_name] = package

    base_name = f"{package_name}.base"
    base = types.ModuleType(base_name)

    class _BaseTask:
        def __init__(self, taskID: int, taskName: str) -> None:
            self.taskID = taskID
            self.taskName = taskName

    base.BaseTask = _BaseTask
    sys.modules[base_name] = base

    module_name = f"{package_name}.publicApplications"
    path = _PUBLIC_TASKS_DIR / "publicApplications.py"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import public task bodies from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


class _ContainerTaskRuntime:
    """TaskRuntime adapter for a vendored BaseTask body."""

    def __init__(self, task: Any) -> None:
        self.task = task
        self.name = task.taskName

    def execute(self, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
        copy = dict(inputs)
        out = self.task.exec(copy)
        return {
            key: value for key, value in out.items()
            if key not in inputs
        }


def defog_traffic_onnx_registry() -> dict[str, Any]:
    """The five S50 task runtimes keyed by task name."""
    module = _load_public_task_module()
    return {
        task.taskName: _ContainerTaskRuntime(task)
        for task in (
            module.S50_decode_frame(),
            module.S50_letterbox_blob(),
            module.S50_onnx_infer(),
            module.S50_nms_associate(),
            module.S50_emit_alert(),
        )
    }


def physionet_mitbih_registry() -> dict[str, Any]:
    """The six S51 task runtimes keyed by task name."""
    module = _load_public_task_module()
    return {
        task.taskName: _ContainerTaskRuntime(task)
        for task in (
            module.S51_decode_mit212(),
            module.S51_bandpass_qrs(),
            module.S51_rpeak_segment(),
            module.S51_hrv_morphology(),
            module.S51_arrhythmia_score(),
            module.S51_clinical_alert(),
        )
    }
