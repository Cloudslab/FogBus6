"""S08 SurveillanceCascade9: the edge video-analytics cascade, live.

Nine task executors for the application defined in
``fogbus6_core/continuum/applications.py``. The per-stage work mirrors
``fogbus6_core/executor/applications.py`` so that the twin's declared cost and
the fleet's measured cost describe the same computation; the two are compared in
the experiments rather than assumed equal.

The request payload is a seed, and each stage derives its data from it. A real
camera also generates its frame locally, so the raw 3.1 MB frame never crosses
the network here --- what crosses is the kilobyte-scale derived state --- and the
twin's byte model is exercised by the ``all`` placement family instead. That
separation is deliberate: it lets compute and transfer be measured apart.
"""

import hashlib

import numpy as np

from .base import BaseTask

FRAME_H, FRAME_W = 1080, 1920
WORK_H, WORK_W = 270, 480
_BASE_FRAMES = {}


def _base_frame(height, width):
    key = (height, width)
    if key not in _BASE_FRAMES:
        pattern = (np.arange(65_536, dtype=np.uint32) % 251).astype(np.uint8)
        _BASE_FRAMES[key] = np.resize(pattern, (height, width))
    return _BASE_FRAMES[key]


def _frame(seed, height, width):
    base = _base_frame(height, width)
    if int(seed) % 251 == 0:
        return base
    return base + np.uint8(int(seed) % 251)


def _seed(inputData):
    value = inputData.get('seed', 0)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'seed must be numeric, got {type(value).__name__}')
    return int(value)


class SurveillanceCapture(BaseTask):
    def __init__(self):
        super().__init__(taskID=201, taskName='SurveillanceCapture')

    def exec(self, inputData):
        seed = _seed(inputData)
        frame = _frame(seed, FRAME_H, FRAME_W)
        inputData['frame_digest'] = hashlib.sha256(
            frame[::8, ::8].tobytes()).hexdigest()[:16]
        inputData['frame_rows'] = FRAME_H
        inputData['frame_cols'] = FRAME_W
        return inputData


class SurveillanceDownscale(BaseTask):
    def __init__(self):
        super().__init__(taskID=202, taskName='SurveillanceDownscale')

    def exec(self, inputData):
        seed = _seed(inputData)
        frame = _frame(seed, FRAME_H, FRAME_W).astype(np.float32)
        small = frame.reshape(WORK_H, 4, WORK_W, 4).mean(axis=(1, 3)).astype(np.uint8)
        inputData['work_digest'] = hashlib.sha256(small.tobytes()).hexdigest()[:16]
        inputData['work_rows'] = WORK_H
        inputData['work_cols'] = WORK_W
        return inputData


class SurveillanceMotionGate(BaseTask):
    def __init__(self):
        super().__init__(taskID=203, taskName='SurveillanceMotionGate')

    def exec(self, inputData):
        seed = _seed(inputData)
        here = _frame(seed, WORK_H, WORK_W).astype(np.int16)
        there = _frame(seed + 7, WORK_H, WORK_W).astype(np.int16)
        movement = float(np.abs(here - there).mean())
        inputData['movement'] = round(movement, 6)
        inputData['gate_open'] = movement > 8.0
        return inputData


class SurveillanceDetect(BaseTask):
    WINDOW = 48
    STRIDE = 8
    WINDOWS = 6000
    WIDTHS = (32, 64, 64)

    def __init__(self):
        super().__init__(taskID=204, taskName='SurveillanceDetect')

    def _patches(self, frame, count):
        rows = []
        span = WORK_H - self.WINDOW
        for index in range(count):
            row = (index * self.STRIDE) % span
            col = (index * 3 * self.STRIDE) % (WORK_W - self.WINDOW)
            rows.append(frame[row:row + self.WINDOW,
                              col:col + self.WINDOW].ravel())
        return np.stack(rows)

    def exec(self, inputData):
        seed = _seed(inputData)
        frame = _frame(seed, WORK_H, WORK_W).astype(np.float32)
        rng = np.random.default_rng(seed + 11)
        bank = self._patches(frame, self.WINDOWS)
        scores = None
        for width in self.WIDTHS:
            weights = rng.standard_normal(
                (bank.shape[1], width)).astype(np.float32)
            scores = bank @ weights
            np.maximum(scores, 0.0, out=scores)
        pooled = scores.reshape(-1, 8, scores.shape[1]).mean(axis=1)
        flat = pooled.ravel()
        top = float(flat.max())
        inputData['detections'] = int((flat > top * 0.6).sum())
        inputData['score_max'] = round(top, 4)
        return inputData


class SurveillanceSceneStats(BaseTask):
    def __init__(self):
        super().__init__(taskID=205, taskName='SurveillanceSceneStats')

    def exec(self, inputData):
        seed = _seed(inputData)
        frame = _frame(seed, WORK_H, WORK_W)
        histogram = np.bincount(frame.ravel(), minlength=256)
        percentiles = np.percentile(frame, [5, 50, 95])
        inputData['histogram_sum'] = int(histogram.sum())
        inputData['median_level'] = round(float(percentiles[1]), 3)
        inputData['dynamic_range'] = round(
            float(percentiles[2] - percentiles[0]), 3)
        return inputData


class SurveillanceNms(BaseTask):
    BOXES = 1500

    def __init__(self):
        super().__init__(taskID=206, taskName='SurveillanceNms')

    def exec(self, inputData):
        seed = _seed(inputData)
        rng = np.random.default_rng(seed + 23)
        x = rng.integers(0, WORK_W - 64, self.BOXES).astype(np.float32)
        y = rng.integers(0, WORK_H - 64, self.BOXES).astype(np.float32)
        score = rng.random(self.BOXES).astype(np.float32)
        order = np.argsort(-score)
        x, y, score = x[order], y[order], score[order]
        keep = np.ones(self.BOXES, dtype=bool)
        for index in range(min(self.BOXES, 64)):
            if not keep[index]:
                continue
            dx = np.minimum(x + 32, x[index] + 32) - np.maximum(x, x[index])
            dy = np.minimum(y + 32, y[index] + 32) - np.maximum(y, y[index])
            overlap = (np.clip(dx, 0, None) * np.clip(dy, 0, None)) / 1024.0
            keep &= ~((overlap > 0.45) & (np.arange(self.BOXES) > index))
        inputData['kept'] = int(keep.sum())
        return inputData


class SurveillanceTrack(BaseTask):
    ITEMS = 1200

    def __init__(self):
        super().__init__(taskID=207, taskName='SurveillanceTrack')

    def exec(self, inputData):
        seed = _seed(inputData)
        rng = np.random.default_rng(seed + 31)
        now = rng.random((self.ITEMS, 2)).astype(np.float32)
        before = rng.random((self.ITEMS, 2)).astype(np.float32)
        distances = ((now[:, None, :] - before[None, :, :]) ** 2).sum(axis=2)
        nearest = distances.argmin(axis=1)
        inputData['tracks'] = int(self.ITEMS)
        inputData['matches'] = int(
            (distances[np.arange(self.ITEMS), nearest] < 0.01).sum())
        return inputData


class SurveillanceClassify(BaseTask):
    FEATURES = 256
    ITEMS = 2000

    def __init__(self):
        super().__init__(taskID=208, taskName='SurveillanceClassify')

    def exec(self, inputData):
        seed = _seed(inputData)
        rng = np.random.default_rng(seed + 41)
        features = rng.standard_normal(
            (self.ITEMS, self.FEATURES)).astype(np.float32)
        weights = rng.standard_normal((self.FEATURES, 32)).astype(np.float32)
        logits = features @ weights
        inputData['logits_sum'] = round(float(logits.sum()), 4)
        inputData['argmax'] = int(np.argmax(logits[0]))
        return inputData


class SurveillanceAlert(BaseTask):
    def __init__(self):
        super().__init__(taskID=209, taskName='SurveillanceAlert')

    def exec(self, inputData):
        seed = _seed(inputData)
        body = (f"camera={seed};movement={inputData.get('movement')};"
                f"tracks={inputData.get('tracks')}")
        inputData['alert'] = body
        inputData['alert_digest'] = hashlib.sha256(
            body.encode()).hexdigest()[:16]
        return inputData
