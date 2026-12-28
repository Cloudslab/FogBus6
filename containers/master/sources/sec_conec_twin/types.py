"""Serializable state used by the live SecConEC digital twin."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class TwinActorState:
    host_id: str
    cpu_cores_norm: float
    cpu_frequency_norm: float
    cpu_utilization: float
    memory_maximum_norm: float
    memory_utilization: float
    running_count_norm: float


@dataclass(slots=True)
class TwinScenario:
    """A frozen real-system snapshot used to start virtual rollouts."""

    application_name: str
    actor_states: list[TwinActorState]
    task_order: list[str]
    original_task_order: list[str]
    dependencies: dict[str, list[str]]
    children: dict[str, list[str]]
    entry_task_count: int
    image_masks: dict[str, list[bool]]
    baseline_processing_ms: dict[str, list[float]]
    latency_ms: list[list[float]]
    captured_at_ms: float
    input_bytes: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TwinScenario":
        payload = dict(data)
        payload["actor_states"] = [
            TwinActorState(**item) for item in payload["actor_states"]
        ]
        return cls(**payload)


@dataclass(slots=True)
class RunningEstimate:
    count: int = 0
    mean: float = 0.0
    variance_ema: float = 0.0

    def update(self, value: float, rate: float) -> None:
        value = float(value)
        if self.count == 0:
            self.mean = value
            self.variance_ema = 0.0
            self.count = 1
            return
        error = value - self.mean
        self.mean += rate * error
        self.variance_ema = (
            (1.0 - rate) * self.variance_ema + rate * error * error
        )
        self.count += 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RunningEstimate":
        return cls(**data)


@dataclass(slots=True)
class TwinPrediction:
    metrics: dict[str, float | bool]
    uncertainty: float
    confidence: float
    model_version: int


@dataclass(slots=True)
class TwinCalibrationResult:
    prediction_error: float
    confidence: float
    ready: bool
    rollout_budget: int
    model_version: int
    details: dict[str, Any] = field(default_factory=dict)
