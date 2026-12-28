"""Online calibration and uncertainty estimation for the live digital twin."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from statistics import mean, pstdev
from threading import RLock
from typing import Any

from sec_conec_drl.config import OnlineDRLConfig
from sec_conec_drl.types import CompletedTrajectory, PlacementEpisode

from .types import RunningEstimate, TwinCalibrationResult, TwinScenario


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _estimate_key(*parts: object) -> str:
    return "\x1f".join(str(part) for part in parts)


class TwinCalibrator:
    """Maintain an online bootstrap ensemble of lightweight timing models."""

    def __init__(self, config: OnlineDRLConfig, state_path: Path, logger=None):
        self.config = config
        self.state_path = state_path
        self.logger = logger
        self.lock = RLock()
        self.rng = random.Random(config.seed + 911)
        member_count = max(2, config.twin_model_members)
        self.task_members: list[dict[str, RunningEstimate]] = [
            {} for _ in range(member_count)
        ]
        self.network_members: list[dict[str, RunningEstimate]] = [
            {} for _ in range(member_count)
        ]
        self.output_members: list[dict[str, RunningEstimate]] = [
            {} for _ in range(member_count)
        ]
        self.overhead_members: list[dict[str, RunningEstimate]] = [
            {} for _ in range(member_count)
        ]
        self.real_episodes = 0
        self.model_version = 0
        self.error_ema = 1.0
        self.last_error = 1.0
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        if config.twin_auto_resume and self.state_path.exists():
            self.load()

    @property
    def member_count(self) -> int:
        return len(self.task_members)

    def _predict_members(
        self,
        stores: list[dict[str, RunningEstimate]],
        key: str,
        fallback: float,
    ) -> tuple[float, float, int]:
        values: list[float] = []
        counts: list[int] = []
        for store in stores:
            estimate = store.get(key)
            if estimate is None or estimate.count == 0:
                values.append(float(fallback))
                counts.append(0)
            else:
                values.append(max(0.0, estimate.mean))
                counts.append(estimate.count)
        prediction = max(0.0, mean(values))
        disagreement = pstdev(values) / max(prediction, 1.0)
        effective_count = int(mean(counts)) if counts else 0
        data_uncertainty = 1.0 / math.sqrt(effective_count + 1.0)
        uncertainty = min(1.0, disagreement + data_uncertainty)
        return prediction, uncertainty, effective_count

    def predict_processing(
        self, application: str, task: str, host_id: str, fallback_ms: float
    ) -> tuple[float, float, int]:
        with self.lock:
            return self._predict_members(
                self.task_members,
                _estimate_key(application, task, host_id),
                max(0.01, fallback_ms),
            )

    def predict_transfer(
        self,
        application: str,
        source_host: str,
        destination_host: str,
        data_bytes: float,
        base_latency_ms: float,
    ) -> tuple[float, float, int]:
        if source_host == destination_host:
            return 0.0, 0.0, max(1, self.real_episodes)
        with self.lock:
            milliseconds_per_byte, uncertainty, count = self._predict_members(
                self.network_members,
                _estimate_key(application, source_host, destination_host),
                0.0,
            )
        transfer = max(0.0, base_latency_ms) + (
            max(1.0, data_bytes) * milliseconds_per_byte
        )
        return transfer, uncertainty, count

    def predict_output_bytes(
        self, application: str, task: str, fallback_bytes: float
    ) -> tuple[float, float, int]:
        with self.lock:
            return self._predict_members(
                self.output_members,
                _estimate_key(application, task),
                max(1.0, fallback_bytes),
            )

    def predict_overhead(
        self, application: str, fallback_ms: float = 0.0
    ) -> tuple[float, float, int]:
        with self.lock:
            return self._predict_members(
                self.overhead_members,
                _estimate_key(application),
                max(0.0, fallback_ms),
            )

    def _bootstrap_update(
        self,
        stores: list[dict[str, RunningEstimate]],
        key: str,
        value: float,
    ) -> None:
        selected = []
        for index, store in enumerate(stores):
            if self.rng.random() <= self.config.twin_bootstrap_probability:
                selected.append((index, store))
        if not selected:
            index = self.rng.randrange(len(stores))
            selected = [(index, stores[index])]
        for _, store in selected:
            estimate = store.setdefault(key, RunningEstimate())
            estimate.update(value, self.config.twin_calibration_rate)

    def observe_real(
        self,
        episode: PlacementEpisode,
        trajectory: CompletedTrajectory,
        predicted_metrics: dict[str, Any] | None,
    ) -> TwinCalibrationResult:
        scenario = episode.twin_scenario
        if not isinstance(scenario, TwinScenario):
            return TwinCalibrationResult(
                prediction_error=1.0,
                confidence=0.0,
                ready=False,
                rollout_budget=0,
                model_version=self.model_version,
                details={"reason": "missing_scenario"},
            )
        metrics = trajectory.metrics
        raw_metrics = list(metrics.get("task_metrics", []))
        assignment_by_task = {
            task: episode.assignments[index]
            for index, task in enumerate(episode.task_order)
            if index < len(episode.assignments)
        }
        host_by_task = {
            task: scenario.actor_states[actor_index].host_id
            for task, actor_index in assignment_by_task.items()
            if 0 <= actor_index < len(scenario.actor_states)
        }
        with self.lock:
            for metric in raw_metrics:
                task = str(metric.get("taskName", "unknown"))
                host = str(metric.get("actorHostID", host_by_task.get(task, "unknown")))
                processing = max(
                    0.01,
                    _safe_float(
                        metric.get("executionMs", metric.get("processingMs")),
                        0.01,
                    ),
                )
                output_bytes = max(1.0, _safe_float(metric.get("outputBytes"), 1.0))
                self._bootstrap_update(
                    self.task_members,
                    _estimate_key(scenario.application_name, task, host),
                    processing,
                )
                self._bootstrap_update(
                    self.output_members,
                    _estimate_key(scenario.application_name, task),
                    output_bytes,
                )

            output_by_task = {
                str(metric.get("taskName", "unknown")): max(
                    1.0, _safe_float(metric.get("outputBytes"), 1.0)
                )
                for metric in raw_metrics
            }
            actor_index_by_task = {
                task: assignment_by_task[task]
                for task in assignment_by_task
                if 0 <= assignment_by_task[task] < len(scenario.actor_states)
            }
            cross_edges: list[tuple[str, str, float, float]] = []
            for task, parents in scenario.dependencies.items():
                destination = host_by_task.get(task)
                destination_index = actor_index_by_task.get(task)
                if destination is None or destination_index is None:
                    continue
                for parent in parents:
                    source = host_by_task.get(parent)
                    source_index = actor_index_by_task.get(parent)
                    if (
                        source is not None
                        and source_index is not None
                        and source != destination
                    ):
                        cross_edges.append((
                            source,
                            destination,
                            output_by_task.get(parent, 1.0),
                            scenario.latency_ms[source_index][destination_index],
                        ))
            network_wait = max(0.0, _safe_float(metrics.get("network_wait_ms")))
            # The current runtime cannot isolate every transfer timestamp yet.
            # Keep a conservative fixed share for container/message overhead and
            # learn a data-size-sensitive transfer coefficient from the rest.
            fixed_overhead = (
                network_wait if not cross_edges else 0.25 * network_wait
            )
            transfer_budget = max(0.0, network_wait - fixed_overhead)
            total_bytes = sum(edge[2] for edge in cross_edges)
            for source, destination, edge_bytes, latency_ms in cross_edges:
                edge_budget = (
                    transfer_budget * edge_bytes / max(total_bytes, 1.0)
                )
                milliseconds_per_byte = max(
                    0.0, (edge_budget - latency_ms) / max(edge_bytes, 1.0)
                )
                self._bootstrap_update(
                    self.network_members,
                    _estimate_key(
                        scenario.application_name, source, destination
                    ),
                    milliseconds_per_byte,
                )

            predicted_response = (
                _safe_float(predicted_metrics.get("response_time_ms"))
                if predicted_metrics else 0.0
            )
            actual_response = max(
                0.01, _safe_float(metrics.get("response_time_ms"), 0.01)
            )
            normalized_error = (
                abs(actual_response - predicted_response) / actual_response
                if predicted_response > 0.0
                else 1.0
            )
            self._bootstrap_update(
                self.overhead_members,
                _estimate_key(scenario.application_name),
                fixed_overhead,
            )
            rate = self.config.twin_error_ema_rate
            self.last_error = min(5.0, normalized_error)
            self.error_ema = (
                (1.0 - rate) * self.error_ema + rate * self.last_error
            )
            self.real_episodes += 1
            self.model_version += 1
            confidence = self.confidence_locked()
            budget = self.rollout_budget_locked(confidence)
            ready = budget > 0
            if (
                self.model_version % self.config.twin_state_save_interval == 0
            ):
                self.save_locked()
        return TwinCalibrationResult(
            prediction_error=self.last_error,
            confidence=confidence,
            ready=ready,
            rollout_budget=budget,
            model_version=self.model_version,
            details={
                "real_episodes": self.real_episodes,
                "task_metrics": len(raw_metrics),
                "cross_edges": len(cross_edges),
            },
        )

    def confidence_locked(self) -> float:
        sample_factor = min(
            1.0,
            self.real_episodes / max(1, self.config.twin_warmup_real_episodes),
        )
        error_factor = math.exp(-self.config.twin_error_sensitivity * self.error_ema)
        return max(0.0, min(1.0, sample_factor * error_factor))

    def confidence(self) -> float:
        with self.lock:
            return self.confidence_locked()

    def rollout_budget_locked(self, confidence: float) -> int:
        if not self.config.twin_enabled:
            return 0
        if self.real_episodes < self.config.twin_warmup_real_episodes:
            return 0
        if confidence < self.config.twin_min_confidence:
            return 0
        low = self.config.twin_min_rollouts_per_real
        high = self.config.twin_max_rollouts_per_real
        if high <= low:
            return max(0, low)
        progress = (
            (confidence - self.config.twin_min_confidence)
            / max(1e-6, 1.0 - self.config.twin_min_confidence)
        )
        return int(round(low + progress * (high - low)))

    def sample_weight(self, uncertainty: float) -> float:
        with self.lock:
            confidence = self.confidence_locked()
        weight = confidence * max(0.0, 1.0 - uncertainty)
        return max(
            self.config.twin_min_sample_weight,
            min(self.config.twin_max_sample_weight, weight),
        )

    def state_dict(self) -> dict[str, Any]:
        def encode(stores: list[dict[str, RunningEstimate]]) -> list[dict[str, Any]]:
            return [
                {key: estimate.to_dict() for key, estimate in store.items()}
                for store in stores
            ]

        return {
            "format_version": 1,
            "real_episodes": self.real_episodes,
            "model_version": self.model_version,
            "error_ema": self.error_ema,
            "last_error": self.last_error,
            "task_members": encode(self.task_members),
            "network_members": encode(self.network_members),
            "output_members": encode(self.output_members),
            "overhead_members": encode(self.overhead_members),
        }

    @staticmethod
    def _decode_members(data: list[dict[str, Any]]) -> list[dict[str, RunningEstimate]]:
        return [
            {key: RunningEstimate.from_dict(value) for key, value in store.items()}
            for store in data
        ]

    def save_locked(self) -> None:
        temporary = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(self.state_dict(), stream, sort_keys=True)
        temporary.replace(self.state_path)

    def save(self) -> None:
        with self.lock:
            self.save_locked()

    def load(self) -> None:
        with self.lock:
            with self.state_path.open("r", encoding="utf-8") as stream:
                data = json.load(stream)
            self.real_episodes = int(data.get("real_episodes", 0))
            self.model_version = int(data.get("model_version", 0))
            self.error_ema = float(data.get("error_ema", 1.0))
            self.last_error = float(data.get("last_error", 1.0))
            for attribute in (
                "task_members", "network_members", "output_members", "overhead_members"
            ):
                value = data.get(attribute)
                if value:
                    setattr(self, attribute, self._decode_members(value))
            if self.logger:
                self.logger.info(
                    "Resumed Digital Twin model version=%d real_episodes=%d",
                    self.model_version,
                    self.real_episodes,
                )
