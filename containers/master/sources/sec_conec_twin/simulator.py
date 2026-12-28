"""In-memory digital-twin environment and discrete-event simulator."""

from __future__ import annotations

import math
from collections import defaultdict
from statistics import mean
from typing import Any

from sec_conec_drl.config import OnlineDRLConfig
from sec_conec_drl.features import (
    _clip,
    _stable_task_hash,
    constraint_admissible,
)
from sec_conec_drl.types import Observation

from .calibrator import TwinCalibrator
from .types import TwinPrediction, TwinScenario


class TwinSchedulingEnvironment:
    """Mirror the real sequential placement interface without containers."""

    def __init__(
        self,
        scenario: TwinScenario,
        calibrator: TwinCalibrator,
        config: OnlineDRLConfig,
    ):
        self.scenario = scenario
        self.calibrator = calibrator
        self.config = config
        self.task_order = list(scenario.task_order)
        self.original_task_order = list(scenario.original_task_order)
        self.original_index = {
            name: index for index, name in enumerate(self.original_task_order)
        }
        self.assignments_by_task: dict[str, int] = {}
        self.assigned_counts = [0 for _ in scenario.actor_states]
        #: Accumulated projected processing load per Actor, so the repaired
        #: objective's bound is mirrored exactly (see features.py). Only
        #: maintained in "constraint" mode, where it is a bound on the action
        #: set rather than a reward penalty.
        self.assigned_load = [0.0 for _ in scenario.actor_states]
        self.step_index = 0
        # Disclosure counters, mirroring the real builder's, so a twin
        # trajectory can be compared with the real one it augments.
        self.constraint_blocks = 0
        self.constraint_yield_steps = 0

    @property
    def done(self) -> bool:
        return self.step_index >= len(self.task_order)

    @property
    def current_task_name(self) -> str:
        return self.task_order[self.step_index]

    def _processing_prediction(
        self, task_name: str, actor_index: int
    ) -> tuple[float, float, int]:
        actor = self.scenario.actor_states[actor_index]
        fallback = self.scenario.baseline_processing_ms[task_name][actor_index]
        return self.calibrator.predict_processing(
            self.scenario.application_name,
            task_name,
            actor.host_id,
            fallback,
        )

    def observe(self) -> Observation:
        return self._observe(count_constraints=True)

    def _observe(self, count_constraints: bool = True) -> Observation:
        if self.done:
            raise RuntimeError("Twin placement episode is complete")
        task_name = self.current_task_name
        task_count = max(1, len(self.task_order))
        actor_count = max(1, len(self.scenario.actor_states))
        parents = self.scenario.dependencies.get(task_name, [])
        children = self.scenario.children.get(task_name, [])
        actor_features: list[list[float]] = []
        action_mask: list[bool] = []
        heuristic_logits: list[float] = []
        constraint_consulted = False
        constraint_satisfiable = False

        for index, actor in enumerate(self.scenario.actor_states):
            image_ok = bool(self.scenario.image_masks[task_name][index])
            parent_actors = [
                self.assignments_by_task[parent]
                for parent in parents
                if parent in self.assignments_by_task
            ]
            local_parent_ratio = (
                sum(parent_index == index for parent_index in parent_actors)
                / len(parent_actors)
                if parent_actors else 1.0
            )
            parent_latencies = [
                self.scenario.latency_ms[parent_index][index]
                for parent_index in parent_actors
            ]
            average_parent_latency = (
                mean(parent_latencies) if parent_latencies else 0.0
            )
            process_estimate, _, _ = self._processing_prediction(
                task_name, index
            )
            assigned_ratio = self.assigned_counts[index] / task_count
            projected_load = _clip(
                max(actor.cpu_utilization, actor.memory_utilization)
                + assigned_ratio * 0.5,
                0.0,
                2.0,
            )
            actor_features.append([
                actor.cpu_cores_norm,
                actor.cpu_frequency_norm,
                actor.cpu_utilization,
                actor.memory_maximum_norm,
                actor.memory_utilization,
                actor.running_count_norm,
                1.0 if image_ok else 0.0,
                assigned_ratio,
                projected_load,
                local_parent_ratio,
                _clip(average_parent_latency / 1000.0),
                _clip(process_estimate / 5000.0),
            ])
            valid = image_ok
            if actor.cpu_utilization >= self.config.max_cpu_utilization:
                valid = False
            if actor.memory_utilization >= self.config.max_memory_utilization:
                valid = False
            if (
                valid
                and self.config.reward_shaping_mode == "constraint"
            ):
                # Objective repair: the twin mirrors the live builder's action
                # set. Without this the frozen policy could select, score and
                # add to PPO/A2C/DQN replay actions that the deployed bound
                # forbids, so the constraint arm's virtual experience would be
                # generated over actions it can never take.
                constraint_consulted = True
                if constraint_admissible(
                    self.assigned_load,
                    index,
                    process_estimate,
                    self.config.reward_shaping_epsilon,
                ):
                    constraint_satisfiable = True
                else:
                    valid = False
                    if count_constraints:
                        self.constraint_blocks += 1
            action_mask.append(valid)
            heuristic_logits.append(float(
                2.0 * (1.0 - actor.cpu_utilization)
                + 2.0 * (1.0 - actor.memory_utilization)
                + 1.5 * local_parent_ratio
                - assigned_ratio
                - min(2.0, average_parent_latency / 250.0)
                - min(2.0, process_estimate / 1000.0)
            ))

        if constraint_consulted and not constraint_satisfiable:
            # Every Actor the bound was consulted for failed it, so the step
            # proceeds unbounded, exactly as the real builder does; the count
            # is what a run discloses as "how often the constraint had to
            # yield".
            if count_constraints:
                self.constraint_yield_steps += 1
        if not any(action_mask):
            action_mask = list(self.scenario.image_masks[task_name])
        if not any(action_mask):
            raise RuntimeError(f"No Twin Actor can execute {task_name}")

        hash_sin, hash_cos = _stable_task_hash(task_name)
        task_features = [
            self.step_index / task_count,
            len(parents) / task_count,
            len(children) / task_count,
            1.0 if not parents else 0.0,
            1.0 if not children else 0.0,
            self.scenario.entry_task_count / task_count,
            hash_sin,
            hash_cos,
            mean(feature[11] for feature in actor_features),
            max(feature[11] for feature in actor_features),
        ]
        cpu_values = [feature[2] for feature in actor_features]
        memory_values = [feature[4] for feature in actor_features]
        global_features = [
            _clip(actor_count / 32.0),
            _clip(task_count / 128.0),
            self.step_index / task_count,
            mean(cpu_values),
            max(cpu_values),
            mean(memory_values),
            max(memory_values),
            sum(self.assigned_counts) / task_count,
        ]
        return Observation(
            actor_features=actor_features,
            task_features=task_features,
            global_features=global_features,
            action_mask=action_mask,
            heuristic_logits=heuristic_logits,
        )

    def apply(self, actor_index: int) -> None:
        if self.done:
            raise RuntimeError("Twin placement episode is already complete")
        if actor_index < 0 or actor_index >= len(self.scenario.actor_states):
            raise IndexError(f"Twin Actor index out of range: {actor_index}")
        # Validation only: the counters are incremented by observe(), once per
        # step, not again by this re-computation of the same mask.
        observation = self._observe(count_constraints=False)
        if not observation.action_mask[actor_index]:
            raise ValueError(
                f"Twin action {actor_index} is invalid for {self.current_task_name}"
            )
        task_name = self.current_task_name
        self.assignments_by_task[task_name] = actor_index
        self.assigned_counts[actor_index] += 1
        if self.config.reward_shaping_mode == "constraint":
            process_estimate, _, _ = self._processing_prediction(
                task_name, actor_index
            )
            self.assigned_load[actor_index] += max(0.0, process_estimate)
        self.step_index += 1

    def assignments_in_original_order(self) -> list[int]:
        if not self.done:
            raise RuntimeError("Twin placement is incomplete")
        return [
            self.assignments_by_task[name] for name in self.original_task_order
        ]

    def task_original_index(self, task_name: str) -> int:
        return self.original_index[task_name]

    @staticmethod
    def _load_imbalance(loads: list[float]) -> float:
        if len(loads) <= 1:
            return 0.0
        average = sum(loads) / len(loads)
        if average <= 0.0:
            return 0.0
        variance = sum((value - average) ** 2 for value in loads) / len(loads)
        return math.sqrt(variance) / average

    def simulate(self) -> TwinPrediction:
        if not self.done:
            raise RuntimeError("Complete Twin placement before simulation")
        scenario = self.scenario
        actor_available = [0.0 for _ in scenario.actor_states]
        processing_load = [0.0 for _ in scenario.actor_states]
        finish_time: dict[str, float] = {}
        processing_time: dict[str, float] = {}
        uncertainty_values: list[float] = []
        network_total = 0.0
        cross_edges = 0
        fallback_bytes = max(
            1.0,
            scenario.input_bytes / max(1, len(scenario.task_order)),
        )

        for task_name in scenario.task_order:
            actor_index = self.assignments_by_task[task_name]
            actor = scenario.actor_states[actor_index]
            processing, processing_uncertainty, _ = self._processing_prediction(
                task_name, actor_index
            )
            uncertainty_values.append(processing_uncertainty)
            parent_ready = 0.0
            for parent in scenario.dependencies.get(task_name, []):
                source_index = self.assignments_by_task[parent]
                source_actor = scenario.actor_states[source_index]
                transfer = 0.0
                if source_index != actor_index:
                    output_bytes, output_uncertainty, _ = (
                        self.calibrator.predict_output_bytes(
                            scenario.application_name,
                            parent,
                            fallback_bytes,
                        )
                    )
                    base_latency = scenario.latency_ms[source_index][actor_index]
                    transfer, transfer_uncertainty, _ = (
                        self.calibrator.predict_transfer(
                            scenario.application_name,
                            source_actor.host_id,
                            actor.host_id,
                            output_bytes,
                            base_latency,
                        )
                    )
                    uncertainty_values.extend([
                        output_uncertainty,
                        transfer_uncertainty,
                    ])
                    network_total += transfer
                    cross_edges += 1
                parent_ready = max(
                    parent_ready,
                    finish_time.get(parent, 0.0) + transfer,
                )
            start = max(parent_ready, actor_available[actor_index])
            finish = start + processing
            finish_time[task_name] = finish
            processing_time[task_name] = processing
            actor_available[actor_index] = finish
            processing_load[actor_index] += processing

        base_response = max(finish_time.values(), default=0.0)
        overhead, overhead_uncertainty, _ = self.calibrator.predict_overhead(
            scenario.application_name, 0.0
        )
        uncertainty_values.append(overhead_uncertainty)
        response_time = base_response + overhead
        critical_processing = self._critical_processing(processing_time)
        overload_count = 0
        for index, actor in enumerate(scenario.actor_states):
            assigned_ratio = self.assigned_counts[index] / max(
                1, len(scenario.task_order)
            )
            projected = max(
                actor.cpu_utilization,
                actor.memory_utilization,
            ) + assigned_ratio * 0.5
            if (
                projected >= self.config.max_cpu_utilization
                or projected >= self.config.max_memory_utilization
            ):
                overload_count += 1
        metrics: dict[str, float | bool] = {
            "success": True,
            "response_time_ms": response_time,
            "processing_time_ms": sum(processing_time.values()),
            "critical_processing_time_ms": critical_processing,
            "network_wait_ms": max(
                network_total + overhead,
                response_time - critical_processing,
            ),
            "load_imbalance": self._load_imbalance(processing_load),
            "placement_imbalance": self._load_imbalance([
                float(value) for value in self.assigned_counts
            ]),
            "overload_ratio": overload_count / max(1, len(scenario.actor_states)),
            "task_metric_count": float(len(scenario.task_order)),
            "process_cpu_time_ms": 0.0,
            "max_process_memory_bytes": 0.0,
            "input_bytes": float(scenario.input_bytes),
            "output_bytes": 0.0,
            "cross_actor_edges": float(cross_edges),
        }
        uncertainty = min(
            1.0,
            mean(uncertainty_values) if uncertainty_values else 1.0,
        )
        confidence = max(0.0, min(1.0, 1.0 - uncertainty))
        return TwinPrediction(
            metrics=metrics,
            uncertainty=uncertainty,
            confidence=confidence,
            model_version=self.calibrator.model_version,
        )

    def _critical_processing(self, processing: dict[str, float]) -> float:
        memo: dict[str, float] = {}

        def visit(task_name: str, visiting: set[str]) -> float:
            if task_name in memo:
                return memo[task_name]
            if task_name in visiting:
                return processing.get(task_name, 0.0)
            parent_cost = max(
                (
                    visit(parent, visiting | {task_name})
                    for parent in self.scenario.dependencies.get(task_name, [])
                ),
                default=0.0,
            )
            memo[task_name] = parent_cost + processing.get(task_name, 0.0)
            return memo[task_name]

        return max(
            (visit(task, set()) for task in self.scenario.task_order),
            default=0.0,
        )


def simulate_fixed_placement(
    scenario: TwinScenario,
    calibrator: TwinCalibrator,
    config: OnlineDRLConfig,
    assignments: list[int],
) -> TwinPrediction:
    environment = TwinSchedulingEnvironment(scenario, calibrator, config)
    by_original = {
        task: assignments[index]
        for index, task in enumerate(scenario.original_task_order)
    }
    for task in scenario.task_order:
        environment.apply(by_original[task])
    return environment.simulate()
