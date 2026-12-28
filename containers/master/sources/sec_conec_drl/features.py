"""Feature extraction and sequential placement state for online DRL."""

from __future__ import annotations

import hashlib
import math
import re
from collections import deque
from statistics import mean
from time import time
from typing import Any

from .config import OnlineDRLConfig
from .types import Observation

def _camel_to_snake(value: str) -> str:
    first = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", value)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", first).lower()


ACTOR_FEATURE_DIM = 12
TASK_FEATURE_DIM = 10
GLOBAL_FEATURE_DIM = 8

#: Reference host used only for a processing record that carries no resource
#: profile of its own. A record that *does* declare its CPU is converted with
#: that CPU, so a measured 10 ms on a 2-core x 500 MHz executor is priced as a
#: 2-core workload rather than as a 4-core x 2400 MHz one.
DEFAULT_REFERENCE_CORES: float = 4.0
DEFAULT_REFERENCE_FREQUENCY_MHZ: float = 2400.0
DEFAULT_REFERENCE_CAPACITY: float = (
    DEFAULT_REFERENCE_CORES * DEFAULT_REFERENCE_FREQUENCY_MHZ
)


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _clip(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def constraint_admissible(
    assigned_load: list[float],
    actor_index: int,
    process_estimate: float,
    epsilon: float,
) -> bool:
    """Would adding ``process_estimate`` to ``actor_index`` keep C_shape bounded?

    ``C_shape`` is the coefficient of variation of projected per-Actor
    processing load --- the quantity the shaping term penalises. Under the
    objective repair it is a bound on the action set rather than a price.

    This is the *one* implementation of the bound. The live placement builder
    uses it to mask actions, and the digital twin's mirror environment uses it
    to build the observation the frozen policy acts on, so a constraint-mode
    run cannot generate virtual experience over actions the deployed builder
    forbids.
    """
    if not assigned_load:
        return True
    if not 0 <= actor_index < len(assigned_load):
        raise IndexError(f"Actor index out of range: {actor_index}")
    projected = list(assigned_load)
    projected[actor_index] += max(0.0, float(process_estimate))
    mean_load = sum(projected) / len(projected)
    if mean_load <= 0.0:
        return True
    variance = (
        sum((load - mean_load) ** 2 for load in projected) / len(projected)
    )
    return (math.sqrt(variance) / mean_load) <= float(epsilon)


def _record_reference_capacity(record: Any) -> float:
    """The CPU capacity a processing measurement was taken on, if recorded."""
    resources = getattr(record, "resources", None)
    cpu = getattr(resources, "cpu", None) if resources is not None else None
    if cpu is None:
        return 0.0
    cores = _finite(getattr(cpu, "cores", 0.0), 0.0)
    frequency = _finite(getattr(cpu, "frequency", 0.0), 0.0)
    if cores <= 0.0 or frequency <= 0.0:
        return 0.0
    return cores * frequency


def _stable_task_hash(name: str) -> tuple[float, float]:
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    angle = int.from_bytes(digest[:4], "big") / (2**32 - 1) * 2 * math.pi
    return math.sin(angle), math.cos(angle)


def topological_task_order(application) -> list[str]:
    """Return a stable topological order, falling back safely on bad DAGs."""
    original = list(application.tasksWithDependency.keys())
    original_rank = {name: index for index, name in enumerate(original)}
    indegree = {name: 0 for name in original}
    children: dict[str, list[str]] = {name: [] for name in original}
    for name, task in application.tasksWithDependency.items():
        for parent in task.parents:
            if parent.name in indegree:
                indegree[name] += 1
        for child in task.children:
            if child.name in children:
                children[name].append(child.name)
    ready = deque(sorted(
        (name for name, degree in indegree.items() if degree == 0),
        key=original_rank.get,
    ))
    result: list[str] = []
    while ready:
        name = ready.popleft()
        result.append(name)
        for child in sorted(children[name], key=original_rank.get):
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
    return result if len(result) == len(original) else original


class PlacementFeatureBuilder:
    """Build variable-sized observations while tasks are placed sequentially."""

    def __init__(
        self, user, actors, system_performance, is_container_mode: bool,
        config: OnlineDRLConfig,
    ):
        self.user = user
        self.application = user.application
        self.actors = list(actors)
        self.system_performance = system_performance
        self.is_container_mode = is_container_mode
        self.config = config
        self.task_order = topological_task_order(self.application)
        self.original_task_order = list(
            self.application.tasksWithDependency.keys()
        )
        self.original_index = {
            name: index for index, name in enumerate(self.original_task_order)
        }
        self.assignments_by_task: dict[str, int] = {}
        self.assigned_counts = [0 for _ in self.actors]
        # Accumulated projected processing load per Actor. Only maintained when
        # the objective is repaired, because that is when the shaping term stops
        # being a reward penalty and becomes a hard constraint on the action set
        # (see reward.py and config.reward_shaping_mode).
        self.assigned_load = [0.0 for _ in self.actors]
        self.step_index = 0
        # Disclosure counters for the repaired objective. ``constraint_blocks``
        # counts the (task, Actor) pairs the bound masked, and
        # ``constraint_yield_steps`` the placement steps at which it masked every
        # Actor it was consulted for, so the step had to proceed unbounded. Both
        # travel with the episode into the experience log; see feedback.py.
        self.constraint_blocks = 0
        self.constraint_yield_steps = 0

    @property
    def done(self) -> bool:
        return self.step_index >= len(self.task_order)

    @property
    def current_task_name(self) -> str:
        return self.task_order[self.step_index]

    def _required_image(self, task_name: str) -> str:
        base = (
            "ObjectDetectionYolov7"
            if task_name.startswith("ObjectDetectionYolov7")
            else task_name
        )
        return f"fogbus2-{_camel_to_snake(base)}:1.0"

    def _has_image(self, actor, task_name: str) -> bool:
        if not self.is_container_mode:
            return True
        images = set(getattr(actor.actorResources, "images", set()))
        required = self._required_image(task_name)
        return required in images or f"cloudslab/{required}" in images

    def _latency(self, source_actor, destination_actor) -> float:
        if source_actor.hostID == destination_actor.hostID:
            return 0.0
        latency = getattr(self.system_performance, "latency", {}) or {}
        for source_key in (
            source_actor.hostID,
            source_actor.nameConsistent,
            source_actor.name,
        ):
            if source_key not in latency:
                continue
            row = latency[source_key]
            for destination_key in (
                destination_actor.hostID,
                destination_actor.nameConsistent,
                destination_actor.name,
            ):
                if destination_key in row:
                    return max(0.0, _finite(row[destination_key], 0.1))
        return 0.1

    def _processing_estimate(self, task_name: str, actor) -> float:
        """Project ``task_name``'s processing time on ``actor``, in ms.

        A measurement in ``systemPerformance.processingTime`` was taken on the
        executor that recorded it, and the record carries that executor's CPU
        resources. The estimate converts each match into reference-core
        milliseconds with the recording host's own capacity and then divides by
        the target Actor's, so a heterogeneous fleet (8-core cloud VM, 2-core
        fog VM, 4-core Pi) is not treated as one reference machine. Only a
        record that carries no resource profile falls back to the documented
        reference host, and that fallback is a named constant.

        The old code assumed every measurement came from a 4-core x 2400 MHz
        host, which overstated the load a fast actor was projected to take (and
        understated a slow one's) by the ratio of the real recording CPU to
        that constant --- and the projected load is the input to the repaired
        objective's bound.
        """
        records = getattr(self.system_performance, "processingTime", {}) or {}
        workloads: list[float] = []
        for key, record in records.items():
            record_name = str(getattr(record, "taskExecutorName", key))
            if task_name not in str(key) and task_name not in record_name:
                continue
            processing = _finite(getattr(record, "processingTime", 0.0), 0.0)
            if processing <= 0:
                continue
            reference = _record_reference_capacity(record)
            workloads.append(
                processing
                * (reference if reference > 0 else DEFAULT_REFERENCE_CAPACITY)
            )
        if workloads:
            base_workload = mean(workloads)
        else:
            # No measurement for this task: one millisecond on the reference
            # host, scaled to the target.
            base_workload = DEFAULT_REFERENCE_CAPACITY
        cpu = actor.actorResources.cpu
        capacity = max(1.0, _finite(cpu.cores, 1.0) *
                       _finite(cpu.frequency, DEFAULT_REFERENCE_FREQUENCY_MHZ))
        return max(0.01, base_workload / capacity)

    def _parents(self, task_name: str) -> list[str]:
        task = self.application.tasksWithDependency[task_name]
        return [
            parent.name for parent in task.parents
            if parent.name in self.application.tasksWithDependency
        ]

    def _children(self, task_name: str) -> list[str]:
        task = self.application.tasksWithDependency[task_name]
        return [
            child.name for child in task.children
            if child.name in self.application.tasksWithDependency
        ]

    def observe(self) -> Observation:
        task_name = self.current_task_name
        task_count = max(1, len(self.task_order))
        actor_count = max(1, len(self.actors))
        parents = self._parents(task_name)
        children = self._children(task_name)
        actor_features: list[list[float]] = []
        mask: list[bool] = []
        heuristic_logits: list[float] = []
        constraint_consulted = False
        constraint_satisfiable = False

        for index, actor in enumerate(self.actors):
            cpu = actor.actorResources.cpu
            memory = actor.actorResources.memory
            cpu_util = _clip(_finite(cpu.utilization, 0.0))
            memory_util = _clip(_finite(memory.utilization, 0.0))
            image_ok = self._has_image(actor, task_name)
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
                self._latency(self.actors[parent_index], actor)
                for parent_index in parent_actors
            ]
            average_parent_latency = (
                mean(parent_latencies) if parent_latencies else 0.0
            )
            process_estimate = self._processing_estimate(task_name, actor)
            assigned_ratio = self.assigned_counts[index] / task_count
            projected_load = _clip(
                max(cpu_util, memory_util) + assigned_ratio * 0.5,
                0.0,
                2.0,
            )
            running_count = len(
                getattr(actor.actorResources, "runningContainers", set())
            )
            memory_max = max(0.0, _finite(memory.maximum, 0.0))
            actor_features.append([
                _clip(math.log2(max(1.0, _finite(cpu.cores, 1.0))) / 6.0),
                _clip(_finite(cpu.frequency, 2400.0) / 5000.0),
                cpu_util,
                _clip(math.log2(max(1.0, memory_max)) / 40.0),
                memory_util,
                _clip(running_count / 32.0),
                1.0 if image_ok else 0.0,
                assigned_ratio,
                projected_load,
                local_parent_ratio,
                _clip(average_parent_latency / 1000.0),
                _clip(process_estimate / 5000.0),
            ])
            valid = image_ok
            if cpu_util >= self.config.max_cpu_utilization:
                valid = False
            if memory_util >= self.config.max_memory_utilization:
                valid = False
            if (
                valid
                and self.config.reward_shaping_mode == "constraint"
            ):
                constraint_consulted = True
                if self._satisfies_shaping_constraint(index, process_estimate):
                    constraint_satisfiable = True
                else:
                    # Objective repair: the shaping term no longer enters the
                    # reward, so an action that would violate it is masked
                    # instead of merely penalized (eq. 6 of the paper, primal
                    # form).
                    valid = False
                    self.constraint_blocks += 1
            mask.append(valid)

            # Safe cold-start score: low load, data locality, low measured
            # latency and low predicted processing time are preferred.
            heuristic = (
                2.0 * (1.0 - cpu_util)
                + 2.0 * (1.0 - memory_util)
                + 1.5 * local_parent_ratio
                - 1.0 * assigned_ratio
                - min(2.0, average_parent_latency / 250.0)
                - min(2.0, process_estimate / 1000.0)
            )
            heuristic_logits.append(float(heuristic))

        # The bound excluded every Actor it was consulted for, so this step has
        # no admissible Actor: the fallback below lets it proceed unbounded. One
        # count per step is the number a run can disclose as "how often the
        # constraint had to yield".
        if constraint_consulted and not constraint_satisfiable:
            self.constraint_yield_steps += 1

        # Never allow stale utilization to make a schedulable task impossible.
        if not any(mask):
            mask = [self._has_image(actor, task_name) for actor in self.actors]
        if not any(mask):
            raise RuntimeError(
                f"No Actor has the image required by {task_name}"
            )

        hash_sin, hash_cos = _stable_task_hash(task_name)
        task_features = [
            self.step_index / task_count,
            len(parents) / task_count,
            len(children) / task_count,
            1.0 if not parents else 0.0,
            1.0 if not children else 0.0,
            len(self.application.entryTasks) / task_count,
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
            action_mask=mask,
            heuristic_logits=heuristic_logits,
        )

    def _satisfies_shaping_constraint(
        self, actor_index: int, process_estimate: float
    ) -> bool:
        """Would assigning the current task here keep C_shape within epsilon?

        ``C_shape`` is the coefficient of variation of projected per-Actor
        processing load -- the same quantity the shipped reward penalizes. Under
        the repair it is bounded rather than priced, so the check is a
        feasibility test, not a score.

        The bound is checked Actor by Actor. If every Actor fails it the
        constraint is unsatisfiable for this step, and imposing it would make the
        task unplaceable; ``observe`` then falls back to image validity and
        records the step in ``constraint_yield_steps``, so a run can report how
        often the constraint had to yield rather than bind.

        The predicate itself is :func:`constraint_admissible`, shared with the
        digital twin's mirror so both builders enforce the identical bound.
        """
        return constraint_admissible(
            self.assigned_load,
            actor_index,
            process_estimate,
            self.config.reward_shaping_epsilon,
        )

    def apply(self, actor_index: int) -> None:
        if self.done:
            raise RuntimeError("All tasks are already placed")
        if actor_index < 0 or actor_index >= len(self.actors):
            raise IndexError(f"Actor index out of range: {actor_index}")
        task_name = self.current_task_name
        self.assignments_by_task[task_name] = actor_index
        self.assigned_counts[actor_index] += 1
        if self.config.reward_shaping_mode == "constraint":
            self.assigned_load[actor_index] += self._processing_estimate(
                task_name, self.actors[actor_index]
            )
        self.step_index += 1

    def assignments_in_original_order(self) -> list[int]:
        if not self.done:
            raise RuntimeError("Placement is incomplete")
        return [
            self.assignments_by_task[name] for name in self.original_task_order
        ]

    def task_original_index(self, task_name: str) -> int:
        return self.original_index[task_name]

    def export_twin_scenario(self):
        """Capture a serializable snapshot for background Twin rollouts."""
        from sec_conec_twin.types import TwinActorState, TwinScenario

        actor_states = []
        for actor in self.actors:
            cpu = actor.actorResources.cpu
            memory = actor.actorResources.memory
            memory_max = max(0.0, _finite(memory.maximum, 0.0))
            running_count = len(
                getattr(actor.actorResources, "runningContainers", set())
            )
            actor_states.append(TwinActorState(
                host_id=str(actor.hostID),
                cpu_cores_norm=_clip(
                    math.log2(max(1.0, _finite(cpu.cores, 1.0))) / 6.0
                ),
                cpu_frequency_norm=_clip(
                    _finite(cpu.frequency, 2400.0) / 5000.0
                ),
                cpu_utilization=_clip(_finite(cpu.utilization, 0.0)),
                memory_maximum_norm=_clip(
                    math.log2(max(1.0, memory_max)) / 40.0
                ),
                memory_utilization=_clip(
                    _finite(memory.utilization, 0.0)
                ),
                running_count_norm=_clip(running_count / 32.0),
            ))
        dependencies = {
            task_name: self._parents(task_name)
            for task_name in self.task_order
        }
        children = {
            task_name: self._children(task_name)
            for task_name in self.task_order
        }
        image_masks = {
            task_name: [
                self._has_image(actor, task_name) for actor in self.actors
            ]
            for task_name in self.task_order
        }
        baseline_processing = {
            task_name: [
                self._processing_estimate(task_name, actor)
                for actor in self.actors
            ]
            for task_name in self.task_order
        }
        latency = [
            [self._latency(source, destination) for destination in self.actors]
            for source in self.actors
        ]
        return TwinScenario(
            application_name=str(
                getattr(self.application, "nameWithLabel", None)
                or getattr(self.application, "name", "application")
            ),
            actor_states=actor_states,
            task_order=list(self.task_order),
            original_task_order=list(self.original_task_order),
            dependencies=dependencies,
            children=children,
            entry_task_count=len(self.application.entryTasks),
            image_masks=image_masks,
            baseline_processing_ms=baseline_processing,
            latency_ms=latency,
            captured_at_ms=time() * 1000,
        )
