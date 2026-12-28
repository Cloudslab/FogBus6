"""HEFT and CPOP: the classical heterogeneous-DAG baselines.

Both are reimplementations of

    H. Topcuoglu, S. Hariri, M.-Y. Wu, "Performance-effective and low-complexity
    task scheduling for heterogeneous computing," IEEE TPDS 13(3):260-274, 2002.

and both keep the published structure: an upward-rank priority, earliest-finish
time processor selection, and (for CPOP) one processor reserved for the critical
path.  Two adaptations are deliberate and are the only departures:

* **The twin's cost model replaces the paper's.**  Computation cost is
  ``fogbus6_core.twin.service_time_ms`` and communication cost is
  ``transfer_time_ms``, so the arm competes on the same physics every other arm
  is scored on.  A cruder model would make any loss a modelling artefact.
* **No host-availability term.**  HEFT's original EFT waits for a processor to
  be free.  The twin represents occupancy as the contention term inside the
  service time (``gamma_cont`` and the co-located sibling demand), not as a
  serial machine, and adding a second availability term would charge
  co-location twice.  The schedule therefore uses the twin's longest-path
  readiness, exactly as ``evaluate_makespan`` does.

Neither arm reads the certificate's candidate set or its makespans.  They may
call the twin evaluators, which is the model every arm is entitled to, but they
search for their own placement.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from external.base import (
    ArmDecision,
    ExternalArmError,
    earliest_finish_ms,
    service_estimate_ms,
    timed,
    transfer_estimate_ms,
    validate_placement,
)
from fogbus6_core.contracts import ContinuumState, ControlSpec, TwinSnapshot
from fogbus6_core.pramana import Feasibility, feasible_hosts
from fogbus6_core.twin import DEFAULT_PARAMS, ModelParams, TaskGraph


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _upward_rank(
    graph: TaskGraph,
    feasibility: Feasibility,
    state: ContinuumState,
    *,
    params: ModelParams,
) -> dict[str, float]:
    """Upward rank: average service time plus the worst-case child path.

    The rank is computed over each task's *admissible* hosts only, so a task the
    residency mask confines to one tier is not ranked as if it could use the
    whole continuum.  The child term averages the communication cost over the
    admissible host pairs, which is the standard HEFT approximation.
    """
    rank: dict[str, float] = {}
    for task in reversed(graph.topological_order()):
        options = feasibility.hosts_by_task[task]
        own = _mean(
            [
                service_estimate_ms(
                    graph, task, host, {}, state, params=params
                )
                for host in options
            ]
        )
        children = graph.children(task)
        if not children:
            rank[task] = own
            continue
        worst = 0.0
        for child in children:
            child_options = feasibility.hosts_by_task[child]
            comm = _mean(
                [
                    transfer_estimate_ms(
                        graph, task, child, src_host, dst_host, state,
                        params=params,
                    )
                    for src_host in options
                    for dst_host in child_options
                ]
            )
            worst = max(worst, comm + rank[child])
        rank[task] = own + worst
    return rank


def _priority_order(graph: TaskGraph, rank: Mapping[str, float]) -> tuple[str, ...]:
    """Decreasing upward rank; declaration order breaks ties deterministically."""
    position = {task: index for index, task in enumerate(graph.task_names)}
    return tuple(
        sorted(
            graph.task_names,
            key=lambda task: (-rank[task], position[task]),
        )
    )


def _schedule_in_order(
    graph: TaskGraph,
    order: Sequence[str],
    feasibility: Feasibility,
    state: ContinuumState,
    *,
    fixed_host: Mapping[str, str] | None = None,
    params: ModelParams,
) -> tuple[dict[str, str], dict[str, float]]:
    """Assign each task in ``order`` to the admissible host with the least EFT.

    ``fixed_host`` pins named tasks (CPOP's critical path); the rest choose
    freely.  Ties go to the first host in the certificate's candidate order.
    """
    placement: dict[str, str] = {}
    finish: dict[str, float] = {}
    pinned = dict(fixed_host or {})
    for task in order:
        options = feasibility.hosts_by_task[task]
        if task in pinned:
            host = pinned[task]
            if host not in options:
                raise ExternalArmError(
                    f"pinned host {host!r} for {task!r} is not admissible"
                )
            placement[task] = host
            finish[task] = earliest_finish_ms(
                graph, task, host, placement, finish, state, params=params
            )
            continue
        best_host = options[0]
        best_finish = math.inf
        for host in options:
            candidate = earliest_finish_ms(
                graph, task, host, placement, finish, state, params=params
            )
            if candidate < best_finish:
                best_host, best_finish = host, candidate
        placement[task] = best_host
        finish[task] = best_finish
    return placement, finish


class HEFTPolicy:
    """Classical HEFT with the twin's cost model (see the module docstring)."""

    name = "HEFT"

    def __init__(self, *, params: ModelParams = DEFAULT_PARAMS) -> None:
        self.params = params

    def place(
        self,
        graph: TaskGraph,
        snapshot: TwinSnapshot,
        spec: ControlSpec,
        *,
        task_classes: Mapping[str, str] | None = None,
        deadline_ms: float | None = None,
    ) -> ArmDecision:
        def _solve() -> dict[str, str]:
            feasibility = feasible_hosts(
                graph, snapshot, spec, task_classes=task_classes
            )
            rank = _upward_rank(
                graph, feasibility, snapshot.state, params=self.params
            )
            placement, _ = _schedule_in_order(
                graph,
                _priority_order(graph, rank),
                feasibility,
                snapshot.state,
                params=self.params,
            )
            return validate_placement(graph, placement, feasibility)

        placement, elapsed = timed(_solve)
        return ArmDecision(
            arm=self.name,
            placement=placement,
            decision_ms=elapsed,
            notes={
                "priority": "upward rank",
                "host_selection": "earliest finish time, twin cost model",
                "adaptation": "no host-availability term; contention is in the twin cost",
                "deadline_used": deadline_ms is not None,
            },
        )


def _critical_path(
    graph: TaskGraph,
    rank: Mapping[str, float],
    feasibility: Feasibility,
    state: ContinuumState,
    *,
    params: ModelParams,
) -> tuple[str, ...]:
    """The CPOP critical path: max-rank entry, then the max-rank child chain."""
    entries = [task for task in graph.task_names if not graph.parents(task)]
    if not entries:
        raise ExternalArmError("a DAG with no entry task cannot have a critical path")
    current = max(entries, key=lambda task: (rank[task], -graph.task_names.index(task)))
    path = [current]
    while graph.children(current):
        options = feasibility.hosts_by_task[current]
        best_child = None
        best_score = -math.inf
        for child in graph.children(current):
            child_options = feasibility.hosts_by_task[child]
            comm = _mean(
                [
                    transfer_estimate_ms(
                        graph, current, child, src, dst, state, params=params
                    )
                    for src in options
                    for dst in child_options
                ]
            )
            score = rank[child] + comm
            if score > best_score:
                best_child, best_score = child, score
        if best_child is None:  # pragma: no cover - children() was non-empty
            break
        path.append(best_child)
        current = best_child
    return tuple(path)


class CPOPPolicy:
    """CPOP: pin the critical path to one host, schedule the rest by rank."""

    name = "CPOP"

    def __init__(self, *, params: ModelParams = DEFAULT_PARAMS) -> None:
        self.params = params

    def place(
        self,
        graph: TaskGraph,
        snapshot: TwinSnapshot,
        spec: ControlSpec,
        *,
        task_classes: Mapping[str, str] | None = None,
        deadline_ms: float | None = None,
    ) -> ArmDecision:
        def _solve() -> dict[str, str]:
            feasibility = feasible_hosts(
                graph, snapshot, spec, task_classes=task_classes
            )
            rank = _upward_rank(
                graph, feasibility, snapshot.state, params=self.params
            )
            critical = _critical_path(
                graph, rank, feasibility, snapshot.state, params=self.params
            )
            common = set(feasibility.hosts_by_task[critical[0]])
            for task in critical[1:]:
                common &= set(feasibility.hosts_by_task[task])
            if not common:
                # No single host is admissible for the whole path; fall back to
                # HEFT rather than pin an inadmissible host.
                placement, _ = _schedule_in_order(
                    graph,
                    _priority_order(graph, rank),
                    feasibility,
                    snapshot.state,
                    params=self.params,
                )
                return validate_placement(graph, placement, feasibility)
            cp_host = min(
                common,
                key=lambda host: sum(
                    service_estimate_ms(
                        graph, task, host, {}, snapshot.state, params=self.params
                    )
                    for task in critical
                ),
            )
            pinned = {task: cp_host for task in critical}
            order = _priority_order(graph, rank)
            placement, _ = _schedule_in_order(
                graph,
                order,
                feasibility,
                snapshot.state,
                fixed_host=pinned,
                params=self.params,
            )
            return validate_placement(graph, placement, feasibility)

        placement, elapsed = timed(_solve)
        return ArmDecision(
            arm=self.name,
            placement=placement,
            decision_ms=elapsed,
            notes={
                "priority": "critical path pinned, then upward rank",
                "host_selection": "critical-path host minimises path service; rest EFT",
                "adaptation": "no host-availability term; contention is in the twin cost",
                "deadline_used": deadline_ms is not None,
            },
        )


__all__ = ["CPOPPolicy", "HEFTPolicy"]
