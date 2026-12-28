"""The fused fast path: the whole DAG in one process, one dispatch, no hops.

Why it exists
-------------
When the placement range ``Delta`` of a request is below the minimum
detectable difference, choosing between actors is not a decision -- every
choice is indistinguishable at the measurement noise floor -- and paying the
distributed runtime's per-task dispatch and inter-process handoff buys nothing.
The runtime should then execute the entire DAG in one process on the best
trusted actor: one dispatch, zero hops, zero per-task receive work, and the
same computation.

What it must not do
-------------------
Compute something different. The fused path runs the *same* registered task
implementations over the *same* payload in the *same* topological order as
:class:`~fogbus6_core.executor.standard.StandardExecutor`, and returns a
:class:`~fogbus6_core.executor.standard.RunReport` with the same fields, so
every test of this package can compare the two field by field and value by
value. A fast path that computes something different is worse than no fast
path.

Where the placement invariant comes from
----------------------------------------
"One process" is only true on one host. A multi-host placement cannot be fused
-- the tasks would cross a network boundary and the "zero hops" premise is
false -- so :meth:`FusedFastPathExecutor.run` raises
:class:`FusedModePlacementError` rather than quietly degrading to the standard
path. Likewise the target host must be in ``state.trusted_hosts``: fusing a
DAG onto a quarantined actor would multiply the blast radius of a compromised
node by the size of the DAG, which is exactly what the security plane exists to
prevent.

Prediction without execution
----------------------------
:func:`fused_predicted_ms` is the number ``PramanaGate`` needs to rank hosts
before committing to a run: the twin's own estimate under
``dispatch_mode="fused"``. :func:`fused_charged_ms` is the number the executor
will actually charge; matching ``twin.models.evaluate_makespan`` in fused mode,
a single entry ``delta_disp`` is charged once up front for the entire request
regardless of DAG topology.

Units: every ``*_ms`` field is milliseconds.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from fogbus6_core.contracts import ContinuumState, Placement
from fogbus6_core.executor.standard import (
    CostProfile,
    RunReport,
    TaskTiming,
    _complete_assignment,
    _critical_path,
    _execute_payload,
)
from fogbus6_core.executor.tasks import TaskRegistry
from fogbus6_core.twin import (
    DEFAULT_PARAMS,
    DispatchMode,
    FusedModePlacementError,
    ModelParams,
    TaskGraph,
    TwinModelError,
    evaluate_makespan,
    service_time_ms,
)

__all__ = [
    "FusedFastPathExecutor",
    "FusedModeHostError",
    "FusedPlan",
    "fused_charged_ms",
    "fused_predicted_ms",
    "plan_fused",
]


class FusedModeHostError(FusedModePlacementError):
    """The single fused host is not trusted by the security plane.

    A subclass of :class:`~fogbus6_core.twin.FusedModePlacementError` so that a
    caller guarding the fused invariant catches one type, while the message
    still says which host failed and on which flag.
    """


def _single_host(
    graph: TaskGraph,
    placement: Mapping[str, str] | Placement,
    state: ContinuumState,
) -> tuple[dict[str, str], str]:
    """Validate that the placement is fusable; return it with its host.

    Raises:
        IncompletePlacementError: a task is not placed.
        UnknownTaskError: the placement names a task outside the graph.
        UnknownHostError: the placement names a host outside the state.
        FusedModePlacementError: the placement uses more than one host.
        FusedModeHostError: the host is quarantined or its signature is bad.
    """
    assignment = _complete_assignment(graph, placement, state)
    hosts = sorted(set(assignment.values()))
    if len(hosts) > 1:
        raise FusedModePlacementError(
            "fused execution is single-host by definition, but the placement "
            f"uses {len(hosts)} hosts {hosts}; a DAG that spans hosts pays "
            "network transfer and cannot pay zero hops, so route it through "
            "the standard path instead"
        )
    host = hosts[0]
    node = state.node(host)
    if not node.trusted:
        reasons = []
        if node.quarantined:
            reasons.append("quarantined")
        if not node.signature_valid:
            reasons.append("signature_valid=False")
        raise FusedModeHostError(
            f"cannot fuse onto host {host!r}: it is not in "
            f"state.trusted_hosts ({', '.join(reasons) or 'untrusted'}); "
            f"trusted hosts are {list(state.trusted_hosts)}"
        )
    return assignment, host


@dataclass(frozen=True, slots=True)
class FusedPlan:
    """The best host to fuse onto, and what fusing there costs.

    ``predicted_ms`` is the twin's estimate (dispatch amortised over ``|V|``
    tasks, the convention Section 4.1 states) and is what the gate should
    compare against the standard path's ``J_phys``. ``charged_ms`` is what
    :class:`FusedFastPathExecutor` actually charges: one full dispatch plus the
    longest path of service time. ``undercharge_ms`` is therefore in
    ``[0, dispatch_ms]`` and is exactly zero when the critical path visits
    every task.

    ``per_host_predicted_ms`` is the same estimate for every trusted host, so
    the gate can see the margin between the chosen host and the runner-up. A
    margin below the minimum detectable difference means the choice of host is
    not identifiable and the gate must not act on it.
    """

    host_id: str
    placement: Placement
    predicted_ms: float
    charged_ms: float
    dispatch_ms: float
    per_host_predicted_ms: Mapping[str, float]
    dispatch_mode: str = DispatchMode.FUSED

    @property
    def undercharge_ms(self) -> float:
        """``charged_ms - predicted_ms``: how optimistic the twin is, in ms."""
        return self.charged_ms - self.predicted_ms

    @property
    def host_margin_ms(self) -> float:
        """Gap to the runner-up trusted host, ms (``inf`` when alone)."""
        others = [
            value
            for host, value in self.per_host_predicted_ms.items()
            if host != self.host_id
        ]
        if not others:
            return float("inf")
        return float(min(others) - self.predicted_ms)

    def to_dict(self) -> dict[str, Any]:
        return {
            "host_id": self.host_id,
            "placement": self.placement.to_dict(),
            "predicted_ms": self.predicted_ms,
            "charged_ms": self.charged_ms,
            "undercharge_ms": self.undercharge_ms,
            "dispatch_ms": self.dispatch_ms,
            "per_host_predicted_ms": dict(self.per_host_predicted_ms),
            "host_margin_ms": None
            if self.host_margin_ms == float("inf")
            else self.host_margin_ms,
            "dispatch_mode": self.dispatch_mode,
        }


def plan_fused(
    graph: TaskGraph,
    state: ContinuumState,
    params: ModelParams = DEFAULT_PARAMS,
) -> FusedPlan:
    """Pick the cheapest trusted host for a fused run, without executing.

    Implements Section 4.2's ``j* = argmin_{j in N_safe} J_fused(G, j, S_t)``.
    Ties are broken by host id, so the plan is a deterministic function of the
    graph and the state.

    Raises:
        FusedModeHostError: no host in ``state`` is trusted.
        TwinModelError: propagated from the twin's evaluation.
    """
    trusted = state.trusted_hosts
    if not trusted:
        raise FusedModeHostError(
            "no trusted host in the continuum state: every host is "
            "quarantined or has an invalid signature, so there is nowhere to "
            "fuse onto"
        )
    zero_dispatch = replace(params, dispatch_ms=0.0)
    predicted: dict[str, float] = {}
    charged: dict[str, float] = {}
    for host in trusted:
        assignment = {task: host for task in graph.task_names}
        twin_report = evaluate_makespan(
            graph,
            assignment,
            state,
            params=params,
            dispatch_mode=DispatchMode.FUSED,
        )
        predicted[host] = twin_report.makespan_ms
        service_only = evaluate_makespan(
            graph,
            assignment,
            state,
            params=zero_dispatch,
            dispatch_mode=DispatchMode.FUSED,
        )
        charged[host] = service_only.makespan_ms + params.dispatch_ms
    best = min(trusted, key=lambda host: (predicted[host], host))
    return FusedPlan(
        host_id=best,
        placement=Placement(
            assignment={task: best for task in graph.task_names}
        ),
        predicted_ms=predicted[best],
        charged_ms=charged[best],
        dispatch_ms=float(params.dispatch_ms),
        per_host_predicted_ms=predicted,
    )


def fused_predicted_ms(
    graph: TaskGraph,
    state: ContinuumState,
    params: ModelParams = DEFAULT_PARAMS,
) -> float:
    """The twin's fused-mode makespan estimate on the best trusted host, ms.

    This is the predictive number for ``PramanaGate``: one twin evaluation per
    trusted host, executing nothing. Use :func:`fused_charged_ms` when the
    number the executor will actually charge matters.
    """
    return plan_fused(graph, state, params=params).predicted_ms


def fused_charged_ms(
    graph: TaskGraph,
    state: ContinuumState,
    params: ModelParams = DEFAULT_PARAMS,
) -> float:
    """What a fused run on the best trusted host will cost, milliseconds.

    Equals ``FusedFastPathExecutor().run(...).makespan_ms`` exactly whenever
    the profile charges no ingress (asserted in the test suite).
    """
    return plan_fused(graph, state, params=params).charged_ms


class FusedFastPathExecutor:
    """Execute an entire DAG in one process on one trusted actor.

    Charges exactly one dispatch (``params.dispatch_ms``), zero hops, zero
    per-task receive overhead and zero transfer -- the placement is single-host
    and Section 4.1 fixes same-host transfer at zero. The ``request_ingress``
    term of the :class:`CostProfile` is still charged, because it is what the
    request pays before and after the DAG and fusion does not remove it; the
    profile's ``hop_ms`` and ``receive_ms`` are deliberately ignored, and
    ``hop_scope`` has no effect.

    The recurrence is the twin's longest path over the *service* time alone::

        start(v)  = ingress + dispatch + max_u finish(u)     (no transfer/hop)
        finish(v) = start(v) + T_comp_without_dispatch(v)

    The dispatch is added once at the head, so every task's ``start_ms``
    includes it and ``makespan_ms`` is the whole request's cost.
    """

    def __init__(
        self,
        *,
        params: ModelParams = DEFAULT_PARAMS,
        profile: CostProfile | None = None,
    ) -> None:
        if not isinstance(params, ModelParams):
            raise TwinModelError(
                f"params must be a ModelParams, got {type(params).__name__}"
            )
        self.params = params
        self.profile = CostProfile() if profile is None else profile
        if not isinstance(self.profile, CostProfile):
            raise TwinModelError(
                "profile must be a CostProfile, got "
                f"{type(self.profile).__name__}"
            )
        # Service time is the twin's T_comp with the dispatch term zeroed:
        # fused mode pays its dispatch once for the whole DAG, not per task.
        self._service_params = replace(params, dispatch_ms=0.0)

    def run(
        self,
        graph: TaskGraph,
        placement: Mapping[str, str] | Placement,
        state: ContinuumState,
        registry: TaskRegistry,
        *,
        inputs: Mapping[str, Any] | None = None,
    ) -> RunReport:
        """Execute the whole DAG in one process on the placement's single host.

        Args:
            graph: the DAG; ``compute_ms`` are the twin's demands.
            placement: task -> host, required to use exactly one trusted host.
            state: the frozen continuum state; the host must be trusted.
            registry: task name -> implementation; every task must be present.
            inputs: the request's initial payload.

        Returns:
            A :class:`RunReport` with the same fields as the standard path's,
            whose ``outputs`` are identical to the standard path's for the same
            graph and registry.

        Raises:
            FusedModePlacementError: the placement uses more than one host.
            FusedModeHostError: the single host is not trusted.
            IncompletePlacementError: a task is not placed.
            UnknownTaskError: the placement names a task outside the graph.
            UnknownHostError: the placement names a host outside the state.
            MissingTaskImplementationError: a graph task is unregistered.
            TwinModelError: the twin's own model errors, unchanged.
        """
        assignment, host = _single_host(graph, placement, state)
        registry.require(graph.task_names)
        params = self.params
        ingress = float(self.profile.request_ingress_ms)
        # One dispatch, paid at the head of the run, before the first task.
        start_offset = ingress + float(params.dispatch_ms)

        finish: dict[str, float] = {}
        timings: dict[str, TaskTiming] = {}
        compute_total = 0.0

        for task in graph.topological_order():
            # Single host, so every dependency is same-host and the twin fixes
            # same-host transfer at exactly 0 ms (Section 4.1).
            service = service_time_ms(
                task,
                host,
                assignment,
                graph,
                state,
                params=self._service_params,
                dispatch_mode=DispatchMode.STANDARD,
            )
            start = start_offset
            source: str | None = None
            for parent in graph.parents(task):
                arrival = finish[parent]
                if source is None or arrival > start:
                    start = arrival
                    source = parent
            task_finish = start + service
            finish[task] = task_finish
            compute_total += service
            timings[task] = TaskTiming(
                task=task,
                host=host,
                start_ms=start,
                dispatch_ms=0.0,
                compute_ms=service,
                receive_ms=0.0,
                transfer_in_ms=0.0,
                hop_in_ms=0.0,
                finish_ms=task_finish,
                arrival_src=source,
            )

        outputs, measured_ms = _execute_payload(graph, registry, inputs)
        makespan = max(finish.values()) if finish else 0.0
        return RunReport(
            mode=DispatchMode.FUSED,
            makespan_ms=makespan,
            request_ingress_ms=ingress,
            dispatch_ms=float(params.dispatch_ms),
            compute_ms=compute_total,
            receive_ms=0.0,
            hop_ms=0.0,
            transfer_ms=0.0,
            timings=timings,
            critical_path=_critical_path(finish, timings),
            outputs=outputs,
            placement=Placement(assignment=dict(assignment)),
            executed_tasks=graph.topological_order(),
            measured_execute_ms=measured_ms,
            dispatch_mode=DispatchMode.FUSED,
        )
