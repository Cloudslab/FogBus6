"""The standard distributed execution path, modelled and recorded.

Why this module models instead of spawning
------------------------------------------
The deployed runtime starts **one fresh CPython interpreter per task**:
``containers/actor/sources/utils/actor/initiator/taskExecutor.py`` runs
``system("... python taskExecutor.py ... &")``, and
``containers/taskExecutor/sources/taskExecutor.py`` then loops
receive -> execute -> forward, handing the payload to the child tokens. A
4-task serial chain therefore pays, per request:

* one framework dispatch per task (the actor has to address every task
  executor, and every interpreter has to register): ``DISPATCH_MS``;
* one actor-side receive -> finish cost per task (deserialise the payload,
  execute, package the result, acknowledge): the 0.5-0.65 ms the live
  deployment shows;
* one inter-process handoff per dependency edge, because the two tasks are
  different processes even when they are on the same machine: the 2.1 ms
  measured between *co-located* processes, which is the dominant term.

Spawning four interpreters inside a unit test would measure the machine, not
the architecture, and would make the fused-vs-standard comparison
unreproducible. So this executor does not spawn anything: it runs the same
registered task implementations, in the same topological order, through the
same payload, and *models and records* the distributed path's cost. The
reported makespan is a prediction, kept in fields named ``*_ms`` next to a
single ``measured_execute_ms`` field that holds the only wall-clock value in
the report.

The reconciliation contract
---------------------------
With :meth:`CostProfile.twin_faithful` -- hop and receive charges at zero --
:class:`StandardExecutor`'s recurrence is the twin's recurrence:

.. code-block:: text

    start(v)  = ingress + max over parents u of
                (finish(u) + transfer(u,v) + hop(u,v))
    finish(v) = start(v) + receive(v) + T_comp(v)

where ``T_comp`` is :func:`fogbus6_core.twin.service_time_ms`. Setting
``ingress = hop = receive = 0`` makes ``finish(v)`` equal to
``fogbus6_core.twin.evaluate_makespan``'s ``finish_ms[v]`` exactly, which
``tests/test_fogbus6_executor.py`` asserts to 1e-9 for several
graph/placement/state combinations. Two cost models that disagree are the
classic simulator-vs-runtime drift, so any disagreement is a test failure
here rather than a footnote.

Units: every ``*_ms`` field is milliseconds. Payload sizes on edges are bytes.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from fogbus6_core.contracts import ContinuumState, Placement
from fogbus6_core.executor.tasks import TaskRegistry
from fogbus6_core.twin import (
    DEFAULT_PARAMS,
    DispatchMode,
    IncompletePlacementError,
    ModelParams,
    TaskGraph,
    TwinModelError,
    UnknownHostError,
    UnknownTaskError,
    dispatch_cost_ms,
    service_time_ms,
    transfer_time_ms,
)

__all__ = [
    "HOP_MS_MEASURED_LOOPBACK",
    "HOP_SCOPE_HOST",
    "HOP_SCOPE_PROCESS",
    "LIVE_4_TASK_BAND_MS",
    "LIVE_4_TASK_MEDIAN_MS",
    "RECEIVE_MS_MEASURED",
    "RECEIVE_MS_MEASURED_HIGH",
    "RECEIVE_MS_MEASURED_LOW",
    "CostProfile",
    "RunReport",
    "StandardExecutor",
    "TaskTiming",
]


# ---------------------------------------------------------------------------
# measured constants
# ---------------------------------------------------------------------------

#: Measured inter-process handoff cost, in milliseconds.
#:
#: 2.1 ms per hop between *co-located* Python processes on the same 32-core
#: host. This is the term that makes the deployed 4-task chain expensive: the
#: work is 8 us and the handoffs are milliseconds, so the handoffs, not the
#: computation, decide what placement can be resolved.
HOP_MS_MEASURED_LOOPBACK: float = 2.1

#: Measured per-task actor-side receive -> finish cost, in milliseconds.
RECEIVE_MS_MEASURED_LOW: float = 0.5
RECEIVE_MS_MEASURED_HIGH: float = 0.65
#: Midpoint of the measured receive -> finish range; what the default
#: "live components" profile charges.
RECEIVE_MS_MEASURED: float = 0.5 * (
    RECEIVE_MS_MEASURED_LOW + RECEIVE_MS_MEASURED_HIGH
)

#: Live end-to-end response median for the 4-task ``NaiveFormula`` chain, ms.
#:
#: Single-host calibration sessions report ``real-run-2`` at 15.63 ms and
#: ``real-run-1`` at 14.12 ms for the same 4-task workload on the same machine.
#: This is a *measurement*, not a parameter of
#: the model: the offline accounting is compared against it in the test suite
#: and never tuned to it silently.
LIVE_4_TASK_MEDIAN_MS: float = 15.63

#: The band the 4-task chain was measured in, milliseconds (lower, upper).
#:
#: It spans the four recorded single-host calibration sessions (10.37, 14.12,
#: 15.63, and the 10.75 warm run).
LIVE_4_TASK_BAND_MS: tuple[float, float] = (10.37, 15.63)

#: Charge a hop only when the two ends sit on different hosts.
#:
#: This is the literal reading of the design note ("one inter-process hop per
#: dependency edge that crosses hosts") and it is exact for the W1 deployment,
#: where every actor hosts exactly one task executor.
HOP_SCOPE_HOST = "host"

#: Charge a hop on every dependency edge, because every edge crosses a process
#: boundary in standard mode.
#:
#: The physically faithful reading: the 2.1 ms hop was measured between
#: *co-located* processes, so a single-host distributed run is not free of
#: hops. Prefer this reading when a placement co-locates two tasks on one
#: actor; the two readings are identical whenever every task runs on its own
#: actor.
HOP_SCOPE_PROCESS = "process"

_HOP_SCOPES = (HOP_SCOPE_HOST, HOP_SCOPE_PROCESS)


def _non_negative(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TwinModelError(
            f"{field_name} must be numeric, got {type(value).__name__}"
        )
    number = float(value)
    if not (number >= 0.0):
        raise TwinModelError(f"{field_name} must be non-negative, got {number}")
    return number


# ---------------------------------------------------------------------------
# cost profile
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CostProfile:
    """The standard path's cost terms that the twin does not model.

    The twin models ``T_comp`` (dispatch + service + queue + contention) and
    cross-host ``T_net``. It does not model the inter-process handoff between
    two task processes, nor the actor-side receive -> finish work, nor what a
    request pays outside the DAG. Those three are here, in milliseconds:

    ``hop_ms``
        Charge per dependency edge that crosses a process boundary (see
        ``hop_scope``).
    ``receive_ms``
        Charge per task, for receive -> finish work in the task's own process.
    ``request_ingress_ms``
        Charge once per request, paid identically by the standard path and by
        the fused fast path. It exists so that the per-request part of the
        framework cost can be charged without pretending it is per task. Being
        paid by both paths, it can only *attenuate* a measured speedup, never
        manufacture one -- the conservative direction.

    Every default is zero: a fresh ``CostProfile()`` is the twin-faithful
    profile, so the executor reconciles with ``evaluate_makespan`` by
    construction until a caller asks for the measured charges.
    """

    hop_ms: float = 0.0
    receive_ms: float = 0.0
    request_ingress_ms: float = 0.0
    hop_scope: str = HOP_SCOPE_HOST

    def __post_init__(self) -> None:
        _non_negative(self.hop_ms, "CostProfile.hop_ms")
        _non_negative(self.receive_ms, "CostProfile.receive_ms")
        _non_negative(self.request_ingress_ms, "CostProfile.request_ingress_ms")
        if self.hop_scope not in _HOP_SCOPES:
            raise TwinModelError(
                f"CostProfile.hop_scope must be one of {_HOP_SCOPES}, got "
                f"{self.hop_scope!r}"
            )

    @classmethod
    def twin_faithful(cls) -> CostProfile:
        """All extra terms zero: the executor reduces to the twin recurrence."""
        return cls()

    @classmethod
    def measured_loopback(
        cls,
        *,
        request_ingress_ms: float = 0.0,
        hop_scope: str = HOP_SCOPE_PROCESS,
    ) -> CostProfile:
        """The measured components of the deployed loopback deployment.

        ``hop_ms = 2.1`` (co-located inter-process handoff), so the default
        scope is ``process``: charging it across processes rather than only
        across hosts ensures co-located tasks still reflect the inter-process
        handoff paid by the live deployment.
        ``receive_ms = 0.575`` (midpoint of the 0.5-0.65 ms range) and the
        dispatch charge is the twin's ``DISPATCH_MS`` (0.884765625 ms).
        ``request_ingress_ms`` defaults to zero; the test suite calibrates it
        against the live 4-task median so the attribution is visible in the
        call site rather than buried in a default.
        """
        return cls(
            hop_ms=HOP_MS_MEASURED_LOOPBACK,
            receive_ms=RECEIVE_MS_MEASURED,
            request_ingress_ms=request_ingress_ms,
            hop_scope=hop_scope,
        )

    def hop_for(self, src_host: str, dst_host: str) -> float:
        """The hop charge for one edge ``src_host -> dst_host``, in ms."""
        if self.hop_scope == HOP_SCOPE_PROCESS:
            return float(self.hop_ms)
        return 0.0 if src_host == dst_host else float(self.hop_ms)


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TaskTiming:
    """One task's modelled schedule, in milliseconds.

    ``service_ms`` is the twin's ``T_comp`` (dispatch + service + queue +
    sibling contention); ``compute_ms`` is that minus the dispatch charge, i.e.
    the work itself plus what makes it slower. ``transfer_in_ms`` and
    ``hop_in_ms`` are the charges on the parent edge that decided ``start_ms``;
    ``arrival_src`` names that parent (``None`` for an entry task).
    """

    task: str
    host: str
    start_ms: float
    dispatch_ms: float
    compute_ms: float
    receive_ms: float
    transfer_in_ms: float
    hop_in_ms: float
    finish_ms: float
    arrival_src: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "host": self.host,
            "start_ms": self.start_ms,
            "dispatch_ms": self.dispatch_ms,
            "compute_ms": self.compute_ms,
            "receive_ms": self.receive_ms,
            "transfer_in_ms": self.transfer_in_ms,
            "hop_in_ms": self.hop_in_ms,
            "finish_ms": self.finish_ms,
            "arrival_src": self.arrival_src,
        }


@dataclass(frozen=True, slots=True)
class RunReport:
    """What one execution path cost, for the same DAG, placement and state.

    Returned by both :class:`~fogbus6_core.executor.standard.StandardExecutor`
    and :class:`~fogbus6_core.executor.fused.FusedFastPathExecutor` with the
    same fields, so a fused-vs-standard comparison is field by field.

    All times are milliseconds. The component totals (``dispatch_ms``,
    ``compute_ms``, ``receive_ms``, ``hop_ms``, ``transfer_ms``) are sums over
    the *whole* DAG, like ``MakespanReport.dispatch_ms``; they therefore do not
    add up to the makespan when the DAG has parallel branches. The exact
    decomposition is :meth:`critical_cost_ms`, which sums only along
    ``critical_path`` and satisfies::

        makespan_ms == request_ingress_ms + sum(critical_cost_ms().values())

    for every report this package produces (asserted in the test suite).

    ``measured_execute_ms`` is the **only** wall-clock field: the time actually
    spent inside the registered task implementations. It is reported next to,
    never mixed into, the modelled costs, because a run whose registered
    runtime is faster or slower than the graph's ``compute_ms`` must still
    predict the same makespan -- the twin's job is to predict the cost, and a
    measurement leaking into it would silently make the prediction circular.
    """

    mode: str
    makespan_ms: float
    request_ingress_ms: float
    dispatch_ms: float
    compute_ms: float
    receive_ms: float
    hop_ms: float
    transfer_ms: float
    timings: Mapping[str, TaskTiming]
    critical_path: tuple[str, ...]
    outputs: Mapping[str, Any]
    placement: Placement
    executed_tasks: tuple[str, ...]
    measured_execute_ms: float
    dispatch_mode: str = DispatchMode.STANDARD

    @property
    def hosts_used(self) -> tuple[str, ...]:
        """The hosts the placement used, sorted."""
        return self.placement.hosts_used()

    def critical_cost_ms(self) -> dict[str, float]:
        """The makespan decomposition along ``critical_path``, milliseconds.

        Returns the five keys ``dispatch_ms``, ``compute_ms``, ``receive_ms``,
        ``hop_ms`` and ``transfer_ms``; their sum plus ``request_ingress_ms``
        is ``makespan_ms`` to within floating-point addition error.

        A dispatch charge that is not attributed to any single task -- the one
        fused dispatch, paid once before the bundle starts -- is included in
        ``dispatch_ms`` here, which is why the fused value is non-zero even
        though no fused ``TaskTiming`` carries a dispatch.
        """
        path = set(self.critical_path)
        attributed = sum(timing.dispatch_ms for timing in self.timings.values())
        breakdown = {
            "dispatch_ms": sum(
                timing.dispatch_ms
                for timing in self.timings.values()
                if timing.task in path
            )
            + (self.dispatch_ms - attributed),
            "compute_ms": 0.0,
            "receive_ms": 0.0,
            "hop_ms": 0.0,
            "transfer_ms": 0.0,
        }
        for task in self.critical_path:
            timing = self.timings[task]
            breakdown["compute_ms"] += timing.compute_ms
            breakdown["receive_ms"] += timing.receive_ms
            breakdown["hop_ms"] += timing.hop_in_ms
            breakdown["transfer_ms"] += timing.transfer_in_ms
        return breakdown

    def totals_ms(self) -> dict[str, float]:
        """The whole-DAG totals in milliseconds, including the ingress charge.

        These do not sum to ``makespan_ms`` when the DAG has parallel
        branches; use :meth:`critical_cost_ms` for the decomposition that does.
        """
        return {
            "request_ingress_ms": self.request_ingress_ms,
            "dispatch_ms": self.dispatch_ms,
            "compute_ms": self.compute_ms,
            "receive_ms": self.receive_ms,
            "hop_ms": self.hop_ms,
            "transfer_ms": self.transfer_ms,
        }

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form (provided the terminal outputs are JSON-safe)."""
        return {
            "mode": self.mode,
            "dispatch_mode": self.dispatch_mode,
            "makespan_ms": self.makespan_ms,
            "request_ingress_ms": self.request_ingress_ms,
            "dispatch_ms": self.dispatch_ms,
            "compute_ms": self.compute_ms,
            "receive_ms": self.receive_ms,
            "hop_ms": self.hop_ms,
            "transfer_ms": self.transfer_ms,
            "critical_path": list(self.critical_path),
            "critical_cost_ms": self.critical_cost_ms(),
            "timings": {
                name: timing.to_dict() for name, timing in self.timings.items()
            },
            "outputs": dict(self.outputs),
            "placement": self.placement.to_dict(),
            "executed_tasks": list(self.executed_tasks),
            "measured_execute_ms": self.measured_execute_ms,
        }


def _as_assignment(
    placement: Mapping[str, str] | Placement,
) -> dict[str, str]:
    if isinstance(placement, Placement):
        return dict(placement.assignment)
    if isinstance(placement, Mapping):
        assignment: dict[str, str] = {}
        for task, host in placement.items():
            if not isinstance(task, str) or not isinstance(host, str):
                raise TwinModelError(
                    "placement keys and values must be strings, got "
                    f"{type(task).__name__} -> {type(host).__name__}"
                )
            assignment[task] = host
        return assignment
    raise TwinModelError(
        "placement must be a Mapping[str, str] or a contracts.Placement, got "
        f"{type(placement).__name__}"
    )


def _complete_assignment(
    graph: TaskGraph,
    placement: Mapping[str, str] | Placement,
    state: ContinuumState,
) -> dict[str, str]:
    """The placement as a complete task -> host map, or a named failure.

    Mirrors the twin's validation and raises the twin's own exception types,
    so a caller that handles ``IncompletePlacementError`` for
    ``evaluate_makespan`` handles it here too.
    """
    assignment = _as_assignment(placement)
    missing = [name for name in graph.task_names if name not in assignment]
    if missing:
        raise IncompletePlacementError(
            f"placement is missing tasks {missing} (every task must be placed)"
        )
    unknown = [name for name in assignment if name not in graph.compute_ms]
    if unknown:
        raise UnknownTaskError(
            "placement assigns tasks that are not in the graph: "
            f"{sorted(unknown)}"
        )
    known_hosts = set(state.host_ids)
    for task, host in assignment.items():
        if host not in known_hosts:
            raise UnknownHostError(
                f"placement maps task {task!r} to unknown host {host!r}"
            )
    return assignment


def _execute_payload(
    graph: TaskGraph,
    registry: TaskRegistry,
    inputs: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], float]:
    """Run every task once in topological order over one shared payload.

    Returns the terminal payload and the measured time spent inside the task
    implementations, in milliseconds. This is the *only* wall-clock quantity
    in this package; it is reported as ``measured_execute_ms`` and never enters
    a cost model.

    The payload is threaded as FogBus2 threads ``inputData``: one mapping
    carried along the DAG, each task receiving everything earlier tasks wrote.
    Parallel branches therefore observe each other's keys in topological
    order. That is the deployed runtime's data flow (it forwards one
    ``inputData`` dict along the chain); both execution paths use the identical
    order and the identical threading, which is what makes their terminal
    outputs comparable at all.
    """
    payload: dict[str, Any] = dict(inputs or {})
    measured_ms = 0.0
    for task in graph.topological_order():
        runtime = registry.resolve(task)
        # Each task is warmed once on the same payload before it is timed: the
        # task bodies cache frames and buffers per process, so warming keeps
        # per-call timing aligned with steady-state deployed executors.
        runtime.execute(dict(payload))
        started = time.perf_counter()
        produced = runtime.execute(payload)
        measured_ms += (time.perf_counter() - started) * 1000.0
        if produced is None:
            raise TwinModelError(
                f"task {task!r} returned None from execute(); a task must "
                "return the mapping it produced (see TaskRuntime)"
            )
        payload.update(produced)
    return payload, measured_ms


# ---------------------------------------------------------------------------
# the standard path
# ---------------------------------------------------------------------------


class StandardExecutor:
    """The distributed path: one process and one dispatch per task.

    Cost model, per task ``v`` on host ``j``::

        T_comp(v) = DISPATCH_MS + own_ms + queue_ms + contention_ms
        start(v)  = ingress + max_u (finish(u) + T_net(u,v) + hop(u,v))
        finish(v) = start(v) + receive_ms + T_comp(v)

    ``T_comp`` and ``T_net`` are the twin's
    :func:`~fogbus6_core.twin.service_time_ms` and
    :func:`~fogbus6_core.twin.transfer_time_ms`, called with
    ``dispatch_mode="standard"``; ``hop`` and ``receive`` come from the
    :class:`CostProfile`. Nothing is spawned: see the module docstring.

    The executor also *runs* every registered task in topological order, so the
    report carries the terminal payload that the fused fast path must
    reproduce value for value.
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

    def run(
        self,
        graph: TaskGraph,
        placement: Mapping[str, str] | Placement,
        state: ContinuumState,
        registry: TaskRegistry,
        *,
        inputs: Mapping[str, Any] | None = None,
    ) -> RunReport:
        """Model, and execute in topological order, one standard-mode request.

        Args:
            graph: the DAG; its ``compute_ms`` are the twin's demands.
            placement: task -> host; every task must be placed and every host
                must exist in ``state``.
            state: the frozen continuum state the costs are evaluated against.
            registry: task name -> implementation; every graph task must be
                registered.
            inputs: the request's initial payload (e.g. ``{"a": 1, ...}``).

        Returns:
            A :class:`RunReport` whose ``makespan_ms`` equals
            ``evaluate_makespan(...).makespan_ms`` when the profile is
            :meth:`CostProfile.twin_faithful`.

        Raises:
            IncompletePlacementError: a task is not placed.
            UnknownTaskError: the placement names a task outside the graph.
            UnknownHostError: a placement host is not in ``state``.
            MissingTaskImplementationError: a graph task is unregistered.
            UnknownTaskNameError: a registered lookup fails mid-run.
            TwinModelError: the twin's own model errors, unchanged.
        """
        assignment = _complete_assignment(graph, placement, state)
        registry.require(graph.task_names)
        params = self.params
        profile = self.profile
        n_tasks = len(graph.compute_ms)
        per_task_dispatch = dispatch_cost_ms(
            n_tasks, dispatch_ms=params.dispatch_ms, mode=DispatchMode.STANDARD
        )
        ingress = float(profile.request_ingress_ms)
        receive = float(profile.receive_ms)

        finish: dict[str, float] = {}
        timings: dict[str, TaskTiming] = {}
        dispatch_total = 0.0
        compute_total = 0.0
        receive_total = 0.0
        hop_total = 0.0
        transfer_total = 0.0

        for task in graph.topological_order():
            host = assignment[task]
            node = state.node(host)
            queue_ms = float(node.queue_backlog_ms) / float(node.service_rate)
            service = service_time_ms(
                task,
                host,
                assignment,
                graph,
                state,
                params=params,
                dispatch_mode=DispatchMode.STANDARD,
                queue_wait_override_ms={host: 0.0},
            )

            # Single-drain initial host queue backlog at t = 0:
            # ST(v) = max(ingress + q_h / mu_h, max_u(FT(u) + T_net + hop)).
            start = ingress + queue_ms
            source: str | None = None
            transfer_in = 0.0
            hop_in = 0.0
            for parent in graph.parents(task):
                parent_host = assignment[parent]
                if parent_host == host:
                    transfer = 0.0
                else:
                    transfer = transfer_time_ms(
                        parent_host,
                        host,
                        graph.edge_bytes(parent, task),
                        state,
                        params=params,
                    )
                hop = profile.hop_for(parent_host, host)
                hop_total += hop
                transfer_total += transfer
                arrival = finish[parent] + transfer + hop
                if arrival > start:
                    start = arrival
                    source = parent
                    transfer_in = transfer
                    hop_in = hop

            compute = (service - per_task_dispatch) + (
                queue_ms if source is None else 0.0
            )
            task_finish = start + receive + service
            finish[task] = task_finish
            dispatch_total += per_task_dispatch
            compute_total += compute
            receive_total += receive
            timings[task] = TaskTiming(
                task=task,
                host=host,
                start_ms=start,
                dispatch_ms=per_task_dispatch,
                compute_ms=compute,
                receive_ms=receive,
                transfer_in_ms=transfer_in,
                hop_in_ms=hop_in,
                finish_ms=task_finish,
                arrival_src=source,
            )

        outputs, measured_ms = _execute_payload(graph, registry, inputs)
        makespan = max(finish.values()) if finish else 0.0
        return RunReport(
            mode="standard",
            makespan_ms=makespan,
            request_ingress_ms=ingress,
            dispatch_ms=dispatch_total,
            compute_ms=compute_total,
            receive_ms=receive_total,
            hop_ms=hop_total,
            transfer_ms=transfer_total,
            timings=timings,
            critical_path=_critical_path(finish, timings),
            outputs=outputs,
            placement=Placement(assignment=dict(assignment)),
            executed_tasks=graph.topological_order(),
            measured_execute_ms=measured_ms,
            dispatch_mode=DispatchMode.STANDARD,
        )


def _critical_path(
    finish: Mapping[str, float], timings: Mapping[str, TaskTiming]
) -> tuple[str, ...]:
    """Backtrack the chain that attains the makespan (deterministic).

    Same rule as the twin: the last task is the first maximum in topological
    insertion order, and the upstream task is the one the recurrence recorded, so
    the path is a function of the placement rather than of dict ordering.
    """
    if not finish:
        return ()
    tail: str | None = max(finish, key=lambda name: finish[name])
    path: list[str] = []
    while tail is not None:
        path.append(tail)
        tail = timings[tail].arrival_src
    path.reverse()
    return tuple(path)
