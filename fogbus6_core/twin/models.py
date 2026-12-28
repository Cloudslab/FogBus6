"""Contention- and network-aware physical model of a FogBus6 continuum.

This module implements the digital-twin critical-path makespan model. Unlike a
static rate-only ``ObjectiveModel.response_time_ms`` baseline that charges no host
occupancy and omits cross-host transfer delay (producing ``Delta(W) = 0`` on
homogeneous independent task graphs), this model accounts for host queues,
co-located sibling contention, and directed inter-host link latency and bandwidth.

The model, with every quantity in the project's fixed units
(``_ms`` milliseconds, ``_bytes`` bytes, ``_bytes_per_ms`` bytes per
millisecond), is::

    T_comp(v, a, S) = delta_disp + w_eff(v, a) / (mu_j * (1 - phi_hijack(j)))

    T_net(u, v, a, S) = 0                                   if a(u) == a(v)
                      = (1 + psi_CNO) * (latency
                          + b_uv / (B * (1 - phi_dos)))      otherwise

    ST(v) = max(q_j / (mu_j * (1 - phi_hijack(j))),
                max_{u in pred(v)} (FT(u) + T_net(u, v)))
    FT(v) = ST(v) + T_comp(v)
    J(a, S) = max_v FT(v)

Units and the assumptions that are load-bearing
------------------------------------------------

* ``w_v`` (``Task.compute_ms``) is CPU-milliseconds **on the reference core**,
  not wall-clock time. ``mu_j`` is the node's speedup relative to that reference
  (``NodeState.service_rate``), so ``w_v / mu_j`` is wall-clock milliseconds.
* ``q_j`` (``NodeState.queue_backlog_ms``) is treated as **service-equivalent
  work** in the same reference-core milliseconds as ``w_v``, not as an already
  elapsed wall-clock wait. The contract's name is ambiguous; the blueprint's
  load formula ``L_j = (q_j + sum c_v) / mu_j`` only type-checks if ``q_j`` is
  work, and Section 4.1 divides it by ``mu_j`` again. A genuinely measured wait
  can still be supplied through ``queue_wait_override_ms`` (see below), which
  is the unit-correct path for calibrated telemetry.
* ``Sib(v)`` is the set of tasks that **may execute concurrently with ``v``**,
  i.e. the co-located tasks with no dependency path in either direction. This
  is the exact operationalisation of "concurrent tasks whose dependency depth
  overlaps" from Section 4.1: for an independent DAG every other co-located
  task is a sibling; for a serial chain no task has a sibling; for a diamond
  only the two middle branches compete. A strict "same longest-path depth"
  reading would miss contention between branches that sit at different depths,
  which is why the ancestor test is used instead of an equality of depths.
* ``gamma_cont = 1 / cores_j`` exactly as specified. Note the consequence,
  derived in ``tests/test_fogbus6_twin.py``: on ``K``-core actors the ratio
  between all-on-one and spread placement is bounded by ``K`` as demands grow.
  At ``cores_j = 1`` the term is the serial queue of co-located tasks and the
  single-host queueing speedup (``> 3.5x`` under burst contention) is captured; at ``cores_j = 4`` the same
  formula saturates near ``2.2x``. This is a property of the specified formula,
  not of a particular test fixture.
* ``phi_hijack`` is supplied by the caller as a per-host mapping, normally from
  ``fogbus6_core.security.siem_dynamic.hijack_loss_by_host``. It is **not** read
  from ``NodeState`` because the contract has no such field; keeping it an
  explicit input keeps this module free of a security import on the master's
  hot path. Values are bounded by ``ModelParams.max_hijack_loss`` so that the
  denominator stays strictly positive.
* A cross-host edge whose directed ``LinkState`` is missing raises
  ``MissingLinkError``. Implicit zero link latency was the modelling defect this module
  exists to remove, so there is deliberately no default link and no fallback.
* A link with zero bandwidth and a positive payload raises
  ``DegenerateBandwidthError``; a zero-byte payload costs only the link
  latency, which is still strictly positive cross-host.

Dispatch accounting in standard vs. ``fused`` mode
--------------------------------------------------

Standard mode charges ``delta_disp`` to every task (one ``TaskExecutor`` IPC
round trip per task, ``|V| * delta_disp`` total across the request). In fused
fast-path mode, the entire DAG runs inside one process on one actor, so
:func:`evaluate_makespan` charges a single entry ``params.dispatch_ms`` once
for the request (together with the host's initial queue drain and optional
off-critical-path stage overhead, reporting ``MakespanReport.dispatch_ms ==
params.dispatch_ms``). This single-entry convention is exact for both serial
and branching DAGs without depending on critical-path length ``L``. The scalar
helper :func:`dispatch_cost_ms` retains the per-task amortised value
``delta_disp / |V|`` for isolated per-task callers such as
:func:`service_time_ms`. Fused mode is only defined for a single-host
placement; ``evaluate_makespan`` raises ``FusedModePlacementError`` otherwise.

Provenance of the constants
---------------------------

* ``DISPATCH_MS = 0.884765625`` is the baseline fitted
  ``per_task_overhead_ms`` (453/512 ms). Later hardware calibration sessions fit
  0.56-0.60 ms, so it is a *default*, not a law: pass a different
  ``ModelParams.dispatch_ms`` when calibrating on a new machine.
* ``CNO_OVERHEAD = 0.017`` is the low end of SecConEC's measured container
  network overlay / secure-communication overhead (``SecConEC.tex``: increased
  ratio of response time "ranges from 1.7% to 21.3%", abstract "minimal 1.7%
  performance overhead"). The blueprint fixes ``psi_CNO ~= 0.017``.
* ``RELATIVE_TOLERANCE``-free exact arithmetic is used throughout: no rounding
  is applied to the physics, because the certificate's ``Delta(W)`` is compared
  against a detection floor that can be tenths of a millisecond.

No numpy and no torch are imported: the master imports this module on the hot
path and torch is an optional extra in ``pyproject.toml``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from fogbus6_core.contracts import ContinuumState, NodeState, Placement

__all__ = [
    "CNO_OVERHEAD",
    "DEFAULT_MAX_HIJACK_LOSS",
    "DISPATCH_MS",
    "DispatchMode",
    "CapacityModel",
    "CycleError",
    "DegenerateBandwidthError",
    "DispatchModeError",
    "Edge",
    "FusedModePlacementError",
    "HijackLossError",
    "IncompletePlacementError",
    "MakespanReport",
    "MissingLinkError",
    "ModelParams",
    "OverrideError",
    "Task",
    "TaskGraph",
    "TaskGraphError",
    "TwinModelError",
    "UnknownHostError",
    "UnknownTaskError",
    "concurrent_siblings",
    "dispatch_cost_ms",
    "effective_parallelism",
    "evaluate_makespan",
    "makespan_ms",
    "projected_loads",
    "service_time_ms",
    "sibling_demand_ms",
    "transfer_time_ms",
]

# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------

#: Per-task dispatch cost in milliseconds (standard multi-task mode).
#:
#: 0.884765625 ms = 453/512 ms, the baseline fitted per-task framework
#: dispatch cost. Later sessions measure 0.56-0.60 ms on unloaded hosts.
#: Override it through ``ModelParams.dispatch_ms``.
DISPATCH_MS: float = 0.884765625

#: Fractional transfer-time overhead of SecConEC's Container Network Overlay.
#:
#: 0.017 is the blueprint's ``psi_CNO`` and the low end of the increase in
#: response time measured for secure communication in ``SecConEC.tex``
#: (1.7%-21.3%; the abstract quotes 1.7% as the minimal overhead).
CNO_OVERHEAD: float = 0.017

#: Upper bound on the fractional capacity loss attributed to MITRE T1496.
#:
#: 0.95 leaves ``1 - phi >= 0.05`` so the service-rate denominator can never
#: reach zero. The bound is a modelling guard, not a measurement.
DEFAULT_MAX_HIJACK_LOSS: float = 0.95

#: Upper bound applied to ``LinkState.dos_degradation`` when a T1498 event is
#: folded into a state. The contract requires ``dos_degradation < 1.0`` so that
#: bandwidth cannot be divided by zero; we stop just short of it.
MAX_DOS_DEGRADATION: float = 0.999


class DispatchMode:
    """Execution modes that differ only in how dispatch cost is charged."""

    STANDARD = "standard"
    FUSED = "fused"
    ALL = (STANDARD, FUSED)


# ---------------------------------------------------------------------------
# errors
# ---------------------------------------------------------------------------


class TwinModelError(ValueError):
    """Base class for inputs the physical model cannot represent.

    Every concrete subclass names the offending field in its message, so a
    caller that catches ``TwinModelError`` still gets an actionable diagnosis.
    """


class TaskGraphError(TwinModelError):
    """A task graph is malformed (names, edges, or topology)."""


class CycleError(TaskGraphError):
    """A task graph contains a cycle and therefore has no topological order."""


class UnknownTaskError(TaskGraphError):
    """A task name is used but absent from the task graph."""


class MissingLinkError(TwinModelError):
    """A cross-host dependency has no directed ``LinkState``.

    Raised instead of silently assuming zero latency, which caused an earlier
    documented failure.
    """


class DegenerateBandwidthError(TwinModelError):
    """A link has zero bandwidth while the payload is positive."""


class UnknownHostError(TwinModelError):
    """A placement, override map or degradation map names an unknown host."""


class IncompletePlacementError(TwinModelError):
    """A placement does not assign every task in the graph."""


class HijackLossError(TwinModelError):
    """A per-host T1496 capacity loss is outside ``[0, max_hijack_loss]``."""


class OverrideError(TwinModelError):
    """A calibration override map is malformed (wrong key type or value)."""


class FusedModePlacementError(TwinModelError):
    """Fused mode was requested for a placement that uses more than one host."""


class DispatchModeError(TwinModelError):
    """An unknown dispatch mode was requested."""


# ---------------------------------------------------------------------------
# parameters
# ---------------------------------------------------------------------------


def _finite(value: float, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TwinModelError(
            f"{field_name} must be numeric, got {type(value).__name__}"
        )
    number = float(value)
    if not math.isfinite(number):
        raise TwinModelError(f"{field_name} must be finite, got {number!r}")
    return number


@dataclass(frozen=True, slots=True)
class ModelParams:
    """Tunable constants of the physical model.

    All times are milliseconds. The defaults reproduce the blueprint's
    Section 4.1 constants; every field is validated in ``__post_init__`` so a
    malformed parameter set fails at construction rather than inside a
    certificate.
    """

    dispatch_ms: float = DISPATCH_MS
    cno_overhead: float = CNO_OVERHEAD
    max_hijack_loss: float = DEFAULT_MAX_HIJACK_LOSS
    contention_enabled: bool = True
    fused_single_worker: bool = False
    fused_off_cp_stage_ms: float = 0.0

    def __post_init__(self) -> None:
        dispatch = _finite(self.dispatch_ms, "dispatch_ms")
        if dispatch < 0.0:
            raise TwinModelError(
                f"dispatch_ms must be non-negative, got {dispatch}"
            )
        cno = _finite(self.cno_overhead, "cno_overhead")
        if cno < 0.0:
            raise TwinModelError(
                f"cno_overhead must be non-negative, got {cno}"
            )
        loss = _finite(self.max_hijack_loss, "max_hijack_loss")
        if not 0.0 <= loss < 1.0:
            raise TwinModelError(
                "max_hijack_loss must lie in [0, 1) so the service-rate "
                f"denominator stays positive, got {loss}"
            )
        if not isinstance(self.contention_enabled, bool):
            raise TwinModelError("contention_enabled must be a bool")
        if not isinstance(self.fused_single_worker, bool):
            raise TwinModelError("fused_single_worker must be a bool")
        off_cp = _finite(self.fused_off_cp_stage_ms, "fused_off_cp_stage_ms")
        if off_cp < 0.0:
            raise TwinModelError(
                f"fused_off_cp_stage_ms must be non-negative, got {off_cp}"
            )


DEFAULT_PARAMS = ModelParams()


def effective_parallelism(
    node: NodeState, *, fused_single_worker: bool = False
) -> float:
    """Effective parallel core budget ``P_eff(j)`` for same-wave contention.

    When ``fused_single_worker`` is ``True`` (single-worker fused container
    execution), parallelism is ``1.0`` so co-located same-wave tasks serialize
    completely. Otherwise, when ``node.capacity_ms`` declares a positive finite
    per-second cgroup CPU quota (ms/s), ``P_eff`` is capped by
    ``min(cpu_cores, max(1.0, capacity_ms / 1000.0))``; when no finite quota is
    declared, it returns ``float(node.cpu_cores)``.
    """
    if not isinstance(fused_single_worker, bool):
        raise TwinModelError("fused_single_worker must be a bool")
    if fused_single_worker:
        return 1.0
    cores = float(node.cpu_cores)
    if hasattr(node, "capacity_ms") and node.capacity_ms is not None:
        cap_val = float(node.capacity_ms)
        if math.isfinite(cap_val) and cap_val > 0.0:
            return min(cores, max(1.0, cap_val / 1000.0))
    return cores


# ---------------------------------------------------------------------------
# task graph
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Task:
    """One unit of work in a task graph.

    ``compute_ms`` is the task's demand in reference-core milliseconds (the
    same units as ``NodeState.service_rate``'s inverse). It must be positive.
    ``name`` identifies the task in placements and calibrator keys.
    """

    name: str
    compute_ms: float

    def __post_init__(self) -> None:
        if not self.name:
            raise TaskGraphError("Task.name must be non-empty")
        compute = _finite(self.compute_ms, f"Task[{self.name!r}].compute_ms")
        if compute <= 0.0:
            raise TaskGraphError(
                f"Task[{self.name!r}].compute_ms must be positive, "
                f"got {compute}"
            )


@dataclass(frozen=True, slots=True)
class Edge:
    """A dependency ``src -> dst`` carrying ``bytes_uv`` bytes of output.

    The byte count is charged only when the producer and consumer are placed on
    different hosts, and is the ``b_uv`` of Section 4.1. ``src != dst`` and the
    byte count must be non-negative.
    """

    src: str
    dst: str
    bytes_uv: float = 0.0

    def __post_init__(self) -> None:
        if not self.src or not self.dst:
            raise TaskGraphError("Edge.src and Edge.dst must be non-empty")
        if self.src == self.dst:
            raise TaskGraphError(
                f"Edge {self.src!r}->{self.dst!r} is a self-loop"
            )
        payload = _finite(
            self.bytes_uv, f"Edge[{self.src!r}->{self.dst!r}].bytes_uv"
        )
        if payload < 0.0:
            raise TaskGraphError(
                f"Edge[{self.src!r}->{self.dst!r}].bytes_uv must be "
                f"non-negative, got {payload}"
            )


@dataclass(frozen=True, slots=True)
class TaskGraph:
    """An immutable DAG of :class:`Task` nodes and :class:`Edge` dependencies.

    Construction validates the graph eagerly (unique task names, known edge
    endpoints, no duplicate edges, acyclicity) and precomputes the topological
    order, parent/child adjacency, ancestor closures and dependency depths.
    Those derivations are stored as read-only tuples/frozensets so an
    evaluation cannot mutate the graph it is reasoning over.

    The class is frozen and hashable-by-identity fields: it is safe to place in
    a ``TwinSnapshot``-carrying pipeline and to share across sessions.
    """

    tasks: tuple[Task, ...]
    edges: tuple[Edge, ...] = ()
    _task_names: tuple[str, ...] = field(init=False, repr=False, compare=False)
    _task_by_name: dict[str, Task] = field(init=False, repr=False, compare=False)
    _compute_ms: Mapping[str, float] = field(
        init=False, repr=False, compare=False
    )
    _compute_ms_raw: dict[str, float] = field(
        init=False, repr=False, compare=False
    )
    _order: tuple[str, ...] = field(init=False, repr=False, compare=False)
    _topological_order: tuple[str, ...] = field(
        init=False, repr=False, compare=False
    )
    _parents: dict[str, tuple[str, ...]] = field(
        init=False, repr=False, compare=False
    )
    _children: dict[str, tuple[str, ...]] = field(
        init=False, repr=False, compare=False
    )
    _incoming_edges: dict[str, tuple[tuple[str, float], ...]] = field(
        init=False, repr=False, compare=False
    )
    _outgoing_edges: dict[str, tuple[tuple[str, float], ...]] = field(
        init=False, repr=False, compare=False
    )
    _ancestors: dict[str, frozenset[str]] = field(
        init=False, repr=False, compare=False
    )
    _concurrent_siblings_by_task: dict[str, frozenset[str]] = field(
        init=False, repr=False, compare=False
    )
    _concurrent_siblings_order: dict[str, tuple[str, ...]] = field(
        init=False, repr=False, compare=False
    )
    _concurrent_siblings_weighted: dict[str, tuple[tuple[str, float], ...]] = (
        field(init=False, repr=False, compare=False)
    )
    _total_sibling_demand: dict[str, float] = field(
        init=False, repr=False, compare=False
    )
    _depth: dict[str, int] = field(init=False, repr=False, compare=False)
    _topological_depth: int = field(init=False, repr=False, compare=False)
    _edge_bytes: dict[tuple[str, str], float] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if not self.tasks:
            raise TaskGraphError("a task graph needs at least one task")
        names = [task.name for task in self.tasks]
        if len(set(names)) != len(names):
            duplicates = sorted(
                {name for name in names if names.count(name) > 1}
            )
            raise TaskGraphError(f"duplicate task names in tasks: {duplicates}")
        task_by_name = {task.name: task for task in self.tasks}
        compute = {task.name: float(task.compute_ms) for task in self.tasks}
        parents: dict[str, list[str]] = {name: [] for name in names}
        children: dict[str, list[str]] = {name: [] for name in names}
        incoming_list: dict[str, list[tuple[str, float]]] = {
            name: [] for name in names
        }
        outgoing_list: dict[str, list[tuple[str, float]]] = {
            name: [] for name in names
        }
        edge_bytes: dict[tuple[str, str], float] = {}
        for edge in self.edges:
            if edge.src not in task_by_name or edge.dst not in task_by_name:
                missing = sorted(
                    {edge.src, edge.dst} - task_by_name.keys()
                )
                raise UnknownTaskError(
                    f"edge {edge.src!r}->{edge.dst!r} references unknown "
                    f"task(s) {missing} in edges"
                )
            key = (edge.src, edge.dst)
            if key in edge_bytes:
                raise TaskGraphError(
                    f"duplicate edge {edge.src!r}->{edge.dst!r} in edges"
                )
            payload = float(edge.bytes_uv)
            edge_bytes[key] = payload
            parents[edge.dst].append(edge.src)
            children[edge.src].append(edge.dst)
            incoming_list[edge.dst].append((edge.src, payload))
            outgoing_list[edge.src].append((edge.dst, payload))

        # Kahn's algorithm; the queue preserves input order so the result is
        # deterministic across runs (needed for reproducible certificates).
        indegree = {name: len(parents[name]) for name in names}
        queue = [name for name in names if indegree[name] == 0]
        order: list[str] = []
        cursor = 0
        while cursor < len(queue):
            name = queue[cursor]
            cursor += 1
            order.append(name)
            for child in children[name]:
                indegree[child] -= 1
                if indegree[child] == 0:
                    queue.append(child)
        if len(order) != len(names):
            unresolved = sorted(set(names) - set(order))
            raise CycleError(
                f"task graph contains a cycle; unresolved tasks: {unresolved}"
            )

        # Bitmask reachability computes ancestor, descendant, and concurrent-
        # sibling closures in O(|V| * (|V| + |E|) / word_size) while preserving
        # declaration order for deterministic IEEE-754 summation.
        bit_of = {name: 1 << idx for idx, name in enumerate(names)}
        anc_mask: dict[str, int] = {}
        ancestors: dict[str, frozenset[str]] = {}
        depth: dict[str, int] = {}
        for name in order:
            amask = 0
            closure: set[str] = set()
            for parent in parents[name]:
                amask |= bit_of[parent] | anc_mask[parent]
                closure.add(parent)
                closure.update(ancestors[parent])
            anc_mask[name] = amask
            ancestors[name] = frozenset(closure)
            depth[name] = (
                0
                if not parents[name]
                else 1 + max(depth[p] for p in parents[name])
            )

        # Same-wave concurrent siblings: tasks sharing the exact same
        # longest-path topological wave (other != name and depth[other] ==
        # depth[name]), preserving declaration order for deterministic IEEE-754
        # summation and preventing cross-wave double counting.
        tasks_by_depth: dict[int, list[str]] = {}
        for name in names:
            tasks_by_depth.setdefault(depth[name], []).append(name)

        sib_by_task: dict[str, frozenset[str]] = {}
        sib_order: dict[str, tuple[str, ...]] = {}
        sib_weighted: dict[str, tuple[tuple[str, float], ...]] = {}
        total_sib_demand: dict[str, float] = {}
        for name in names:
            wave = tasks_by_depth[depth[name]]
            if len(wave) <= 1:
                sib_by_task[name] = frozenset()
                sib_order[name] = ()
                sib_weighted[name] = ()
                total_sib_demand[name] = 0.0
            else:
                ordered_sibs = [other for other in wave if other != name]
                weighted_sibs = [
                    (other, compute[other]) for other in ordered_sibs
                ]
                total_w = sum(w for _, w in weighted_sibs)
                sib_by_task[name] = frozenset(ordered_sibs)
                sib_order[name] = tuple(ordered_sibs)
                sib_weighted[name] = tuple(weighted_sibs)
                total_sib_demand[name] = total_w

        order_tuple = tuple(order)
        object.__setattr__(self, "_task_names", tuple(names))
        object.__setattr__(self, "_task_by_name", task_by_name)
        object.__setattr__(self, "_compute_ms_raw", compute)
        object.__setattr__(self, "_compute_ms", MappingProxyType(compute))
        object.__setattr__(self, "_order", order_tuple)
        object.__setattr__(self, "_topological_order", order_tuple)
        object.__setattr__(
            self, "_parents", {k: tuple(v) for k, v in parents.items()}
        )
        object.__setattr__(
            self, "_children", {k: tuple(v) for k, v in children.items()}
        )
        object.__setattr__(
            self,
            "_incoming_edges",
            {k: tuple(v) for k, v in incoming_list.items()},
        )
        object.__setattr__(
            self,
            "_outgoing_edges",
            {k: tuple(v) for k, v in outgoing_list.items()},
        )
        object.__setattr__(self, "_ancestors", ancestors)
        object.__setattr__(self, "_concurrent_siblings_by_task", sib_by_task)
        object.__setattr__(self, "_concurrent_siblings_order", sib_order)
        object.__setattr__(self, "_concurrent_siblings_weighted", sib_weighted)
        object.__setattr__(self, "_total_sibling_demand", total_sib_demand)
        object.__setattr__(self, "_depth", depth)
        object.__setattr__(
            self,
            "_topological_depth",
            (max(depth.values()) + 1) if depth else 0,
        )
        object.__setattr__(self, "_edge_bytes", edge_bytes)

    # -- derivations -----------------------------------------------------

    @property
    def task_names(self) -> tuple[str, ...]:
        """Task names in declaration order."""
        return self._task_names

    @property
    def compute_ms(self) -> Mapping[str, float]:
        """Read-only task name -> demand in reference-core milliseconds."""
        return self._compute_ms

    def parents(self, task: str) -> tuple[str, ...]:
        """Direct predecessors of ``task`` in declaration-edge order."""
        return self._parents[task]

    def children(self, task: str) -> tuple[str, ...]:
        """Direct successors of ``task`` in declaration-edge order."""
        return self._children[task]

    def ancestors(self, task: str) -> frozenset[str]:
        """Every task that must finish before ``task`` (its ancestors)."""
        return self._ancestors[task]

    def depth(self, task: str) -> int:
        """Longest chain length before ``task`` (entry tasks are 0)."""
        return self._depth[task]

    @property
    def topological_depth(self) -> int:
        """Vertex count of the longest directed chain in the DAG."""
        return self._topological_depth

    def topological_order(self) -> tuple[str, ...]:
        """A deterministic topological order of the task names."""
        return self._topological_order

    def edge_bytes(self, src: str, dst: str) -> float:
        """Payload of edge ``src -> dst`` in bytes (raises if absent)."""
        try:
            return self._edge_bytes[(src, dst)]
        except KeyError:
            raise UnknownTaskError(
                f"no edge {src!r}->{dst!r} in the task graph"
            ) from None

    @classmethod
    def independent(
        cls, names: Sequence[str], compute_ms: float | Sequence[float]
    ) -> TaskGraph:
        """A graph with no dependencies (``independent-T<n>``)."""
        tasks = _tasks_from(names, compute_ms)
        return cls(tasks=tasks, edges=())

    @classmethod
    def chain(
        cls,
        names: Sequence[str],
        compute_ms: float | Sequence[float],
        *,
        edge_bytes: float | Sequence[float] = 0.0,
    ) -> TaskGraph:
        """A serial graph ``n0 -> n1 -> ...`` with one payload per edge."""
        tasks = _tasks_from(names, compute_ms)
        payloads = _per_task_values(
            edge_bytes, max(0, len(tasks) - 1), "edge_bytes"
        )
        edges = tuple(
            Edge(tasks[index].name, tasks[index + 1].name, payloads[index])
            for index in range(len(tasks) - 1)
        )
        return cls(tasks=tasks, edges=edges)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe representation, for experiment records."""
        return {
            "tasks": [
                {"name": task.name, "compute_ms": task.compute_ms}
                for task in self.tasks
            ],
            "edges": [
                {
                    "src": edge.src,
                    "dst": edge.dst,
                    "bytes_uv": edge.bytes_uv,
                }
                for edge in self.edges
            ],
        }


def _tasks_from(
    names: Sequence[str], compute_ms: float | Sequence[float]
) -> tuple[Task, ...]:
    if not names:
        raise TaskGraphError("a task graph needs at least one task")
    values = _per_task_values(compute_ms, len(names), "compute_ms")
    return tuple(
        Task(name=name, compute_ms=value)
        for name, value in zip(names, values, strict=True)
    )


def _per_task_values(
    value: float | Sequence[float], count: int, field_name: str
) -> tuple[float, ...]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return (float(value),) * count
    if isinstance(value, str):
        raise TaskGraphError(
            f"{field_name} must be a number or a sequence of numbers, got str"
        )
    if isinstance(value, Sequence):
        if len(value) != count:
            raise TaskGraphError(
                f"{field_name} has {len(value)} entries but {count} are "
                "required"
            )
        return tuple(float(item) for item in value)
    raise TaskGraphError(
        f"{field_name} must be a number or a sequence of numbers, "
        f"got {type(value).__name__}"
    )


# ---------------------------------------------------------------------------
# dispatch accounting
# ---------------------------------------------------------------------------


def dispatch_cost_ms(
    n_tasks: int,
    *,
    dispatch_ms: float = DISPATCH_MS,
    mode: str = DispatchMode.STANDARD,
) -> float:
    """Per-task dispatch charge for a request of ``n_tasks`` tasks.

    Units: milliseconds per task. Standard mode charges the full per-task
    dispatch (one TaskExecutor round trip per task, the quantity the
    loopback ``per_task_overhead_ms`` measured). In fused mode this scalar
    helper returns the per-task amortised value ``dispatch_ms / n_tasks`` for
    per-task callers (such as :func:`service_time_ms`), while
    :func:`evaluate_makespan` charges a single entry ``dispatch_ms`` once for
    the whole single-host request (reporting ``MakespanReport.dispatch_ms ==
    params.dispatch_ms``) so non-serial DAGs incur the exact single-entry
    dispatch overhead.

    Raises:
        DispatchModeError: ``mode`` is not one of ``DispatchMode.ALL``.
        TwinModelError: ``n_tasks`` is not a positive integer, or
            ``dispatch_ms`` is negative or non-finite.
    """
    if not isinstance(n_tasks, int) or isinstance(n_tasks, bool) or n_tasks < 1:
        raise TwinModelError(
            f"n_tasks must be a positive integer, got {n_tasks!r}"
        )
    unit = _finite(dispatch_ms, "dispatch_ms")
    if unit < 0.0:
        raise TwinModelError(f"dispatch_ms must be non-negative, got {unit}")
    if mode == DispatchMode.STANDARD:
        return unit
    if mode == DispatchMode.FUSED:
        return unit / n_tasks
    raise DispatchModeError(
        f"mode must be one of {DispatchMode.ALL}, got {mode!r}"
    )


# ---------------------------------------------------------------------------
# input normalisation
# ---------------------------------------------------------------------------


def _as_assignment(placement: Mapping[str, str] | Placement) -> dict[str, str]:
    if isinstance(placement, Placement):
        return dict(placement.assignment)
    if isinstance(placement, Mapping):
        assignment: dict[str, str] = {}
        for task, host in placement.items():
            if not isinstance(task, str) or not isinstance(host, str):
                raise OverrideError(
                    "placement keys and values must be strings, got "
                    f"{type(task).__name__} -> {type(host).__name__}"
                )
            assignment[task] = host
        return assignment
    raise TwinModelError(
        "placement must be a Mapping[str, str] or a contracts.Placement, "
        f"got {type(placement).__name__}"
    )


def _validate_assignment(
    graph: TaskGraph, assignment: Mapping[str, str], state: ContinuumState
) -> None:
    task_names = graph._task_names
    compute_raw = graph._compute_ms_raw
    if len(assignment) < len(task_names):
        missing = [name for name in task_names if name not in assignment]
        raise IncompletePlacementError(
            f"placement is missing tasks {missing} (every task must be placed)"
        )
    if len(assignment) == len(task_names):
        for name in task_names:
            if name not in assignment:
                missing = [t for t in task_names if t not in assignment]
                raise IncompletePlacementError(
                    f"placement is missing tasks {missing} (every task must be placed)"
                )
    else:
        missing = [name for name in task_names if name not in assignment]
        if missing:
            raise IncompletePlacementError(
                f"placement is missing tasks {missing} (every task must be placed)"
            )
        unknown = [name for name in assignment if name not in compute_raw]
        if unknown:
            raise UnknownTaskError(
                "placement assigns tasks that are not in the graph: "
                f"{sorted(unknown)}"
            )
    known_hosts = state._node_by_id
    for task, host in assignment.items():
        if host not in known_hosts:
            raise UnknownHostError(
                f"placement maps task {task!r} to unknown host {host!r}"
            )


def _host_map(
    values: Mapping[str, float] | None,
    state: ContinuumState,
    field_name: str,
) -> dict[str, float]:
    if values is None:
        return {}
    if not isinstance(values, Mapping):
        raise OverrideError(
            f"{field_name} must be a Mapping[str, float] or None, "
            f"got {type(values).__name__}"
        )
    if not values:
        return {}
    known = state._node_by_id
    result: dict[str, float] = {}
    for host, value in values.items():
        if not isinstance(host, str):
            raise OverrideError(
                f"{field_name} keys must be host ids, got {host!r}"
            )
        if host not in known:
            raise UnknownHostError(
                f"{field_name} references unknown host {host!r}"
            )
        number = _finite(value, f"{field_name}[{host!r}]")
        if number < 0.0:
            raise OverrideError(
                f"{field_name}[{host!r}] must be non-negative, got {number}"
            )
        result[host] = number
    return result


def _execution_overrides(
    values: Mapping[tuple[str, str], float] | None,
    graph: TaskGraph,
    state: ContinuumState,
) -> dict[tuple[str, str], float]:
    if values is None:
        return {}
    if not isinstance(values, Mapping):
        raise OverrideError(
            "execution_override_ms must be a Mapping[(task, host), float] or "
            f"None, got {type(values).__name__}"
        )
    if not values:
        return {}
    known_hosts = state._node_by_id
    compute_raw = graph._compute_ms_raw
    result: dict[tuple[str, str], float] = {}
    for key, value in values.items():
        if not isinstance(key, tuple) or len(key) != 2:
            raise OverrideError(
                "execution_override_ms keys must be (task, host) tuples, "
                f"got {key!r}"
            )
        task, host = key
        if task not in compute_raw:
            raise UnknownTaskError(
                f"execution_override_ms references unknown task {task!r}"
            )
        if host not in known_hosts:
            raise UnknownHostError(
                f"execution_override_ms references unknown host {host!r}"
            )
        number = _finite(value, f"execution_override_ms[({task!r}, {host!r})]")
        if number < 0.0:
            raise OverrideError(
                "execution_override_ms values must be non-negative, got "
                f"{number} for ({task!r}, {host!r})"
            )
        result[(task, host)] = number
    return result


def _transfer_overrides(
    values: Mapping[tuple[str, str], float] | None,
    state: ContinuumState,
) -> dict[tuple[str, str], float]:
    """Validate the calibrated transfer delays, keyed ``(src, dst)``.

    Values are clean end-to-end link delays in milliseconds (CNO overhead
    included, DoS degradation not). They are composed with the live link by
    :func:`_calibrated_transfer_time_ms`, which also requires the directed
    ``LinkState`` to exist: a calibrated sample must not hide a withdrawn link.
    """
    if values is None:
        return {}
    if not isinstance(values, Mapping):
        raise OverrideError(
            "transfer_override_ms must be a Mapping[(src, dst), float] "
            "or None, "
            f"got {type(values).__name__}"
        )
    if not values:
        return {}
    known_hosts = state._node_by_id
    result: dict[tuple[str, str], float] = {}
    for key, value in values.items():
        if not isinstance(key, tuple) or len(key) != 2:
            raise OverrideError(
                "transfer_override_ms keys must be (src, dst) tuples, "
                f"got {key!r}"
            )
        src, dst = key
        if src == dst:
            raise OverrideError(
                "transfer_override_ms must not override a same-host edge: "
                "Section 4.1 fixes same-host transfer at exactly 0 ms"
            )
        for host in (src, dst):
            if host not in known_hosts:
                raise UnknownHostError(
                    f"transfer_override_ms references unknown host {host!r}"
                )
        number = _finite(value, f"transfer_override_ms[({src!r}, {dst!r})]")
        if number < 0.0:
            raise OverrideError(
                "transfer_override_ms values must be non-negative, got "
                f"{number} for ({src!r}, {dst!r})"
            )
        result[(src, dst)] = number
    return result


# ---------------------------------------------------------------------------
# contention
# ---------------------------------------------------------------------------


def concurrent_siblings(
    graph: TaskGraph, task: str, assignment: Mapping[str, str]
) -> tuple[str, ...]:
    """Co-located tasks in the same topological wave as ``task``.

    A task ``other`` is a concurrent sibling of ``task`` when ``other != task``,
    both are placed on the same host, and they share the same longest-path
    topological depth (``depth(other) == depth(task)``). Restricting siblings
    to the same topological wave avoids double-counting cross-wave branches in
    the longest-path recurrence while preserving declaration order: for an
    independent graph every other co-located task is in wave 0, for a diamond
    the two middle branches share wave 1, and for a serial chain every wave is
    a singleton.

    ``assignment`` may be a partial assignment in the sense of the shield, in
    which case only placed tasks are considered.
    """
    if task not in graph._compute_ms_raw:
        raise UnknownTaskError(f"unknown task {task!r} in concurrent_siblings")
    host = assignment.get(task)
    if host is None:
        return ()
    candidates = graph._concurrent_siblings_order[task]
    if not candidates:
        return ()
    return tuple(other for other in candidates if assignment.get(other) == host)


def sibling_demand_ms(
    graph: TaskGraph, task: str, assignment: Mapping[str, str]
) -> float:
    """Reference-core demand (ms) of ``task``'s concurrent siblings."""
    if task not in graph._compute_ms_raw:
        raise UnknownTaskError(f"unknown task {task!r} in concurrent_siblings")
    host = assignment.get(task)
    if host is None:
        return 0.0
    weighted = graph._concurrent_siblings_weighted[task]
    if not weighted:
        return 0.0
    total = 0.0
    for other, weight in weighted:
        if assignment.get(other) == host:
            total += weight
    return total


def _capacity_loss(host_id: str, hijack_loss: Mapping[str, float]) -> float:
    return hijack_loss.get(host_id, 0.0)


# ---------------------------------------------------------------------------
# primitives
# ---------------------------------------------------------------------------


def service_time_ms(
    task: str,
    host_id: str,
    assignment: Mapping[str, str],
    graph: TaskGraph,
    state: ContinuumState,
    *,
    params: ModelParams = DEFAULT_PARAMS,
    dispatch_mode: str = DispatchMode.STANDARD,
    hijack_loss: Mapping[str, float] | None = None,
    queue_wait_override_ms: Mapping[str, float] | None = None,
    execution_override_ms: Mapping[tuple[str, str], float] | None = None,
) -> float:
    """``T_comp(v, a, S)``: contention-aware service time of one task, in ms.

    Implements Section 4.1 exactly when no override is supplied::

        delta_disp + (q_j + w_v + gamma_cont * sum_siblings w_u)
                    / (mu_j * (1 - phi_hijack))

    with ``gamma_cont = 1 / cores_j`` and ``Sib(v)`` the co-located tasks that
    may execute concurrently with ``v`` (see :func:`concurrent_siblings`).

    Overrides (all optional, for calibrated telemetry; see
    ``TwinBackend``):

    Override contract (all three channels share it): an override is a
    **calibrated clean measurement**, i.e. the value the term takes with no
    live security degradation. The state's live degradation is composed on top
    rather than replaced, because a calibration sample describes the clean
    actor and not a hijacked or DoS-degraded one. Composing ``(1 - phi)`` on
    top ensures a T1496 hijack remains visible in calibrated predictions.

    * ``execution_override_ms[(task, host)]`` replaces ``w_v / mu`` -- the
      task's own clean service time -- and is then divided by ``(1-phi)``, so a
      hijacked actor's calibrated service time slows exactly as the model's own
      term does. Dispatch, queue wait and sibling contention are still added,
      so the override must follow the same convention (own service time, not
      end-to-end latency).
    * ``queue_wait_override_ms[host]`` replaces the host's clean queue term,
      expressed directly as a wall-clock wait in milliseconds, which is what a
      calibrator observes. It is likewise divided by ``(1-phi)``: the same
      backlog drains more slowly while the actor's effective capacity is cut.
      This is the unit-correct alternative to reinterpreting
      ``NodeState.queue_backlog_ms``.
    * ``transfer_override_ms`` in :func:`evaluate_makespan` replaces a link's
      clean end-to-end delay and is composed with the live ``dos_degradation``
      and ``cno_overhead`` by :func:`_calibrated_transfer_time_ms`; the
      directed ``LinkState`` must still exist.
    * sibling contention always uses the model demands, not the calibrated
      overrides: the calibrator has no per-sibling attribution. This is a
      documented approximation; it only matters when overrides differ sharply
      between co-located tasks.

    Raises:
        UnknownTaskError: ``task`` is not in ``graph``.
        UnknownHostError: ``host_id`` is not in ``state``.
        HijackLossError: the effective capacity loss for ``host_id`` lies
            outside ``[0, params.max_hijack_loss]``.
        TwinModelError: an override value is negative or non-finite.
    """
    if task not in graph._compute_ms_raw:
        raise UnknownTaskError(f"unknown task {task!r} in service_time_ms")
    node = state._node_by_id.get(host_id)
    if node is None:
        raise UnknownHostError(f"unknown host {host_id!r} in service_time_ms")
    return _service_time_with_node(
        task,
        host_id,
        node,
        assignment,
        graph,
        params=params,
        dispatch_mode=dispatch_mode,
        hijack_loss=hijack_loss,
        queue_wait_override_ms=queue_wait_override_ms,
        execution_override_ms=execution_override_ms,
    )


def _service_time_with_node(
    task: str,
    host_id: str,
    node: NodeState,
    assignment: Mapping[str, str],
    graph: TaskGraph,
    *,
    params: ModelParams,
    dispatch_mode: str,
    hijack_loss: Mapping[str, float] | None,
    queue_wait_override_ms: Mapping[str, float] | None,
    execution_override_ms: Mapping[tuple[str, str], float] | None,
    per_task_dispatch: float | None = None,
) -> float:
    phi = hijack_loss.get(host_id, 0.0) if hijack_loss else 0.0
    cap = params.max_hijack_loss
    if not 0.0 <= phi <= cap:
        raise HijackLossError(
            f"hijack_loss[{host_id!r}] = {phi} must lie in [0, "
            f"{cap}] (max_hijack_loss)"
        )
    one_minus_phi = 1.0 - phi
    denominator = float(node.service_rate) * one_minus_phi
    if (
        denominator <= 0.0
    ):  # defensive: contracts already forbid service_rate <= 0
        raise TwinModelError(
            f"host {host_id!r} has a non-positive effective service rate "
            f"mu*(1-phi) = {denominator}"
        )
    override = (
        execution_override_ms.get((task, host_id))
        if execution_override_ms
        else None
    )
    w_task = graph._compute_ms_raw[task]
    if queue_wait_override_ms and host_id in queue_wait_override_ms:
        # Same contract for the queue term: the clean measured wall-clock wait
        # stretches by 1/(1-phi) while the actor's effective capacity is cut.
        queue_ms = queue_wait_override_ms[host_id] / one_minus_phi
    else:
        queue_ms = float(node.queue_backlog_ms) / denominator
    if params.contention_enabled:
        weighted = graph._concurrent_siblings_weighted[task]
        if weighted:
            sib = 0.0
            for other, weight in weighted:
                if assignment.get(other) == host_id:
                    sib += weight
        else:
            sib = 0.0
        if sib != 0.0:
            p_eff = effective_parallelism(
                node,
                fused_single_worker=(
                    dispatch_mode == DispatchMode.FUSED
                    and params.fused_single_worker
                ),
            )
            w_eff = max(w_task, (w_task + sib) / p_eff)
        else:
            w_eff = w_task
        if override is not None:
            # The override is a CALIBRATED measurement of the clean
            # (un-degraded) own service time, so the live capacity loss still
            # applies on top of it so a T1496 hijack stays visible.
            own_ms = override / one_minus_phi
            contention_ms = max(0.0, w_eff - w_task) / denominator
            work_ms = own_ms + contention_ms
        else:
            work_ms = w_eff / denominator
    else:
        if override is not None:
            work_ms = override / one_minus_phi
        else:
            work_ms = w_task / denominator
    if per_task_dispatch is None:
        dispatch = dispatch_cost_ms(
            len(graph._compute_ms_raw),
            dispatch_ms=params.dispatch_ms,
            mode=dispatch_mode,
        )
    else:
        dispatch = per_task_dispatch
    return dispatch + work_ms + queue_ms


def transfer_time_ms(
    src_host: str,
    dst_host: str,
    bytes_uv: float,
    state: ContinuumState,
    *,
    params: ModelParams = DEFAULT_PARAMS,
) -> float:
    """``T_net``: one dependency's transfer time in milliseconds.

    Units, fixed by the contracts and stated so this cannot be misread:
    ``bytes_uv`` is **bytes**, ``LinkState.bandwidth_bytes_per_ms`` is **bytes
    per millisecond**, ``latency_ms`` and the result are **milliseconds**.
    There is no bit anywhere in this signature, which is why the blueprint's
    ``8 * b / B`` factor does not appear (see below).

    Returns exactly ``0.0`` for a same-host dependency (Section 4.1, and the
    reason a distribution premium exists at all). For a cross-host dependency
    on link ``src_host -> dst_host``::

        (1 + psi_CNO) * (latency_ms + bytes_uv
                         / (bandwidth_bytes_per_ms * (1 - phi_dos)))

    **Unit reconciliation.** Section 4.1 writes ``8 * b_uv / B`` because it
    states ``B`` in bits per millisecond. The contract fixes the field as
    ``bandwidth_bytes_per_ms``, so the factor 8 cancels against the unit and
    the implemented quotient is ``bytes / (bytes per ms)``. Using the literal
    ``8 * b / B`` with this contract would overstate every transfer by 8x;
    ``tests/test_fogbus6_twin.py`` pins the compliant value (1 MB over
    250 Mbps costs 32 ms of serialisation, not 256 ms).

    ``phi_dos`` is ``LinkState.dos_degradation`` (MITRE T1498), guaranteed to
    be ``< 1.0`` by the contract. A zero payload costs latency only.

    Raises:
        DegenerateBandwidthError: bandwidth is not positive while bytes > 0.
        MissingLinkError: there is no directed link ``src_host -> dst_host``.
        TwinModelError: ``bytes_uv`` or ``params`` is invalid.
    """
    if src_host == dst_host:
        return 0.0
    node_by_id = state._node_by_id
    if src_host not in node_by_id or dst_host not in node_by_id:
        missing = src_host if src_host not in node_by_id else dst_host
        raise UnknownHostError(
            f"transport endpoint {missing!r} is not in the state"
        )
    payload = _finite(bytes_uv, "bytes_uv")
    if payload < 0.0:
        raise TwinModelError(f"bytes_uv must be non-negative, got {payload}")
    link = state._link_by_pair.get((src_host, dst_host))
    if link is None:
        raise MissingLinkError(
            f"no directed link {src_host!r}->{dst_host!r} in the continuum "
            "state; add the LinkState instead of assuming zero transfer time"
        )
    latency = float(link.latency_ms)
    bandwidth = float(link.bandwidth_bytes_per_ms)
    remaining = 1.0 - float(link.dos_degradation)
    if payload > 0.0 and bandwidth <= 0.0:
        raise DegenerateBandwidthError(
            f"link {src_host!r}->{dst_host!r} has bandwidth_bytes_per_ms = "
            f"{bandwidth} but carries {payload} bytes; model a dead link by "
            "removing it from the state"
        )
    serialisation = 0.0 if payload == 0.0 else payload / (bandwidth * remaining)
    return (1.0 + params.cno_overhead) * (latency + serialisation)


def _calibrated_transfer_time_ms(
    src_host: str,
    dst_host: str,
    clean_ms: float,
    state: ContinuumState,
    *,
    params: ModelParams,
) -> float:
    """``T_net`` for a link whose delay was calibrated on a clean state.

    ``clean_ms`` is the measured (un-degraded) end-to-end transfer delay, i.e.
    ``(1 + psi_CNO) * (latency + b / B)``. Returned value is the same physical
    link with the *live* link degradation applied::

        (1 + psi_CNO) * (latency + (clean_ms / (1 + psi_CNO) - latency)
                                   / (1 - phi_dos))

    The split is what makes the composition exact rather than approximate: only
    the serialisation component (the part above the declared latency) slows
    under a T1498 DoS, while the propagation latency does not. The formula
    returns ``clean_ms`` unchanged at ``phi_dos = 0`` (so a clean prediction is
    not moved by this fix) and reproduces the physics value on a degraded link
    (a 10 ms-latency, 1 ms-serialisation link calibrated at 11.187 ms gives
    12.204 ms at ``phi_dos = 0.5``).

    The directed ``LinkState`` must still exist even when an override is
    supplied. The model has exactly one way to express a partition or a
    withdrawn link -- removing the ``LinkState`` -- and a calibrated sample must
    not turn that signal into a stale cost estimate.

    Raises:
        MissingLinkError: there is no directed link ``src -> dst``.
        UnknownHostError: an endpoint is not in the state.
    """
    node_by_id = state._node_by_id
    if src_host not in node_by_id or dst_host not in node_by_id:
        missing = src_host if src_host not in node_by_id else dst_host
        raise UnknownHostError(
            f"transport endpoint {missing!r} is not in the state"
        )
    link = state._link_by_pair.get((src_host, dst_host))
    if link is None:
        raise MissingLinkError(
            f"no directed link {src_host!r}->{dst_host!r} in the continuum "
            "state; a calibrated transfer delay is not a substitute for the "
            "link -- add the LinkState instead of letting the override hide a "
            "withdrawn link"
        )
    latency = float(link.latency_ms)
    remaining = 1.0 - float(link.dos_degradation)
    cno = float(params.cno_overhead)
    serialisation = max(0.0, float(clean_ms) / (1.0 + cno) - latency)
    return (1.0 + cno) * (latency + serialisation / remaining)


# ---------------------------------------------------------------------------
# makespan
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MakespanReport:
    """The full result of one ``J_phys(a, S)`` evaluation.

    All times are milliseconds. ``finish_ms`` maps every task to its finish
    time, ``compute_ms`` to its ``T_comp`` (including dispatch, queue and
    contention), ``transfer_ms`` to the transfer charged on each dependency
    edge and ``demand_ms`` to the reference-core demand placed on each host.
    ``critical_path`` is the chain that attains ``makespan_ms``; it is derived
    by backtracking the parent that produced each finish time, so it is
    deterministic for a given placement.
    """

    makespan_ms: float
    finish_ms: Mapping[str, float]
    compute_ms: Mapping[str, float]
    transfer_ms: Mapping[tuple[str, str], float]
    demand_ms: Mapping[str, float]
    dispatch_ms: float
    dispatch_mode: str
    critical_path: tuple[str, ...]

    @property
    def transfer_total_ms(self) -> float:
        """Sum of all dependency transfers charged in this placement, in ms."""
        return float(sum(self.transfer_ms.values()))

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form; edge keys become ``"src->dst"`` strings."""
        return {
            "makespan_ms": self.makespan_ms,
            "finish_ms": dict(self.finish_ms),
            "compute_ms": dict(self.compute_ms),
            "transfer_ms": {
                f"{src}->{dst}": value
                for (src, dst), value in self.transfer_ms.items()
            },
            "demand_ms": dict(self.demand_ms),
            "dispatch_ms": self.dispatch_ms,
            "dispatch_mode": self.dispatch_mode,
            "critical_path": list(self.critical_path),
        }


def evaluate_makespan(
    graph: TaskGraph,
    placement: Mapping[str, str] | Placement,
    state: ContinuumState,
    *,
    params: ModelParams = DEFAULT_PARAMS,
    dispatch_mode: str = DispatchMode.STANDARD,
    hijack_loss: Mapping[str, float] | None = None,
    queue_wait_override_ms: Mapping[str, float] | None = None,
    execution_override_ms: Mapping[tuple[str, str], float] | None = None,
    transfer_override_ms: Mapping[tuple[str, str], float] | None = None,
) -> MakespanReport:
    """Compute ``J_phys(a, S)`` by the Section 4.1 longest-path recurrence.

    For every task in topological order::

        FT(v) = max over parents u of (FT(u) + T_net(u, v)) + T_comp(v)

    and the makespan is the maximum finish time. There is deliberately no
    host-availability term (``start = max(parent finishes, host free time)``):
    the blueprint's recurrence is a pure longest path, and host occupancy is
    represented by the contention term inside ``T_comp``. Adding an availability
    term would charge co-located independent tasks twice and would break the
    negative control that proves the contention gate tests the mechanism (with
    contention disabled the all-on-one and spread makespans must be exactly
    equal).

    Overrides, all optional, are applied as documented in
    :func:`service_time_ms` and :func:`transfer_time_ms`; they exist so a
    calibrated twin can replace model primitives with measured ones without
    changing the recurrence.

    Raises:
        TwinModelError: any of the input-validation conditions listed by the
            helpers, including ``IncompletePlacementError`` (a task is not
            placed), ``UnknownHostError`` and ``MissingLinkError``.
        FusedModePlacementError: ``dispatch_mode="fused"`` was requested for a
            placement that uses more than one host.
    """
    assignment = _as_assignment(placement)
    _validate_assignment(graph, assignment, state)
    if dispatch_mode not in DispatchMode.ALL:
        raise DispatchModeError(
            f"dispatch_mode must be one of {DispatchMode.ALL}, "
            f"got {dispatch_mode!r}"
        )
    used_hosts = set(assignment.values())
    single_host = len(used_hosts) == 1
    if dispatch_mode == DispatchMode.FUSED and not single_host:
        raise FusedModePlacementError(
            "fused dispatch is defined only for single-host placements; the "
            f"placement uses {sorted(used_hosts)}"
        )
    losses = _host_map(hijack_loss, state, "hijack_loss")
    queue_overrides = _host_map(
        queue_wait_override_ms, state, "queue_wait_override_ms"
    )
    execution_overrides = _execution_overrides(
        execution_override_ms, graph, state
    )
    transfer_overrides = _transfer_overrides(transfer_override_ms, state)
    n_tasks = len(graph._compute_ms_raw)
    is_fused = dispatch_mode == DispatchMode.FUSED
    fused_single_worker = is_fused and params.fused_single_worker

    node_by_id = state._node_by_id
    link_by_pair = state._link_by_pair
    compute_raw = graph._compute_ms_raw
    incoming_edges = graph._incoming_edges
    sib_weighted = graph._concurrent_siblings_weighted
    total_sib = graph._total_sibling_demand
    contention_enabled = params.contention_enabled
    cno_factor = 1.0 + params.cno_overhead
    cap = params.max_hijack_loss
    order = graph._topological_order

    finish: dict[str, float] = {}
    compute: dict[str, float] = {}
    transfers: dict[tuple[str, str], float] = {}
    demand: dict[str, float] = {host: 0.0 for host in state._host_ids}
    arrival_source: dict[str, str | None] = {}
    fused_queue_ms = 0.0

    if is_fused and fused_single_worker and order:
        host = assignment[order[0]]
        node = node_by_id[host]
        phi = losses.get(host, 0.0) if losses else 0.0
        if not 0.0 <= phi <= cap:
            raise HijackLossError(
                f"hijack_loss[{host!r}] = {phi} must lie in [0, "
                f"{cap}] (max_hijack_loss)"
            )
        one_minus_phi = 1.0 - phi
        denominator = float(node.service_rate) * one_minus_phi
        if denominator <= 0.0:
            raise TwinModelError(
                f"host {host!r} has a non-positive effective service rate "
                f"mu*(1-phi) = {denominator}"
            )
        if queue_overrides and host in queue_overrides:
            fused_queue_ms = queue_overrides[host] / one_minus_phi
        else:
            fused_queue_ms = float(node.queue_backlog_ms) / denominator
        running = 0.0
        prev_task: str | None = None
        for task in order:
            w_task = compute_raw[task]
            has_override = bool(
                execution_overrides and (task, host) in execution_overrides
            )
            if has_override:
                work_ms = execution_overrides[(task, host)] / one_minus_phi
            else:
                work_ms = w_task / denominator
            for parent, _payload in incoming_edges[task]:
                transfers[(parent, task)] = 0.0
            finish[task] = running + work_ms
            compute[task] = work_ms
            arrival_source[task] = prev_task
            running = finish[task]
            prev_task = task
            demand[host] += w_task
    else:
        for task in order:
            host = assignment[task]
            node = node_by_id[host]
            phi = losses.get(host, 0.0) if losses else 0.0
            if not 0.0 <= phi <= cap:
                raise HijackLossError(
                    f"hijack_loss[{host!r}] = {phi} must lie in [0, "
                    f"{cap}] (max_hijack_loss)"
                )
            one_minus_phi = 1.0 - phi
            denominator = float(node.service_rate) * one_minus_phi
            if denominator <= 0.0:
                raise TwinModelError(
                    f"host {host!r} has a non-positive effective service rate "
                    f"mu*(1-phi) = {denominator}"
                )
            w_task = compute_raw[task]
            if queue_overrides and host in queue_overrides:
                queue_ms = queue_overrides[host] / one_minus_phi
            else:
                queue_ms = float(node.queue_backlog_ms) / denominator
            if is_fused:
                fused_queue_ms = queue_ms
            has_override = bool(
                execution_overrides and (task, host) in execution_overrides
            )
            if contention_enabled:
                if single_host:
                    sib = total_sib[task]
                else:
                    weighted = sib_weighted[task]
                    if weighted:
                        sib = 0.0
                        for other, weight in weighted:
                            if assignment[other] == host:
                                sib += weight
                    else:
                        sib = 0.0
                if sib != 0.0:
                    p_eff = effective_parallelism(
                        node, fused_single_worker=fused_single_worker
                    )
                    w_eff = max(w_task, (w_task + sib) / p_eff)
                else:
                    w_eff = w_task
                if has_override:
                    own_ms = execution_overrides[(task, host)] / one_minus_phi
                    contention_ms = max(0.0, w_eff - w_task) / denominator
                    work_ms = own_ms + contention_ms
                else:
                    work_ms = w_eff / denominator
            else:
                if has_override:
                    work_ms = execution_overrides[(task, host)] / one_minus_phi
                else:
                    work_ms = w_task / denominator
            t_comp = work_ms if is_fused else (params.dispatch_ms + work_ms)

            # In dist mode, initial host queue backlog drains once at t = 0:
            # ST(v) = max(q_h / (mu_h * (1 - phi_h)), max_pred(FT(u) + T_net)).
            start = 0.0 if is_fused else queue_ms
            source_parent: str | None = None
            for parent, payload in incoming_edges[task]:
                parent_host = assignment[parent]
                if parent_host == host:
                    transfer = 0.0
                elif (
                    transfer_overrides
                    and (parent_host, host) in transfer_overrides
                ):
                    transfer = _calibrated_transfer_time_ms(
                        parent_host,
                        host,
                        transfer_overrides[(parent_host, host)],
                        state,
                        params=params,
                    )
                else:
                    link = link_by_pair.get((parent_host, host))
                    if link is None:
                        raise MissingLinkError(
                            f"no directed link {parent_host!r}->{host!r} in the "
                            "continuum state; add the LinkState instead of "
                            "assuming zero transfer time"
                        )
                    latency = float(link.latency_ms)
                    bandwidth = float(link.bandwidth_bytes_per_ms)
                    if payload > 0.0 and bandwidth <= 0.0:
                        raise DegenerateBandwidthError(
                            f"link {parent_host!r}->{host!r} has "
                            f"bandwidth_bytes_per_ms = {bandwidth} but carries "
                            f"{payload} bytes; model a dead link by removing it "
                            "from the state"
                        )
                    serialisation = (
                        0.0
                        if payload == 0.0
                        else payload
                        / (bandwidth * (1.0 - float(link.dos_degradation)))
                    )
                    transfer = cno_factor * (latency + serialisation)
                transfers[(parent, task)] = transfer
                arrival = finish[parent] + transfer
                if arrival > start:
                    start = arrival
                    source_parent = parent
            finish[task] = start + t_comp
            compute[task] = t_comp
            arrival_source[task] = source_parent
            demand[host] += w_task

    if is_fused and order:
        off_cp_ms = (
            max(0, n_tasks - graph._topological_depth)
            * float(params.fused_off_cp_stage_ms)
            if params.fused_off_cp_stage_ms > 0.0
            else 0.0
        )
        entry_ms = params.dispatch_ms + fused_queue_ms + off_cp_ms
        for task in order:
            finish[task] = finish[task] + entry_ms
        compute[order[0]] += entry_ms
        dispatch_total = float(params.dispatch_ms)
    else:
        dispatch_total = float(params.dispatch_ms) * n_tasks

    makespan = max(finish.values()) if finish else 0.0
    critical: list[str] = []
    if finish:
        tail: str | None = max(finish, key=finish.__getitem__)
        while tail is not None:
            critical.append(tail)
            tail = arrival_source.get(tail)
        critical.reverse()
    return MakespanReport(
        makespan_ms=makespan,
        finish_ms=finish,
        compute_ms=compute,
        transfer_ms=transfers,
        demand_ms=demand,
        dispatch_ms=dispatch_total,
        dispatch_mode=dispatch_mode,
        critical_path=tuple(critical),
    )


def _fast_makespan_ms(
    graph: TaskGraph,
    assignment: Mapping[str, str],
    state: ContinuumState,
    params: ModelParams,
    dispatch_mode: str,
) -> float:
    """Fast-path scalar makespan for already-validated placements without overrides."""
    is_fused = dispatch_mode == DispatchMode.FUSED
    node_by_id = state._node_by_id
    link_by_pair = state._link_by_pair
    compute_raw = graph._compute_ms_raw
    incoming_edges = graph._incoming_edges
    sib_weighted = graph._concurrent_siblings_weighted
    total_sib = graph._total_sibling_demand
    contention_enabled = params.contention_enabled
    cno_factor = 1.0 + params.cno_overhead

    # Detect single-host placement in one pass without set allocation.
    order = graph._topological_order
    first_host = assignment[order[0]]
    single_host = True
    for task in order:
        if assignment[task] != first_host:
            single_host = False
            break
    if is_fused and not single_host:
        raise FusedModePlacementError(
            "fused dispatch is defined only for single-host placements; the "
            f"placement uses {sorted(set(assignment.values()))}"
        )

    finish: dict[str, float] = {}
    makespan = 0.0
    if single_host:
        node = node_by_id[first_host]
        mu = float(node.service_rate)
        q_over_mu = float(node.queue_backlog_ms) / mu
        p_eff = effective_parallelism(
            node, fused_single_worker=(is_fused and params.fused_single_worker)
        )
        if is_fused:
            off_cp_ms = (
                max(0, len(order) - graph._topological_depth)
                * float(params.fused_off_cp_stage_ms)
                if params.fused_off_cp_stage_ms > 0.0
                else 0.0
            )
            if params.fused_single_worker:
                total_work = 0.0
                for task in order:
                    total_work += compute_raw[task]
                return (params.dispatch_ms + q_over_mu + off_cp_ms) + total_work / mu
            for task in order:
                w_task = compute_raw[task]
                if contention_enabled:
                    sib = total_sib[task]
                    w_eff = (
                        max(w_task, (w_task + sib) / p_eff)
                        if sib != 0.0
                        else w_task
                    )
                else:
                    w_eff = w_task
                t_comp = w_eff / mu
                start = 0.0
                for parent, _payload in incoming_edges[task]:
                    arr = finish[parent]
                    if arr > start:
                        start = arr
                ft = start + t_comp
                finish[task] = ft
                if ft > makespan:
                    makespan = ft
            return makespan + (params.dispatch_ms + q_over_mu + off_cp_ms)
        dispatch_val = params.dispatch_ms
        for task in order:
            w_task = compute_raw[task]
            if contention_enabled:
                sib = total_sib[task]
                w_eff = (
                    max(w_task, (w_task + sib) / p_eff)
                    if sib != 0.0
                    else w_task
                )
            else:
                w_eff = w_task
            t_comp = dispatch_val + w_eff / mu
            start = q_over_mu
            for parent, _payload in incoming_edges[task]:
                arr = finish[parent]
                if arr > start:
                    start = arr
            ft = start + t_comp
            finish[task] = ft
            if ft > makespan:
                makespan = ft
        return makespan

    dispatch_val = params.dispatch_ms
    for task in order:
        host = assignment[task]
        node = node_by_id[host]
        mu = float(node.service_rate)
        w_task = compute_raw[task]
        if contention_enabled:
            weighted = sib_weighted[task]
            if weighted:
                sib = 0.0
                for other, weight in weighted:
                    if assignment[other] == host:
                        sib += weight
                if sib != 0.0:
                    p_eff = effective_parallelism(
                        node, fused_single_worker=False
                    )
                    w_eff = max(w_task, (w_task + sib) / p_eff)
                else:
                    w_eff = w_task
            else:
                w_eff = w_task
        else:
            w_eff = w_task
        t_comp = dispatch_val + w_eff / mu
        start = float(node.queue_backlog_ms) / mu
        for parent, payload in incoming_edges[task]:
            parent_host = assignment[parent]
            if parent_host == host:
                arr = finish[parent]
            else:
                link = link_by_pair.get((parent_host, host))
                if link is None:
                    raise MissingLinkError(
                        f"no directed link {parent_host!r}->{host!r} in the "
                        "continuum state; add the LinkState instead of "
                        "assuming zero transfer time"
                    )
                latency = float(link.latency_ms)
                bandwidth = float(link.bandwidth_bytes_per_ms)
                if payload > 0.0 and bandwidth <= 0.0:
                    raise DegenerateBandwidthError(
                        f"link {parent_host!r}->{host!r} has "
                        f"bandwidth_bytes_per_ms = {bandwidth} but carries "
                        f"{payload} bytes; model a dead link by removing it "
                        "from the state"
                    )
                serialisation = (
                    0.0
                    if payload == 0.0
                    else payload / (bandwidth * (1.0 - float(link.dos_degradation)))
                )
                arr = finish[parent] + cno_factor * (latency + serialisation)
            if arr > start:
                start = arr
        ft = start + t_comp
        finish[task] = ft
        if ft > makespan:
            makespan = ft
    return makespan


def makespan_ms(
    graph: TaskGraph,
    placement: Mapping[str, str] | Placement,
    state: ContinuumState,
    **kwargs: Any,
) -> float:
    """Convenience wrapper returning only ``J_phys`` in milliseconds."""
    return evaluate_makespan(graph, placement, state, **kwargs).makespan_ms


# ---------------------------------------------------------------------------
# capacity model (published for TwinShield, blueprint Section 4.3 Step 2)
# ---------------------------------------------------------------------------


def projected_loads(
    state: ContinuumState,
    assignment: Mapping[str, str],
    demands: Mapping[str, float],
    *,
    hijack_loss: Mapping[str, float] | None = None,
    use_degraded_rate: bool = False,
) -> dict[str, float]:
    """Projected capacity-normalised load ``L_j`` for a (partial) placement.

    This is the helper the blueprint's Section 4.3 shield calls at every task
    step. For every host ``j``::

        L_j = (q_j + sum_{v: a(v) = j} w_v) / mu_j

    where ``q_j`` is ``NodeState.queue_backlog_ms`` interpreted as
    service-equivalent work in reference-core milliseconds (the same unit as
    ``w_v``), and ``mu_j`` is ``NodeState.service_rate``. With
    ``use_degraded_rate=True`` the denominator becomes ``mu_j * (1 - phi_j)``,
    which is the capacity the host actually offers while a T1496 hijack is in
    progress; the default reproduces the blueprint formula, which does not fold
    the hijack into ``L_j`` because the security gate handles it separately.

    The assignment may be **partial**: tasks that are not yet placed contribute
    nothing. Every task in ``assignment`` must appear in ``demands`` and every
    host must exist in ``state``; violations raise instead of being ignored.

    Units: the result is dimensionless work-per-service-rate (reference-core
    milliseconds divided by speedup), i.e. milliseconds of service that the
    host must deliver. It is **not** clipped to ``[0, 1]``: a host can be
    projected above its capacity, and the shield needs to see that.

    Args:
        state: the frozen continuum state.
        assignment: task name -> host id, possibly partial.
        demands: task name -> reference-core demand ``w_v`` in milliseconds.
        hijack_loss: optional host -> fractional capacity loss in ``[0, 1)``.
        use_degraded_rate: divide by ``mu * (1 - phi)`` instead of ``mu``.

    Raises:
        UnknownHostError: ``assignment`` or ``hijack_loss`` names an unknown
            host.
        UnknownTaskError: ``assignment`` names a task absent from ``demands``.
        OverrideError: a demand or loss value is negative or non-finite.
    """
    node_by_id = state._node_by_id
    losses = _host_map(hijack_loss, state, "hijack_loss")
    demand = {host: 0.0 for host in state._host_ids}
    for task, host in assignment.items():
        if host not in node_by_id:
            raise UnknownHostError(
                f"assignment maps task {task!r} to unknown host {host!r}"
            )
        if task not in demands:
            raise UnknownTaskError(
                f"assignment places task {task!r} but demands has no "
                "entry for it"
            )
        weight = _finite(demands[task], f"demands[{task!r}]")
        if weight < 0.0:
            raise OverrideError(
                f"demands[{task!r}] must be non-negative, got {weight}"
            )
        demand[host] += weight
    loads: dict[str, float] = {}
    for node in state.nodes:
        host = node.host_id
        rate = float(node.service_rate)
        if use_degraded_rate and losses:
            rate *= 1.0 - losses.get(host, 0.0)
        if rate <= 0.0:  # defensive: contracts forbid service_rate <= 0
            raise TwinModelError(
                f"host {host!r} has a non-positive effective service "
                f"rate {rate}"
            )
        loads[host] = (float(node.queue_backlog_ms) + demand[host]) / rate
    return loads


class CapacityModel:
    """Binds a state to the projected-load helper so the shield can reuse it.

    The blueprint's ``TwinShield`` recomputes ``L_j`` for every candidate actor
    at every placement step (Section 4.3, Step 2). Constructing this object
    once per snapshot avoids re-validating the state and the loss map per step::

        model = CapacityModel(snapshot.state)
        loads = model.loads(partial_assignment, workload.compute_ms)

    ``loads()`` is exactly :func:`projected_loads` with the bound state and
    options; it is stateless across calls.
    """

    def __init__(
        self,
        state: ContinuumState,
        *,
        hijack_loss: Mapping[str, float] | None = None,
        use_degraded_rate: bool = False,
    ) -> None:
        if not isinstance(state, ContinuumState):
            raise TwinModelError(
                "CapacityModel requires a ContinuumState, got "
                f"{type(state).__name__}"
            )
        self._state = state
        self._hijack = _host_map(hijack_loss, state, "hijack_loss")
        if not isinstance(use_degraded_rate, bool):
            raise TwinModelError("use_degraded_rate must be a bool")
        self._degraded = use_degraded_rate
        self._host_ids = state._host_ids
        self._node_by_id = state._node_by_id
        queues: dict[str, float] = {}
        eff_rates: dict[str, float] = {}
        for node in state.nodes:
            host = node.host_id
            rate = float(node.service_rate)
            if use_degraded_rate and self._hijack:
                rate *= 1.0 - self._hijack.get(host, 0.0)
            if rate <= 0.0:
                raise TwinModelError(
                    f"host {host!r} has a non-positive effective service "
                    f"rate {rate}"
                )
            queues[host] = float(node.queue_backlog_ms)
            eff_rates[host] = rate
        self._queues = queues
        self._effective_rates = eff_rates

    @property
    def state(self) -> ContinuumState:
        """The bound continuum state."""
        return self._state

    def effective_rate(self, host_id: str) -> float:
        """Service rate used for ``host_id``: ``mu`` or ``mu * (1 - phi)``."""
        try:
            return self._effective_rates[host_id]
        except KeyError:
            raise KeyError(f"no such host {host_id!r}") from None

    def loads(
        self,
        assignment: Mapping[str, str] | None = None,
        demands: Mapping[str, float] | None = None,
    ) -> dict[str, float]:
        """Per-host projected load, in the units documented by the function."""
        if not assignment:
            queues = self._queues
            eff_rates = self._effective_rates
            return {h: queues[h] / eff_rates[h] for h in self._host_ids}
        if demands is None:
            demands = {}
        node_by_id = self._node_by_id
        demand = {host: 0.0 for host in self._host_ids}
        for task, host in assignment.items():
            if host not in node_by_id:
                raise UnknownHostError(
                    f"assignment maps task {task!r} to unknown host {host!r}"
                )
            if task not in demands:
                raise UnknownTaskError(
                    f"assignment places task {task!r} but demands has no "
                    "entry for it"
                )
            weight = _finite(demands[task], f"demands[{task!r}]")
            if weight < 0.0:
                raise OverrideError(
                    f"demands[{task!r}] must be non-negative, got {weight}"
                )
            demand[host] += weight
        queues = self._queues
        eff_rates = self._effective_rates
        return {
            host: (queues[host] + demand[host]) / eff_rates[host]
            for host in self._host_ids
        }

    def load(
        self,
        host_id: str,
        assignment: Mapping[str, str],
        demands: Mapping[str, float],
    ) -> float:
        """Projected load for one host (shield convenience)."""
        if host_id not in self._node_by_id:
            raise UnknownHostError(
                f"CapacityModel.load references unknown host {host_id!r}"
            )
        return self.loads(assignment, demands)[host_id]
