"""Parameterised workload synthesis over the axes E3 sweeps.

A naive static workload generator that charges no host occupancy and prices
cross-host transfers at zero produces identically zero placement range on
homogeneous independent task graphs. This module builds canonical DAG workload
shapes directly as :class:`fogbus6_core.twin.TaskGraph` instances paired with
tier-calibrated ``ContinuumState`` records so the contention-aware,
network-aware twin evaluates them accurately.

Reuse, not a parallel type
--------------------------
Every graph is a :class:`fogbus6_core.twin.TaskGraph` built with the twin's own
constructor (:meth:`TaskGraph.chain`, :meth:`TaskGraph.independent`, or the
validated dataclass constructor with ``Task``/``Edge`` records). There is no
second graph type, no second demand representation and no second validation
path: whatever the twin accepts is what E3 certifies.

The axes
--------
======================================  ====================================
axis                                     values
======================================  ====================================
DAG shape                                serial, independent, diamond, layered
tasks ``T``                              4, 6, 8
actors per tier ``N_t``                  1, 2 (three tiers: edge/fog/cloud)
service-rate heterogeneity ``h``         1, 2, 4, 8 (geometric across tiers)
transfer payload ``b`` (bytes)           0, 64, 65_536
per-task compute ``c`` (ms)              0.01, 0.1, 1, 10, 100
======================================  ====================================

Why the compute grid is ``{0.01, 0.1, 1, 10, 100}`` ms
-----------------------------------------------------
``c`` is not a nuisance axis: it is the *only* variable that separates the two
model forms of host heterogeneity the certificate reports as an interval
(``certificate.py``). Under the multiplicative-rate form the placement range
scales with ``c``; under the additive-overhead form it does not. The two are
indistinguishable from placement-only data, and they are separated by varying
task size, so the grid must reach both regimes and cross the boundary:

* The per-task dispatch cost the additive form scales is ``delta_disp``:
  0.885 ms in the session that fitted ``DISPATCH_MS`` and 2.26 ms per
  inter-process handoff in the calibrated continuum session. The two
  attributions give the *same* range exactly when ``c`` equals that per-task
  cost, because the range is ``T * spread * coefficient`` with the coefficient
  being ``c`` in one form and the per-task cost in the other.
* ``c = 1 ms`` sits inside that 0.885-2.26 ms window: it is the grid point at
  which the two forms agree to within 13-77%, i.e. the crossover is *inside* the
  grid rather than between grid points.
* ``c = 0.01 ms`` (10 us) is the deployed ``Micro-Telemetry-4`` scale (8 us), the
  single-host regime where ``Delta = 0.0025 ms`` under one form
  and 0.29 ms under the other.
* ``c = 0.1 ms`` is one decade above the micro-DAG and still far below the
  dispatch cost: the multiplicative form still predicts a sub-MDD range.
* ``c = 10`` and ``c = 100 ms`` are compute-dominant: the multiplicative form's
  range exceeds the additive form's by 10-100x, so *both* forms clear any
  plausible detection floor. That is the regime in which the identifiability
  verdict stops depending on the model form.

A four-decade span with the crossover inside it is what makes the grid able to
*measure* the ambiguity instead of assuming one side of it.

Units are milliseconds and bytes throughout, matching the contracts.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from fogbus6_core.contracts import (
    TIERS,
    ContinuumState,
    LinkState,
    NodeState,
)
from fogbus6_core.twin import Edge, Task, TaskGraph

__all__ = [
    "ACTORS_PER_TIER",
    "COMPUTE_MS",
    "DISPATCH_SCALE_MS",
    "HETEROGENEITIES",
    "SERVICE_HORIZON_MS",
    "SHAPES",
    "TASK_COUNTS",
    "TIER_BANDWIDTH_BYTES_PER_MS",
    "TIER_LATENCY_MS",
    "TRANSFER_BYTES",
    "WorkloadPoint",
    "build_workload",
    "grid",
    "grid_size",
]

#: DAG shapes E3 sweeps so canonical benchmark grids compare point by point.
SHAPES: tuple[str, ...] = ("serial", "independent", "diamond", "layered")

#: Task counts. 4 is the deployed micro-DAG, 8 the largest DAG the project runs;
#: 6 fills the gap so a shape effect is not confounded with a size effect.
TASK_COUNTS: tuple[int, ...] = (4, 6, 8)

#: Actors per tier. With three tiers this gives 3 actors (one per tier) or 6
#: actors (the canonical 6-host continuum: 2 edge, 2 fog, 2 cloud).
ACTORS_PER_TIER: tuple[int, ...] = (1, 2)

#: Service-rate heterogeneity ``h = max_i mu_i / min_i mu_i``, spread
#: geometrically across the three tiers so that the *tier* is what carries the
#: rate difference (as it does in the deployment).
HETEROGENEITIES: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0)

#: Payload per dependency edge in bytes.
#:
#: 0 is a control-flow-only dependency (and the configuration in which the
#: placement range is attributable to host effects alone); 64 bytes is the
#: minimal loopback payload baseline; 65_536 (64 KiB) is a realistic small
#: artifact. Larger payloads belong to W2's 50 KiB-2 MiB band, which is a
#: per-experiment workload rather than a grid axis.
TRANSFER_BYTES: tuple[float, ...] = (0.0, 64.0, 65_536.0)

#: Per-task compute in reference-core milliseconds. See the module docstring for
#: why the grid spans four decades and contains the dispatch scale.
COMPUTE_MS: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0)

#: The per-task dispatch cost window the compute grid is designed to straddle,
#: in milliseconds: the fitted single-host value and the calibrated FogBus6
#: measurement of inter-process handoff. Declared, not measured here.
DISPATCH_SCALE_MS: tuple[float, float] = (0.885, 2.26)

#: One-way inter-tier latency in milliseconds.
#:
#: ``edge-edge``, ``edge-fog`` and ``fog-cloud`` are the canonical 6-host
#: injection values (1 ms / 1 Gbps, 8 ms / 250 Mbps, 35 ms / 100 Mbps). The
#: remaining pairs are **declared modelling choices, not measurements**:
#: ``edge-cloud`` is the sum of the two hops it traverses with the slower
#: endpoint's bandwidth, and same-tier ``fog``/``cloud`` latencies are set to
#: plausible in-tier values. Any experiment that quotes a number depending on
#: them must label it simulation.
TIER_LATENCY_MS: Mapping[tuple[str, str], float] = {
    ("edge", "edge"): 1.0,
    ("edge", "fog"): 8.0,
    ("edge", "cloud"): 43.0,
    ("fog", "edge"): 8.0,
    ("fog", "fog"): 2.0,
    ("fog", "cloud"): 35.0,
    ("cloud", "edge"): 43.0,
    ("cloud", "fog"): 35.0,
    ("cloud", "cloud"): 1.0,
}

#: One-way inter-tier bandwidth in **bytes per millisecond** (the contract's
#: unit), from the blueprint's 1 Gbps / 250 Mbps / 100 Mbps link definitions.
TIER_BANDWIDTH_BYTES_PER_MS: Mapping[tuple[str, str], float] = {
    ("edge", "edge"): 125_000.0,
    ("edge", "fog"): 31_250.0,
    ("edge", "cloud"): 12_500.0,
    ("fog", "edge"): 31_250.0,
    ("fog", "fog"): 125_000.0,
    ("fog", "cloud"): 12_500.0,
    ("cloud", "edge"): 12_500.0,
    ("cloud", "fog"): 12_500.0,
    ("cloud", "cloud"): 125_000.0,
}

#: Service budget of one actor over the scheduling horizon, in milliseconds of
#: wall-clock service.
#:
#: ``NodeState.capacity_ms`` is what makes ``ControlSpec.epsilon_load`` (a ratio
#: in ``[0, 1]``) mean "at most this fraction of the actor's service budget": the
#: certificate's capacity rule divides by ``mu_j * capacity_ms``, giving a
#: utilisation. 1000 ms is a **declared horizon, not a measurement** -- the
#: blueprint does not specify one -- and it is recorded in every point's
#: metadata so an artefact cannot quote a load number without it.
SERVICE_HORIZON_MS: float = 1_000.0

#: Cores per actor. 4 is what the project's deployment provides and what the
#: twin's contention gate is calibrated against; ``gamma_cont = 1/cores`` makes
#: the packed/spread ratio saturate near 2.1x rather than the blueprint's 3.5x
#: claim, which only holds on single-core actors.
DEFAULT_CORES: int = 4


def _tier_rate(tier_index: int, heterogeneity: float) -> float:
    """Service rate of a tier: geometric across the three tiers, mean 1.

    With three tiers the exponents are ``-1/2, 0, +1/2``, so
    ``max(mu) / min(mu) == heterogeneity`` exactly while the geometric mean stays
    at 1.0. That is what makes ``h`` the axis and keeps the absolute scale of the
    continuum fixed as ``h`` varies.
    """
    return float(heterogeneity) ** ((float(tier_index) - 1.0) / 2.0)


def _host_ids(actors_per_tier: int) -> tuple[str, ...]:
    return tuple(
        f"{tier}{index}"
        for tier in TIERS
        for index in range(actors_per_tier)
    )


def _tier_of(host: str) -> str:
    for tier in TIERS:
        if host.startswith(tier):
            return tier
    raise ValueError(f"host {host!r} does not start with a known tier {TIERS}")


def _links(hosts: Sequence[str]) -> tuple[LinkState, ...]:
    """Every directed inter-actor link, tier-correct in both directions."""
    return tuple(
        LinkState(
            src=src,
            dst=dst,
            latency_ms=TIER_LATENCY_MS[(_tier_of(src), _tier_of(dst))],
            bandwidth_bytes_per_ms=TIER_BANDWIDTH_BYTES_PER_MS[
                (_tier_of(src), _tier_of(dst))
            ],
        )
        for src in hosts
        for dst in hosts
        if src != dst
    )


def _graph(
    shape: str,
    task_names: Sequence[str],
    compute_ms: float,
    transfer_bytes: float,
) -> TaskGraph:
    """Build the shape's graph with the twin's own constructors.

    Raises:
        ValueError: ``shape`` is not one of :data:`SHAPES`.
    """
    if shape not in SHAPES:
        raise ValueError(f"unknown shape {shape!r}; expected one of {SHAPES}")
    names = list(task_names)
    count = len(names)
    if count < 2:
        raise ValueError(
            f"a synthetic graph needs at least 2 tasks, got {count}"
        )
    if shape == "serial":
        return TaskGraph.chain(names, compute_ms, edge_bytes=transfer_bytes)
    if shape == "independent":
        return TaskGraph.independent(names, compute_ms)
    tasks = tuple(Task(name=name, compute_ms=compute_ms) for name in names)
    if shape == "diamond":
        # Canonical diamond DAG: a split entry, a joined exit, and a chain
        # through the interior tasks so the shape is defined for every T >= 4.
        pairs = [(0, 1), (0, 2), (1, count - 1), (2, count - 1)]
        pairs += [
            (index - 1, index) for index in range(3, count - 1)
        ]
    else:  # layered
        # A stratified DAG: each task depends on the task `width` positions
        # before it, which produces `width` parallel strata feeding the tail.
        width = max(2, count // 2)
        pairs = [(max(0, index - width), index) for index in range(1, count)]
    edges: list[Edge] = []
    seen: set[tuple[int, int]] = set()
    for parent, child in pairs:
        if parent == child or (parent, child) in seen:
            continue
        seen.add((parent, child))
        edges.append(
            Edge(names[parent], names[child], bytes_uv=float(transfer_bytes))
        )
    return TaskGraph(tasks=tasks, edges=tuple(edges))


@dataclass(frozen=True, slots=True)
class WorkloadPoint:
    """One point of the E3 grid: a task graph plus the continuum it runs on.

    ``graph`` is a ``fogbus6_core.twin.TaskGraph`` and ``state`` a
    ``fogbus6_core.contracts.ContinuumState``, so the certificate, the twin and
    the shield consume it without an adapter. Frozen: a point is a fixture, and
    mutating one between two arms of an experiment would invalidate the pairing.
    """

    name: str
    shape: str
    tasks: int
    actors_per_tier: int
    heterogeneity: float
    transfer_bytes: float
    compute_ms: float
    graph: TaskGraph
    state: ContinuumState
    metadata: Mapping[str, Any] = field(default_factory=dict)

    # -- geometry --------------------------------------------------------

    @property
    def actors(self) -> int:
        return len(self.state.nodes)

    @property
    def placement_space_size(self) -> int:
        """``N**T`` before any mask: the size of the placement space."""
        return self.actors**len(self.graph.tasks)

    @property
    def total_transfer_bytes(self) -> float:
        return float(sum(edge.bytes_uv for edge in self.graph.edges))

    @property
    def total_compute_ms(self) -> float:
        return float(
            sum(self.graph.compute_ms[task] for task in self.graph.task_names)
        )

    @property
    def compute_to_dispatch_ratio(self) -> float:
        """``c / delta_disp`` at the fitted dispatch scale (0.885 ms).

        Below 1 the workload is overhead-dominated and the two host-effect model
        forms disagree by orders of magnitude; above 1 compute dominates and
        both forms predict a resolvable range.
        """
        return self.compute_ms / DISPATCH_SCALE_MS[0]

    def service_rates(self) -> dict[str, float]:
        return {node.host_id: node.service_rate for node in self.state.nodes}

    def tiers(self) -> dict[str, str]:
        return {node.host_id: node.tier for node in self.state.nodes}

    # -- records ---------------------------------------------------------

    def describe(self, *, include_payload: bool = False) -> dict[str, Any]:
        """A JSON-safe row describing this point, for an experiment record.

        ``include_payload`` adds the serialised ``graph`` and ``state`` so a
        record can be replayed without re-running the generator; it is off by
        default because a 1440-point grid would otherwise carry 1440 full
        continuum descriptions.
        """
        payload: dict[str, Any] = {
            "name": self.name,
            "shape": self.shape,
            "tasks": self.tasks,
            "actors": self.actors,
            "actors_per_tier": self.actors_per_tier,
            "service_rate_heterogeneity": self.heterogeneity,
            "transfer_bytes": self.transfer_bytes,
            "compute_ms": self.compute_ms,
            "edges": len(self.graph.edges),
            "total_transfer_bytes": self.total_transfer_bytes,
            "total_compute_ms": self.total_compute_ms,
            "placement_space_size": self.placement_space_size,
            "compute_to_dispatch_ratio": self.compute_to_dispatch_ratio,
            "crossover_within_dispatch_window": (
                DISPATCH_SCALE_MS[0] <= self.compute_ms <= DISPATCH_SCALE_MS[1]
            ),
            "service_rates": self.service_rates(),
            "tiers": self.tiers(),
            "critical_path_tasks": self.critical_path_length(),
            **dict(self.metadata),
        }
        if include_payload:
            payload["graph"] = self.graph.to_dict()
            payload["state"] = self.state.to_dict()
        return payload

    def critical_path_length(self) -> int:
        """Number of tasks on the longest dependency chain."""
        depths = [self.graph.depth(task) for task in self.graph.task_names]
        return max(depths) + 1 if depths else 0

    def to_dict(self) -> dict[str, Any]:
        """Alias of :meth:`describe` with the payload included."""
        return self.describe(include_payload=True)


def build_workload(
    *,
    shape: str,
    tasks: int,
    actors_per_tier: int,
    heterogeneity: float,
    transfer_bytes: float,
    compute_ms: float,
    cores: int = DEFAULT_CORES,
    generation: int = 1,
    timestamp_ms: float = 1_000.0,
    name: str | None = None,
) -> WorkloadPoint:
    """Construct one grid point.

    Args:
        shape: one of :data:`SHAPES`.
        tasks: number of tasks ``T`` (at least 2).
        actors_per_tier: actors in each of the three tiers (at least 1).
        heterogeneity: ``h = max(mu)/min(mu)``; must be >= 1.
        transfer_bytes: payload on every dependency edge, in bytes.
        compute_ms: per-task compute in reference-core milliseconds (> 0).
        cores: cores per actor, used by the twin's ``gamma_cont = 1/cores``.
        generation: ``ContinuumState.generation`` for the synthetic state.
        timestamp_ms: ``ContinuumState.timestamp_ms``.
        name: explicit point name; defaults to the canonical grid naming convention.

    Raises:
        ValueError: any axis value is outside its documented domain.
    """
    if shape not in SHAPES:
        raise ValueError(f"unknown shape {shape!r}; expected one of {SHAPES}")
    if isinstance(tasks, bool) or not isinstance(tasks, int) or tasks < 2:
        raise ValueError(f"tasks must be an int >= 2, got {tasks!r}")
    if (
        isinstance(actors_per_tier, bool)
        or not isinstance(actors_per_tier, int)
        or actors_per_tier < 1
    ):
        raise ValueError(
            f"actors_per_tier must be an int >= 1, got {actors_per_tier!r}"
        )
    if not isinstance(heterogeneity, (int, float)) or isinstance(
        heterogeneity, bool
    ):
        raise ValueError(
            f"heterogeneity must be numeric, got {type(heterogeneity).__name__}"
        )
    if not math.isfinite(float(heterogeneity)) or float(heterogeneity) < 1.0:
        raise ValueError(
            f"heterogeneity must be finite and >= 1, got {heterogeneity!r}"
        )
    for label, value in (
        ("transfer_bytes", transfer_bytes),
        ("compute_ms", compute_ms),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                f"{label} must be numeric, got {type(value).__name__}"
            )
        if not math.isfinite(float(value)) or float(value) < 0.0:
            raise ValueError(
                f"{label} must be finite and non-negative, got {value!r}"
            )
    if float(compute_ms) <= 0.0:
        raise ValueError(f"compute_ms must be positive, got {compute_ms!r}")
    if isinstance(cores, bool) or not isinstance(cores, int) or cores < 1:
        raise ValueError(f"cores must be an int >= 1, got {cores!r}")

    hosts = _host_ids(actors_per_tier)
    nodes = tuple(
        NodeState(
            host_id=host,
            tier=_tier_of(host),
            cpu_cores=cores,
            service_rate=_tier_rate(TIERS.index(_tier_of(host)), heterogeneity),
            capacity_ms=SERVICE_HORIZON_MS,
        )
        for host in hosts
    )
    state = ContinuumState(
        generation=generation,
        timestamp_ms=timestamp_ms,
        nodes=nodes,
        links=_links(hosts),
        provenance="synthetic",
    )
    task_names = tuple(f"t{index:02d}" for index in range(tasks))
    graph = _graph(shape, task_names, float(compute_ms), float(transfer_bytes))
    label = name or (
        f"{shape}-T{tasks}-N{actors_per_tier}-h{float(heterogeneity):g}"
        f"-b{int(transfer_bytes)}-c{float(compute_ms):g}"
    )
    return WorkloadPoint(
        name=label,
        shape=shape,
        tasks=tasks,
        actors_per_tier=actors_per_tier,
        heterogeneity=float(heterogeneity),
        transfer_bytes=float(transfer_bytes),
        compute_ms=float(compute_ms),
        graph=graph,
        state=state,
        metadata={
            "generator": "fogbus6_core.pramana.synthesizer",
            "cores": cores,
            "service_horizon_ms": SERVICE_HORIZON_MS,
            "declared_not_measured": (
                "tier latencies and bandwidths are declared modelling values, "
                "not measurements (see synthesizer.TIER_LATENCY_MS)"
            ),
        },
    )


def grid(
    *,
    shapes: Sequence[str] = SHAPES,
    task_counts: Sequence[int] = TASK_COUNTS,
    actors_per_tier: Sequence[int] = ACTORS_PER_TIER,
    heterogeneities: Sequence[float] = HETEROGENEITIES,
    transfer_bytes: Sequence[float] = TRANSFER_BYTES,
    compute_ms: Sequence[float] = COMPUTE_MS,
    cores: int = DEFAULT_CORES,
) -> Iterator[WorkloadPoint]:
    """Yield every point of the grid, in a stable (documented) order.

    The order is the Cartesian product in the argument order above, so
    ``shapes[0]`` varies slowest and ``compute_ms[-1]`` fastest. Deterministic
    ordering is what lets two arms of an experiment pair points by index.
    """
    for (
        shape,
        tasks,
        per_tier,
        heterogeneity,
        payload,
        compute,
    ) in itertools.product(
        shapes,
        task_counts,
        actors_per_tier,
        heterogeneities,
        transfer_bytes,
        compute_ms,
    ):
        yield build_workload(
            shape=shape,
            tasks=tasks,
            actors_per_tier=per_tier,
            heterogeneity=heterogeneity,
            transfer_bytes=payload,
            compute_ms=compute,
            cores=cores,
        )


def grid_size(
    *,
    shapes: Sequence[str] = SHAPES,
    task_counts: Sequence[int] = TASK_COUNTS,
    actors_per_tier: Sequence[int] = ACTORS_PER_TIER,
    heterogeneities: Sequence[float] = HETEROGENEITIES,
    transfer_bytes: Sequence[float] = TRANSFER_BYTES,
    compute_ms: Sequence[float] = COMPUTE_MS,
) -> int:
    """Number of points :func:`grid` yields, without building them."""
    return (
        len(shapes)
        * len(task_counts)
        * len(actors_per_tier)
        * len(heterogeneities)
        * len(transfer_bytes)
        * len(compute_ms)
    )
