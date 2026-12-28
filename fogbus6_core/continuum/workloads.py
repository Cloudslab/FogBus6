"""The three representative continuum workloads W1, W2 and W3.

Why three, and why these three
==============================

A single tiny four-task chain alone cannot separate placement choices and could
not tell whether placement matters: the four-task 8-microsecond chain had a
placement range of 0.0025-0.32 ms against a minimum detectable difference of
at least 6.07 ms. The experiments need a workload whose placement range is
*below* any plausible detection floor (W1), one whose is far above it (W2),
and one whose feasible set is narrowed by a security mask (W3 so the HIPAA /
GDPR tier constraints have something to bite on).

=========  =======================  =======  =============  =================
id         name                     tasks    compute        role
=========  =======================  =======  =============  =================
``W1``     ``MicroTelemetry4``      4        8 us / task    unidentifiable
``W2``     ``VideoOcrPipeline6``    6        40-250 ms      compute + bytes
``W3``     ``MedicalStreamAnalytics8`` 8    30-150 ms      security-constrained
=========  =======================  =======  =============  =================

Every workload is a ``fogbus6_core.twin.models.TaskGraph`` -- deliberately the
twin's graph type, not a competing one, so the same object can be evaluated by
the twin, the certificate and the experiments without a conversion that could
drift. An edge's ``bytes_uv`` is charged only when the producer and consumer
are placed on different hosts, per the twin's transfer model.

Task sizes are emulated workload parameters, not measurements of any real
image or video pipeline; they are chosen to exercise the regime boundaries the
blueprint names (W2's compute range and payload range are from Section 5.3
canonical continuum suite). The tier constraints are a *policy* encoding of HIPAA/GDPR
practice (raw and derived PHI stay on premise; de-identified aggregates may
leave), not a legal analysis.

Regime separation and the placement range
-----------------------------------------

``placement_range_ms`` computes ``Delta(W) = max_a J(a) - min_a J(a)`` -- the
same quantity the certificate certifies -- over two families of placements:

* the **fused** family (default, ``family="fused"``): every task on one
  actor. This is the family the online gate actually chooses within for a
  micro-DAG, and it isolates the *compute-attributable* range, because no
  cross-host transfer is ever charged. Measured on the default profile: W1
  0.027 ms, W2 588.75 ms, W3 460.0 ms. W2/W1 = 22,078, which is the regime
  separation the experiments depend on.
* the **all-placements** family (``family="all"``): every constraint-
  respecting assignment, i.e. the certificate's ``A_safe``. This adds the
  link delays the twin model declares, and for W1 it makes the range large
  (131.27 ms on the default profile) for a reason that is *not* compute
  heterogeneity: splitting a serial chain across tiers pays 1-43 ms of
  declared delay per crossed edge. That range is a property of the modelled
  network regime (see ``tiers.py``; nothing in the live transport applies
  those delays), not evidence that an 8 us task is sensitive to host speed.
  Experiments must say which family they report; a paper claim that W1 is
  unidentifiable while using the declared-latency matrix must therefore
  restrict the candidate set to the fused family or report the
  network-attributable component separately. This module does not hide the
  distinction: both numbers are returned and both are documented.

``scale_compute`` moves a workload between the micro and heavy regimes. It is
the variable that decides whether placement is identifiable at all: scaling
W1 by ``f`` multiplies its fused placement range by ``f`` (the dispatch and
contention terms do not scale with task compute in the same way), so a sweep
in ``f`` locates the factor at which the range crosses a given detection
floor.

Units: compute in reference-core milliseconds (``_ms``), payloads in bytes
(``_bytes``). No numpy and no torch are imported.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from fogbus6_core.continuum.trace import TraceMetrics
from fogbus6_core.contracts import TIERS, ContinuumState
from fogbus6_core.twin.models import (
    DEFAULT_PARAMS,
    Edge,
    ModelParams,
    Task,
    TaskGraph,
    evaluate_makespan,
)

__all__ = [
    "PLACEMENT_FAMILIES",
    "W1",
    "W2",
    "W3",
    "WORKLOADS",
    "PlacementRange",
    "WorkloadError",
    "WorkloadSpec",
    "get_workload",
    "placement_range_ms",
    "scale_compute",
]

#: The two placement families :func:`placement_range_ms` can enumerate.
PLACEMENT_FAMILIES: tuple[str, ...] = ("fused", "all")


class WorkloadError(ValueError):
    """A workload specification is malformed; the message names the field."""


# ---------------------------------------------------------------------------
# the workload record
# ---------------------------------------------------------------------------


def _finite(value: float, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WorkloadError(
            f"{field_name} must be numeric, got {type(value).__name__}"
        )
    number = float(value)
    if not math.isfinite(number):
        raise WorkloadError(f"{field_name} must be finite, got {number!r}")
    return number


@dataclass(frozen=True, slots=True)
class WorkloadSpec:
    """A DAG, its tier constraints, its expected ranges and its provenance.

    ``graph`` is the twin's ``TaskGraph``. ``task_classes`` names each task's
    security class and ``tier_constraints`` maps a class to the tiers it may
    run on; together they encode the HIPAA/GDPR mask the shield must respect
    (``SecurityState`` decides *trust*; this decides *eligibility*). A task
    class with a single allowed tier is legal; a class with no allowed tier
    is not, and is rejected.

    ``expected_compute_range_ms`` is the declared design range, not a
    measurement. It must contain the graph's actual compute range, so a
    workload edited away from its declared regime fails loudly instead of
    silently invalidating a results table.

    ``compute_scale`` records how far :func:`scale_compute` has moved the
    workload from its base instance; 1.0 is the base. Scaling keeps the name
    stable so a trace can group the sweep, and puts the factor in
    :meth:`describe` so a results row cannot lose it.
    """

    name: str
    graph: TaskGraph
    task_classes: Mapping[str, str]
    tier_constraints: Mapping[str, tuple[str, ...]]
    expected_compute_range_ms: tuple[float, float]
    expected_payload_range_bytes: tuple[float, float] = (0.0, 0.0)
    shape: str = "dag"
    description: str = ""
    compute_scale: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise WorkloadError("WorkloadSpec.name must be a non-empty string")
        if not isinstance(self.graph, TaskGraph):
            raise WorkloadError(
                "WorkloadSpec.graph must be a TaskGraph, got "
                f"{type(self.graph).__name__}"
            )
        if not isinstance(self.task_classes, Mapping):
            raise WorkloadError(
                "WorkloadSpec.task_classes must be a mapping task -> class"
            )
        if not isinstance(self.tier_constraints, Mapping):
            raise WorkloadError(
                "WorkloadSpec.tier_constraints must be a mapping class -> "
                "allowed tiers"
            )
        if not isinstance(self.shape, str) or not self.shape:
            raise WorkloadError("WorkloadSpec.shape must be a non-empty string")
        if not isinstance(self.description, str):
            raise WorkloadError("WorkloadSpec.description must be a string")

        names = set(self.graph.task_names)
        if set(self.task_classes) != names:
            missing = sorted(names - set(self.task_classes))
            extra = sorted(set(self.task_classes) - names)
            raise WorkloadError(
                "WorkloadSpec.task_classes must name every task exactly once "
                f"in task_classes (missing={missing}, extra={extra})"
            )
        for task, task_class in self.task_classes.items():
            if not isinstance(task_class, str) or not task_class:
                raise WorkloadError(
                    f"WorkloadSpec.task_classes[{task!r}] must be a "
                    f"non-empty class name, got {task_class!r}"
                )

        for task_class, allowed in self.tier_constraints.items():
            if not isinstance(task_class, str) or not task_class:
                raise WorkloadError(
                    "WorkloadSpec.tier_constraints keys must be non-empty "
                    "class names"
                )
            if not isinstance(allowed, tuple) or not allowed:
                raise WorkloadError(
                    f"WorkloadSpec.tier_constraints[{task_class!r}] must be "
                    "a non-empty tuple of tiers"
                )
            for tier in allowed:
                if tier not in TIERS:
                    raise WorkloadError(
                        f"WorkloadSpec.tier_constraints[{task_class!r}] "
                        f"contains unknown tier {tier!r}; known: {TIERS}"
                    )
            if len(set(allowed)) != len(allowed):
                raise WorkloadError(
                    f"WorkloadSpec.tier_constraints[{task_class!r}] contains "
                    "duplicate tiers"
                )
        unused = sorted(
            set(self.task_classes.values()) - set(self.tier_constraints)
        )
        if unused:
            raise WorkloadError(
                "WorkloadSpec.tier_constraints has no entry for class(es) "
                f"{unused} used in task_classes"
            )

        low, high = self._range(
            self.expected_compute_range_ms, "expected_compute_range_ms"
        )
        if low <= 0.0:
            raise WorkloadError(
                "WorkloadSpec.expected_compute_range_ms lower bound must be "
                f"positive, got {low}"
            )
        compute = list(self.graph.compute_ms.values())
        if min(compute) < low - 1e-12 or max(compute) > high + 1e-12:
            raise WorkloadError(
                "WorkloadSpec.expected_compute_range_ms must contain the "
                f"graph's actual compute range [{min(compute)}, "
                f"{max(compute)}], got [{low}, {high}]"
            )
        payload_low, payload_high = self._range(
            self.expected_payload_range_bytes,
            "expected_payload_range_bytes",
        )
        if payload_low < 0.0:
            raise WorkloadError(
                "WorkloadSpec.expected_payload_range_bytes lower bound must "
                f"be non-negative, got {payload_low}"
            )
        payloads = [float(edge.bytes_uv) for edge in self.graph.edges]
        if payloads and (
            min(payloads) < payload_low - 1e-9
            or max(payloads) > payload_high + 1e-9
        ):
            raise WorkloadError(
                "WorkloadSpec.expected_payload_range_bytes must contain the "
                f"graph's actual payload range [{min(payloads)}, "
                f"{max(payloads)}], got [{payload_low}, {payload_high}]"
            )
        scale = _finite(self.compute_scale, "compute_scale")
        if scale <= 0.0:
            raise WorkloadError(
                f"WorkloadSpec.compute_scale must be positive, got {scale}"
            )

    @staticmethod
    def _range(
        value: tuple[float, float], field_name: str
    ) -> tuple[float, float]:
        if not isinstance(value, tuple) or len(value) != 2:
            raise WorkloadError(
                f"WorkloadSpec.{field_name} must be a (low, high) tuple, "
                f"got {value!r}"
            )
        low = _finite(value[0], f"WorkloadSpec.{field_name}[0]")
        high = _finite(value[1], f"WorkloadSpec.{field_name}[1]")
        if low > high:
            raise WorkloadError(
                f"WorkloadSpec.{field_name} must be ordered low <= high, "
                f"got {value!r}"
            )
        return low, high

    # -- derived views ---------------------------------------------------

    @property
    def tasks(self) -> tuple[str, ...]:
        """Task names in graph declaration order."""
        return self.graph.task_names

    @property
    def task_count(self) -> int:
        """Number of tasks in the DAG."""
        return len(self.graph.tasks)

    @property
    def total_compute_ms(self) -> float:
        """Sum of task compute in reference-core milliseconds (not makespan)."""
        return float(sum(self.graph.compute_ms.values()))

    @property
    def total_payload_bytes(self) -> float:
        """Sum of all dependency payloads in bytes."""
        return float(sum(float(edge.bytes_uv) for edge in self.graph.edges))

    def allowed_tiers(self, task: str) -> tuple[str, ...]:
        """Tiers a task's security class may run on."""
        if task not in self.graph.compute_ms:
            raise WorkloadError(
                f"task {task!r} is not in WorkloadSpec {self.name!r}"
            )
        task_class = self.task_classes[task]
        return tuple(self.tier_constraints[task_class])

    def eligible_hosts(
        self, state: ContinuumState
    ) -> dict[str, tuple[str, ...]]:
        """Task -> hosts in ``state`` whose tier the task may use.

        Raises when a task's class admits no host in the state: a security
        mask that empties the feasible set is a configuration error, not a
        shielding decision, and must not be hidden as an empty tuple.
        """
        if not isinstance(state, ContinuumState):
            raise WorkloadError(
                "eligible_hosts requires a ContinuumState, got "
                f"{type(state).__name__}"
            )
        tier_of = state.tier_of
        eligible: dict[str, tuple[str, ...]] = {}
        for task in self.tasks:
            allowed = self.allowed_tiers(task)
            hosts = tuple(
                host for host in state.host_ids if tier_of[host] in allowed
            )
            if not hosts:
                raise WorkloadError(
                    f"task {task!r} (class {self.task_classes[task]!r}) "
                    f"allows tiers {allowed} but no host in the state has "
                    "one of them"
                )
            eligible[task] = hosts
        return eligible

    def describe(self) -> dict[str, Any]:
        """JSON-safe description for a trace header or a results row."""
        compute = list(self.graph.compute_ms.values())
        payloads = [float(edge.bytes_uv) for edge in self.graph.edges]
        return {
            "name": self.name,
            "shape": self.shape,
            "description": self.description,
            "compute_scale": self.compute_scale,
            "tasks": [
                {
                    "name": task,
                    "compute_ms": float(self.graph.compute_ms[task]),
                    "class": self.task_classes[task],
                    "allowed_tiers": list(self.allowed_tiers(task)),
                }
                for task in self.tasks
            ],
            "task_count": self.task_count,
            "edges": [
                {
                    "src": edge.src,
                    "dst": edge.dst,
                    "bytes_uv": float(edge.bytes_uv),
                }
                for edge in self.graph.edges
            ],
            "edge_count": len(self.graph.edges),
            "total_compute_ms": self.total_compute_ms,
            "compute_min_ms": float(min(compute)),
            "compute_max_ms": float(max(compute)),
            "expected_compute_range_ms": list(self.expected_compute_range_ms),
            "total_payload_bytes": self.total_payload_bytes,
            "payload_min_bytes": float(min(payloads)) if payloads else 0.0,
            "payload_max_bytes": float(max(payloads)) if payloads else 0.0,
            "expected_payload_range_bytes": list(
                self.expected_payload_range_bytes
            ),
            "tier_constraints": {
                task_class: list(allowed)
                for task_class, allowed in self.tier_constraints.items()
            },
        }


# ---------------------------------------------------------------------------
# W1: the unidentifiable micro-DAG
# ---------------------------------------------------------------------------


def _micro_telemetry() -> WorkloadSpec:
    """W1 ``MicroTelemetry4``: the 4-task 8-microsecond serial chain.

    This is the minimal baseline workload shape: a four-task telemetry chain in
    which each task costs 8 us of compute on the reference core. It exists to
    prove the gate detects that placement cannot be resolved at this scale,
    not to be placed well. Every task may run on any tier.

    The 256-byte edge payloads are negligible (0.002 ms at the slowest
    emulated link) and are present only so the graph has the payload
    structure a real telemetry chain would have.
    """
    names = (
        "telemetry_capture",
        "telemetry_parse",
        "telemetry_validate",
        "telemetry_forward",
    )
    graph = TaskGraph.chain(names, 0.008, edge_bytes=256.0)
    return WorkloadSpec(
        name="MicroTelemetry4",
        graph=graph,
        shape="serial",
        description="4-task 8 us telemetry chain; unidentifiable micro-DAG",
        task_classes={task: "telemetry" for task in names},
        tier_constraints={"telemetry": TIERS},
        expected_compute_range_ms=(0.008, 0.008),
        expected_payload_range_bytes=(256.0, 256.0),
    )


# ---------------------------------------------------------------------------
# W2: the compute- and bandwidth-intensive pipeline
# ---------------------------------------------------------------------------


def _video_ocr_pipeline() -> WorkloadSpec:
    """W2 ``VideoOcrPipeline6``: a 6-task video OCR / object-detection DAG.

    Compute is in the 40-250 ms range and every cross-host edge carries
    50 KB-2 MB, matching the canonical continuum workload specification. The two
    inference branches (object detection and OCR) are concurrent -- they
    depend only on the decoded frames -- so co-locating them charges the
    twin's contention term, which is what makes packing a bad idea on a
    low-core tier. Every task may run on any tier: this workload exercises
    placement through compute and bandwidth, not through the security mask.
    """
    tasks = (
        ("video_ingest", 40.0),
        ("frame_decode", 180.0),
        ("object_detect", 250.0),
        ("ocr_infer", 220.0),
        ("result_fusion", 65.0),
        ("alert_dispatch", 45.0),
    )
    edges = (
        Edge("video_ingest", "frame_decode", 2_000_000.0),  # 2 MB raw chunk
        Edge("frame_decode", "object_detect", 1_500_000.0),  # decoded frames
        Edge("frame_decode", "ocr_infer", 800_000.0),  # OCR-sized frames
        Edge("object_detect", "result_fusion", 256_000.0),  # detections
        Edge("ocr_infer", "result_fusion", 131_072.0),  # 128 KiB transcripts
        Edge("result_fusion", "alert_dispatch", 51_200.0),  # 50 KiB alert
    )
    graph = TaskGraph(
        tasks=tuple(Task(name, compute) for name, compute in tasks),
        edges=edges,
    )
    classes = {
        "video_ingest": "ingest",
        "frame_decode": "perception",
        "object_detect": "perception",
        "ocr_infer": "perception",
        "result_fusion": "fusion",
        "alert_dispatch": "dispatch",
    }
    return WorkloadSpec(
        name="VideoOcrPipeline6",
        graph=graph,
        shape="diamond",
        description="6-task video OCR / object detection pipeline",
        task_classes=classes,
        tier_constraints={
            "ingest": TIERS,
            "perception": TIERS,
            "fusion": TIERS,
            "dispatch": TIERS,
        },
        expected_compute_range_ms=(40.0, 250.0),
        expected_payload_range_bytes=(50_000.0, 2_000_000.0),
    )


# ---------------------------------------------------------------------------
# W3: the security-constrained streaming analytics DAG
# ---------------------------------------------------------------------------


def _medical_stream_analytics() -> WorkloadSpec:
    """W3 ``MedicalStreamAnalytics8``: 8-task parallel medical streaming.

    Three parallel branches (vitals, labs, imaging) run concurrently, so the
    contention term has real work to do, and a two-stage merge. The security
    mask is the HIPAA/GDPR reading of the blueprint's W3: raw and derived PHI
    may run only on the on-premise ``edge`` and ``fog`` tiers, while the
    de-identified aggregate may go anywhere. Cloud actors are therefore
    ineligible for seven of the eight tasks, which is exactly the pressure
    ``TwinShield``'s hard mask must survive; a mask that empty-handedly
    removed every host would be a configuration error (``eligible_hosts``
    raises), and a mask that removed only the *preferred* host is what makes
    the security gate observable in E5.
    """
    tasks = (
        ("ingest_vitals", 30.0),
        ("parse_vitals", 60.0),
        ("parse_labs", 75.0),
        ("parse_imaging", 90.0),
        ("vitals_anomaly", 120.0),
        ("lab_risk_score", 150.0),
        ("deidentify_phi", 80.0),
        ("stream_aggregate", 45.0),
    )
    edges = (
        Edge("ingest_vitals", "parse_vitals", 25_600.0),
        Edge("ingest_vitals", "parse_labs", 40_960.0),
        Edge("ingest_vitals", "parse_imaging", 1_048_576.0),  # 1 MB study
        Edge("parse_vitals", "vitals_anomaly", 204_800.0),
        Edge("parse_labs", "lab_risk_score", 51_200.0),
        Edge("parse_imaging", "deidentify_phi", 2_097_152.0),  # 2 MB study
        Edge("vitals_anomaly", "stream_aggregate", 12_288.0),
        Edge("lab_risk_score", "stream_aggregate", 20_480.0),
        Edge("deidentify_phi", "stream_aggregate", 26_624.0),
    )
    graph = TaskGraph(
        tasks=tuple(Task(name, compute) for name, compute in tasks),
        edges=edges,
    )
    classes = {
        "ingest_vitals": "phi_raw",
        "parse_vitals": "phi_raw",
        "parse_labs": "phi_raw",
        "parse_imaging": "phi_raw",
        "vitals_anomaly": "phi_derived",
        "lab_risk_score": "phi_derived",
        "deidentify_phi": "phi_derived",
        "stream_aggregate": "deidentified",
    }
    return WorkloadSpec(
        name="MedicalStreamAnalytics8",
        graph=graph,
        shape="fork_join",
        description="8-task streaming analytics under HIPAA/GDPR tiers",
        task_classes=classes,
        tier_constraints={
            "phi_raw": ("edge", "fog"),
            "phi_derived": ("edge", "fog"),
            "deidentified": TIERS,
        },
        expected_compute_range_ms=(30.0, 150.0),
        expected_payload_range_bytes=(12_288.0, 2_097_152.0),
    )


#: The three representative workloads, built once at import.
W1: WorkloadSpec = _micro_telemetry()
W2: WorkloadSpec = _video_ocr_pipeline()
W3: WorkloadSpec = _medical_stream_analytics()

#: Registry keyed by experiment id; the full names are accepted by
#: :func:`get_workload` as aliases.
WORKLOADS: dict[str, WorkloadSpec] = {"W1": W1, "W2": W2, "W3": W3}


def get_workload(name: str) -> WorkloadSpec:
    """Look up a workload by experiment id (``W1``) or full name.

    Case-insensitive; surrounding whitespace is ignored. Raises
    ``WorkloadError`` naming the available workloads for an unknown key.
    """
    if not isinstance(name, str) or not name.strip():
        raise WorkloadError(
            f"workload name must be a non-empty string, got {name!r}"
        )
    key = name.strip()
    if key in WORKLOADS:
        return WORKLOADS[key]
    if key.upper() in WORKLOADS:
        return WORKLOADS[key.upper()]
    for workload in WORKLOADS.values():
        if workload.name.lower() == key.lower():
            return workload
    try:
        from fogbus6_core.continuum.alibaba_live import ALIBABA_LIVE_WORKLOADS

        if key in ALIBABA_LIVE_WORKLOADS:
            return ALIBABA_LIVE_WORKLOADS[key]
        if key.upper() in ALIBABA_LIVE_WORKLOADS:
            return ALIBABA_LIVE_WORKLOADS[key.upper()]
        for workload in ALIBABA_LIVE_WORKLOADS.values():
            if workload.name.lower() == key.lower():
                return workload
    except Exception:
        pass
    raise WorkloadError(
        f"unknown workload {name!r}; known: "
        f"{sorted(WORKLOADS)} and {sorted(w.name for w in WORKLOADS.values())}"
    )


# ---------------------------------------------------------------------------
# the compute sweep
# ---------------------------------------------------------------------------


def scale_compute(workload: WorkloadSpec, factor: float) -> WorkloadSpec:
    """Return ``workload`` with every task's compute multiplied by ``factor``.

    This is the sweep variable that decides whether placement is identifiable
    at all. Scaling compute leaves the DAG shape, the payloads (bandwidth
    cost does not grow with compute), the security mask and the workload name
    unchanged, and records the cumulative factor in ``compute_scale`` so a
    results row can recover it.

    Args:
        workload: the base workload.
        factor: dimensionless multiplier; finite and strictly positive. The
            returned workload's tasks are ``compute_ms * factor``.

    Raises:
        WorkloadError: ``workload`` is not a ``WorkloadSpec`` or ``factor`` is
            not finite and positive; the message names the field.
    """
    if not isinstance(workload, WorkloadSpec):
        raise WorkloadError(
            "scale_compute requires a WorkloadSpec, got "
            f"{type(workload).__name__}"
        )
    multiplier = _finite(factor, "factor")
    if multiplier <= 0.0:
        raise WorkloadError(f"factor must be positive, got {multiplier}")
    graph = workload.graph
    scaled = TaskGraph(
        tasks=tuple(
            Task(task.name, float(task.compute_ms) * multiplier)
            for task in graph.tasks
        ),
        edges=tuple(graph.edges),
    )
    low, high = workload.expected_compute_range_ms
    return replace(
        workload,
        graph=scaled,
        expected_compute_range_ms=(low * multiplier, high * multiplier),
        compute_scale=workload.compute_scale * multiplier,
    )


# ---------------------------------------------------------------------------
# placement-range measurement (the Delta(W) probe)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PlacementRange:
    """``Delta(W)`` over one family of constraint-respecting placements.

    All times are milliseconds. ``best`` and ``worst`` are the assignments
    that attained the minimum and maximum; they are stored so a reader can
    audit a surprising range instead of re-deriving it. ``family`` says which
    family was enumerated and ``network_included`` says whether any cross-host
    transfer was charged (the fused family never charges one).
    """

    workload: str
    family: str
    minimum_ms: float
    maximum_ms: float
    best: Mapping[str, str]
    worst: Mapping[str, str]
    placements: int
    network_included: bool
    compute_scale: float

    def __post_init__(self) -> None:
        if self.family not in PLACEMENT_FAMILIES:
            raise WorkloadError(
                f"PlacementRange.family must be one of {PLACEMENT_FAMILIES}, "
                f"got {self.family!r}"
            )
        if not math.isfinite(self.minimum_ms) or not math.isfinite(
            self.maximum_ms
        ):
            raise WorkloadError(
                "PlacementRange bounds must be finite, got "
                f"[{self.minimum_ms}, {self.maximum_ms}]"
            )
        if self.minimum_ms > self.maximum_ms:
            raise WorkloadError(
                "PlacementRange.minimum_ms must not exceed maximum_ms, got "
                f"[{self.minimum_ms}, {self.maximum_ms}]"
            )
        if self.placements <= 0:
            raise WorkloadError(
                "PlacementRange.placements must be positive, got "
                f"{self.placements}"
            )

    @property
    def range_ms(self) -> float:
        """``Delta(W) = max_a J(a) - min_a J(a)`` in milliseconds."""
        return self.maximum_ms - self.minimum_ms

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe row for a trace or a results table."""
        return {
            "workload": self.workload,
            "family": self.family,
            "minimum_ms": self.minimum_ms,
            "maximum_ms": self.maximum_ms,
            "range_ms": self.range_ms,
            "placements": self.placements,
            "network_included": self.network_included,
            "compute_scale": self.compute_scale,
            "best": dict(self.best),
            "worst": dict(self.worst),
        }

    def trace_metrics(self) -> TraceMetrics:
        """Sealed trace metrics for this probe: provenance ``twin``.

        The ranges are ``evaluate_makespan`` predictions, so they are model
        output and never measurements. Sealing them here means a
        ``TraceWriter`` cannot record them as ``live`` even if a caller asks;
        pass the result to ``add_episode(metrics=...)`` instead of a bare
        mapping and the provenance travels with the numbers.
        """
        return TraceMetrics.from_twin(self.to_dict())


def placement_range_ms(
    workload: WorkloadSpec,
    state: ContinuumState,
    *,
    family: str = "fused",
    params: ModelParams = DEFAULT_PARAMS,
    max_placements: int = 200_000,
) -> PlacementRange:
    """Measure ``Delta(W)`` over the fused or the all-placements family.

    ``family="fused"`` enumerates the assignments that put every task on the
    same actor, for every actor eligible for every task. It is the family the
    online gate chooses within for a micro-DAG and it isolates the
    compute-attributable range: same-host dependencies cost exactly zero, so
    no link delay is charged.

    ``family="all"`` enumerates every assignment whose hosts are eligible for
    the task under the workload's tier constraints -- the certificate's
    ``A_safe``. It charges the link delays the twin model declares, so its
    range includes the network-attributable component (the live transport
    does not charge them; see ``tiers.py``). The two families are not
    interchangeable; ``network_included`` records which one produced a row.

    Enumeration is exhaustive and deterministic (tasks in DAG order, hosts in
    state order, ``itertools.product``). There is no sampling: if the family
    is larger than ``max_placements`` the call raises instead of silently
    reporting a sampled range, because a sampled extremum understates the
    range.

    Args:
        workload: the workload to place.
        state: the continuum to place it on.
        family: ``"fused"`` (single-actor placements) or ``"all"``.
        params: twin model constants used for every evaluation.
        max_placements: upper bound on the number of placements evaluated.

    Raises:
        WorkloadError: ``workload``/``state`` is the wrong type, ``family``
            is unknown, ``max_placements`` is not positive, the tier mask
            empties the feasible set, or the family exceeds
            ``max_placements``.
    """
    if not isinstance(workload, WorkloadSpec):
        raise WorkloadError(
            "placement_range_ms requires a WorkloadSpec, got "
            f"{type(workload).__name__}"
        )
    if not isinstance(state, ContinuumState):
        raise WorkloadError(
            "placement_range_ms requires a ContinuumState, got "
            f"{type(state).__name__}"
        )
    if family not in PLACEMENT_FAMILIES:
        raise WorkloadError(
            f"family must be one of {PLACEMENT_FAMILIES}, got {family!r}"
        )
    if (
        isinstance(max_placements, bool)
        or not isinstance(max_placements, int)
        or max_placements <= 0
    ):
        raise WorkloadError(
            f"max_placements must be a positive integer, got {max_placements!r}"
        )
    eligible = workload.eligible_hosts(state)
    tasks = workload.tasks
    if family == "fused":
        shared = tuple(
            host
            for host in eligible[tasks[0]]
            if all(host in eligible[task] for task in tasks)
        )
        if not shared:
            raise WorkloadError(
                "no actor is eligible for every task; the fused family is "
                "empty, so a fused placement cannot be evaluated"
            )
        assignments = [{task: host for task in tasks} for host in shared]
    else:
        total = 1
        for task in tasks:
            total *= len(eligible[task])
        if total > max_placements:
            raise WorkloadError(
                f"the all-placements family has {total} placements, above "
                f"max_placements={max_placements}; pass an explicit cap only "
                "if you accept that the reported range is of a family that "
                "large, or measure the fused family instead"
            )
        assignments = [
            dict(zip(tasks, combination, strict=True))
            for combination in itertools.product(
                *(eligible[task] for task in tasks)
            )
        ]

    best: dict[str, str] | None = None
    worst: dict[str, str] | None = None
    minimum = math.inf
    maximum = -math.inf
    for assignment in assignments:
        makespan = evaluate_makespan(
            workload.graph, assignment, state, params=params
        ).makespan_ms
        if makespan < minimum:
            minimum = makespan
            best = assignment
        if makespan > maximum:
            maximum = makespan
            worst = assignment
    if best is None or worst is None:  # pragma: no cover - emptiness guarded
        raise WorkloadError(
            "the placement family was empty; nothing to measure"
        )
    return PlacementRange(
        workload=workload.name,
        family=family,
        minimum_ms=float(minimum),
        maximum_ms=float(maximum),
        best=best,
        worst=worst,
        placements=len(assignments),
        network_included=family == "all",
        compute_scale=workload.compute_scale,
    )
