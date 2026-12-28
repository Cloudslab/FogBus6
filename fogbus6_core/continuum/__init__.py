"""The emulated heterogeneous continuum, its workloads and its attack traces.

This package is the experimental substrate of FogBus6. It replaces
static offline traces with three components an experiment
can actually vary:

``tiers``
    A validated, fully configurable multi-tier continuum: six actors across
    ``edge``/``fog``/``cloud`` with service-rate heterogeneity ``h = 6``, a
    complete directed link matrix with configurable declared latency and
    bandwidth (consumed by the twin model, not by the live transport), and
    helpers that apply runtime degradation (T1498 bandwidth loss, T1496
    capacity loss) to a ``ContinuumState``.
``workloads``
    The three representative DAGs W1 (4-task 8 us telemetry chain, the
    unidentifiable micro-DAG), W2 (6-task video OCR pipeline, compute- and
    bandwidth-intensive) and W3 (8-task medical streaming analytics under
    HIPAA/GDPR tier constraints), each carrying its security mask, its
    declared ranges, a ``describe()`` row for results, a compute-scaling
    helper for the regime sweep and a placement-range probe.
``injectors``
    Reproducible MITRE ATT&CK for Containers injections -- T1204.003, T1496,
    T1498 -- that fold into both the physical and the security plane, plus a
    ``ScenarioSchedule`` that replays them from a seed.
``trace``
    The JSONL record format for experiments: a header that must declare
    ``live`` / ``twin`` / ``synthetic`` provenance, then per-episode records
    that may be downgraded but never upgraded.

Honesty
=======

The actors of the emulated continuum are processes on **one host**. Service
rates and link delays are declared data that the **twin model** evaluates;
nothing in the live runtime or transport applies them, and an opt-in
delay/pacing/cost hook for live actors does not exist yet (see the known gap
in ``tiers``). The tier constants are assumptions unless the provenance table
in ``tiers`` marks them ``measured``. The trace format exists so that a
twin-predicted or synthetic episode cannot be recorded as a live one.

Typical wiring::

    from fogbus6_core.continuum import (
        ContinuumProfile, build_state, make_snapshot,
        get_workload, scale_compute, placement_range_ms,
        ScenarioSchedule,
    )

    profile = ContinuumProfile.emulated()          # canonical 6-host continuum
    state = build_state(profile, timestamp_ms=0.0)
    snapshot = make_snapshot(state)
    workload = get_workload("W2")
    delta = placement_range_ms(workload, state, family="fused")
    heavy = scale_compute(workload, 4.0)
    schedule = ScenarioSchedule.randomized(
        seed=7, hosts=state.host_ids, episodes=range(4)
    )
"""

from __future__ import annotations

# The application catalogue registers itself into WORKLOADS here rather than in
# workloads.py, so that module stays the anchors and this one grows.
from fogbus6_core.continuum.applications import (
    DEFOG_TRAFFIC_ONNX5,
    PHYSIONET_MITBIH6,
    S08,
    S50,
    S51,
    SURVEILLANCE_CASCADE9,
    register_applications,
)

# The data-driven catalogue: several applications, one row each.
from fogbus6_core.continuum.catalogue import (
    CATALOGUE,
    SPECS,
    register_catalogue,
)
from fogbus6_core.continuum.injectors import (
    DEFAULT_HIJACK_SEVERITY,
    INJECTABLE_TECHNIQUES,
    InjectionError,
    InjectionOutcome,
    InjectionPlan,
    ScenarioSchedule,
    inject_cpu_hijack,
    inject_network_dos,
    inject_unsigned_image,
)
from fogbus6_core.continuum.tiers import (
    ASSUMED,
    DEFAULT_ACCOUNTING_WINDOW_MS,
    DEFAULT_BANDWIDTH_BYTES_PER_MS,
    DEFAULT_LATENCY_MS,
    DEFAULT_LINK_TEMPLATES,
    DEFAULT_TIER_LAYOUT,
    MEASURED,
    TIER_CONSTANTS,
    ConstantProvenance,
    ContinuumProfile,
    ContinuumProfileError,
    DegradationError,
    TierProfile,
    apply_bandwidth_loss,
    apply_capacity_loss,
    build_state,
    make_snapshot,
)
from fogbus6_core.continuum.trace import (
    HEADER_KIND,
    TRACE_PROVENANCES,
    Trace,
    TraceFormatError,
    TraceHeader,
    TraceMetrics,
    TraceRecord,
    TraceWriter,
    read_trace,
    twin_metrics,
    write_trace,
)
from fogbus6_core.continuum.workloads import (
    PLACEMENT_FAMILIES,
    W1,
    W2,
    W3,
    WORKLOADS,
    PlacementRange,
    WorkloadError,
    WorkloadSpec,
    get_workload,
    placement_range_ms,
    scale_compute,
)

register_applications()
register_catalogue()

from fogbus6_core.continuum.alibaba_live import (  # noqa: E402
    ALIBABA_LIVE_JSON_PATH,
    ALIBABA_LIVE_RAW_ROWS,
    ALIBABA_LIVE_WORKLOAD_IDS,
    ALIBABA_LIVE_WORKLOADS,
    ALL_LIVE_35_WORKLOAD_IDS,
    LIVE_APP_BY_WORKLOAD_ID,
    LIVE_CATALOG_WORKLOAD_IDS,
    LIVE_WORKLOAD_ID_BY_APP,
    get_live_workload,
)

__all__ = [
    # tiers
    "ASSUMED",
    "DEFAULT_ACCOUNTING_WINDOW_MS",
    "DEFAULT_BANDWIDTH_BYTES_PER_MS",
    "DEFAULT_LATENCY_MS",
    "DEFAULT_LINK_TEMPLATES",
    "DEFAULT_TIER_LAYOUT",
    "MEASURED",
    "TIER_CONSTANTS",
    "ConstantProvenance",
    "ContinuumProfile",
    "ContinuumProfileError",
    "DegradationError",
    "TierProfile",
    "apply_bandwidth_loss",
    "apply_capacity_loss",
    "build_state",
    "make_snapshot",
    # workloads & live 35-DAG suite
    "ALIBABA_LIVE_JSON_PATH",
    "ALIBABA_LIVE_RAW_ROWS",
    "ALIBABA_LIVE_WORKLOADS",
    "ALIBABA_LIVE_WORKLOAD_IDS",
    "ALL_LIVE_35_WORKLOAD_IDS",
    "CATALOGUE",
    "LIVE_APP_BY_WORKLOAD_ID",
    "LIVE_CATALOG_WORKLOAD_IDS",
    "LIVE_WORKLOAD_ID_BY_APP",
    "PLACEMENT_FAMILIES",
    "S08",
    "S50",
    "S51",
    "SPECS",
    "SURVEILLANCE_CASCADE9",
    "DEFOG_TRAFFIC_ONNX5",
    "PHYSIONET_MITBIH6",
    "W1",
    "W2",
    "W3",
    "WORKLOADS",
    "PlacementRange",
    "WorkloadError",
    "WorkloadSpec",
    "get_live_workload",
    "get_workload",
    "placement_range_ms",
    "scale_compute",
    # injectors
    "DEFAULT_HIJACK_SEVERITY",
    "INJECTABLE_TECHNIQUES",
    "InjectionError",
    "InjectionOutcome",
    "InjectionPlan",
    "ScenarioSchedule",
    "inject_cpu_hijack",
    "inject_network_dos",
    "inject_unsigned_image",
    # trace
    "HEADER_KIND",
    "TRACE_PROVENANCES",
    "Trace",
    "TraceFormatError",
    "TraceHeader",
    "TraceMetrics",
    "TraceRecord",
    "TraceWriter",
    "read_trace",
    "twin_metrics",
    "write_trace",
]
