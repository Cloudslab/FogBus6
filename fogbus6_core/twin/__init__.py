"""Contention- and network-aware digital twin.

This package is the executable Section 4.1/4.2 model that the certificate
(``fogbus6_core.pramana``), the shield (``fogbus6_core.scheduler``) and the
runtime gate all evaluate against. It has three modules:

``models``
    Task graphs, the contention-aware service time, the CNO/DoS-aware transfer
    time, the longest-path makespan recurrence, and the capacity-normalised load
    projection the shield uses at every placement step.
``calibrator``
    Exponential (``alpha = 0.25``) online estimates of execution, network and
    queue timing, plus the split-conformal residual window.
``snapshot``
    Immutable ``TwinSnapshot`` construction/forking and ``TwinBackend``, the
    counterfactual makespan predictor.

Published API for dependent work packages
-----------------------------------------

``TwinShield`` imports the load projection from here::

    from fogbus6_core.twin import CapacityModel, projected_loads

    # state: contracts.ContinuumState; assignment: task -> host (may be partial)
    loads = projected_loads(state, assignment, workload.compute_ms)
    # or, bound once per snapshot:
    loads = CapacityModel(state).loads(assignment, workload.compute_ms)

Both return ``{host_id: L_j}`` with
``L_j = (q_j + sum of placed demand on j) / mu_j`` (dimensionless; not clipped
to [0, 1]). ``CapacityModel(..., use_degraded_rate=True)`` divides by
``mu_j * (1 - phi_hijack_j)`` instead, when the shield wants the capacity that
survives a T1496 hijack.

Work Packages 2 and 3 also use ``evaluate_makespan`` (or ``TwinBackend``) for
``J_phys``, ``dispatch_cost_ms`` for the fused-vs-standard dispatch accounting,
and ``TwinCalibrator.conformal_quantile`` for the conformal Dyna-Twin gate.

All public functions and classes carry unit-annotated docstrings. Times are
milliseconds, payloads bytes, bandwidth bytes per millisecond. The physics
module deliberately imports neither numpy nor torch (the master evaluates it on
the hot path and torch is an optional extra).
"""

from __future__ import annotations

from fogbus6_core.twin.calibrator import (
    ALPHA,
    DEFAULT_CONFORMAL_ALPHA,
    DEFAULT_MIN_SAMPLES,
    CalibrationUpdate,
    ConformalCalibrator,
    RunningEstimate,
    TransitionObservation,
    TwinCalibrationError,
    TwinCalibrator,
)
from fogbus6_core.twin.models import (
    CNO_OVERHEAD,
    DEFAULT_MAX_HIJACK_LOSS,
    DEFAULT_PARAMS,
    DISPATCH_MS,
    CapacityModel,
    CycleError,
    DegenerateBandwidthError,
    DispatchMode,
    DispatchModeError,
    Edge,
    FusedModePlacementError,
    HijackLossError,
    IncompletePlacementError,
    MakespanReport,
    MissingLinkError,
    ModelParams,
    OverrideError,
    Task,
    TaskGraph,
    TaskGraphError,
    TwinModelError,
    UnknownHostError,
    UnknownTaskError,
    concurrent_siblings,
    dispatch_cost_ms,
    effective_parallelism,
    evaluate_makespan,
    makespan_ms,
    projected_loads,
    service_time_ms,
    sibling_demand_ms,
    transfer_time_ms,
)
from fogbus6_core.twin.snapshot import (
    SnapshotError,
    TwinBackend,
    TwinPrediction,
    build_snapshot,
    fork_snapshot,
)

__all__ = [
    # models: physics
    "CNO_OVERHEAD",
    "DEFAULT_MAX_HIJACK_LOSS",
    "DISPATCH_MS",
    "DEFAULT_PARAMS",
    "CapacityModel",
    "DispatchMode",
    "Edge",
    "MakespanReport",
    "ModelParams",
    "Task",
    "TaskGraph",
    "concurrent_siblings",
    "dispatch_cost_ms",
    "effective_parallelism",
    "evaluate_makespan",
    "makespan_ms",
    "projected_loads",
    "service_time_ms",
    "sibling_demand_ms",
    "transfer_time_ms",
    # models: errors
    "CycleError",
    "DegenerateBandwidthError",
    "DispatchModeError",
    "FusedModePlacementError",
    "HijackLossError",
    "IncompletePlacementError",
    "MissingLinkError",
    "OverrideError",
    "TaskGraphError",
    "TwinModelError",
    "UnknownHostError",
    "UnknownTaskError",
    # calibration
    "ALPHA",
    "DEFAULT_CONFORMAL_ALPHA",
    "DEFAULT_MIN_SAMPLES",
    "CalibrationUpdate",
    "ConformalCalibrator",
    "RunningEstimate",
    "TransitionObservation",
    "TwinCalibrationError",
    "TwinCalibrator",
    # snapshots
    "SnapshotError",
    "TwinBackend",
    "TwinPrediction",
    "build_snapshot",
    "fork_snapshot",
]
