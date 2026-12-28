"""Immutable twin snapshots, isolated forks, and the predictive backend.

A :class:`~fogbus6_core.contracts.TwinSnapshot` is Darpan's branch point
``Q_t``: the frozen continuum state, the security plane's view, the identity of
the model that produced it, and the seed that makes a branch reproducible.
This module owns the *construction* and *forking* of those records, plus
:class:`TwinBackend`, the counterfactual evaluator that answers "what would the
makespan be if this placement ran against this snapshot?" without executing
anything.

Design rules:

* **Snapshots are immutable.** Building and forking use the frozen contract
  record; a fork never aliases a mapping it could later mutate. The parent's
  ``snapshot_id``, ``state``, ``security``, ``model_version``, ``calibration``
  and ``seed`` are provably unchanged after a fork.
* **No silent model mixing.** The backend evaluates exactly the physics in
  ``fogbus6_core.twin.models``; when a calibrator has observations for a
  channel it *overrides that primitive* (execution, queue wait, or link delay)
  and reports the calibrated interval. It never blends calibrated and modelled
  values within one primitive.
* **Deterministic.** No RNG is consumed here. ``TwinSnapshot.seed`` is carried
  for stochastic rollout extensions that fork snapshots; this module
  documents that it does not consume it.
* **No hidden fallbacks.** A placement naming an unknown host, a missing link,
  or a malformed calibration mapping raises rather than being repaired.

Units are milliseconds and bytes throughout, matching the contracts.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from fogbus6_core.contracts import (
    Action,
    ContinuumState,
    Placement,
    RoutingMode,
    SecurityState,
    TwinSnapshot,
)
from fogbus6_core.twin.calibrator import (
    DEFAULT_CONFORMAL_ALPHA,
    TwinCalibrator,
)
from fogbus6_core.twin.models import (
    DEFAULT_PARAMS,
    DispatchMode,
    DispatchModeError,
    ModelParams,
    TaskGraph,
    UnknownHostError,
    _fast_makespan_ms,
    evaluate_makespan,
)

__all__ = [
    "TwinBackend",
    "TwinPrediction",
    "build_snapshot",
    "fork_snapshot",
]


class SnapshotError(ValueError):
    """A snapshot cannot be built or forked from the supplied inputs."""


# ---------------------------------------------------------------------------
# construction
# ---------------------------------------------------------------------------


def build_snapshot(
    state: ContinuumState,
    *,
    security: SecurityState | None = None,
    model_version: str = "unfitted",
    calibration: Mapping[str, float] | None = None,
    seed: int = 0,
    snapshot_id: str | None = None,
    created_at_ms: float | None = None,
) -> TwinSnapshot:
    """Build an immutable ``TwinSnapshot`` from a continuum state.

    Args:
        state: the frozen physical plane (``ContinuumState``).
        security: the security plane's view; defaults to an empty
            ``SecurityState`` (no events, no quarantine). Pass the live one
            whenever the twin is used for a placement decision.
        model_version: identifier of the fitted model (stored verbatim).
        calibration: all-float mapping summarising the calibrator; normally
            ``TwinCalibrator.calibration_dict()``. Values must be finite.
        seed: non-negative integer carried for reproducible forks.
        snapshot_id: explicit id. Defaults to
            ``"snap-<generation>-<created_at_ms:g>"``, which is deterministic
            but not unique across two snapshots of the same generation and
            timestamp; pass an explicit id when branching.
        created_at_ms: snapshot clock in milliseconds. Defaults to
            ``state.timestamp_ms`` so a replay from a recorded state is
            reproducible.

    Raises:
        SnapshotError: ``state`` is not a ``ContinuumState``, ``security`` is
            not a ``SecurityState``, or ``created_at_ms`` is invalid.
        ValueError: a contract validation failure (empty id, negative seed,
            non-finite calibration value).
    """
    if not isinstance(state, ContinuumState):
        raise SnapshotError(
            f"state must be a ContinuumState, got {type(state).__name__}"
        )
    if security is not None and not isinstance(security, SecurityState):
        raise SnapshotError(
            f"security must be a SecurityState, got {type(security).__name__}"
        )
    if snapshot_id is None:
        stamp = state.timestamp_ms if created_at_ms is None else created_at_ms
        if not isinstance(stamp, (int, float)) or isinstance(stamp, bool):
            raise SnapshotError(
                f"created_at_ms must be numeric, got {type(stamp).__name__}"
            )
        snapshot_id = f"snap-{state.generation}-{float(stamp):g}"
    stamp = state.timestamp_ms if created_at_ms is None else created_at_ms
    payload = _calibration_map(calibration)
    return TwinSnapshot(
        snapshot_id=snapshot_id,
        created_at_ms=stamp,
        state=state,
        security=security if security is not None else SecurityState(),
        model_version=model_version,
        calibration=payload,
        seed=seed,
    )


def fork_snapshot(
    snapshot: TwinSnapshot,
    *,
    snapshot_id: str,
    state: ContinuumState | None = None,
    security: SecurityState | None = None,
    calibration: Mapping[str, float] | None = None,
    seed: int | None = None,
    created_at_ms: float | None = None,
) -> TwinSnapshot:
    """Derive an isolated branch of ``snapshot``.

    Every argument except ``snapshot_id`` is optional and inherited from the
    parent when omitted. ``snapshot_id`` must differ from the parent's: a fork
    that silently reuses the id would make two different branch points
    indistinguishable in the transition log, which is precisely the aliasing
    the frozen contract exists to prevent.

    The parent is not modified (``TwinSnapshot`` is a frozen dataclass and the
    returned record owns copies of the mapping inputs).

    Raises:
        SnapshotError: ``snapshot`` is not a ``TwinSnapshot``, or the new id
            equals the parent's.
        ValueError: a contract validation failure.
    """
    if not isinstance(snapshot, TwinSnapshot):
        raise SnapshotError(
            f"snapshot must be a TwinSnapshot, got {type(snapshot).__name__}"
        )
    if not isinstance(snapshot_id, str) or not snapshot_id:
        raise SnapshotError("snapshot_id must be a non-empty string")
    if snapshot_id == snapshot.snapshot_id:
        raise SnapshotError(
            f"fork snapshot_id {snapshot_id!r} must differ from the parent's"
        )
    if state is not None and not isinstance(state, ContinuumState):
        raise SnapshotError(
            f"state must be a ContinuumState, got {type(state).__name__}"
        )
    if security is not None and not isinstance(security, SecurityState):
        raise SnapshotError(
            f"security must be a SecurityState, got {type(security).__name__}"
        )
    if calibration is None:
        calibration_payload = dict(snapshot.calibration)
    else:
        calibration_payload = _calibration_map(calibration)
    if seed is None:
        seed = snapshot.seed
    if created_at_ms is None:
        created_at_ms = snapshot.created_at_ms
    return TwinSnapshot(
        snapshot_id=snapshot_id,
        created_at_ms=created_at_ms,
        state=snapshot.state if state is None else state,
        security=snapshot.security if security is None else security,
        model_version=snapshot.model_version,
        calibration=calibration_payload,
        seed=seed,
    )


def _calibration_map(
    calibration: Mapping[str, float] | None,
) -> dict[str, float]:
    if calibration is None:
        return {}
    if not isinstance(calibration, Mapping):
        raise SnapshotError(
            "calibration must be a Mapping[str, float], got "
            f"{type(calibration).__name__}"
        )
    payload: dict[str, float] = {}
    for key, value in calibration.items():
        if not isinstance(key, str) or not key:
            raise SnapshotError(
                f"calibration keys must be non-empty strings, got {key!r}"
            )
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise SnapshotError(
                f"calibration[{key!r}] must be numeric, got "
                f"{type(value).__name__}"
            )
        number = float(value)
        if not math.isfinite(number):
            raise SnapshotError(
                f"calibration[{key!r}] must be finite, got {number!r}"
            )
        payload[key] = number
    return payload


# ---------------------------------------------------------------------------
# prediction
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TwinPrediction:
    """The twin's counterfactual answer for one placement against one snapshot.

    All times are milliseconds. ``makespan_ms`` is the predicted ``J_phys`` of
    the placement on the snapshot's state; ``compute_ms`` and ``transfer_ms``
    are the summed per-task service and per-edge transfer contributions;
    ``dispatch_ms`` is the total dispatch charged across the DAG (the fused-mode
    accounting is documented in ``fogbus6_core.twin.models``).

    ``interval_ms`` is the conformal split-conformal interval around
    ``makespan_ms`` and is ``None`` while the calibrator's residual window has
    fewer than ``min_samples`` observations -- the honest "do not trust a
    synthetic rollout yet" signal, never a zero-width interval. An upper bound
    of ``+inf`` is permitted and means the requested tail probability is too
    small for the number of residuals to certify any finite bound; a gate that
    compares the quantile against a budget will correctly refuse to open.
    ``unsafe_hosts`` names placement targets that the snapshot's security view
    already distrusts; the prediction is still produced (a counterfactual is
    allowed to be unsafe), while ``precommit.valid_at_dispatch`` is what refuses to
    commit it.
    """

    snapshot_id: str
    model_version: str
    makespan_ms: float
    compute_ms: float
    transfer_ms: float
    dispatch_ms: float
    dispatch_mode: str
    critical_path: tuple[str, ...]
    demand_ms: Mapping[str, float]
    unsafe_hosts: tuple[str, ...] = ()
    interval_ms: tuple[float, float] | None = None
    conformal_samples: int = 0

    def __post_init__(self) -> None:
        if not self.snapshot_id:
            raise SnapshotError("TwinPrediction.snapshot_id must be non-empty")
        for name in ("makespan_ms", "compute_ms", "transfer_ms", "dispatch_ms"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise SnapshotError(f"{name} must be numeric")
            if not math.isfinite(value) or value < 0.0:
                raise SnapshotError(f"{name} must be finite and non-negative")
        if self.dispatch_mode not in DispatchMode.ALL:
            raise DispatchModeError(
                f"dispatch_mode must be one of {DispatchMode.ALL}, "
                f"got {self.dispatch_mode!r}"
            )
        if self.interval_ms is not None:
            lower, upper = self.interval_ms
            if math.isnan(lower) or math.isnan(upper):
                raise SnapshotError("interval_ms bounds must not be NaN")
            if lower < 0.0:
                raise SnapshotError("interval_ms lower bound must be >= 0")
            if lower > upper:
                raise SnapshotError(
                    "interval_ms lower bound exceeds upper bound"
                )
            if not lower <= self.makespan_ms <= upper:
                raise SnapshotError(
                    "interval_ms must bracket makespan_ms "
                    f"(got {self.interval_ms} around {self.makespan_ms})"
                )
        if self.conformal_samples < 0:
            raise SnapshotError("conformal_samples must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe representation for experiment records."""
        return {
            "snapshot_id": self.snapshot_id,
            "model_version": self.model_version,
            "makespan_ms": self.makespan_ms,
            "compute_ms": self.compute_ms,
            "transfer_ms": self.transfer_ms,
            "dispatch_ms": self.dispatch_ms,
            "dispatch_mode": self.dispatch_mode,
            "critical_path": list(self.critical_path),
            "demand_ms": dict(self.demand_ms),
            "unsafe_hosts": list(self.unsafe_hosts),
            "interval_ms": None
            if self.interval_ms is None
            else list(self.interval_ms),
            "conformal_samples": self.conformal_samples,
        }


class TwinBackend:
    """Predict ``J_phys`` for a placement against a snapshot, without executing.

    The backend is the twin half of the "TwinBackend vs RealBackend" comparison
    the experiment plan requires. It is deterministic: the same snapshot,
    workload and placement always produce the same number.

    When constructed with a ``TwinCalibrator``, each model primitive for which
    the calibrator holds at least one observation is replaced by the learned
    value (execution time per ``(host, task)``, queue wait per host, transfer
    delay per directed link); the physics is used only where nothing has been
    observed. This is the same override convention as
    ``models.evaluate_makespan`` and is stated in ``TwinPrediction``'s
    ``conformal_samples`` field.

    Args:
        snapshot: the frozen branch point to evaluate against.
        workload: the task graph (``TaskGraph``) of the incoming request.
        calibrator: optional fitted calibrator; ``None`` means pure physics.
        params: model constants (dispatch cost, CNO overhead, contention).
        hijack_loss: optional host -> fractional T1496 capacity loss, normally
            from ``security.siem_dynamic.hijack_loss_by_host``. Keys must be
            hosts of the snapshot's state.
        dispatch_mode: default mode; per-call overrides are allowed.
        conformal_alpha: tail probability used when building the interval.

    Raises:
        SnapshotError: a constructor argument has the wrong type.
        UnknownHostError: ``hijack_loss`` names a host absent from the snapshot.
    """

    def __init__(
        self,
        snapshot: TwinSnapshot,
        workload: TaskGraph,
        *,
        calibrator: TwinCalibrator | None = None,
        params: ModelParams = DEFAULT_PARAMS,
        hijack_loss: Mapping[str, float] | None = None,
        dispatch_mode: str = DispatchMode.STANDARD,
        conformal_alpha: float = DEFAULT_CONFORMAL_ALPHA,
    ) -> None:
        if not isinstance(snapshot, TwinSnapshot):
            raise SnapshotError(
                "snapshot must be a TwinSnapshot, got "
                f"{type(snapshot).__name__}"
            )
        if not isinstance(workload, TaskGraph):
            raise SnapshotError(
                f"workload must be a TaskGraph, got {type(workload).__name__}"
            )
        if calibrator is not None and not isinstance(
            calibrator, TwinCalibrator
        ):
            raise SnapshotError(
                "calibrator must be a TwinCalibrator or None, got "
                f"{type(calibrator).__name__}"
            )
        if not isinstance(params, ModelParams):
            raise SnapshotError(
                f"params must be ModelParams, got {type(params).__name__}"
            )
        if dispatch_mode not in DispatchMode.ALL:
            raise DispatchModeError(
                f"dispatch_mode must be one of {DispatchMode.ALL}, "
                f"got {dispatch_mode!r}"
            )
        losses = dict(hijack_loss or {})
        known = snapshot.state._node_by_id
        for host, loss in losses.items():
            if host not in known:
                raise UnknownHostError(
                    f"hijack_loss references unknown host {host!r}"
                )
            if isinstance(loss, bool) or not isinstance(loss, (int, float)):
                raise SnapshotError(f"hijack_loss[{host!r}] must be numeric")
            number = float(loss)
            if not math.isfinite(number) or number < 0.0:
                raise SnapshotError(
                    f"hijack_loss[{host!r}] must be finite and non-negative"
                )
            losses[host] = number
        self._snapshot = snapshot
        self._workload = workload
        self._calibrator = calibrator
        self._params = params
        self._hijack_loss = losses
        self._dispatch_mode = dispatch_mode
        self._conformal_alpha = float(conformal_alpha)

    # -- properties ------------------------------------------------------

    @property
    def snapshot(self) -> TwinSnapshot:
        """The frozen snapshot every prediction is evaluated against."""
        return self._snapshot

    @property
    def workload(self) -> TaskGraph:
        """The task graph of the request being predicted."""
        return self._workload

    @property
    def calibrator(self) -> TwinCalibrator | None:
        """The fitted calibrator, or ``None`` for pure physics."""
        return self._calibrator

    # -- evaluation ------------------------------------------------------

    def predict(
        self,
        placement: Mapping[str, str] | Placement,
        *,
        dispatch_mode: str | None = None,
    ) -> TwinPrediction:
        """Predict the placement's makespan against the snapshot.

        Args:
            placement: task -> host for every task in the workload.
            dispatch_mode: overrides the constructor's mode for this call
                (``"fused"`` requires a single-host placement).

        Raises:
            ValueError: any physics validation failure (missing task, unknown
                host, missing link, degraded bandwidth, invalid override).
            SnapshotError: ``placement`` is neither a mapping nor a Placement.
        """
        assignment = _assignment(placement)
        mode = self._dispatch_mode if dispatch_mode is None else dispatch_mode
        execution_overrides, queue_overrides, transfer_overrides = (
            self._calibration_overrides(assignment)
        )
        report = evaluate_makespan(
            self._workload,
            assignment,
            self._snapshot.state,
            params=self._params,
            dispatch_mode=mode,
            hijack_loss=self._hijack_loss,
            queue_wait_override_ms=queue_overrides,
            execution_override_ms=execution_overrides,
            transfer_override_ms=transfer_overrides,
        )
        unsafe = self._unsafe_hosts(assignment)
        interval: tuple[float, float] | None = None
        samples = 0
        if self._calibrator is not None:
            samples = self._calibrator.conformal.samples
            interval = self._calibrator.interval(
                report.makespan_ms, self._conformal_alpha
            )
        # A calibrated prediction must not be labelled "unfitted": reflect the
        # calibrator's own version and estimate counts in ``model_version``.
        model_version = self._snapshot.model_version
        if self._calibrator is not None:
            summary = self._calibrator.calibration_dict()
            estimates = int(
                summary["execution_estimates"]
                + summary["network_estimates"]
                + summary["queue_estimates"]
            )
            model_version = f"calibrated-v{int(summary['version'])}-n{estimates}"
        return TwinPrediction(
            snapshot_id=self._snapshot.snapshot_id,
            model_version=model_version,
            makespan_ms=report.makespan_ms,
            compute_ms=float(sum(report.compute_ms.values())),
            transfer_ms=report.transfer_total_ms,
            dispatch_ms=report.dispatch_ms,
            dispatch_mode=report.dispatch_mode,
            critical_path=report.critical_path,
            demand_ms=dict(report.demand_ms),
            unsafe_hosts=unsafe,
            interval_ms=interval,
            conformal_samples=samples,
        )

    def predict_action(self, action: Action) -> TwinPrediction:
        """Predict for a contracts ``Action``, honouring its mode and placement.

        The mode is part of the action: a fused action executes in one process
        and pays a single dispatch, rather than ``|V|`` standard dispatches.

        Raises:
            SnapshotError: ``action`` is not an ``Action``.
        """
        if not isinstance(action, Action):
            raise SnapshotError(
                f"action must be an Action, got {type(action).__name__}"
            )
        mode = "fused" if action.mode == RoutingMode.FUSED_FAST_PATH else "standard"
        return self.predict(action.placement, dispatch_mode=mode)

    def makespan_ms(
        self,
        placement: Mapping[str, str] | Placement,
        *,
        dispatch_mode: str | None = None,
    ) -> float:
        """Convenience wrapper returning only the predicted makespan in ms."""
        if self._calibrator is None and not self._hijack_loss:
            assignment = _assignment(placement)
            mode = self._dispatch_mode if dispatch_mode is None else dispatch_mode
            if mode not in DispatchMode.ALL:
                raise DispatchModeError(
                    f"dispatch_mode must be one of {DispatchMode.ALL}, got {mode!r}"
                )
            from fogbus6_core.twin.models import _validate_assignment

            _validate_assignment(self._workload, assignment, self._snapshot.state)
            return _fast_makespan_ms(
                self._workload, assignment, self._snapshot.state, self._params, mode
            )
        return self.predict(placement, dispatch_mode=dispatch_mode).makespan_ms

    def _validated_makespan_ms(
        self,
        placement: Mapping[str, str],
        *,
        dispatch_mode: str | None = None,
    ) -> float:
        """Fast scalar makespan for callers with already-validated placements."""
        mode = self._dispatch_mode if dispatch_mode is None else dispatch_mode
        if self._calibrator is None and not self._hijack_loss:
            return _fast_makespan_ms(
                self._workload, placement, self._snapshot.state, self._params, mode
            )
        return self.predict(placement, dispatch_mode=mode).makespan_ms

    def with_snapshot(self, snapshot: TwinSnapshot) -> TwinBackend:
        """Rebind to a forked snapshot, keeping workload, model and calibration.

        Used by the Dyna-Twin rollout loop: the caller forks a branch for a
        hypothetical action and evaluates the next placement against it.
        """
        return TwinBackend(
            snapshot,
            self._workload,
            calibrator=self._calibrator,
            params=self._params,
            hijack_loss=self._hijack_loss,
            dispatch_mode=self._dispatch_mode,
            conformal_alpha=self._conformal_alpha,
        )

    # -- internals -------------------------------------------------------

    def _calibration_overrides(
        self, assignment: Mapping[str, str]
    ) -> tuple[
        dict[tuple[str, str], float],
        dict[str, float],
        dict[tuple[str, str], float],
    ]:
        execution: dict[tuple[str, str], float] = {}
        queue: dict[str, float] = {}
        transfer: dict[tuple[str, str], float] = {}
        if self._calibrator is None:
            return execution, queue, transfer
        calibrator = self._calibrator
        for task in self._workload.task_names:
            host = assignment[task]
            estimate = calibrator.execution_estimate(host, task)
            if estimate is not None and estimate.count > 0:
                execution[(task, host)] = estimate.mean
        for host in set(assignment.values()):
            estimate = calibrator.queue_estimate(host)
            if estimate is not None and estimate.count > 0:
                queue[host] = estimate.mean
        for task in self._workload.topological_order():
            dst = assignment[task]
            for parent in self._workload.parents(task):
                src = assignment[parent]
                if src == dst:
                    continue
                estimate = calibrator.network_estimate(src, dst)
                if estimate is not None and estimate.count > 0:
                    transfer[(src, dst)] = estimate.mean
        return execution, queue, transfer

    def _unsafe_hosts(self, assignment: Mapping[str, str]) -> tuple[str, ...]:
        snapshot = self._snapshot
        unsafe: set[str] = set()
        for host in set(assignment.values()):
            node = snapshot.state.node(host)
            if not node.trusted or snapshot.security.blocked(host):
                unsafe.add(host)
        return tuple(sorted(unsafe))


def _assignment(placement: Mapping[str, str] | Placement) -> dict[str, str]:
    if isinstance(placement, Placement):
        payload = dict(placement.assignment)
    elif isinstance(placement, Mapping):
        payload = {}
        for task, host in placement.items():
            if not isinstance(task, str) or not isinstance(host, str):
                raise SnapshotError(
                    "placement keys and values must be strings, got "
                    f"{type(task).__name__} -> {type(host).__name__}"
                )
            payload[task] = host
    else:
        raise SnapshotError(
            "placement must be a Mapping[str, str] or a contracts.Placement, "
            f"got {type(placement).__name__}"
        )
    if not payload:
        raise SnapshotError("a placement must place at least one task")
    return payload
