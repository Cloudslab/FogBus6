"""Online calibration and split-conformal error bounds for the digital twin.

The twin's physics (``fogbus6_core.twin.models``) predicts from the blueprint's
model constants. The calibrator learns the *residual* between those predictions
and what the continuum actually did, so a snapshot can carry a fitted model
version instead of an assumption.

Two mechanisms are implemented:

Online exponential calibration
    Per ``(host, task)`` execution time, per ``(source, destination)`` network
    delay and per-host queue delay are tracked with the same running estimate
    the shipped twin uses (``containers/master/sources/sec_conec_twin/
    types.py``: first observation sets the mean, later ones move it by
    ``alpha`` of the error and update a variance EMA). ``alpha = 0.25`` is the
    shipped default ``twin_calibration_rate`` (``containers/master/sources/
    sec_conec_drl/config.py``) and the blueprint's calibration rate.

Split-conformal prediction intervals
    A rolling window of absolute twin-vs-physical makespan residuals yields the
    finite-sample quantile ``q_hat`` used by the conformal Dyna-Twin gate:
    ``k = ceil((n + 1) * (1 - alpha))``, ``q_hat = residuals[k-1]`` (the
    ``k``-th smallest residual). Under exchangeability this gives marginal
    coverage of at least ``1 - alpha`` for a *new* residual, which is weaker
    than conditioning on the current state -- a distinction the gate's
    ``0.25 * Delta(W)`` comparison relies on and that should be stated in the
    paper rather than hidden. ``conformal_quantile`` returns ``None`` until
    ``min_samples`` residuals exist; that is the explicit warm-up guard, not a
    silent zero-width interval.

Units
    Every timing quantity is milliseconds. Residuals are absolute errors, so a
    two-sided interval is ``[point - q_hat, point + q_hat]``, clipped at zero
    for the lower bound.

No numpy and no torch are imported: the master imports this module on the hot
path.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "ALPHA",
    "DEFAULT_CONFORMAL_ALPHA",
    "DEFAULT_MIN_SAMPLES",
    "DEFAULT_WINDOW",
    "CalibrationUpdate",
    "ConformalCalibrator",
    "RunningEstimate",
    "TransitionObservation",
    "TwinCalibrationError",
    "TwinCalibrator",
]

#: Default online learning rate for the exponential running estimates.
#:
#: 0.25 is the blueprint's calibration rate (``alpha = 0.25``) and the shipped
#: twin's ``twin_calibration_rate`` default (``sec_conec_drl/config.py``). It is
#: also what ``RunningEstimate.update`` receives in the shipped calibrator.
ALPHA: float = 0.25

#: Default tail probability for conformal intervals (a 90% interval).
DEFAULT_CONFORMAL_ALPHA: float = 0.10

#: Number of residuals below which ``conformal_quantile`` returns ``None``.
#:
#: 20 observations are the smallest window in which the 90% finite-sample
#: index exists with room to spare (``ceil(21 * 0.9) = 19 <= 20``). The guard is
#: a policy choice and is configurable.
DEFAULT_MIN_SAMPLES: int = 20

#: Default rolling window length for conformal residuals.
DEFAULT_WINDOW: int = 200


class TwinCalibrationError(ValueError):
    """An observation cannot be folded into the calibration state.

    Raised for negative or non-finite timings, unknown scope names, and
    same-host network observations (a same-host transfer is zero by definition
    and must not be learned as a delay).
    """


def _finite(value: float, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TwinCalibrationError(
            f"{field_name} must be numeric, got {type(value).__name__}"
        )
    number = float(value)
    if not math.isfinite(number):
        raise TwinCalibrationError(
            f"{field_name} must be finite, got {number!r}"
        )
    return number


def _non_negative(value: float, field_name: str) -> float:
    number = _finite(value, field_name)
    if number < 0.0:
        raise TwinCalibrationError(
            f"{field_name} must be non-negative, got {number}"
        )
    return number


@dataclass(slots=True)
class RunningEstimate:
    """Exponentially weighted mean and variance of one measured quantity.

    Mirrors ``containers/master/sources/sec_conec_twin/types.py``'s
    ``RunningEstimate`` exactly: the first observation initialises the mean,
    later observations update ``mean += rate * (value - mean)`` and
    ``variance_ema = (1 - rate) * variance_ema + rate * error**2``. Times are
    milliseconds; the stored variance is therefore in ms^2.
    """

    count: int = 0
    mean: float = 0.0
    variance_ema: float = 0.0

    def update(self, value: float, rate: float = ALPHA) -> None:
        """Fold one observation in.

        Raises:
            TwinCalibrationError: ``value`` is negative or non-finite, or
                ``rate`` is not in ``(0, 1]``.
        """
        observed = _non_negative(value, "value")
        learning_rate = _finite(rate, "rate")
        if not 0.0 < learning_rate <= 1.0:
            raise TwinCalibrationError(
                f"rate must lie in (0, 1], got {learning_rate}"
            )
        if self.count == 0:
            self.mean = observed
            self.variance_ema = 0.0
            self.count = 1
            return
        error = observed - self.mean
        self.mean += learning_rate * error
        self.variance_ema = (
            1.0 - learning_rate
        ) * self.variance_ema + learning_rate * error * error
        self.count += 1

    @property
    def std(self) -> float:
        """Exponentially weighted standard deviation in milliseconds."""
        return math.sqrt(max(0.0, self.variance_ema))

    def to_dict(self) -> dict[str, float]:
        """JSON-safe record (all fields are floats for experiment records)."""
        return {
            "count": float(self.count),
            "mean_ms": self.mean,
            "variance_ema_ms2": self.variance_ema,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> RunningEstimate:
        """Rebuild an estimate from :meth:`to_dict` output."""
        return cls(
            count=int(payload["count"]),
            mean=float(payload["mean_ms"]),
            variance_ema=float(payload["variance_ema_ms2"]),
        )


class ConformalCalibrator:
    """Rolling split-conformal residual window for one scalar prediction.

    Residuals are absolute errors in milliseconds. The quantile is the
    finite-sample one, not the plug-in empirical quantile: for ``n`` residuals
    and tail probability ``alpha`` the returned value is the
    ``ceil((n + 1) * (1 - alpha))``-th smallest residual. If that index exceeds
    ``n`` (only possible for very small ``alpha`` relative to ``n``) the
    quantile is ``+inf`` -- the honest answer, since no finite sample can
    certify the requested coverage.

    The class is intentionally not thread-safe; ``TwinCalibrator`` documents the
    same. The session owns both.
    """

    def __init__(
        self,
        *,
        window: int = DEFAULT_WINDOW,
        min_samples: int = DEFAULT_MIN_SAMPLES,
    ) -> None:
        if (
            not isinstance(window, int)
            or isinstance(window, bool)
            or window < 1
        ):
            raise TwinCalibrationError(
                f"window must be a positive integer, got {window!r}"
            )
        if (
            not isinstance(min_samples, int)
            or isinstance(min_samples, bool)
            or min_samples < 1
        ):
            raise TwinCalibrationError(
                f"min_samples must be a positive integer, got {min_samples!r}"
            )
        if min_samples > window:
            raise TwinCalibrationError(
                "min_samples must not exceed window, otherwise the quantile "
                f"can never be produced (min_samples={min_samples}, "
                f"window={window})"
            )
        self._window = window
        self._min_samples = min_samples
        self._residuals: deque[float] = deque(maxlen=window)

    @property
    def window(self) -> int:
        """Maximum number of retained residuals."""
        return self._window

    @property
    def min_samples(self) -> int:
        """Residual count required before a quantile is produced."""
        return self._min_samples

    @property
    def samples(self) -> int:
        """Number of residuals currently retained."""
        return len(self._residuals)

    @property
    def residuals(self) -> tuple[float, ...]:
        """Retained residuals in arrival order (oldest first)."""
        return tuple(self._residuals)

    def observe_residual(self, residual_ms: float) -> None:
        """Record one absolute twin-vs-physical error in milliseconds."""
        self._residuals.append(_non_negative(residual_ms, "residual_ms"))

    def observe(self, predicted_ms: float, measured_ms: float) -> None:
        """Record ``|predicted - measured|`` from one completed request."""
        predicted = _non_negative(predicted_ms, "predicted_ms")
        measured = _non_negative(measured_ms, "measured_ms")
        self._residuals.append(abs(measured - predicted))

    def conformal_quantile(
        self, alpha: float = DEFAULT_CONFORMAL_ALPHA
    ) -> float | None:
        """Return ``q_hat(alpha)`` in milliseconds, or ``None`` during warm-up.

        Raises:
            TwinCalibrationError: ``alpha`` is outside ``(0, 1)`` or non-finite.
        """
        tail = _finite(alpha, "alpha")
        if not 0.0 < tail < 1.0:
            raise TwinCalibrationError(f"alpha must lie in (0, 1), got {tail}")
        if len(self._residuals) < self._min_samples:
            return None
        ordered = sorted(self._residuals)
        index = math.ceil((len(ordered) + 1) * (1.0 - tail))
        if index > len(ordered):
            return math.inf
        return ordered[index - 1]

    def interval(
        self,
        point_ms: float,
        alpha: float = DEFAULT_CONFORMAL_ALPHA,
    ) -> tuple[float, float] | None:
        """Two-sided interval around ``point_ms``, or ``None`` during warm-up.

        The lower bound is clipped at zero: a makespan cannot be negative.
        """
        point = _non_negative(point_ms, "point_ms")
        quantile = self.conformal_quantile(alpha)
        if quantile is None:
            return None
        return (max(0.0, point - quantile), point + quantile)

    def reset(self) -> None:
        """Drop every retained residual (used when the model is refitted)."""
        self._residuals.clear()

    def to_dict(self) -> dict[str, float]:
        """JSON-safe summary; residual values themselves stay in memory."""
        payload: dict[str, float] = {
            "samples": float(self.samples),
            "window": float(self.window),
            "min_samples": float(self.min_samples),
        }
        for tail in (0.10, 0.05):
            quantile = self.conformal_quantile(tail)
            if quantile is not None and math.isfinite(quantile):
                payload[f"q{int(round((1.0 - tail) * 100)):d}_ms"] = quantile
        return payload


@dataclass(frozen=True, slots=True)
class TransitionObservation:
    """One observed request, decomposed into the channels the twin calibrates.

    ``execution`` maps ``(host, task) -> own service time in ms`` (excluding
    dispatch, host queue wait and sibling contention, matching
    ``models.execution_override_ms``). The order is host first, like
    :meth:`TwinCalibrator.observe_execution`: a swapped pair misses the lookup
    and silently falls back to the physics estimate. ``transfers`` maps
    ``(source_host, destination_host) -> measured transfer delay in ms``.
    ``queue`` maps a host to its measured queue wait in ms. ``predicted`` and
    ``measured`` are end-to-end makespans; supplying both folds the absolute
    residual into the conformal window. Supplying only one is an error, because
    a half-observed transition would otherwise silently disable the conformal
    update.
    """

    execution: Mapping[tuple[str, str], float] = field(default_factory=dict)
    transfers: Mapping[tuple[str, str], float] = field(default_factory=dict)
    queue: Mapping[str, float] = field(default_factory=dict)
    predicted_makespan_ms: float | None = None
    measured_makespan_ms: float | None = None
    timestamp_ms: float = 0.0

    def __post_init__(self) -> None:
        if (self.predicted_makespan_ms is None) != (
            self.measured_makespan_ms is None
        ):
            raise TwinCalibrationError(
                "predicted_makespan_ms and measured_makespan_ms must be "
                "supplied together or not at all"
            )
        if self.predicted_makespan_ms is not None:
            _non_negative(self.predicted_makespan_ms, "predicted_makespan_ms")
            _non_negative(self.measured_makespan_ms, "measured_makespan_ms")
        _non_negative(self.timestamp_ms, "timestamp_ms")
        for key, value in self.execution.items():
            _validate_pair_key(key, "execution")
            _non_negative(value, f"execution[{key!r}]")
        for key, value in self.transfers.items():
            _validate_pair_key(key, "transfers")
            if key[0] == key[1]:
                raise TwinCalibrationError(
                    "transfers must not contain a same-host pair: a same-host "
                    "transfer is zero by definition"
                )
            _non_negative(value, f"transfers[{key!r}]")
        for host, value in self.queue.items():
            if not host:
                raise TwinCalibrationError(
                    "queue keys must be non-empty host ids"
                )
            _non_negative(value, f"queue[{host!r}]")


def _validate_pair_key(key: Any, field_name: str) -> None:
    if (
        not isinstance(key, tuple)
        or len(key) != 2
        or not all(isinstance(part, str) and part for part in key)
    ):
        raise TwinCalibrationError(
            f"{field_name} keys must be non-empty (str, str) tuples, "
            f"got {key!r}"
        )


@dataclass(frozen=True, slots=True)
class CalibrationUpdate:
    """What one ``observe_transition`` call changed, for logging."""

    version: int
    residual_ms: float | None
    conformal_samples: int
    conformal_quantile_ms: float | None


class TwinCalibrator:
    """Online, scope-local calibration of execution, network and queue timing.

    All three channels are keyed by a ``scope`` (an application or workload
    name, as in the shipped calibrator's ``application`` key) so two workloads
    sharing a host do not overwrite each other's estimates. Times are
    milliseconds.

    The class is mutable and not thread-safe by design: a session owns one
    calibrator, and snapshots copy out an immutable ``calibration`` mapping via
    :meth:`calibration_dict`.
    """

    def __init__(
        self,
        *,
        scope: str = "default",
        alpha: float = ALPHA,
        conformal: ConformalCalibrator | None = None,
    ) -> None:
        if not isinstance(scope, str) or not scope:
            raise TwinCalibrationError("scope must be a non-empty string")
        learning_rate = _finite(alpha, "alpha")
        if not 0.0 < learning_rate <= 1.0:
            raise TwinCalibrationError(
                f"alpha must lie in (0, 1], got {learning_rate}"
            )
        self._scope = scope
        self._alpha = learning_rate
        self._conformal = (
            conformal if conformal is not None else ConformalCalibrator()
        )
        self._execution: dict[tuple[str, str, str], RunningEstimate] = {}
        self._network: dict[tuple[str, str, str], RunningEstimate] = {}
        self._queue: dict[tuple[str, str], RunningEstimate] = {}
        self._version = 0

    # -- properties ------------------------------------------------------

    @property
    def scope(self) -> str:
        """Workload/application scope the estimates are keyed by."""
        return self._scope

    @property
    def alpha(self) -> float:
        """Exponential learning rate applied by this calibrator."""
        return self._alpha

    @property
    def conformal(self) -> ConformalCalibrator:
        """The conformal residual window bound to this calibrator."""
        return self._conformal

    @property
    def model_version(self) -> int:
        """Number of observations folded in since construction."""
        return self._version

    # -- observation -----------------------------------------------------

    def observe_execution(
        self, host_id: str, task: str, observed_ms: float
    ) -> None:
        """Fold a task's own service time (ms) on ``host_id`` into the model."""
        _validate_name(host_id, "host_id")
        _validate_name(task, "task")
        observed = _non_negative(observed_ms, "observed_ms")
        self._estimate(self._execution, (self._scope, host_id, task)).update(
            observed, self._alpha
        )
        self._version += 1

    def observe_network(self, src: str, dst: str, observed_ms: float) -> None:
        """Fold a measured ``src -> dst`` transfer delay into the model."""
        _validate_name(src, "src")
        _validate_name(dst, "dst")
        if src == dst:
            raise TwinCalibrationError(
                "a same-host transfer is zero by definition and must not be "
                "learned as a delay (src == dst)"
            )
        observed = _non_negative(observed_ms, "observed_ms")
        self._estimate(self._network, (self._scope, src, dst)).update(
            observed, self._alpha
        )
        self._version += 1

    def observe_queue(self, host_id: str, observed_ms: float) -> None:
        """Fold one measured queue wait (ms) on ``host_id`` into the model."""
        _validate_name(host_id, "host_id")
        observed = _non_negative(observed_ms, "observed_ms")
        self._estimate(self._queue, (self._scope, host_id)).update(
            observed, self._alpha
        )
        self._version += 1

    def observe_transition(
        self, observation: TransitionObservation
    ) -> CalibrationUpdate:
        """Fold a whole decomposed request into every channel at once.

        Execution and network observations update their exponential means; the
        end-to-end residual updates the conformal window. Returns a
        :class:`CalibrationUpdate` describing what changed, which is what the
        experiment recorder writes.
        """
        if not isinstance(observation, TransitionObservation):
            raise TwinCalibrationError(
                "observation must be a TransitionObservation, got "
                f"{type(observation).__name__}"
            )
        for (task, host), value in observation.execution.items():
            self.observe_execution(host, task, value)
        for (src, dst), value in observation.transfers.items():
            self.observe_network(src, dst, value)
        for host, value in observation.queue.items():
            self.observe_queue(host, value)
        residual: float | None = None
        if (
            observation.predicted_makespan_ms is not None
            and observation.measured_makespan_ms is not None
        ):
            self._conformal.observe(
                observation.predicted_makespan_ms,
                observation.measured_makespan_ms,
            )
            residual = abs(
                observation.measured_makespan_ms
                - observation.predicted_makespan_ms
            )
        return CalibrationUpdate(
            version=self._version,
            residual_ms=residual,
            conformal_samples=self._conformal.samples,
            conformal_quantile_ms=self._conformal.conformal_quantile(),
        )

    # -- prediction ------------------------------------------------------

    def execution_estimate(
        self, host_id: str, task: str
    ) -> RunningEstimate | None:
        """Current execution estimate for ``(host, task)``, or ``None``."""
        return self._execution.get((self._scope, host_id, task))

    def network_estimate(self, src: str, dst: str) -> RunningEstimate | None:
        """Current transfer-delay estimate for ``(src, dst)``, or ``None``."""
        return self._network.get((self._scope, src, dst))

    def queue_estimate(self, host_id: str) -> RunningEstimate | None:
        """Current queue-wait estimate for ``host_id``, or ``None``."""
        return self._queue.get((self._scope, host_id))

    def predict_execution(
        self, host_id: str, task: str, fallback_ms: float
    ) -> float:
        """Execution estimate in ms, or ``fallback_ms`` when nothing is learned.

        The fallback must be supplied explicitly (it is normally the physics
        prediction); there is no hidden default because a silent zero would
        hide a missing calibration sample.
        """
        fallback = _non_negative(fallback_ms, "fallback_ms")
        estimate = self.execution_estimate(host_id, task)
        return (
            fallback
            if estimate is None or estimate.count == 0
            else estimate.mean
        )

    def predict_network(self, src: str, dst: str, fallback_ms: float) -> float:
        """Transfer-delay estimate in ms, or ``fallback_ms`` when unlearned."""
        fallback = _non_negative(fallback_ms, "fallback_ms")
        if src == dst:
            raise TwinCalibrationError(
                "a same-host transfer is zero by definition (src == dst)"
            )
        estimate = self.network_estimate(src, dst)
        return (
            fallback
            if estimate is None or estimate.count == 0
            else estimate.mean
        )

    def predict_queue(self, host_id: str, fallback_ms: float) -> float:
        """Queue-wait estimate in ms, or ``fallback_ms`` when unlearned."""
        fallback = _non_negative(fallback_ms, "fallback_ms")
        estimate = self.queue_estimate(host_id)
        return (
            fallback
            if estimate is None or estimate.count == 0
            else estimate.mean
        )

    def conformal_quantile(self, alpha: float | None = None) -> float | None:
        """``(1 - alpha)`` conformal residual quantile in ms, or ``None``."""
        return self._conformal.conformal_quantile(self._conformal_alpha(alpha))

    def interval(
        self, point_ms: float, alpha: float | None = None
    ) -> tuple[float, float] | None:
        """Interval around ``point_ms`` in ms, or ``None`` in warm-up."""
        return self._conformal.interval(point_ms, self._conformal_alpha(alpha))

    def _conformal_alpha(self, alpha: float | None) -> float:
        if alpha is None:
            return DEFAULT_CONFORMAL_ALPHA
        if not isinstance(alpha, float) and not isinstance(alpha, int):
            raise TwinCalibrationError(
                f"alpha must be numeric, got {type(alpha).__name__}"
            )
        return _finite(alpha, "alpha")

    # -- derived ---------------------------------------------------------

    def calibration_dict(self) -> dict[str, float]:
        """Immutable summary suitable for ``TwinSnapshot.calibration``.

        All values are floats so the mapping round-trips through the contract's
        ``TwinSnapshot`` validation. Residual quantiles are included only once
        the conformal window has produced one; their absence is the signal that
        the gate must not open, not a zero-width claim.
        """
        payload: dict[str, float] = {
            "alpha": self._alpha,
            "version": float(self._version),
            "execution_estimates": float(len(self._execution)),
            "network_estimates": float(len(self._network)),
            "queue_estimates": float(len(self._queue)),
            "execution_observations": float(
                sum(estimate.count for estimate in self._execution.values())
            ),
            "network_observations": float(
                sum(estimate.count for estimate in self._network.values())
            ),
            "queue_observations": float(
                sum(estimate.count for estimate in self._queue.values())
            ),
            "conformal_samples": float(self._conformal.samples),
            "conformal_alpha": DEFAULT_CONFORMAL_ALPHA,
        }
        quantile = self._conformal.conformal_quantile(DEFAULT_CONFORMAL_ALPHA)
        if quantile is not None and math.isfinite(quantile):
            payload["conformal_q90_ms"] = quantile
        residuals = self._conformal.residuals
        if residuals:
            mean = sum(residuals) / len(residuals)
            ordered = sorted(residuals)
            payload["conformal_mean_ms"] = mean
            payload["conformal_q50_ms"] = ordered[len(ordered) // 2]
        return payload

    def reset(self) -> None:
        """Clear every channel and bump the version (a full refit boundary)."""
        self._execution.clear()
        self._network.clear()
        self._queue.clear()
        self._conformal.reset()
        self._version += 1

    # -- internals -------------------------------------------------------

    @staticmethod
    def _estimate(
        store: dict[Any, RunningEstimate], key: Any
    ) -> RunningEstimate:
        estimate = store.get(key)
        if estimate is None:
            estimate = RunningEstimate()
            store[key] = estimate
        return estimate


def _validate_name(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value:
        raise TwinCalibrationError(
            f"{field_name} must be a non-empty string, got {value!r}"
        )
