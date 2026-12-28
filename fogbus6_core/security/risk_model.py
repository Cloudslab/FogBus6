"""STRIDE-weighted per-host risk accumulation with exponential decay.

``SecurityState`` in ``fogbus6_core.contracts`` carries a per-host risk score in
``[0, 1]``, a quarantine set and a bounded event window, but it does not say how
those numbers are produced. This module is that producer: it folds
``SecurityEvent`` records (from the SecConEC bridge) into a risk score whose
weighting is derived from the STRIDE threat category each MITRE technique
exercises, and whose memory decays exponentially so a host that was attacked an
hour ago is not permanently condemned by arithmetic alone (quarantine remains
sticky; see below).

The model
---------

Each technique maps to a *profile* over the six STRIDE categories (fractions
that sum to 1), and each category has an operational severity weight. One event
of severity ``s`` on host ``j`` adds::

    increment_j = s * sum_c profile_technique[c] * weight_c      (<= s)

Risk decays between events as ``r_j(t) = r_j(t_last) * exp(-lambda * dt)`` with
``lambda = ln(2) / half_life``. Quarantine fires when a host's decayed risk
reaches ``quarantine_threshold`` (default 0.75, the same threshold
``SecurityState.with_event`` uses for a single severe event) and stays in force
until an operator calls :meth:`SecurityRiskModel.release`: a quarantined host
must not silently come back because its score decayed.

The STRIDE weights and profiles are **policy constants, not measurements**.
They are exposed as module data so an experiment can vary them; the defaults
encode the plain reading that denial of service is the most operationally
damaging category for a capacity-constrained continuum and repudiation the
least.

Time is milliseconds. The model is mutable and not thread-safe; a session owns
one.

Idempotence
-----------
SIEM replay is expected (the event window is replayed into the twin), so
observing an event whose ``event_id`` is already inside the retained window is a
no-op: replaying a window must not double-count risk. An event that has already
aged out of the window *will* be counted again if replayed; that is the
documented cost of a bounded window.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from fogbus6_core.contracts import (
    MITRE_TECHNIQUES,
    SecurityEvent,
    SecurityState,
)

__all__ = [
    "DEFAULT_STRIDE_WEIGHTS",
    "QUARANTINE_THRESHOLD",
    "RISK_LIMIT",
    "STRIDE_CATEGORIES",
    "THREAT_STRIDE_PROFILES",
    "DEFAULT_RISK_CONFIG",
    "RiskConfig",
    "RiskModelError",
    "SecurityRiskModel",
    "accumulate",
    "stride_factor",
    "validate_stride_policy",
]

#: The six STRIDE categories, in the canonical order.
STRIDE_CATEGORIES: tuple[str, ...] = (
    "Spoofing",
    "Tampering",
    "Repudiation",
    "Information disclosure",
    "Denial of service",
    "Elevation of privilege",
)

#: Operational severity of each STRIDE category, dimensionless in ``[0, 1]``.
#:
#: Policy constants, not measurements: denial of service is weighted highest
#: because the continuum is capacity-bound, repudiation lowest because it does
#: not change the execution cost of a request. Every weight is <= 1 so that an
#: event's risk increment never exceeds its contract-validated severity.
DEFAULT_STRIDE_WEIGHTS: dict[str, float] = {
    "Spoofing": 0.60,
    "Tampering": 0.80,
    "Repudiation": 0.30,
    "Information disclosure": 0.70,
    "Denial of service": 1.00,
    "Elevation of privilege": 0.90,
}

#: Attribution of each supported MITRE technique to STRIDE categories.
#:
#: Each profile sums to 1.0. ``T1204.003`` (malicious image) is tampering of the
#: deployed artifact plus privilege obtained by running it; ``T1496``
#: (resource hijacking) and ``T1498`` (network DoS) are denial of service;
#: ``T1610``/``T1609`` (deploy container / container admin) are privilege
#: elevation, with deployment also tampering the running set.
THREAT_STRIDE_PROFILES: dict[str, dict[str, float]] = {
    "T1204.003": {"Tampering": 0.5, "Elevation of privilege": 0.5},
    "T1496": {"Denial of service": 1.0},
    "T1498": {"Denial of service": 0.8, "Tampering": 0.2},
    "T1610": {"Tampering": 0.3, "Elevation of privilege": 0.7},
    "T1609": {"Information disclosure": 0.4, "Elevation of privilege": 0.6},
}

#: Risk at or above which a host is quarantined.
#:
#: 0.75 matches ``SecurityState.with_event``'s single-event quarantine
#: threshold, so the contract's own folding and this model agree on when a host
#: must be taken out of service.
QUARANTINE_THRESHOLD: float = 0.75

#: Risk above which a placement is refused even without quarantine.
#:
#: 0.25 is the blueprint's ``epsilon_sec`` default (``ControlSpec.epsilon_sec``
#: and the W3 HIPAA constraint), i.e. the shield's security budget.
RISK_LIMIT: float = 0.25


class RiskModelError(ValueError):
    """A risk-model input is malformed (bad event, config or timestamp)."""


def validate_stride_policy(
    weights: Mapping[str, float] | None = None,
    profiles: Mapping[str, Mapping[str, float]] | None = None,
) -> None:
    """Fail if the STRIDE policy tables are inconsistent.

    Public because the module docstring invites an experiment to vary the tables,
    and a policy that is validated only once at import is validated before the
    experiment changes it. :meth:`SecurityRiskModel.__init__` calls this, so a
    post-import edit cannot reach a model unchecked.

    The checks are the ones a *profile over the six STRIDE categories* implies:
    every category has a weight, every weight and every fraction lies in
    ``[0, 1]``, every technique has a profile and each profile sums to 1. The
    range check is not decoration: a profile like
    ``{"Repudiation": 1.43, "Denial of service": -0.43}`` sums to 1.0 and passes
    a sum-only check, while giving ``stride_factor("T1496") == -0.001`` — an
    attack that *lowers* the host's risk.

    Raises:
        RiskModelError: any of the above is violated.
    """
    weights = DEFAULT_STRIDE_WEIGHTS if weights is None else weights
    profiles = THREAT_STRIDE_PROFILES if profiles is None else profiles
    unknown = sorted(set(profiles) - set(MITRE_TECHNIQUES))
    if unknown:
        raise RiskModelError(
            f"THREAT_STRIDE_PROFILES names techniques absent from "
            f"MITRE_TECHNIQUES: {unknown}"
        )
    missing = sorted(set(MITRE_TECHNIQUES) - set(profiles))
    if missing:
        raise RiskModelError(
            f"MITRE_TECHNIQUES has no STRIDE profile for: {missing}"
        )
    for technique, profile in profiles.items():
        categories = set(profile)
        if categories - set(STRIDE_CATEGORIES):
            raise RiskModelError(
                f"THREAT_STRIDE_PROFILES[{technique!r}] names unknown STRIDE "
                f"categories: {sorted(categories - set(STRIDE_CATEGORIES))}"
            )
        for category, fraction in profile.items():
            if isinstance(fraction, bool) or not isinstance(fraction, (int, float)):
                raise RiskModelError(
                    f"THREAT_STRIDE_PROFILES[{technique!r}][{category!r}] must "
                    f"be numeric, got {type(fraction).__name__}"
                )
            if not 0.0 <= float(fraction) <= 1.0:
                raise RiskModelError(
                    f"THREAT_STRIDE_PROFILES[{technique!r}][{category!r}] must "
                    f"be a fraction in [0, 1], got {fraction}"
                )
        mass = sum(float(value) for value in profile.values())
        if abs(mass - 1.0) > 1e-9:
            raise RiskModelError(
                f"THREAT_STRIDE_PROFILES[{technique!r}] must sum to 1.0, "
                f"got {mass}"
            )
    if set(weights) != set(STRIDE_CATEGORIES):
        raise RiskModelError(
            "DEFAULT_STRIDE_WEIGHTS must define exactly the STRIDE categories "
            f"{list(STRIDE_CATEGORIES)}; missing "
            f"{sorted(set(STRIDE_CATEGORIES) - set(weights))}, unknown "
            f"{sorted(set(weights) - set(STRIDE_CATEGORIES))}"
        )
    for category, weight in weights.items():
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise RiskModelError(
                f"DEFAULT_STRIDE_WEIGHTS[{category!r}] must be numeric, got "
                f"{type(weight).__name__}"
            )
        if not 0.0 <= float(weight) <= 1.0:
            raise RiskModelError(
                f"DEFAULT_STRIDE_WEIGHTS[{category!r}] must lie in [0, 1], "
                f"got {weight}"
            )


#: Back-compatible private alias: the validator was private when it only ran at
#: import time.
_validate_profiles = validate_stride_policy

validate_stride_policy()


def stride_factor(technique: str) -> float:
    """Severity multiplier in ``[0, 1]`` implied by a STRIDE profile.

    This is ``sum_c profile[c] * weight_c``. For ``T1496`` it is exactly 1.0
    (pure denial of service at weight 1.0), so a hijack event contributes its
    full severity to risk; for ``T1204.003`` it is 0.85.

    Raises:
        RiskModelError: ``technique`` is not in ``MITRE_TECHNIQUES``.
    """
    if technique not in MITRE_TECHNIQUES:
        raise RiskModelError(
            f"unknown technique {technique!r}; "
            f"known: {sorted(MITRE_TECHNIQUES)}"
        )
    profile = THREAT_STRIDE_PROFILES[technique]
    return sum(
        fraction * DEFAULT_STRIDE_WEIGHTS[category]
        for category, fraction in profile.items()
    )


@dataclass(frozen=True, slots=True)
class RiskConfig:
    """Constants of :class:`SecurityRiskModel`.

    ``decay_half_life_ms`` is the time after which an unattended risk score is
    halved. ``quarantine_threshold`` and ``risk_limit`` are the two decision
    levels: at or above the former the host is taken out of service, above the
    latter a placement is refused but the host may still be observed.
    ``event_window`` bounds the retained ``SecurityEvent`` records that the
    contract's ``SecurityState.events`` carries.
    """

    decay_half_life_ms: float = 60_000.0
    quarantine_threshold: float = QUARANTINE_THRESHOLD
    risk_limit: float = RISK_LIMIT
    event_window: int = 64

    def __post_init__(self) -> None:
        half_life = _finite(self.decay_half_life_ms, "decay_half_life_ms")
        if half_life <= 0.0:
            raise RiskModelError(
                f"decay_half_life_ms must be positive, got {half_life}"
            )
        for name in ("quarantine_threshold", "risk_limit"):
            value = _finite(getattr(self, name), name)
            if not 0.0 <= value <= 1.0:
                raise RiskModelError(f"{name} must lie in [0, 1], got {value}")
        if self.risk_limit > self.quarantine_threshold:
            raise RiskModelError(
                "risk_limit must not exceed quarantine_threshold, otherwise a "
                f"host is quarantined before it is ever refused "
                f"(risk_limit={self.risk_limit}, "
                f"quarantine_threshold={self.quarantine_threshold})"
            )
        if (
            not isinstance(self.event_window, int)
            or isinstance(self.event_window, bool)
            or self.event_window < 1
        ):
            raise RiskModelError(
                f"event_window must be a positive integer, got "
                f"{self.event_window!r}"
            )

    @property
    def decay_constant_per_ms(self) -> float:
        """``lambda = ln(2) / half_life`` in inverse milliseconds."""
        return math.log(2.0) / float(self.decay_half_life_ms)


def _finite(value: float, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RiskModelError(
            f"{field_name} must be numeric, got {type(value).__name__}"
        )
    number = float(value)
    if not math.isfinite(number):
        raise RiskModelError(f"{field_name} must be finite, got {number!r}")
    return number


#: Shared default configuration. ``RiskConfig`` is frozen, so one instance is
#: safe as a default argument (and avoids constructing it on every call).
DEFAULT_RISK_CONFIG = RiskConfig()


class SecurityRiskModel:
    """Accumulate ``SecurityEvent`` records into a ``SecurityState``.

    The model owns a monotone event clock: events are folded at their own
    timestamp when it is newer than the last folded event, and at the last
    event's timestamp when an older observation arrives (the alternative --
    decaying backwards, i.e. multiplying risk by a factor > 1 -- would let a
    late-arriving packet inflate a score, so it is refused by construction and
    documented here rather than raising).

    Quarantine is sticky and survives decay; call :meth:`release` deliberately.

    Use :meth:`observe` per event, or :meth:`state` for a read at a chosen time.
    :func:`accumulate` is the stateless convenience for a whole window.
    """

    def __init__(self, config: RiskConfig = DEFAULT_RISK_CONFIG) -> None:
        if not isinstance(config, RiskConfig):
            raise RiskModelError(
                f"config must be a RiskConfig, got {type(config).__name__}"
            )
        # Re-validate on construction: the tables are documented experiment
        # knobs, and an edit made after import would otherwise reach the model
        # unchecked (a negative fraction silences risk instead of raising).
        validate_stride_policy()
        self._config = config
        self._risk: dict[str, float] = {}
        self._last_update_ms: dict[str, float] = {}
        self._quarantine: set[str] = set()
        self._unsigned: set[str] = set()
        self._stride: dict[str, dict[str, float]] = {}
        self._events: deque[SecurityEvent] = deque(maxlen=config.event_window)
        self._last_event_ms: float | None = None

    # -- properties ------------------------------------------------------

    @property
    def config(self) -> RiskConfig:
        """The configuration this model was built with."""
        return self._config

    @property
    def event_count(self) -> int:
        """Number of events currently retained in the bounded window."""
        return len(self._events)

    # -- observation -----------------------------------------------------

    def observe(self, event: SecurityEvent) -> SecurityState:
        """Fold one event in and return the resulting ``SecurityState``.

        The returned state is a snapshot; the model keeps accumulating.

        Raises:
            RiskModelError: ``event`` is not a ``SecurityEvent``.
        """
        if not isinstance(event, SecurityEvent):
            raise RiskModelError(
                f"event must be a SecurityEvent, got {type(event).__name__}"
            )
        if any(
            existing.event_id == event.event_id for existing in self._events
        ):
            return self.state()
        fold_at = float(event.timestamp_ms)
        if self._last_event_ms is not None:
            fold_at = max(fold_at, self._last_event_ms)
        self._decay_to(fold_at)
        host = event.target_host
        increment = float(event.severity) * stride_factor(event.technique)
        self._risk[host] = min(1.0, self._risk.get(host, 0.0) + increment)
        self._last_update_ms[host] = fold_at
        profile = self._stride.setdefault(host, {})
        for category, fraction in THREAT_STRIDE_PROFILES[
            event.technique
        ].items():
            profile[category] = min(
                1.0,
                profile.get(category, 0.0) + float(event.severity) * fraction,
            )
        if event.technique == "T1204.003":
            self._unsigned.add(host)
        if (
            event.severity >= self._config.quarantine_threshold
            or self._risk[host] >= self._config.quarantine_threshold
        ):
            self._quarantine.add(host)
        self._events.append(event)
        self._last_event_ms = fold_at
        return self.state()

    def observe_all(self, events: Iterable[SecurityEvent]) -> SecurityState:
        """Fold an iterable of events in order.

        Raises:
            RiskModelError: an element is not a ``SecurityEvent``.
        """
        for event in events:
            if not isinstance(event, SecurityEvent):
                raise RiskModelError(
                    f"events must contain SecurityEvent, got "
                    f"{type(event).__name__}"
                )
            self.observe(event)
        return self.state()

    # -- read-out --------------------------------------------------------

    def state(self, *, timestamp_ms: float | None = None) -> SecurityState:
        """The ``SecurityState`` at ``timestamp_ms`` (default: latest event).

        Risk is decayed for the read only; the model's stored scores are
        unchanged, so a read cannot lose information. ``detected_at_ms`` is the
        latest event time, which is what the contract's provenance field means.

        Raises:
            RiskModelError: ``timestamp_ms`` is negative or non-finite.
        """
        now = self._read_time(timestamp_ms)
        risks = {
            host: min(1.0, max(0.0, self._decayed(host, now)))
            for host in self._risk
        }
        return SecurityState(
            risk_by_host=risks,
            quarantined=frozenset(self._quarantine),
            unsigned_images=frozenset(self._unsigned),
            # Newest-first, as the contract's own window order: ``with_event``
            # prepends. ``accumulate`` sorts before folding for exactly this
            # reason.
            events=tuple(reversed(self._events)),
            detected_at_ms=self._last_event_ms,
        )

    def risk_of(
        self, host_id: str, *, timestamp_ms: float | None = None
    ) -> float:
        """Decayed risk of ``host_id`` at ``timestamp_ms``, in ``[0, 1]``."""
        now = self._read_time(timestamp_ms)
        return min(1.0, max(0.0, self._decayed(host_id, now)))

    def quarantined(self) -> frozenset[str]:
        """Hosts currently quarantined (sticky until :meth:`release`)."""
        return frozenset(self._quarantine)

    def stride_profile(self, host_id: str) -> Mapping[str, float]:
        """Accumulated STRIDE attribution for ``host_id`` (diagnostic)."""
        return dict(self._stride.get(host_id, {}))

    def release(self, host_id: str) -> None:
        """Lift a host's quarantine, keeping its risk score.

        Raises:
            RiskModelError: ``host_id`` is empty or is not quarantined.
        """
        if not host_id:
            raise RiskModelError("host_id must be non-empty")
        if host_id not in self._quarantine:
            raise RiskModelError(f"host {host_id!r} is not quarantined")
        self._quarantine.discard(host_id)

    def reset(self) -> None:
        """Forget every event, score and decision."""
        self._risk.clear()
        self._last_update_ms.clear()
        self._quarantine.clear()
        self._unsigned.clear()
        self._stride.clear()
        self._events.clear()
        self._last_event_ms = None

    # -- internals -------------------------------------------------------

    def _read_time(self, timestamp_ms: float | None) -> float:
        if timestamp_ms is None:
            return 0.0 if self._last_event_ms is None else self._last_event_ms
        now = _finite(timestamp_ms, "timestamp_ms")
        if now < 0.0:
            raise RiskModelError(
                f"timestamp_ms must be non-negative, got {now}"
            )
        return now

    def _decayed(self, host_id: str, now: float) -> float:
        risk = self._risk.get(host_id, 0.0)
        last = self._last_update_ms.get(host_id)
        if risk <= 0.0 or last is None or now <= last:
            return risk
        return risk * math.exp(
            -self._config.decay_constant_per_ms * (now - last)
        )

    def _decay_to(self, now: float) -> None:
        for host in self._risk:
            self._risk[host] = self._decayed(host, now)
            self._last_update_ms[host] = now


def accumulate(
    events: Iterable[SecurityEvent],
    *,
    config: RiskConfig = DEFAULT_RISK_CONFIG,
) -> SecurityState:
    """Fold ``events`` into a fresh model and return the final state.

    Stateless convenience for replaying a recorded window; the same
    configuration yields the same state, which is what makes a security
    regression reproducible.

    **Order matters, and the contract stores the window newest-first.**
    ``SecurityState.events`` is emitted as ``tuple(reversed(self._events))`` (the
    contract's ``with_event`` also prepends), so the natural call
    ``accumulate(state.events)`` feeds the window in the reverse of the order the
    model folded it. ``observe`` clamps an out-of-order event to the last
    timestamp instead of decaying backwards, so folding a newest-first window as
    given charges every event at the newest instant and *raises* the re-derived
    risk: with a 60 s half-life, two 0.4-severity T1496 events at 0 ms and
    60 000 ms re-derive 0.8 instead of the model's 0.6, crossing the 0.75
    quarantine threshold and turning a `deny_risk` into a `deny_quarantine`.
    The window is therefore sorted by timestamp first; the sort is stable, so
    events sharing a timestamp keep their recorded order.
    """
    materialised: list[SecurityEvent] = []
    for event in events:
        if not isinstance(event, SecurityEvent):
            raise RiskModelError(
                f"events must contain SecurityEvent, got {type(event).__name__}"
            )
        materialised.append(event)
    materialised.sort(key=lambda event: float(event.timestamp_ms))
    return SecurityRiskModel(config).observe_all(materialised)
