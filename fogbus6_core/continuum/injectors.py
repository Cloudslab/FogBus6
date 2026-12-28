"""Reproducible MITRE ATT&CK for Containers attack injections.

Why injections are a package, not a script
==========================================

The security experiments (E5) and the twin's fidelity claim both need attacks
that are (a) the same events the SecConEC bridge would produce, (b) applied to
both planes -- the physical state *and* the security state -- and (c)
bit-reproducible from a seed, so an under-attack latency claim can be re-run.
A shell script that flips a flag satisfies none of the three.

This module emits the three techniques the security plane reacts to, in the
exact vocabulary ``fogbus6_core.security`` consumes:

======================  ==================  =================================
injector                technique           physical-plane effect
======================  ==================  =================================
``inject_unsigned_image``  ``T1204.003``   host marked unsigned/untrusted
``inject_cpu_hijack``      ``T1496``       ``capacity_ms`` reduced by severity
``inject_network_dos``     ``T1498``       directed link ``dos_degradation``
======================  ==================  =================================

Each injector returns ``(new_state, new_security_state, event)`` and only ever
*adds* to the state (``ContinuumState.advanced`` / ``NodeState`` replacement),
so applying two injections composes: the second sees the first's effects. The
security side goes through ``SecurityState.with_event``, which is what
``security.risk_model`` and ``security.siem_dynamic.hijack_loss_by_host``
read, so the injected events feed the same risk accumulation and capacity-loss
projection a live SIEM detection would.

Honesty
=======

An injected event is synthetic: it is produced by this module, not observed by
the SecConEC monitors. The events carry ``source="injector-mitre-*"`` so a
record can never be mistaken for a live SIEM detection, and the trace header
for an episode containing them must be stamped ``synthetic`` (see
``continuum.trace``). The *effects* are real in the only sense the emulated
continuum has: a T1496 injection really does lower the capacity the twin
models and a T1498 injection really does raise the transfer time the twin
predicts.

Determinism
===========

``seed`` participates in every ``event_id`` (a SHA-256 of the technique, seed,
host, timestamp and discriminator), so the same (seed, call) always yields the
same identifier, on any machine and in any process. Nothing reads the wall
clock or the global ``random`` state: timestamps are parameters and
``random.Random(seed)`` instances are local to their function.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Any

from fogbus6_core.continuum.tiers import (
    apply_bandwidth_loss,
    apply_capacity_loss,
)
from fogbus6_core.contracts import (
    ContinuumState,
    SecurityEvent,
    SecurityState,
)
from fogbus6_core.security.siem_dynamic import (
    DEFAULT_UNSIGNED_IMAGE_SEVERITY,
)

__all__ = [
    "DEFAULT_HIJACK_SEVERITY",
    "INJECTABLE_TECHNIQUES",
    "InjectionError",
    "InjectionOutcome",
    "InjectionPlan",
    "ScenarioSchedule",
    "inject_cpu_hijack",
    "inject_network_dos",
    "inject_unsigned_image",
]

#: Techniques this module can inject, in the contracts' vocabulary.
INJECTABLE_TECHNIQUES: tuple[str, ...] = ("T1204.003", "T1496", "T1498")

#: Default T1496 severity. Above the twin's 0.75 quarantine threshold? No:
#: 0.65 is a serious hijack that leaves 35% of the host, so the experiments can
#: observe degraded-but-alive behaviour; the quarantine path is exercised by
#: ``inject_unsigned_image`` (0.90) and by an explicit larger severity.
DEFAULT_HIJACK_SEVERITY: float = 0.65


class InjectionError(ValueError):
    """An injection cannot be applied; the message names the field."""


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _finite(value: float, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InjectionError(
            f"{field_name} must be numeric, got {type(value).__name__}"
        )
    number = float(value)
    if not math.isfinite(number):
        raise InjectionError(f"{field_name} must be finite, got {number!r}")
    return number


def _timestamp(value: float) -> float:
    stamp = _finite(value, "at_ms")
    if stamp < 0.0:
        raise InjectionError(f"at_ms must be non-negative, got {stamp}")
    return stamp


def _severity(value: float, field_name: str = "severity") -> float:
    number = _finite(value, field_name)
    if not 0.0 < number <= 1.0:
        raise InjectionError(
            f"{field_name} must lie in (0, 1], got {number}; an injection with "
            "zero severity would be a no-op that still claims to be an attack"
        )
    return number


def _check_state(state: ContinuumState) -> None:
    if not isinstance(state, ContinuumState):
        raise InjectionError(
            f"injection requires a ContinuumState, got {type(state).__name__}"
        )


def _check_security(security: SecurityState) -> None:
    if not isinstance(security, SecurityState):
        raise InjectionError(
            f"injection requires a SecurityState, got {type(security).__name__}"
        )


def _host(state: ContinuumState, host_id: str, field_name: str) -> None:
    if not isinstance(host_id, str) or not host_id:
        raise InjectionError(f"{field_name} must be a non-empty actor id")
    if host_id not in state.host_ids:
        raise InjectionError(
            f"{field_name} {host_id!r} is not an actor in the state; known: "
            f"{list(state.host_ids)}"
        )


def _monotonic(state: ContinuumState, stamp: float) -> None:
    """Refuse an injection that would move the state clock backwards."""
    clock = float(state.timestamp_ms)
    if stamp < clock:
        raise InjectionError(
            f"at_ms {stamp} would move the state clock backwards from {clock}; "
            "an injection must be stamped at or after the state it is applied "
            "to (set ScenarioSchedule.base_ms for a run-timed state)"
        )


def _sequence(value: int) -> int:
    """Validate the occurrence discriminator threaded from a schedule."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise InjectionError(
            f"sequence must be a non-negative integer, got {value!r}"
        )
    return value


def _event_id(
    technique: str,
    *,
    seed: int,
    host_id: str,
    at_ms: float,
    severity: float,
    discriminator: str = "",
    sequence: int = 0,
) -> str:
    """Stable event id from the injection's own inputs (no wall clock).

    ``severity`` and ``sequence`` are part of the canonical string because they
    change the emitted event or its effect: two identical T1496 injections with
    different severities used to share one id, so ``SecurityState.with_event``
    silently dropped the second record while both capacity losses were applied.
    ``sequence`` is the occurrence discriminator a schedule threads in; direct
    callers that inject the same technique twice on the same host and stamp
    must pass distinct ``sequence`` values.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise InjectionError(
            f"seed must be a non-negative integer, got {seed!r}"
        )
    ordinal = _sequence(sequence)
    canonical = (
        f"{technique}|{seed}|{host_id}|{at_ms:.6f}|{severity:.6f}|"
        f"{ordinal}|{discriminator}"
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return f"inject-{technique.replace('.', '')}-{digest}"


def _patch_node(
    state: ContinuumState,
    host_id: str,
    *,
    at_ms: float,
    risk_score: float | None = None,
    cpu_utilization: float | None = None,
    signature_valid: bool | None = None,
    quarantined: bool | None = None,
) -> ContinuumState:
    """Replace named fields of one node and advance the state clock."""
    nodes = []
    for node in state.nodes:
        if node.host_id != host_id:
            nodes.append(node)
            continue
        nodes.append(
            replace(
                node,
                risk_score=(
                    node.risk_score
                    if risk_score is None
                    else min(1.0, max(0.0, float(risk_score)))
                ),
                cpu_utilization=(
                    node.cpu_utilization
                    if cpu_utilization is None
                    else min(1.0, max(0.0, float(cpu_utilization)))
                ),
                signature_valid=(
                    node.signature_valid
                    if signature_valid is None
                    else bool(signature_valid)
                ),
                quarantined=(
                    node.quarantined
                    if quarantined is None
                    else bool(quarantined)
                ),
            )
        )
    return state.advanced(nodes=tuple(nodes), timestamp_ms=at_ms)


# ---------------------------------------------------------------------------
# T1204.003 -- malicious / unsigned image
# ---------------------------------------------------------------------------


def inject_unsigned_image(
    state: ContinuumState,
    security: SecurityState,
    host_id: str,
    *,
    at_ms: float,
    seed: int = 0,
    severity: float = DEFAULT_UNSIGNED_IMAGE_SEVERITY,
    image: str = "fogbus6/injected:unsigned",
    reason: str = "image signature did not verify",
    sequence: int = 0,
    event_id: str | None = None,
) -> tuple[ContinuumState, SecurityState, SecurityEvent]:
    """Inject MITRE T1204.003: an unsigned image is deployed on ``host_id``.

    The image-integrity failure is a deployment-integrity failure, so the
    physical plane marks the actor ``signature_valid=False`` (and mirrors the
    security plane's quarantine flag), while the security plane folds a
    ``T1204.003`` event into ``SecurityState`` and records the host in
    ``unsigned_images``. Both are what ``security.precommit.valid_at_dispatch``
    reads, so a placement planned against the pre-injection snapshot is
    rejected by the sub-2 ms pre-commit check -- the E5 mechanism.

    Args:
        state: physical plane (not mutated).
        security: security plane (not mutated).
        host_id: actor on which the unsigned image was run.
        at_ms: event time in milliseconds, non-negative.
        seed: injection seed, folded into the deterministic ``event_id``.
        severity: risk increment in ``(0, 1]``; the default 0.90 is
            ``siem_dynamic.DEFAULT_UNSIGNED_IMAGE_SEVERITY`` and is above the
            contract's 0.75 quarantine threshold.
        image: image reference recorded in the event detail.
        reason: why the integrity check failed, recorded verbatim.
        sequence: occurrence discriminator for a repeated injection in one
            episode; folded into ``event_id`` so two identical injections keep
            two event records.
        event_id: explicit override; defaults to the seeded deterministic id.

    Returns:
        ``(new_state, new_security_state, event)``.

    Raises:
        InjectionError: a wrong type, an unknown host, a negative ``at_ms``, a
            severity outside ``(0, 1]``, or a negative ``seed``.
    """
    _check_state(state)
    _check_security(security)
    _host(state, host_id, "host_id")
    stamp = _timestamp(at_ms)
    weight = _severity(severity)
    ordinal = _sequence(sequence)
    _monotonic(state, stamp)
    if not image:
        raise InjectionError("image must be non-empty")
    if not reason:
        raise InjectionError("reason must be non-empty")
    identifier = event_id or _event_id(
        "T1204.003",
        seed=seed,
        host_id=host_id,
        at_ms=stamp,
        severity=weight,
        discriminator=image,
        sequence=ordinal,
    )
    event = SecurityEvent(
        event_id=identifier,
        timestamp_ms=stamp,
        technique="T1204.003",
        target_host=host_id,
        severity=weight,
        detail=f"image {image}: {reason}",
        source="injector-mitre-T1204.003",
    )
    new_security = security.with_event(event)
    new_security = replace(
        new_security,
        unsigned_images=security.unsigned_images | {host_id},
    )
    new_state = _patch_node(
        state,
        host_id,
        at_ms=stamp,
        risk_score=new_security.risk_of(host_id),
        signature_valid=False,
        quarantined=host_id in new_security.quarantined,
    )
    return new_state, new_security, event


# ---------------------------------------------------------------------------
# T1496 -- resource hijacking
# ---------------------------------------------------------------------------


def inject_cpu_hijack(
    state: ContinuumState,
    security: SecurityState,
    host_id: str,
    *,
    at_ms: float,
    severity: float = DEFAULT_HIJACK_SEVERITY,
    seed: int = 0,
    container_id: str = "injected-hijack",
    sequence: int = 0,
    event_id: str | None = None,
) -> tuple[ContinuumState, SecurityState, SecurityEvent]:
    """Inject MITRE T1496: ``host_id``'s CPU is hijacked.

    Two effects, both required for the injection to be usable:

    1. **Physical capacity.** ``capacity_ms`` is reduced by ``severity`` (see
       :func:`continuum.tiers.apply_capacity_loss`), and the node's
       ``cpu_utilization`` grows by the same fraction, which is the telemetry
       the SDA3 computation monitor would have seen.
    2. **Security state.** A ``T1496`` event is folded in, so
       ``security.siem_dynamic.hijack_loss_by_host`` projects the same
       ``phi_hijack`` the twin applies to the service rate; the host's risk
       score rises by the STRIDE-weighted severity.

    The advertised ``service_rate`` is not rewritten: it is a nominal property
    of the tier, and the loss is transient and security-attributed.

    Args:
        state: physical plane (not mutated).
        security: security plane (not mutated).
        host_id: actor whose CPU is hijacked.
        at_ms: event time in milliseconds, non-negative.
        severity: hijacked fraction of the host in ``(0, 1]``; also the event
            severity, which the risk model reads.
        seed: injection seed, folded into the deterministic ``event_id``.
        container_id: container reference recorded in the detail.
        sequence: occurrence discriminator, as for ``inject_unsigned_image``.
        event_id: explicit override.

    Returns:
        ``(new_state, new_security_state, event)``.

    Raises:
        InjectionError: a wrong type, an unknown host, invalid ``at_ms``,
            ``severity`` outside ``(0, 1]``, or a negative ``seed``.
    """
    _check_state(state)
    _check_security(security)
    _host(state, host_id, "host_id")
    stamp = _timestamp(at_ms)
    weight = _severity(severity)
    ordinal = _sequence(sequence)
    _monotonic(state, stamp)
    if not container_id:
        raise InjectionError("container_id must be non-empty")
    identifier = event_id or _event_id(
        "T1496",
        seed=seed,
        host_id=host_id,
        at_ms=stamp,
        severity=weight,
        discriminator=container_id,
        sequence=ordinal,
    )
    event = SecurityEvent(
        event_id=identifier,
        timestamp_ms=stamp,
        technique="T1496",
        target_host=host_id,
        severity=weight,
        detail=(
            f"container {container_id}: cpu hijack of {weight:.6g} of the "
            "host's capacity"
        ),
        source="injector-mitre-T1496",
    )
    new_security = security.with_event(event)
    # Apply the capacity loss first, then patch the telemetry the monitor
    # would have reported (each is a physical mutation, hence two generations).
    reduced = apply_capacity_loss(state, host_id, weight, at_ms=stamp)
    node = reduced.node(host_id)
    new_state = _patch_node(
        reduced,
        host_id,
        at_ms=stamp,
        risk_score=new_security.risk_of(host_id),
        cpu_utilization=node.cpu_utilization + weight,
        quarantined=host_id in new_security.quarantined,
    )
    return new_state, new_security, event


# ---------------------------------------------------------------------------
# T1498 -- network denial of service
# ---------------------------------------------------------------------------


def inject_network_dos(
    state: ContinuumState,
    security: SecurityState,
    host_id: str,
    to_host: str,
    *,
    at_ms: float,
    degradation: float,
    severity: float | None = None,
    seed: int = 0,
    sequence: int = 0,
    event_id: str | None = None,
) -> tuple[ContinuumState, SecurityState, SecurityEvent]:
    """Inject MITRE T1498: a network DoS on ``host_id``'s link to ``to_host``.

    The directed link ``host_id -> to_host`` has its ``dos_degradation``
    compounded (``1 - (1 - old)(1 - degradation)``, clamped below 1), which is
    exactly the term the twin divides the serialisation time by. Only that
    one direction is degraded: a real T1498 is often asymmetric and an
    experiment may want to degrade a single path; use the other direction's
    link explicitly for a bidirectional flood.

    The security plane receives one ``T1498`` event whose target is
    ``host_id`` (the host running the offending container), so its risk score
    rises. ``severity`` defaults to ``degradation`` because there is no
    further evidence to separate the reported risk from the observed loss;
    pass it explicitly when an experiment models the two differently.

    Args:
        state: physical plane (not mutated).
        security: security plane (not mutated).
        host_id: actor whose egress link is degraded and whose risk rises.
        to_host: peer of the degraded directed link; must differ from
            ``host_id`` and be an actor in the state.
        at_ms: event time in milliseconds, non-negative.
        degradation: fraction of the link's remaining bandwidth removed, in
            ``(0, 1)``.
        severity: event severity in ``(0, 1]``; defaults to ``degradation``.
        seed: injection seed, folded into the deterministic ``event_id``.
        sequence: occurrence discriminator, as for ``inject_unsigned_image``.
        event_id: explicit override.

    Returns:
        ``(new_state, new_security_state, event)``.

    Raises:
        InjectionError: a wrong type, an unknown or equal host pair, invalid
            ``at_ms``/``degradation``/``severity``, or a negative ``seed``.
    """
    _check_state(state)
    _check_security(security)
    _host(state, host_id, "host_id")
    _host(state, to_host, "to_host")
    if host_id == to_host:
        raise InjectionError(
            "to_host must differ from host_id: a link connects two distinct "
            "hosts"
        )
    stamp = _timestamp(at_ms)
    loss = _finite(degradation, "degradation")
    if not 0.0 < loss < 1.0:
        raise InjectionError(
            f"degradation must lie in (0, 1), got {loss}; a dead link should "
            "be removed from the state instead"
        )
    weight = _severity(loss if severity is None else severity)
    ordinal = _sequence(sequence)
    _monotonic(state, stamp)
    identifier = event_id or _event_id(
        "T1498",
        seed=seed,
        host_id=host_id,
        at_ms=stamp,
        severity=weight,
        discriminator=f"->{to_host}|{loss:.6f}",
        sequence=ordinal,
    )
    event = SecurityEvent(
        event_id=identifier,
        timestamp_ms=stamp,
        technique="T1498",
        target_host=host_id,
        severity=weight,
        detail=(
            f"link {host_id}->{to_host}: {loss:.6g} of remaining bandwidth "
            "removed during the sampling interval"
        ),
        source="injector-mitre-T1498",
    )
    new_security = security.with_event(event)
    degraded_state = apply_bandwidth_loss(
        state, host_id, to_host, loss, at_ms=stamp
    )
    new_state = _patch_node(
        degraded_state,
        host_id,
        at_ms=stamp,
        risk_score=new_security.risk_of(host_id),
        quarantined=host_id in new_security.quarantined,
    )
    return new_state, new_security, event


# ---------------------------------------------------------------------------
# scenario schedules
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class InjectionPlan:
    """One scheduled injection: when (episode) and what (technique, target).

    ``at_ms`` defaults to ``episode * ScenarioSchedule.episode_ms``; set it
    explicitly when the episode clock is not uniform. Technique-specific
    requirements are validated here so a malformed schedule fails at
    construction rather than in the middle of a run:

    * ``T1204.003``: only a target host.
    * ``T1496``: requires ``severity`` in ``(0, 1]``.
    * ``T1498``: requires ``to_host`` (distinct peer) and ``degradation`` in
      ``(0, 1)``.
    """

    episode: int
    technique: str
    host_id: str
    at_ms: float | None = None
    severity: float | None = None
    to_host: str | None = None
    degradation: float | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.episode, bool)
            or not isinstance(self.episode, int)
            or self.episode < 0
        ):
            raise InjectionError(
                f"InjectionPlan.episode must be a non-negative integer, got "
                f"{self.episode!r}"
            )
        if self.technique not in INJECTABLE_TECHNIQUES:
            raise InjectionError(
                "InjectionPlan.technique must be one of "
                f"{INJECTABLE_TECHNIQUES}, got {self.technique!r}"
            )
        if not isinstance(self.host_id, str) or not self.host_id:
            raise InjectionError(
                "InjectionPlan.host_id must be a non-empty actor id"
            )
        if self.at_ms is not None:
            _timestamp(self.at_ms)
        if self.technique == "T1496":
            if self.severity is None:
                raise InjectionError(
                    "InjectionPlan.severity is required for a T1496 plan"
                )
            _severity(self.severity)
        elif self.technique == "T1204.003" and self.severity is not None:
            _severity(self.severity)
        elif self.technique == "T1498":
            if not isinstance(self.to_host, str) or not self.to_host:
                raise InjectionError(
                    "InjectionPlan.to_host is required for a T1498 plan"
                )
            if self.to_host == self.host_id:
                raise InjectionError(
                    "InjectionPlan.to_host must differ from host_id"
                )
            if self.degradation is None:
                raise InjectionError(
                    "InjectionPlan.degradation is required for a T1498 plan"
                )
            loss = _finite(self.degradation, "degradation")
            if not 0.0 < loss < 1.0:
                raise InjectionError(
                    f"InjectionPlan.degradation must lie in (0, 1), got {loss}"
                )
            if self.severity is not None:
                _severity(self.severity)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe plan, for a trace header."""
        return {
            "episode": self.episode,
            "technique": self.technique,
            "host_id": self.host_id,
            "at_ms": self.at_ms,
            "severity": self.severity,
            "to_host": self.to_host,
            "degradation": self.degradation,
        }


@dataclass(frozen=True, slots=True)
class InjectionOutcome:
    """The result of applying a schedule (or one episode of it)."""

    state: ContinuumState
    security: SecurityState
    events: tuple[SecurityEvent, ...] = ()

    @property
    def techniques(self) -> tuple[str, ...]:
        """The techniques applied, in order."""
        return tuple(event.technique for event in self.events)


@dataclass(frozen=True, slots=True)
class ScenarioSchedule:
    """Injections at specified episode indices, reproducible from a seed.

    The schedule is the declared part -- which technique, on which actor, at
    which episode -- and the seed is the reproducibility salt that makes the
    emitted ``event_id`` values stable and distinct. ``apply(episode, ...)``
    folds every plan for that episode into the state and security plane and
    returns the events; ``apply_all`` replays the whole schedule in episode
    order.

    A schedule is a *declaration*: the same plans always emit the same
    injections. :meth:`randomized` derives a schedule deterministically from
    a seed; because its generation algorithm is part of the experiment, a
    trace must record ``describe()`` rather than only the seed.

    ``episode_ms`` is the episode clock (milliseconds per episode), used only
    to default a plan's ``at_ms``. ``base_ms`` offsets that derived clock onto
    the run's timeline: the episode clock is relative by default (episode 0 is
    t=0), so applying it to a state that is already running at, say, the
    snapshot stamp needs ``base_ms`` at or before that stamp. A plan with an
    explicit ``at_ms`` keeps the absolute stamp and is not offset. Applying a
    schedule whose stamp precedes the state's own clock raises
    :class:`InjectionError` instead of rewinding it.
    """

    plans: tuple[InjectionPlan, ...]
    seed: int = 0
    episode_ms: float = 1000.0
    base_ms: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.plans, tuple):
            raise InjectionError(
                "ScenarioSchedule.plans must be a tuple of InjectionPlan"
            )
        for plan in self.plans:
            if not isinstance(plan, InjectionPlan):
                raise InjectionError(
                    "ScenarioSchedule.plans must contain InjectionPlan, got "
                    f"{type(plan).__name__}"
                )
        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or self.seed < 0
        ):
            raise InjectionError(
                f"ScenarioSchedule.seed must be a non-negative integer, got "
                f"{self.seed!r}"
            )
        clock = _finite(self.episode_ms, "episode_ms")
        if clock <= 0.0:
            raise InjectionError(
                f"ScenarioSchedule.episode_ms must be positive, got {clock}"
            )
        base = _finite(self.base_ms, "base_ms")
        if base < 0.0:
            raise InjectionError(
                f"ScenarioSchedule.base_ms must be non-negative, got {base}"
            )

    @property
    def episodes(self) -> tuple[int, ...]:
        """Episode indices carrying at least one injection, ascending."""
        return tuple(sorted({plan.episode for plan in self.plans}))

    def plans_at(self, episode: int) -> tuple[InjectionPlan, ...]:
        """Plans scheduled for ``episode``, in declaration order."""
        if isinstance(episode, bool) or not isinstance(episode, int):
            raise InjectionError(f"episode must be an integer, got {episode!r}")
        return tuple(plan for plan in self.plans if plan.episode == episode)

    def _clock(self, plan: InjectionPlan, episode: int) -> float:
        if plan.at_ms is not None:
            return float(plan.at_ms)
        return float(self.base_ms) + float(episode) * float(self.episode_ms)

    def apply(
        self,
        episode: int,
        state: ContinuumState,
        security: SecurityState,
    ) -> InjectionOutcome:
        """Apply every plan for ``episode``, in declaration order.

        The occurrence index threaded into each injector is the plan's position
        in the *whole* schedule, so two identical plans (same technique, host,
        severity and stamp) still emit two distinct ``event_id`` values and the
        security event log keeps both records. Applying a plan that would stamp
        a state earlier than its own clock raises rather than rewinding it; use
        :attr:`base_ms` to put an episode clock on the run's timeline.
        """
        _check_state(state)
        _check_security(security)
        if isinstance(episode, bool) or not isinstance(episode, int):
            raise InjectionError(f"episode must be an integer, got {episode!r}")
        stamped = [
            (ordinal, plan)
            for ordinal, plan in enumerate(self.plans)
            if plan.episode == episode
        ]
        events: list[SecurityEvent] = []
        for ordinal, plan in stamped:
            at_ms = self._clock(plan, episode)
            _monotonic(state, at_ms)
            if plan.technique == "T1204.003":
                state, security, event = inject_unsigned_image(
                    state,
                    security,
                    plan.host_id,
                    at_ms=at_ms,
                    seed=self.seed,
                    severity=(
                        DEFAULT_UNSIGNED_IMAGE_SEVERITY
                        if plan.severity is None
                        else plan.severity
                    ),
                    sequence=ordinal,
                )
            elif plan.technique == "T1496":
                assert plan.severity is not None  # validated at construction
                state, security, event = inject_cpu_hijack(
                    state,
                    security,
                    plan.host_id,
                    at_ms=at_ms,
                    severity=plan.severity,
                    seed=self.seed,
                    sequence=ordinal,
                )
            else:
                assert plan.degradation is not None  # validated
                assert plan.to_host is not None  # validated
                state, security, event = inject_network_dos(
                    state,
                    security,
                    plan.host_id,
                    plan.to_host,
                    at_ms=at_ms,
                    degradation=plan.degradation,
                    severity=plan.severity,
                    seed=self.seed,
                    sequence=ordinal,
                )
            events.append(event)
        return InjectionOutcome(
            state=state,
            security=security,
            events=tuple(events),
        )

    def apply_all(
        self,
        state: ContinuumState,
        security: SecurityState,
    ) -> InjectionOutcome:
        """Apply the whole schedule in episode order, accumulating effects."""
        _check_state(state)
        _check_security(security)
        events: list[SecurityEvent] = []
        for episode in self.episodes:
            outcome = self.apply(episode, state, security)
            state, security = outcome.state, outcome.security
            events.extend(outcome.events)
        return InjectionOutcome(
            state=state, security=security, events=tuple(events)
        )

    def describe(self) -> dict[str, Any]:
        """JSON-safe schedule description, for a trace header."""
        return {
            "seed": self.seed,
            "episode_ms": self.episode_ms,
            "base_ms": self.base_ms,
            "episodes": list(self.episodes),
            "plans": [plan.to_dict() for plan in self.plans],
        }

    @classmethod
    def randomized(
        cls,
        *,
        seed: int,
        hosts: Sequence[str],
        episodes: Iterable[int],
        techniques: Sequence[str] = INJECTABLE_TECHNIQUES,
        max_per_episode: int = 2,
        episode_ms: float = 1000.0,
        base_ms: float = 0.0,
    ) -> ScenarioSchedule:
        """Derive a schedule deterministically from ``seed``.

        For each episode the generator draws an injection count in
        ``0..max_per_episode`` and then, for each injection, a technique and a
        target uniformly from the supplied pools; a ``T1498`` plan draws a
        distinct peer and a degradation in ``[0.2, 0.8)``, and a ``T1496``
        plan a severity in ``[0.2, 0.9)``. Both are rounded to three decimals
        so the schedule description round-trips.

        ``base_ms`` is passed through to the schedule so a generated schedule
        can be applied to a state that is already on a run clock; see
        :class:`ScenarioSchedule`.

        This generation algorithm is a documented part of the experiment: a
        run is reproducible from ``(seed, hosts, episodes, techniques,
        max_per_episode, episode_ms, base_ms)`` and a trace must record
        :meth:`describe` so the derivation can be reconstructed even if the
        generator changes.

        Raises:
            InjectionError: an empty host pool, an unknown technique, an
                invalid ``episode_ms``/``base_ms``, or ``max_per_episode``
                outside ``0..4``.
        """
        pool = [host for host in hosts]
        if not pool:
            raise InjectionError(
                "ScenarioSchedule.randomized requires a non-empty host pool"
            )
        for host in pool:
            if not isinstance(host, str) or not host:
                raise InjectionError(
                    "ScenarioSchedule.randomized host ids must be non-empty "
                    f"strings, got {host!r}"
                )
        technique_pool = list(techniques)
        if not technique_pool:
            raise InjectionError(
                "ScenarioSchedule.randomized requires a non-empty technique "
                "pool"
            )
        for technique in technique_pool:
            if technique not in INJECTABLE_TECHNIQUES:
                raise InjectionError(
                    f"unknown technique {technique!r}; known: "
                    f"{INJECTABLE_TECHNIQUES}"
                )
        if (
            isinstance(max_per_episode, bool)
            or not isinstance(max_per_episode, int)
            or not 0 <= max_per_episode <= 4
        ):
            raise InjectionError(
                "max_per_episode must be an integer in 0..4, got "
                f"{max_per_episode!r}"
            )
        episode_list = sorted({int(episode) for episode in episodes})
        if any(episode < 0 for episode in episode_list):
            raise InjectionError("episode indices must be non-negative")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise InjectionError(
                f"seed must be a non-negative integer, got {seed!r}"
            )
        rng = random.Random(seed)
        plans: list[InjectionPlan] = []
        for episode in episode_list:
            count = rng.randrange(max_per_episode + 1)
            for _ in range(count):
                technique = rng.choice(technique_pool)
                host = rng.choice(pool)
                if technique == "T1498":
                    peers = [
                        candidate for candidate in pool if candidate != host
                    ]
                    if not peers:  # pragma: no cover - pool has >= 1 host
                        continue
                    plans.append(
                        InjectionPlan(
                            episode=episode,
                            technique=technique,
                            host_id=host,
                            to_host=rng.choice(peers),
                            degradation=round(rng.uniform(0.2, 0.8), 3),
                        )
                    )
                elif technique == "T1496":
                    plans.append(
                        InjectionPlan(
                            episode=episode,
                            technique=technique,
                            host_id=host,
                            severity=round(rng.uniform(0.2, 0.9), 3),
                        )
                    )
                else:
                    plans.append(
                        InjectionPlan(
                            episode=episode,
                            technique=technique,
                            host_id=host,
                        )
                    )
        return cls(
            plans=tuple(plans),
            seed=seed,
            episode_ms=episode_ms,
            base_ms=base_ms,
        )
