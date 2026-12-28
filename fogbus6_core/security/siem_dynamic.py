"""SDA bridge: MITRE ATT&CK detections from SecConEC's dynamic monitors.

SecConEC's Security Dynamic Analysis (SDA) plane polls every actor and applies
one policy per resource class. The policies are notification formatters: they
return ``(subject, body)`` strings that are emailed, so their output cannot be
fed to a scheduler. This module keeps their **decision rules and thresholds
verbatim** and turns them into typed ``SecurityEvent`` records from
``fogbus6_core.contracts``:

=============================  ==========================================
vendored policy                technique and FogBus6 consequence
=============================  ==========================================
``computation.py``             ``T1496`` Resource Hijacking. The event's
                               severity becomes the fractional capacity loss
                               ``phi_hijack`` that slows the twin's service
                               time (see ``hijack_loss_by_host``).
``network_container.py``       ``T1498`` Network Denial of Service. Folding
                               ``apply_dos_event`` into a state raises the
                               affected links' ``dos_degradation``, which
                               directly increases the twin's transfer time.
``images.py`` / signature      ``T1204.003`` Malicious/unsigned image. A
                               failed signature check or an image outside the
                               allowlist blocks the host through
                               ``SecurityState.unsigned_images``.
=============================  ==========================================

Thresholds, and why they are reproduced rather than imported
------------------------------------------------------------

The vendored modules define their thresholds inside the policy classes and only
consume them to build an email string. The bridge needs the same constants *and*
structured values (CPU fraction, bytes, container id), so it restates the
comparison exactly and documents its source:

* ``computation.py``: ``cpu_percent = data['cpu_percent'] * 100`` then
  ``cpu_percent > 80 or memory_percent > 80``. Restated as a strict
  ``> 0.80`` on the fraction; exactly 80% is *not* suspicious, matching the
  vendored ``>``.
* ``network_container.py``: ``rx_bytes > 1_000_000 or tx_bytes > 1_000_000``,
  strict. Those constants are reproduced unchanged.
* ``images.py`` and ``dynamic/policies/container.py``: membership in
  ``valid_images``.

Two caveats the paper must state rather than hide:

1. The vendored network policy compares **cumulative** Docker counters against
   1 MB, so in a real deployment every container that ever transferred 1 MB is
   "suspicious". ``NetworkSample`` therefore requires **bytes observed during
   the sampling interval**, not lifetime counters. The constant is preserved;
   the measurement window is made explicit.
2. Severity is a **policy mapping**, not a measurement. It converts an
   exceedance into a risk increment in ``[0, 1]`` with a documented linear ramp
   (``SEVERITY_FLOOR`` plus the remaining headroom), because the contracts need
   a bounded severity and the vendored policies emit only a boolean. These
   constants are experiment knobs and are named as such.

Times are milliseconds, bytes are bytes. No numpy, no torch, and this module
never executes a container or opens a socket: it is a pure transformer from
samples to events.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

from fogbus6_core.contracts import (
    ContinuumState,
    LinkState,
    SecurityEvent,
    SecurityState,
)
from fogbus6_core.security.siem_static import ImageSignatureCheck
from fogbus6_core.twin.models import DEFAULT_MAX_HIJACK_LOSS

__all__ = [
    "CPU_THRESHOLD",
    "DEFAULT_MAX_DOS_LOSS",
    "DEFAULT_NETWORK_SEVERITY_FLOOR",
    "DEFAULT_SEVERITY_FLOOR",
    "DEFAULT_UNSIGNED_IMAGE_SEVERITY",
    "MAX_DOS_DEGRADATION",
    "MEMORY_THRESHOLD",
    "RX_THRESHOLD_BYTES",
    "TX_THRESHOLD_BYTES",
    "ComputationSample",
    "NetworkSample",
    "SiemDynamicError",
    "apply_dos_event",
    "detect_computation",
    "detect_network",
    "dos_loss",
    "exceedance_severity",
    "hijack_loss_by_host",
    "image_signature_events",
    "unsigned_image_event",
]

# ---------------------------------------------------------------------------
# thresholds (kept in lock-step with the vendored policies by a test)
# ---------------------------------------------------------------------------

#: CPU fraction above which ``computation.py`` raises a T1496 warning.
#:
#: The vendored policy scales the fraction by 100 and compares ``> 80``; this is
#: the same strict inequality on ``0.80``.
CPU_THRESHOLD: float = 0.80

#: Memory fraction above which ``computation.py`` raises a T1496 warning.
MEMORY_THRESHOLD: float = 0.80

#: Received bytes above which ``network_container.py`` raises a T1498 warning.
RX_THRESHOLD_BYTES: float = 1_000_000.0

#: Transmitted bytes above which ``network_container.py`` raises T1498.
TX_THRESHOLD_BYTES: float = 1_000_000.0

#: Severity ramps start here so that even a borderline detection is non-zero.
DEFAULT_SEVERITY_FLOOR: float = 0.20

#: Network detections ramp from a lower floor: a single 1 MB burst is weaker
#: evidence of T1498 than a sustained CPU saturation is of T1496.
DEFAULT_NETWORK_SEVERITY_FLOOR: float = 0.10

#: Severity assigned to an image whose SecConEC signature does not verify.
#:
#: Above the contract's 0.75 quarantine threshold (``SecurityState.with_event``)
#: because an unsigned image is a deployment-integrity failure, but below 1.0
#: because "unsigned" is not the same claim as "known malicious".
DEFAULT_UNSIGNED_IMAGE_SEVERITY: float = 0.90

#: Fraction of a link's remaining bandwidth a T1498 event can remove.
DEFAULT_MAX_DOS_LOSS: float = 0.95

#: Contract ``dos_degradation`` must stay strictly below 1.0; stop just short.
MAX_DOS_DEGRADATION: float = 0.999


class SiemDynamicError(ValueError):
    """A detector input is not something the SDA bridge can interpret."""


def _finite(value: float, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SiemDynamicError(
            f"{field_name} must be numeric, got {type(value).__name__}"
        )
    number = float(value)
    if not math.isfinite(number):
        raise SiemDynamicError(f"{field_name} must be finite, got {number!r}")
    return number


def _non_negative(value: float, field_name: str) -> float:
    number = _finite(value, field_name)
    if number < 0.0:
        raise SiemDynamicError(
            f"{field_name} must be non-negative, got {number}"
        )
    return number


def _ratio(value: float, field_name: str) -> float:
    number = _finite(value, field_name)
    if not 0.0 <= number <= 1.0:
        raise SiemDynamicError(f"{field_name} must lie in [0, 1], got {number}")
    return number


# ---------------------------------------------------------------------------
# samples
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ComputationSample:
    """One container's CPU and memory utilisation, as SDA3 reports it.

    ``cpu_fraction`` is the fraction of **one core** that the container used in
    the sampling interval (the convention the vendored policy implies when it
    multiplies by 100 and compares with 80). It may exceed 1.0 on a multi-core
    host, in which case the detection is certainly triggered.
    ``memory_fraction`` is the fraction of the host's memory in ``[0, 1]``.
    """

    host_id: str
    container_id: str
    cpu_fraction: float
    memory_fraction: float
    timestamp_ms: float

    def __post_init__(self) -> None:
        if not self.host_id:
            raise SiemDynamicError(
                "ComputationSample.host_id must be non-empty"
            )
        if not self.container_id:
            raise SiemDynamicError(
                "ComputationSample.container_id must be non-empty"
            )
        _non_negative(self.cpu_fraction, "cpu_fraction")
        _ratio(self.memory_fraction, "memory_fraction")
        _non_negative(self.timestamp_ms, "timestamp_ms")


@dataclass(frozen=True, slots=True)
class NetworkSample:
    """One container's network traffic **during the sampling interval**.

    ``rx_bytes`` and ``tx_bytes`` are interval deltas, not the lifetime
    cumulative counters Docker reports. The vendored policy compares cumulative
    counters, which over-triggers; the constant is preserved but the window is
    made explicit (see the module docstring).
    """

    host_id: str
    container_id: str
    rx_bytes: float
    tx_bytes: float
    timestamp_ms: float

    def __post_init__(self) -> None:
        if not self.host_id:
            raise SiemDynamicError("NetworkSample.host_id must be non-empty")
        if not self.container_id:
            raise SiemDynamicError(
                "NetworkSample.container_id must be non-empty"
            )
        _non_negative(self.rx_bytes, "rx_bytes")
        _non_negative(self.tx_bytes, "tx_bytes")
        _non_negative(self.timestamp_ms, "timestamp_ms")


# ---------------------------------------------------------------------------
# severity mapping
# ---------------------------------------------------------------------------


def exceedance_severity(
    value: float,
    threshold: float,
    *,
    ceiling: float,
    floor: float = DEFAULT_SEVERITY_FLOOR,
) -> float:
    """Map how far ``value`` exceeds ``threshold`` onto ``[floor, 1]``.

    The ramp is linear in the remaining headroom::

        ratio = min(1, (value - threshold) / (ceiling - threshold))
        severity = floor + (1 - floor) * ratio

    ``value <= threshold`` returns ``0.0`` (no event). ``ceiling`` is the value
    at which the detection is maximally severe: for a fraction bounded by 1.0
    it is 1.0; for byte counters it is ``2 * threshold``. The floor and ceiling
    are **policy constants, not measurements**; they are parameters so an
    experiment can sweep them.

    Raises:
        SiemDynamicError: a threshold is not positive, ``ceiling <= threshold``,
            ``floor`` is outside ``[0, 1]``, or a value is non-finite.
    """
    limit = _finite(threshold, "threshold")
    top = _finite(ceiling, "ceiling")
    base = _ratio(floor, "floor")
    if limit <= 0.0:
        raise SiemDynamicError(f"threshold must be positive, got {limit}")
    if top <= limit:
        raise SiemDynamicError(
            f"ceiling must exceed threshold, got ceiling={top}, "
            f"threshold={limit}"
        )
    observed = _finite(value, "value")
    if observed <= limit:
        return 0.0
    ratio = min(1.0, (observed - limit) / (top - limit))
    return min(1.0, base + (1.0 - base) * ratio)


# ---------------------------------------------------------------------------
# detectors
# ---------------------------------------------------------------------------


def _event_id(
    source: str, host_id: str, technique: str, timestamp_ms: float, subject: str
) -> str:
    """Stable, collision-free identity for one detection.

    The timestamp field used to be formatted with ``:g`` — six significant
    digits — so at epoch-millisecond magnitude (the convention the live feed
    uses: ``time.time() * 1000.0``) every detection of the same container on the
    same host within roughly 2.8 hours collided into one id. The risk model
    treats a repeated ``event_id`` as a window replay and drops it, so a
    sustained attack was counted exactly once and accumulated risk never crossed
    ``risk_limit`` or ``quarantine_threshold``: the mask and the commit-time gate
    kept allowing the host. ``repr(float)`` is the shortest representation that
    round-trips exactly, so two distinct timestamps cannot share an id, and the
    id stays readable (no hash to reverse when reading a SIEM log).
    """
    if isinstance(timestamp_ms, bool) or not isinstance(timestamp_ms, (int, float)):
        raise SiemDynamicError(
            f"timestamp_ms must be numeric, got {type(timestamp_ms).__name__}"
        )
    return (
        f"{source}:{host_id}:{technique}:{float(timestamp_ms)!r}:{subject}"
    )


def detect_computation(
    sample: ComputationSample,
    *,
    cpu_threshold: float = CPU_THRESHOLD,
    memory_threshold: float = MEMORY_THRESHOLD,
    severity_floor: float = DEFAULT_SEVERITY_FLOOR,
    event_id: str | None = None,
) -> tuple[SecurityEvent, ...]:
    """SDA3 computation monitor: T1496 Resource Hijacking.

    Applies the vendored policy's strict comparison (CPU or memory **above**
    80% of one core / of host memory). When triggered, emits one T1496 event
    whose severity is the larger of the two exceedance ramps; the detail names
    both fractions and both thresholds so an auditor can recompute the
    decision.

    Raises:
        SiemDynamicError: ``sample`` is not a ``ComputationSample`` or a
            threshold is invalid.
    """
    if not isinstance(sample, ComputationSample):
        raise SiemDynamicError(
            f"sample must be a ComputationSample, got {type(sample).__name__}"
        )
    cpu_severity = exceedance_severity(
        sample.cpu_fraction,
        cpu_threshold,
        ceiling=1.0,
        floor=severity_floor,
    )
    memory_severity = exceedance_severity(
        sample.memory_fraction,
        memory_threshold,
        ceiling=1.0,
        floor=severity_floor,
    )
    severity = max(cpu_severity, memory_severity)
    if severity <= 0.0:
        return ()
    identifier = event_id or _event_id(
        "secconec-sda3",
        sample.host_id,
        "T1496",
        sample.timestamp_ms,
        sample.container_id,
    )
    return (
        SecurityEvent(
            event_id=identifier,
            timestamp_ms=sample.timestamp_ms,
            technique="T1496",
            target_host=sample.host_id,
            severity=severity,
            detail=(
                f"container {sample.container_id}: cpu_fraction="
                f"{sample.cpu_fraction:.6g} (threshold {cpu_threshold:.6g}), "
                f"memory_fraction={sample.memory_fraction:.6g} "
                f"(threshold {memory_threshold:.6g})"
            ),
            source="secconec-sda3-computation",
        ),
    )


def detect_network(
    sample: NetworkSample,
    *,
    rx_threshold_bytes: float = RX_THRESHOLD_BYTES,
    tx_threshold_bytes: float = TX_THRESHOLD_BYTES,
    severity_floor: float = DEFAULT_NETWORK_SEVERITY_FLOOR,
    event_id: str | None = None,
) -> tuple[SecurityEvent, ...]:
    """SDA1 network monitor: T1498 Network Denial of Service.

    Applies the vendored policy's strict ``rx > 1 MB or tx > 1 MB`` test on
    interval bytes. The severity ramp is relative to the *smaller* of the two
    thresholds that was crossed, with a ceiling of twice that threshold, so a
    host pushing twice its allowance is maximally severe.

    Raises:
        SiemDynamicError: ``sample`` is not a ``NetworkSample`` or a threshold
            is not positive.
    """
    if not isinstance(sample, NetworkSample):
        raise SiemDynamicError(
            f"sample must be a NetworkSample, got {type(sample).__name__}"
        )
    rx_limit = _finite(rx_threshold_bytes, "rx_threshold_bytes")
    tx_limit = _finite(tx_threshold_bytes, "tx_threshold_bytes")
    if rx_limit <= 0.0 or tx_limit <= 0.0:
        raise SiemDynamicError(
            "rx_threshold_bytes and tx_threshold_bytes must be positive, got "
            f"rx={rx_limit}, tx={tx_limit}"
        )
    rx_crossed = sample.rx_bytes > rx_limit
    tx_crossed = sample.tx_bytes > tx_limit
    if not (rx_crossed or tx_crossed):
        return ()
    candidates = []
    if rx_crossed:
        candidates.append(
            exceedance_severity(
                sample.rx_bytes,
                rx_limit,
                ceiling=2.0 * rx_limit,
                floor=severity_floor,
            )
        )
    if tx_crossed:
        candidates.append(
            exceedance_severity(
                sample.tx_bytes,
                tx_limit,
                ceiling=2.0 * tx_limit,
                floor=severity_floor,
            )
        )
    severity = max(candidates)
    identifier = event_id or _event_id(
        "secconec-sda1",
        sample.host_id,
        "T1498",
        sample.timestamp_ms,
        sample.container_id,
    )
    return (
        SecurityEvent(
            event_id=identifier,
            timestamp_ms=sample.timestamp_ms,
            technique="T1498",
            target_host=sample.host_id,
            severity=severity,
            detail=(
                f"container {sample.container_id}: "
                f"rx_bytes={sample.rx_bytes:.6g} "
                f"(threshold {rx_limit:.6g}), tx_bytes={sample.tx_bytes:.6g} "
                f"(threshold {tx_limit:.6g}) during the sampling interval"
            ),
            source="secconec-sda1-network",
        ),
    )


def unsigned_image_event(
    host_id: str,
    image: str,
    *,
    timestamp_ms: float,
    reason: str,
    severity: float = DEFAULT_UNSIGNED_IMAGE_SEVERITY,
    event_id: str | None = None,
) -> SecurityEvent:
    """Build a T1204.003 event for an image whose integrity check failed.

    ``reason`` is free text naming the failed check (missing signature, invalid
    signature, not in the allowlist); it is copied into the event detail so the
    audit trail records *why*, not just that the image was refused.

    Raises:
        SiemDynamicError: a required string is empty or ``severity`` is outside
            ``[0, 1]``.
    """
    if not host_id:
        raise SiemDynamicError("host_id must be non-empty")
    if not image:
        raise SiemDynamicError("image must be non-empty")
    if not reason:
        raise SiemDynamicError("reason must be non-empty")
    return SecurityEvent(
        event_id=event_id
        or _event_id("secconec-ssa", host_id, "T1204.003", timestamp_ms, image),
        timestamp_ms=timestamp_ms,
        technique="T1204.003",
        target_host=host_id,
        severity=_ratio(severity, "severity"),
        detail=f"image {image}: {reason}",
        source="secconec-ssa-images",
    )


def image_signature_events(
    host_id: str,
    image: str,
    check: ImageSignatureCheck,
    *,
    timestamp_ms: float,
    severity: float = DEFAULT_UNSIGNED_IMAGE_SEVERITY,
    event_id: str | None = None,
) -> tuple[SecurityEvent, ...]:
    """T1204.003 events for one image: empty when the signature verifies.

    This is the wiring point between ``siem_static.ImageSignatureVerifier`` and
    the risk model. A failed check yields exactly one event whose detail names
    the verifier's reason and the signed-bytes digest, so the event can be
    reconciled with the audit record.

    Raises:
        SiemDynamicError: ``check`` is not an ``ImageSignatureCheck``.
    """
    if not isinstance(check, ImageSignatureCheck):
        raise SiemDynamicError(
            f"check must be an ImageSignatureCheck, got {type(check).__name__}"
        )
    if check.valid:
        return ()
    reason = (
        f"{check.reason} (algorithm={check.algorithm}, "
        f"signed_sha256={check.payload_sha256})"
    )
    return (
        unsigned_image_event(
            host_id,
            image,
            timestamp_ms=timestamp_ms,
            reason=reason,
            severity=severity,
            event_id=event_id,
        ),
    )


# ---------------------------------------------------------------------------
# folding detections back into the physical/security state
# ---------------------------------------------------------------------------


def hijack_loss_by_host(
    security: SecurityState,
    *,
    cap: float = DEFAULT_MAX_HIJACK_LOSS,
) -> dict[str, float]:
    """Fractional service-capacity loss per host implied by T1496 events.

    Every T1496 event in the state's bounded event window removes
    ``severity`` of the remaining capacity independently::

        phi_j = min(cap, 1 - prod(1 - severity_i))

    The compounding form means two 0.5-severity hijacks cost 75% of the host,
    which is the conservative reading of concurrent hijacks. The result is
    capped at ``cap < 1`` so the twin's service-rate denominator
    ``mu * (1 - phi)`` stays positive; ``cap`` defaults to the same bound as
    ``twin.models.DEFAULT_MAX_HIJACK_LOSS``.

    The function reads the event window rather than ``risk_by_host`` on
    purpose: risk is STRIDE-weighted and decayed (see
    ``security.risk_model``), whereas the capacity loss must be attributable to
    T1496 specifically.

    Returns:
        ``{host_id: phi}`` for hosts with at least one T1496 event; hosts with
        none are omitted (the twin treats them as zero loss).

    Raises:
        SiemDynamicError: ``cap`` is outside ``[0, 1)``.
    """
    bound = _ratio(cap, "cap")
    if bound >= 1.0:
        raise SiemDynamicError(f"cap must be < 1, got {bound}")
    remaining: dict[str, float] = {}
    for event in security.events:
        if event.technique != "T1496":
            continue
        remaining[event.target_host] = remaining.get(event.target_host, 1.0) * (
            1.0 - float(event.severity)
        )
    return {
        host: min(bound, 1.0 - value)
        for host, value in remaining.items()
        if 1.0 - value > 0.0
    }


def dos_loss(
    event: SecurityEvent,
    *,
    cap: float = DEFAULT_MAX_DOS_LOSS,
) -> float:
    """Fraction of remaining link bandwidth removed by one T1498 event.

    ``loss = cap * severity``. ``cap`` defaults to 0.95 so that even a
    maximally severe event leaves 5% of the link, consistent with the contract's
    requirement that ``dos_degradation < 1``.

    Raises:
        SiemDynamicError: the event is not a T1498 event, or ``cap`` is invalid.
    """
    if not isinstance(event, SecurityEvent):
        raise SiemDynamicError(
            f"event must be a SecurityEvent, got {type(event).__name__}"
        )
    if event.technique != "T1498":
        raise SiemDynamicError(
            f"dos_loss requires a T1498 event, got {event.technique!r}"
        )
    bound = _ratio(cap, "cap")
    return min(MAX_DOS_DEGRADATION, bound * float(event.severity))


def apply_dos_event(
    state: ContinuumState,
    event: SecurityEvent,
    *,
    cap: float = DEFAULT_MAX_DOS_LOSS,
) -> ContinuumState:
    """Return a new state whose incident links are degraded by a T1498 event.

    Every link whose ``src`` or ``dst`` is the event's ``target_host`` has its
    ``dos_degradation`` compounded::

        new = 1 - (1 - old) * (1 - loss)

    and clamped below 1.0. The twin's transfer time divides serialisation by
    ``(1 - dos_degradation)``, so a degraded link directly increases the
    predicted cost of a cross-host dependency -- the bridge from a live SIEM
    detection to the certificate's ``J_phys``.

    If the host has no incident links the state is returned unchanged (there is
    nothing to degrade; this is a documented no-op, not a silent fallback).

    Raises:
        SiemDynamicError: the event is not a T1498 event or ``cap`` is invalid.
    """
    if not isinstance(state, ContinuumState):
        raise SiemDynamicError(
            f"state must be a ContinuumState, got {type(state).__name__}"
        )
    loss = dos_loss(event, cap=cap)
    if loss <= 0.0:
        return state
    target = event.target_host
    changed = False
    links: list[LinkState] = []
    for link in state.links:
        if link.src != target and link.dst != target:
            links.append(link)
            continue
        degraded = 1.0 - (1.0 - float(link.dos_degradation)) * (1.0 - loss)
        degraded = min(MAX_DOS_DEGRADATION, degraded)
        links.append(
            LinkState(
                src=link.src,
                dst=link.dst,
                latency_ms=link.latency_ms,
                bandwidth_bytes_per_ms=link.bandwidth_bytes_per_ms,
                dos_degradation=degraded,
            )
        )
        changed = True
    if not changed:
        return state
    return state.advanced(links=tuple(links))


def host_risk_increments(
    events: Iterable[SecurityEvent],
) -> dict[str, float]:
    """Sum raw event severities per host (unweighted ``SecurityState`` view).

    Not the STRIDE-weighted score of ``security.risk_model.SecurityRiskModel``;
    exposed because the contract's own ``SecurityState.with_event`` folds
    severities additively and a caller may want the same arithmetic before the
    risk model is built.

    Raises:
        SiemDynamicError: an element is not a ``SecurityEvent``.
    """
    increments: dict[str, float] = {}
    for event in events:
        if not isinstance(event, SecurityEvent):
            raise SiemDynamicError(
                f"events must contain SecurityEvent, got {type(event).__name__}"
            )
        increments[event.target_host] = increments.get(
            event.target_host, 0.0
        ) + float(event.severity)
    return increments
