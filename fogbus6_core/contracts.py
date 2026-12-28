"""Canonical data contracts shared by every FogBus6 component.

This module is the frozen interface between the physical plane, the digital
twin, the certifier (`Pramana`), the shield (`TwinShield`), and any pluggable
intelligence. Nothing here imports the framework, torch, or a component's
``utils``: the contracts must stay importable from a bare interpreter so that
offline analysis, tests and the LLM plugins can construct them without a
running continuum.

Design rules, in order of importance:

1. **Immutable.** Every record is a frozen dataclass with tuple-typed
   collections, so a snapshot handed to a plugin cannot be mutated underneath
   the session that owns it. Darpan's whole safety argument rests on snapshots
   being forkable without aliasing.
2. **Serialisable.** ``to_dict`` / ``from_dict`` round-trip exactly, and the
   JSON form is the wire format between the master, the twin manager, the SIEM
   bridge and the recorded artefacts. Anything that cannot round-trip is a bug,
   not a detail.
3. **Validated at construction.** Invalid states raise immediately, at the point
   of creation, with a message naming the field. A certificate computed over a
   malformed state is worse than a crash.
4. **Explicit about uncertainty.** ``CertificateReport`` carries an interval for
   the placement range, not a point estimate, because the deployed workload is
   known to admit two model forms that differ by two orders of magnitude.

Units are fixed and stated in every field name: ``_ms`` milliseconds, ``_bytes``
bytes, ``_bytes_per_ms`` bytes per millisecond, ratios dimensionless in [0, 1]
unless named ``score``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any

__all__ = [
    "TIERS",
    "SCHEMA_VERSION",
    "PHYSICAL_TERMS",
    "SHAPING_TERMS",
    "MITRE_TECHNIQUES",
    "SecurityVerdict",
    "NodeState",
    "LinkState",
    "ContinuumState",
    "SecurityEvent",
    "SecurityState",
    "TwinSnapshot",
    "ControlSpec",
    "CertificateReport",
    "Placement",
    "RoutingMode",
    "Action",
    "CanonicalTransition",
    "ContinuumDigest",
    "tier_mask_key",
    "resolve_tier_allow_list",
]

TIERS: tuple[str, ...] = ("edge", "fog", "cloud")

#: Version of the wire/dict form of every record in this module.
#:
#: It is emitted by every ``to_dict`` and *required* by every ``from_dict``: a
#: document without it was written by a revision whose field set cannot be
#: trusted, and silently reading it is how an older master or a hand-trimmed
#: results file promotes a partial record to a trusted, allowed, ``live`` state.
#: Bump it whenever a field is added, removed or changes meaning.
SCHEMA_VERSION: int = 1

#: Reward terms that are objective-derived, keyed as they are in ``ControlSpec``.
#:
#: These two tuples are the *vocabulary* of a specification: the certifier
#: (:func:`fogbus6_core.pramana.certificate.reward_cost_terms`) raises on a term
#: name outside them, so an advisor that invents a term name hands the certifier
#: something it must refuse. They live here, in the contract module, so that the
#: producer of a ``ControlSpec`` (an advisor) and its auditor (Pramana) check the
#: same tuple instead of two copies that can drift.
PHYSICAL_TERMS: tuple[str, ...] = ("response", "processing", "network")

#: Reward terms that exist to make learning tractable rather than to express the
#: operator's objective. The names follow the shipped reward's
#: ``load_imbalance`` and ``overload_ratio``.
SHAPING_TERMS: tuple[str, ...] = ("imbalance", "overload")

#: MITRE ATT&CK for Containers techniques the security plane reacts to. The
#: identifiers are the ones `SecConEC`'s SIEM policies raise; keeping them in
#: one place stops the bridge and the shield drifting apart.
MITRE_TECHNIQUES: dict[str, str] = {
    "T1204.003": "Malicious Image",
    "T1496": "Resource Hijacking",
    "T1498": "Network Denial of Service",
    "T1610": "Deploy Container",
    "T1609": "Container Administration Command",
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _finite(value: float, field_name: str) -> float:
    _require(isinstance(value, (int, float)), f"{field_name} must be numeric")
    _require(math.isfinite(value), f"{field_name} must be finite, got {value!r}")
    return float(value)


def _ratio(value: float, field_name: str) -> float:
    value = _finite(value, field_name)
    _require(0.0 <= value <= 1.0, f"{field_name} must lie in [0, 1], got {value}")
    return value


def _non_negative(value: float, field_name: str) -> float:
    value = _finite(value, field_name)
    _require(value >= 0.0, f"{field_name} must be non-negative, got {value}")
    return value


def _payload_version(payload: Mapping[str, Any], record: str) -> int:
    """Require a payload written by this schema version.

    A dict that does not carry ``schema_version`` cannot be checked for field
    drift, so it is rejected rather than read with permissive defaults. A newer
    (or older) version number raises for the same reason.
    """
    if "schema_version" not in payload:
        raise ValueError(
            f"{record}.from_dict requires 'schema_version'={SCHEMA_VERSION}; the "
            "payload was written by a revision whose fields cannot be validated"
        )
    raw = payload["schema_version"]
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(
            f"{record}.from_dict schema_version must be an integer, got {raw!r}"
        )
    _require(
        raw == SCHEMA_VERSION,
        f"{record}.from_dict schema_version {raw} != {SCHEMA_VERSION}; a "
        "producer and a consumer from different revisions must not exchange "
        "records silently",
    )
    return raw


def _required(payload: Mapping[str, Any], key: str) -> Any:
    """Read an authority-bearing field, refusing any fail-open default."""
    if key not in payload:
        raise ValueError(
            f"{key!r} is required: a missing authority-bearing field must be "
            "refused, not defaulted to the permissive value"
        )
    return payload[key]


def _freeze_mapping(value: Mapping[Any, Any], field_name: str) -> MappingProxyType:
    """Copy a mapping into an immutable view.

    ``frozen=True`` is attribute-deep only, so a mapping field stored by
    reference can still be mutated through the caller's dict (or through a
    fork's shared field). Copy first, then expose a read-only view: the record
    owns its own entries and nothing can add, remove or overwrite one.
    """
    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must be a mapping, got {type(value).__name__}")
    return MappingProxyType(dict(value))


# ---------------------------------------------------------------------------
# physical plane
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class NodeState:
    """One actor's advertised and observed capability at a point in time."""

    host_id: str
    tier: str
    cpu_cores: int
    service_rate: float
    cpu_utilization: float = 0.0
    memory_utilization: float = 0.0
    queue_backlog_ms: float = 0.0
    signature_valid: bool = True
    quarantined: bool = False
    risk_score: float = 0.0
    capacity_ms: float = math.inf

    def __post_init__(self) -> None:
        _require(bool(self.host_id), "host_id must be non-empty")
        _require(self.tier in TIERS, f"tier must be one of {TIERS}, got {self.tier!r}")
        _require(int(self.cpu_cores) > 0, "cpu_cores must be positive")
        _require(
            _finite(self.service_rate, "service_rate") > 0.0,
            "service_rate must be positive",
        )
        _ratio(self.cpu_utilization, "cpu_utilization")
        _ratio(self.memory_utilization, "memory_utilization")
        _non_negative(self.queue_backlog_ms, "queue_backlog_ms")
        _ratio(self.risk_score, "risk_score")
        # ``+inf`` is the declared sentinel for "this actor declares no
        # capacity"; every other value must be a positive, finite millisecond
        # budget. Pramana divides by this field
        # (``certificate._host_load``/``capacity_fraction``), so a negative, zero
        # or NaN capacity would turn a rejected state into a certified one --
        # exactly the fail-open direction the contract exists to prevent.
        capacity = float(self.capacity_ms)
        _require(
            (math.isinf(capacity) and capacity > 0.0)
            or (math.isfinite(capacity) and capacity > 0.0),
            "capacity_ms must be a positive finite number of milliseconds, or "
            f"+inf when the actor declares no capacity, got {self.capacity_ms!r}",
        )

    @property
    def trusted(self) -> bool:
        """Whether this node's *own* flags permit work: signed and not quarantined.

        Deliberately node-local: it is not the security plane's permission.
        ``SecurityState.blocked`` (quarantine and unsigned images) is a separate
        predicate, and the two must be combined where a decision is made. The
        snapshot's :attr:`TwinSnapshot.safe_hosts` and the plugin digest's
        ``trusted`` field are the combined views; a bare ``trusted_hosts`` from
        the physical state is not.
        """
        return self.signature_valid and not self.quarantined

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "host_id": self.host_id,
            "tier": self.tier,
            "cpu_cores": self.cpu_cores,
            "service_rate": self.service_rate,
            "cpu_utilization": self.cpu_utilization,
            "memory_utilization": self.memory_utilization,
            "queue_backlog_ms": self.queue_backlog_ms,
            "signature_valid": self.signature_valid,
            "quarantined": self.quarantined,
            "risk_score": self.risk_score,
            "capacity_ms": None
            if math.isinf(self.capacity_ms)
            else float(self.capacity_ms),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> NodeState:
        _payload_version(payload, "NodeState")
        capacity = payload.get("capacity_ms")
        return cls(
            host_id=str(payload["host_id"]),
            tier=str(payload["tier"]),
            cpu_cores=int(payload["cpu_cores"]),
            service_rate=float(payload["service_rate"]),
            cpu_utilization=float(payload.get("cpu_utilization", 0.0)),
            memory_utilization=float(payload.get("memory_utilization", 0.0)),
            queue_backlog_ms=float(payload.get("queue_backlog_ms", 0.0)),
            signature_valid=bool(_required(payload, "signature_valid")),
            quarantined=bool(_required(payload, "quarantined")),
            risk_score=float(payload.get("risk_score", 0.0)),
            capacity_ms=math.inf if capacity is None else float(capacity),
        )


@dataclass(frozen=True, slots=True)
class LinkState:
    """A directed inter-actor link as the twin currently believes it to be."""

    src: str
    dst: str
    latency_ms: float
    bandwidth_bytes_per_ms: float
    dos_degradation: float = 0.0

    def __post_init__(self) -> None:
        _require(self.src != self.dst, "a link must connect two distinct hosts")
        _non_negative(self.latency_ms, "latency_ms")
        _non_negative(self.bandwidth_bytes_per_ms, "bandwidth_bytes_per_ms")
        _ratio(self.dos_degradation, "dos_degradation")
        _require(
            self.dos_degradation < 1.0,
            "dos_degradation == 1.0 would zero the bandwidth; model a dead link "
            "by removing it from the state instead",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "src": self.src,
            "dst": self.dst,
            "latency_ms": self.latency_ms,
            "bandwidth_bytes_per_ms": self.bandwidth_bytes_per_ms,
            "dos_degradation": self.dos_degradation,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> LinkState:
        _payload_version(payload, "LinkState")
        return cls(
            src=str(payload["src"]),
            dst=str(payload["dst"]),
            latency_ms=float(payload["latency_ms"]),
            bandwidth_bytes_per_ms=float(payload["bandwidth_bytes_per_ms"]),
            dos_degradation=float(payload.get("dos_degradation", 0.0)),
        )


@dataclass(frozen=True, slots=True)
class ContinuumState:
    """The physical plane, frozen. ``generation`` increments on every change."""

    generation: int
    timestamp_ms: float
    nodes: tuple[NodeState, ...]
    links: tuple[LinkState, ...] = ()
    provenance: str = "live"
    _host_ids: tuple[str, ...] = field(init=False, repr=False, compare=False)
    _node_by_id: dict[str, NodeState] = field(init=False, repr=False, compare=False)
    _link_by_pair: dict[tuple[str, str], LinkState] = field(
        init=False, repr=False, compare=False
    )
    _trusted_hosts: tuple[str, ...] = field(init=False, repr=False, compare=False)
    _tier_of: dict[str, str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _require(int(self.generation) >= 0, "generation must be >= 0")
        _non_negative(self.timestamp_ms, "timestamp_ms")
        _require(len(self.nodes) > 0, "a continuum state needs at least one node")
        host_ids_list: list[str] = []
        node_by_id: dict[str, NodeState] = {}
        trusted_list: list[str] = []
        tier_of: dict[str, str] = {}
        for node in self.nodes:
            hid = node.host_id
            if hid in node_by_id:
                raise ValueError("node host_ids must be unique")
            host_ids_list.append(hid)
            node_by_id[hid] = node
            tier_of[hid] = node.tier
            if node.trusted:
                trusted_list.append(hid)
        _require(
            self.provenance in {"live", "twin", "replay", "synthetic"},
            f"unknown provenance {self.provenance!r}",
        )
        link_by_pair: dict[tuple[str, str], LinkState] = {}
        for link in self.links:
            _require(
                link.src in node_by_id and link.dst in node_by_id,
                f"link {link.src}->{link.dst} references an unknown host",
            )
            link_by_pair.setdefault((link.src, link.dst), link)
        object.__setattr__(self, "_host_ids", tuple(host_ids_list))
        object.__setattr__(self, "_node_by_id", node_by_id)
        object.__setattr__(self, "_link_by_pair", link_by_pair)
        object.__setattr__(self, "_trusted_hosts", tuple(trusted_list))
        object.__setattr__(self, "_tier_of", tier_of)

    # -- lookups ---------------------------------------------------------

    @property
    def host_ids(self) -> tuple[str, ...]:
        return self._host_ids

    def has_host(self, host_id: str) -> bool:
        return host_id in self._node_by_id

    def node(self, host_id: str) -> NodeState:
        try:
            return self._node_by_id[host_id]
        except KeyError:
            raise KeyError(f"no such host {host_id!r}") from None

    def link(self, src: str, dst: str) -> LinkState:
        try:
            return self._link_by_pair[(src, dst)]
        except KeyError:
            raise KeyError(f"no such link {src}->{dst}") from None

    def has_link(self, src: str, dst: str) -> bool:
        return (src, dst) in self._link_by_pair

    @property
    def trusted_hosts(self) -> tuple[str, ...]:
        return self._trusted_hosts

    @property
    def tier_of(self) -> dict[str, str]:
        return dict(self._tier_of)

    # -- derivation ------------------------------------------------------

    def advanced(self, **changes: Any) -> ContinuumState:
        """Return a copy with ``generation`` bumped and ``changes`` applied."""
        return replace(
            self,
            generation=self.generation + 1,
            timestamp_ms=changes.pop("timestamp_ms", self.timestamp_ms),
            **changes,
        )

    def with_node(self, node: NodeState) -> ContinuumState:
        others = [n for n in self.nodes if n.host_id != node.host_id]
        ordered = sorted(others + [node], key=lambda n: n.host_id)
        return self.advanced(nodes=tuple(ordered))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "generation": self.generation,
            "timestamp_ms": self.timestamp_ms,
            "nodes": [node.to_dict() for node in self.nodes],
            "links": [link.to_dict() for link in self.links],
            "provenance": self.provenance,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ContinuumState:
        _payload_version(payload, "ContinuumState")
        # ``provenance`` is an evidence rank: defaulting an absent stamp to
        # "live" promotes an unknown-origin record to measured evidence, the one
        # direction ``continuum.trace`` explicitly forbids. Require it instead.
        return cls(
            generation=int(payload["generation"]),
            timestamp_ms=float(payload["timestamp_ms"]),
            nodes=tuple(NodeState.from_dict(item) for item in payload["nodes"]),
            links=tuple(LinkState.from_dict(item) for item in payload.get("links", ())),
            provenance=str(_required(payload, "provenance")),
        )


# ---------------------------------------------------------------------------
# security plane
# ---------------------------------------------------------------------------


class SecurityVerdict(str):
    """Closed vocabulary for how the commit gate judged an action.

    The four ``deny_*`` host verdicts are the security plane's; ``deny_residency``
    is the specification's, recorded in the same vocabulary so one outcome carries
    one verdict and the paper can name the reason a plan was refused.
    """

    ALLOW = "allow"
    DENY_SIGNATURE = "deny_signature"
    DENY_QUARANTINE = "deny_quarantine"
    DENY_RISK = "deny_risk"
    DENY_NO_ACTOR = "deny_no_actor"
    DENY_RESIDENCY = "deny_residency"


@dataclass(frozen=True, slots=True)
class SecurityEvent:
    """A single SIEM observation, in the vocabulary the shield consumes.

    ``technique`` is a MITRE ATT&CK for Containers identifier; ``target_host``
    is the actor the observation concerns; ``severity`` is a risk increment in
    [0, 1] the `SecurityRiskModel` adds to that host's score.
    """

    event_id: str
    timestamp_ms: float
    technique: str
    target_host: str
    severity: float
    detail: str = ""
    source: str = "siem"

    def __post_init__(self) -> None:
        _require(bool(self.event_id), "event_id must be non-empty")
        _non_negative(self.timestamp_ms, "timestamp_ms")
        _require(
            self.technique in MITRE_TECHNIQUES,
            f"unknown technique {self.technique!r}; known: {sorted(MITRE_TECHNIQUES)}",
        )
        _require(bool(self.target_host), "target_host must be non-empty")
        _ratio(self.severity, "severity")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "event_id": self.event_id,
            "timestamp_ms": self.timestamp_ms,
            "technique": self.technique,
            "target_host": self.target_host,
            "severity": self.severity,
            "detail": self.detail,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> SecurityEvent:
        _payload_version(payload, "SecurityEvent")
        return cls(
            event_id=str(payload["event_id"]),
            timestamp_ms=float(payload["timestamp_ms"]),
            technique=str(payload["technique"]),
            target_host=str(payload["target_host"]),
            severity=float(payload["severity"]),
            detail=str(payload.get("detail", "")),
            source=str(payload.get("source", "siem")),
        )


@dataclass(frozen=True, slots=True)
class SecurityState:
    """The security plane's view at snapshot time.

    ``risk_by_host`` is the STRIDE-weighted score the twin's
    ``SecurityRiskModel`` maintains; ``events`` is the bounded window the
    session replays into the twin's event log.
    """

    risk_by_host: Mapping[str, float] = field(default_factory=dict)
    quarantined: frozenset[str] = frozenset()
    unsigned_images: frozenset[str] = frozenset()
    events: tuple[SecurityEvent, ...] = ()
    detected_at_ms: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "risk_by_host", _freeze_mapping(self.risk_by_host, "risk_by_host")
        )
        for host, risk in self.risk_by_host.items():
            _require(bool(host), "risk_by_host keys must be non-empty")
            _ratio(risk, f"risk_by_host[{host!r}]")
        if self.detected_at_ms is not None:
            _non_negative(self.detected_at_ms, "detected_at_ms")

    def risk_of(self, host_id: str) -> float:
        """Risk the model reports for ``host_id``; 0.0 means "known and clean".

        A miss is 0.0 only because the snapshot boundary cross-checks every key
        against ``state.host_ids`` (``TwinSnapshot.__post_init__`` rejects a
        security plane that names a host the physical plane does not have), so
        an unknown id cannot reach a consumer through a validated snapshot. A
        typo in ``risk_by_host`` is then a construction error rather than a
        silent clean bill of health.
        """
        return float(self.risk_by_host.get(host_id, 0.0))

    def blocked(self, host_id: str) -> bool:
        return host_id in self.quarantined or host_id in self.unsigned_images

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "risk_by_host": dict(self.risk_by_host),
            "quarantined": sorted(self.quarantined),
            "unsigned_images": sorted(self.unsigned_images),
            "events": [event.to_dict() for event in self.events],
            "detected_at_ms": self.detected_at_ms,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> SecurityState:
        _payload_version(payload, "SecurityState")
        detected = payload.get("detected_at_ms")
        # The three host-keyed fields are the security plane's authority. A
        # document that omitted them used to parse as "nothing is quarantined,
        # nothing is unsigned, no host carries risk" -- i.e. allow everything.
        # Require them and make the caller omit-by-error, which the feed turns
        # into its fail-closed "no live state".
        return cls(
            risk_by_host={
                str(k): float(v)
                for k, v in _required(payload, "risk_by_host").items()
            },
            quarantined=frozenset(_required(payload, "quarantined")),
            unsigned_images=frozenset(_required(payload, "unsigned_images")),
            events=tuple(SecurityEvent.from_dict(item) for item in payload.get("events", ())),
            detected_at_ms=None if detected is None else float(detected),
        )

    def with_event(self, event: SecurityEvent, *, decay: float = 0.0) -> SecurityState:
        """Fold one event in: additive risk on its target, quarantine on high severity."""
        risks = {host: float(risk) * (1.0 - decay) for host, risk in self.risk_by_host.items()}
        current = risks.get(event.target_host, 0.0)
        risks[event.target_host] = min(1.0, current + event.severity)
        quarantined = set(self.quarantined)
        if event.severity >= 0.75:
            quarantined.add(event.target_host)
        return SecurityState(
            risk_by_host=risks,
            quarantined=frozenset(quarantined),
            unsigned_images=self.unsigned_images,
            events=(event,) + tuple(e for e in self.events if e.event_id != event.event_id),
            detected_at_ms=event.timestamp_ms,
        )


# ---------------------------------------------------------------------------
# twin
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TwinSnapshot:
    """An immutable, forkable branch point: Darpan's ``Q_t``.

    ``model_version`` and ``calibration`` identify the fitted twin so that a
    certificate issued against a snapshot can be checked against the models it
    used. ``seed`` makes a forked branch reproducible.
    """

    snapshot_id: str
    created_at_ms: float
    state: ContinuumState
    security: SecurityState = field(default_factory=SecurityState)
    model_version: str = "unfitted"
    calibration: Mapping[str, float] = field(default_factory=dict)
    seed: int = 0
    _safe_hosts: tuple[str, ...] = field(init=False, repr=False, compare=False)
    _default_digest: Any = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _require(bool(self.snapshot_id), "snapshot_id must be non-empty")
        _non_negative(self.created_at_ms, "created_at_ms")
        _require(int(self.seed) >= 0, "seed must be non-negative")
        object.__setattr__(
            self, "calibration", _freeze_mapping(self.calibration, "calibration")
        )
        for key, value in self.calibration.items():
            _finite(value, f"calibration[{key!r}]")
        # The snapshot is the only place both planes are in hand, so it is where
        # the security plane's host vocabulary is checked. A key that names no
        # actor (edge-0 vs edge0, an upper-cased board label, a stray space) made
        # the risk, quarantine and unsigned-image lookups silently miss, which
        # reads as "clean at risk 0.0" instead of "no such host".
        known = self.state._node_by_id
        for name, keys in (
            ("risk_by_host", self.security.risk_by_host),
            ("quarantined", self.security.quarantined),
            ("unsigned_images", self.security.unsigned_images),
        ):
            if keys:
                unknown = sorted(k for k in keys if k not in known)
                _require(
                    not unknown,
                    f"security.{name} names host(s) absent from state.nodes: "
                    f"{unknown}; known: {sorted(known)}",
                )
        if self.security.events:
            unknown_events = sorted(
                {
                    event.target_host
                    for event in self.security.events
                    if event.target_host not in known
                }
            )
            _require(
                not unknown_events,
                f"security.events target host(s) absent from state.nodes: "
                f"{unknown_events}; known: {sorted(known)}",
            )
        object.__setattr__(
            self,
            "_safe_hosts",
            tuple(
                host
                for host in self.state._trusted_hosts
                if not self.security.blocked(host)
            ),
        )
        object.__setattr__(self, "_default_digest", None)

    @property
    def hosts(self) -> tuple[str, ...]:
        return self.state._host_ids

    @property
    def safe_hosts(self) -> tuple[str, ...]:
        """Actors both planes permit: node flags *and* the security plane.

        The physical state's ``trusted_hosts`` is node-local; this is the
        combined predicate a placement decision must use. It exists so the two
        views cannot be consulted inconsistently (the plugin digest and the
        fused path are its consumers).
        """
        return self._safe_hosts

    def fork(self, *, snapshot_id: str, state: ContinuumState | None = None) -> TwinSnapshot:
        """Derive an isolated branch; the parent is untouched."""
        return replace(
            self,
            snapshot_id=snapshot_id,
            state=state if state is not None else self.state,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "snapshot_id": self.snapshot_id,
            "created_at_ms": self.created_at_ms,
            "state": self.state.to_dict(),
            "security": self.security.to_dict(),
            "model_version": self.model_version,
            "calibration": dict(self.calibration),
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> TwinSnapshot:
        _payload_version(payload, "TwinSnapshot")
        return cls(
            snapshot_id=str(payload["snapshot_id"]),
            created_at_ms=float(payload["created_at_ms"]),
            state=ContinuumState.from_dict(payload["state"]),
            security=SecurityState.from_dict(_required(payload, "security")),
            model_version=str(payload.get("model_version", "unfitted")),
            calibration={str(k): float(v) for k, v in payload.get("calibration", {}).items()},
            seed=int(payload.get("seed", 0)),
        )


# ---------------------------------------------------------------------------
# control plane
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ControlSpec:
    """A proposed controller configuration: the object `Pramana` certifies.

    Produced by a `SpecAdvisorPlugin` (an LLM, a symbolic tuner, or a human) and
    never applied until ``CertificateReport.passed`` is true.
    """

    spec_id: str
    weights_physical: Mapping[str, float]
    weights_shaping: Mapping[str, float] = field(default_factory=dict)
    time_scale_ms: float = 1000.0
    epsilon_sec: float = 0.25
    epsilon_load: float = 0.35
    queue_gate_ms: float = 0.0
    tier_mask: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    routing_margin_eta: float = 0.0
    provenance: str = "hand_written"
    iteration: int = 0

    def __post_init__(self) -> None:
        _require(bool(self.spec_id), "spec_id must be non-empty")
        _require(len(self.weights_physical) > 0, "weights_physical must be non-empty")
        object.__setattr__(
            self,
            "weights_physical",
            _freeze_mapping(self.weights_physical, "weights_physical"),
        )
        object.__setattr__(
            self,
            "weights_shaping",
            _freeze_mapping(self.weights_shaping, "weights_shaping"),
        )
        object.__setattr__(
            self,
            "tier_mask",
            MappingProxyType(
                {
                    str(task_class): tuple(allowed)
                    for task_class, allowed in self.tier_mask.items()
                }
            ),
        )
        for key, value in self.weights_physical.items():
            _non_negative(value, f"weights_physical[{key!r}]")
        for key, value in self.weights_shaping.items():
            _non_negative(value, f"weights_shaping[{key!r}]")
        _require(
            _finite(self.time_scale_ms, "time_scale_ms") > 0.0,
            "time_scale_ms must be positive",
        )
        _ratio(self.epsilon_sec, "epsilon_sec")
        _ratio(self.epsilon_load, "epsilon_load")
        _non_negative(self.queue_gate_ms, "queue_gate_ms")
        _finite(self.routing_margin_eta, "routing_margin_eta")
        _require(int(self.iteration) >= 0, "iteration must be >= 0")
        for task_class, allowed in self.tier_mask.items():
            _require(bool(task_class), "tier_mask keys must be non-empty")
            for tier in allowed:
                _require(
                    tier in TIERS,
                    f"tier_mask[{task_class!r}] contains unknown tier {tier!r}",
                )

    @property
    def shaping_mass(self) -> float:
        return float(sum(self.weights_shaping.values()))

    @property
    def physical_mass(self) -> float:
        return float(sum(self.weights_physical.values()))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "spec_id": self.spec_id,
            "weights_physical": dict(self.weights_physical),
            "weights_shaping": dict(self.weights_shaping),
            "time_scale_ms": self.time_scale_ms,
            "epsilon_sec": self.epsilon_sec,
            "epsilon_load": self.epsilon_load,
            "queue_gate_ms": self.queue_gate_ms,
            "tier_mask": {k: list(v) for k, v in self.tier_mask.items()},
            "routing_margin_eta": self.routing_margin_eta,
            "provenance": self.provenance,
            "iteration": self.iteration,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ControlSpec:
        _payload_version(payload, "ControlSpec")
        return cls(
            spec_id=str(payload["spec_id"]),
            weights_physical={str(k): float(v) for k, v in payload["weights_physical"].items()},
            weights_shaping={str(k): float(v) for k, v in payload.get("weights_shaping", {}).items()},
            time_scale_ms=float(payload.get("time_scale_ms", 1000.0)),
            epsilon_sec=float(payload.get("epsilon_sec", 0.25)),
            epsilon_load=float(payload.get("epsilon_load", 0.35)),
            queue_gate_ms=float(payload.get("queue_gate_ms", 0.0)),
            # A tier mask is a residency constraint: a spec that dropped it would
            # be admitted with no restriction at all, so a missing mask is an
            # error rather than "no mask".
            tier_mask={
                str(k): tuple(v)
                for k, v in _required(payload, "tier_mask").items()
            },
            routing_margin_eta=float(payload.get("routing_margin_eta", 0.0)),
            provenance=str(payload.get("provenance", "hand_written")),
            iteration=int(payload.get("iteration", 0)),
        )


@dataclass(frozen=True, slots=True)
class CertificateReport:
    """The verdict `Pramana` returns, with everything a repairer needs.

    The placement range is reported as an **interval**, not a point. On the
    deployed workload two defensible model forms (multiplicative host rates
    applied to execution time, versus additive host effects on per-task
    overhead) fit the same placement data and predict ranges that differ by two
    orders of magnitude. Reporting a single number would hide exactly the
    ambiguity that makes placement studies unresolvable; reporting the
    interval, and naming which form produced each bound, makes the ambiguity a
    quantity an independent reader can check.
    """

    spec_id: str
    snapshot_id: str
    passed: bool
    kappa: float
    rho: float
    shield_yield: float
    delta_lower_ms: float
    delta_upper_ms: float
    mdd_ms: float
    delta_basis: str
    mdd_statistic: str
    failures: tuple[str, ...] = ()
    load_percentiles: Mapping[str, float] = field(default_factory=dict)
    security_percentiles: Mapping[str, float] = field(default_factory=dict)
    samples: int = 0
    detail: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require(bool(self.spec_id), "spec_id must be non-empty")
        _require(bool(self.snapshot_id), "snapshot_id must be non-empty")
        _non_negative(self.kappa, "kappa")
        _ratio(self.rho, "rho")
        _ratio(self.shield_yield, "shield_yield")
        object.__setattr__(
            self,
            "load_percentiles",
            _freeze_mapping(self.load_percentiles, "load_percentiles"),
        )
        object.__setattr__(
            self,
            "security_percentiles",
            _freeze_mapping(self.security_percentiles, "security_percentiles"),
        )
        object.__setattr__(
            self, "detail", _freeze_mapping(self.detail, "detail")
        )
        _non_negative(self.delta_lower_ms, "delta_lower_ms")
        _non_negative(self.delta_upper_ms, "delta_upper_ms")
        _require(
            self.delta_lower_ms <= self.delta_upper_ms,
            "delta_lower_ms must not exceed delta_upper_ms",
        )
        _non_negative(self.mdd_ms, "mdd_ms")
        _require(
            self.delta_basis
            in {
                "measured",
                "model_multiplicative_rate",
                "model_additive_overhead",
                "model_amdahl_partial",
                "bounded",
            },
            f"unknown delta_basis {self.delta_basis!r}",
        )
        _require(
            self.mdd_statistic in {"bonferroni_z", "studentized_range_q", "both"},
            f"unknown mdd_statistic {self.mdd_statistic!r}",
        )
        _require(int(self.samples) >= 0, "samples must be >= 0")
        if not self.passed:
            _require(
                len(self.failures) > 0,
                "an unsuccessful certificate must name at least one failed condition",
            )

    @property
    def separable(self) -> bool:
        """Whether the *lower* bound on the range clears the detection floor.

        Deliberately conservative: an upper-bound-only clearance is not
        evidence that placement can be resolved, only that it cannot be ruled
        out.
        """
        return self.delta_lower_ms >= self.mdd_ms

    def to_dict(self) -> dict[str, Any]:
        return {
            "spec_id": self.spec_id,
            "snapshot_id": self.snapshot_id,
            "passed": self.passed,
            "kappa": self.kappa,
            "rho": self.rho,
            "shield_yield": self.shield_yield,
            "delta_lower_ms": self.delta_lower_ms,
            "delta_upper_ms": self.delta_upper_ms,
            "mdd_ms": self.mdd_ms,
            "delta_basis": self.delta_basis,
            "mdd_statistic": self.mdd_statistic,
            "failures": list(self.failures),
            "load_percentiles": dict(self.load_percentiles),
            "security_percentiles": dict(self.security_percentiles),
            "samples": self.samples,
            "detail": dict(self.detail),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> CertificateReport:
        return cls(
            spec_id=str(payload["spec_id"]),
            snapshot_id=str(payload["snapshot_id"]),
            passed=bool(payload["passed"]),
            kappa=float(payload["kappa"]),
            rho=float(payload["rho"]),
            shield_yield=float(payload["shield_yield"]),
            delta_lower_ms=float(payload["delta_lower_ms"]),
            delta_upper_ms=float(payload["delta_upper_ms"]),
            mdd_ms=float(payload["mdd_ms"]),
            delta_basis=str(payload["delta_basis"]),
            mdd_statistic=str(payload["mdd_statistic"]),
            failures=tuple(payload.get("failures", ())),
            load_percentiles={str(k): float(v) for k, v in payload.get("load_percentiles", {}).items()},
            security_percentiles={
                str(k): float(v) for k, v in payload.get("security_percentiles", {}).items()
            },
            samples=int(payload.get("samples", 0)),
            detail=dict(payload.get("detail", {})),
        )


# ---------------------------------------------------------------------------
# action plane
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Placement:
    """A placement of named tasks onto named hosts."""

    assignment: Mapping[str, str]

    def __post_init__(self) -> None:
        _require(len(self.assignment) > 0, "a placement must place at least one task")
        for task, host in self.assignment.items():
            _require(bool(task), "task names must be non-empty")
            _require(bool(host), f"task {task!r} has an empty host")
        object.__setattr__(
            self, "assignment", _freeze_mapping(self.assignment, "assignment")
        )

    def hosts_used(self) -> tuple[str, ...]:
        return tuple(sorted(set(self.assignment.values())))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "assignment": dict(self.assignment),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> Placement:
        _payload_version(payload, "Placement")
        return cls(assignment={str(k): str(v) for k, v in payload["assignment"].items()})


class RoutingMode(str):
    """Which execution path the gate selected for a request."""

    FUSED_FAST_PATH = "fused_fast_path"
    TWIN_SHIELDED_DRL = "twin_shielded_drl"

    ALL = (FUSED_FAST_PATH, TWIN_SHIELDED_DRL)


@dataclass(frozen=True, slots=True)
class Action:
    """What the runtime will do for one request.

    ``gate_decision`` records *why* this mode was chosen, because the paper's
    central claim is about the router's discrimination, and a bare mode label
    cannot be audited.
    """

    mode: str
    placement: Placement
    gate_decision: Mapping[str, float] = field(default_factory=dict)
    security_verdict: str = SecurityVerdict.ALLOW
    policy_version: int = 0

    def __post_init__(self) -> None:
        _require(
            self.mode in RoutingMode.ALL,
            f"mode must be one of {RoutingMode.ALL}, got {self.mode!r}",
        )
        _require(int(self.policy_version) >= 0, "policy_version must be >= 0")
        object.__setattr__(
            self, "gate_decision", _freeze_mapping(self.gate_decision, "gate_decision")
        )
        if self.security_verdict != SecurityVerdict.ALLOW:
            _require(
                self.security_verdict.startswith("deny_"),
                "security_verdict must be 'allow' or a 'deny_*' verdict",
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "mode": self.mode,
            "placement": self.placement.to_dict(),
            "gate_decision": dict(self.gate_decision),
            "security_verdict": self.security_verdict,
            "policy_version": self.policy_version,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> Action:
        _payload_version(payload, "Action")
        return cls(
            mode=str(payload["mode"]),
            placement=Placement.from_dict(payload["placement"]),
            gate_decision={str(k): float(v) for k, v in payload.get("gate_decision", {}).items()},
            # The security verdict is the action's authority claim: defaulting a
            # missing one to ``allow`` is the one direction that must fail.
            security_verdict=str(_required(payload, "security_verdict")),
            policy_version=int(payload.get("policy_version", 0)),
        )


@dataclass(frozen=True, slots=True)
class CanonicalTransition:
    """One step of experience, real or imagined, in the learner's vocabulary.

    ``is_virtual`` is the flag the conformal gate sets; a learner must be able
    to separate physically incurred cost from twin-generated cost, and the
    unverified placement studies fail when they cannot distinguish signal from noise.
    """

    transition_id: str
    snapshot_id: str
    action: Action
    reward: float
    done: bool
    response_time_ms: float
    is_virtual: bool = False
    next_snapshot_id: str | None = None
    fidelity_error_ms: float | None = None
    metrics: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require(bool(self.transition_id), "transition_id must be non-empty")
        _require(bool(self.snapshot_id), "snapshot_id must be non-empty")
        _finite(self.reward, "reward")
        _non_negative(self.response_time_ms, "response_time_ms")
        object.__setattr__(
            self, "metrics", _freeze_mapping(self.metrics, "metrics")
        )
        if self.fidelity_error_ms is not None:
            _non_negative(self.fidelity_error_ms, "fidelity_error_ms")
        for key, value in self.metrics.items():
            _finite(value, f"metrics[{key!r}]")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "transition_id": self.transition_id,
            "snapshot_id": self.snapshot_id,
            "action": self.action.to_dict(),
            "reward": self.reward,
            "done": self.done,
            "response_time_ms": self.response_time_ms,
            "is_virtual": self.is_virtual,
            "next_snapshot_id": self.next_snapshot_id,
            "fidelity_error_ms": self.fidelity_error_ms,
            "metrics": dict(self.metrics),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> CanonicalTransition:
        _payload_version(payload, "CanonicalTransition")
        fidelity = payload.get("fidelity_error_ms")
        return cls(
            transition_id=str(payload["transition_id"]),
            snapshot_id=str(payload["snapshot_id"]),
            action=Action.from_dict(payload["action"]),
            reward=float(payload["reward"]),
            done=bool(payload["done"]),
            response_time_ms=float(payload["response_time_ms"]),
            # Provenance of the experience: defaulting a missing flag to False
            # counts a synthetic rollout as a real one, which is the separation
            # the conformal gate exists to protect.
            is_virtual=bool(_required(payload, "is_virtual")),
            next_snapshot_id=payload.get("next_snapshot_id"),
            fidelity_error_ms=None if fidelity is None else float(fidelity),
            metrics={str(k): float(v) for k, v in payload.get("metrics", {}).items()},
        )


@dataclass(frozen=True, slots=True)
class ContinuumDigest:
    """The compact, plugin-facing view of a snapshot.

    Pluggable intelligence — an LLM advisor, a foundation model, a symbolic
    tuner — must not receive the full runtime objects: they carry file handles,
    live actors and mutable registries. The digest is the whole contract a
    plugin gets, and it is plain JSON so an out-of-process advisor can consume
    it unchanged.
    """

    snapshot_id: str
    created_at_ms: float
    generation: int
    hosts: tuple[Mapping[str, Any], ...]
    links: tuple[Mapping[str, Any], ...]
    security_summary: Mapping[str, Any]
    model_version: str
    recent_response_ms: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require(bool(self.snapshot_id), "snapshot_id must be non-empty")
        _require(int(self.generation) >= 0, "generation must be >= 0")
        _require(len(self.hosts) > 0, "a digest needs at least one host")
        object.__setattr__(
            self,
            "hosts",
            tuple(
                _freeze_mapping(host, "hosts entry") for host in self.hosts
            ),
        )
        object.__setattr__(
            self,
            "links",
            tuple(
                _freeze_mapping(link, "links entry") for link in self.links
            ),
        )
        object.__setattr__(
            self,
            "security_summary",
            _freeze_mapping(self.security_summary, "security_summary"),
        )
        object.__setattr__(
            self,
            "recent_response_ms",
            _freeze_mapping(self.recent_response_ms, "recent_response_ms"),
        )
        for key, value in self.recent_response_ms.items():
            _finite(value, f"recent_response_ms[{key!r}]")

    @classmethod
    def from_snapshot(
        cls,
        snapshot: TwinSnapshot,
        *,
        recent_response_ms: Mapping[str, float] | None = None,
    ) -> ContinuumDigest:
        if recent_response_ms is None:
            cached = snapshot._default_digest
            if cached is not None:
                return cached
        digest = cls(
            snapshot_id=snapshot.snapshot_id,
            created_at_ms=snapshot.created_at_ms,
            generation=snapshot.state.generation,
            hosts=tuple(
                {
                    "host_id": node.host_id,
                    "tier": node.tier,
                    "cpu_cores": node.cpu_cores,
                    "service_rate": node.service_rate,
                    "cpu_utilization": node.cpu_utilization,
                    "queue_backlog_ms": node.queue_backlog_ms,
                    # The combined predicate: a node whose own flags are clean but
                    # which the security plane has quarantined is not "trusted".
                    # The digest used to emit the node-local flag, producing a
                    # record that said ``trusted: true`` next to a security
                    # summary that quarantined the same host.
                    "trusted": node.trusted
                    and not snapshot.security.blocked(node.host_id),
                    "risk_score": snapshot.security.risk_of(node.host_id),
                }
                for node in snapshot.state.nodes
            ),
            links=tuple(link.to_dict() for link in snapshot.state.links),
            security_summary={
                "quarantined": sorted(snapshot.security.quarantined),
                "unsigned_images": sorted(snapshot.security.unsigned_images),
                "max_risk": max(
                    (snapshot.security.risk_of(h) for h in snapshot.state._host_ids),
                    default=0.0,
                ),
            },
            model_version=snapshot.model_version,
            recent_response_ms=dict(recent_response_ms or {}),
        )
        if recent_response_ms is None:
            object.__setattr__(snapshot, "_default_digest", digest)
        return digest

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "snapshot_id": self.snapshot_id,
            "created_at_ms": self.created_at_ms,
            "generation": self.generation,
            "hosts": [dict(host) for host in self.hosts],
            "links": [dict(link) for link in self.links],
            "security_summary": dict(self.security_summary),
            "model_version": self.model_version,
            "recent_response_ms": dict(self.recent_response_ms),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ContinuumDigest:
        _payload_version(payload, "ContinuumDigest")
        return cls(
            snapshot_id=str(payload["snapshot_id"]),
            created_at_ms=float(payload["created_at_ms"]),
            generation=int(payload["generation"]),
            hosts=tuple(payload["hosts"]),
            links=tuple(payload.get("links", ())),
            security_summary=dict(payload["security_summary"]),
            model_version=str(payload.get("model_version", "unfitted")),
            recent_response_ms={str(k): float(v) for k, v in payload.get("recent_response_ms", {}).items()},
        )


# ---------------------------------------------------------------------------
# tier masks: one reading, shared by every component that enforces one
# ---------------------------------------------------------------------------


def tier_mask_key(
    tier_mask: Mapping[str, tuple[str, ...]],
    task: str,
    task_classes: Mapping[str, str] | None = None,
) -> str | None:
    """The key of ``tier_mask`` that decides ``task``'s tiers, if any does.

    Resolution is by key *presence*, most specific first: the task's own name,
    then its class, then the ``"*"`` wildcard. A ``None`` return means no key
    speaks to this task, which is the only reading under which it is
    unconstrained.

    The order lives here, once, because three components enforce a residency
    mask: the certificate (over the feasible set), the shield (per placement
    step) and the commit-time check (over the placement about to be dispatched).
    Two of them reading the same mask differently is how a residency rule ends up
    enforced on one path and silently ignored on another.
    """
    if not tier_mask:
        return None
    if task in tier_mask:
        return task
    if task_classes:
        task_class = task_classes.get(task)
        if task_class is not None and task_class in tier_mask:
            return task_class
    if "*" in tier_mask:
        return "*"
    return None


def resolve_tier_allow_list(
    tier_mask: Mapping[str, tuple[str, ...]],
    task: str,
    task_classes: Mapping[str, str] | None = None,
) -> tuple[str, ...] | None:
    """The tier allow-list that applies to ``task``, or ``None`` if none does.

    A present-but-empty tuple is returned as ``()`` rather than as ``None``, so a
    caller can fail closed on it: ``tier_mask={"phi": ()}`` is the strictest mask
    an operator can write ("this class may run nowhere"), and an ``or`` chain in
    which ``()`` is falsy falls through to the wildcard or to "every verified
    host", i.e. the constraint is advertised and binds nothing.
    """
    key = tier_mask_key(tier_mask, task, task_classes)
    if key is None:
        return None
    return tuple(tier_mask[key])


# ---------------------------------------------------------------------------
# record helpers
# ---------------------------------------------------------------------------


def dump_records(records: Iterable[Any], path: str | Any) -> int:
    """Append JSONL records; returns the number written.

    Kept here rather than in a component so that every experiment writes the
    same envelope, which is what makes the artefacts comparable across E1–E6.
    """
    count = 0
    with open(path, "a", encoding="utf-8") as handle:
        for record in records:
            payload = record.to_dict() if hasattr(record, "to_dict") else record
            handle.write(json.dumps(payload, sort_keys=True) + "\n")
            count += 1
    return count


def load_records(path: str | Any) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sequence_of(values: Sequence[float]) -> tuple[float, ...]:
    """Normalise a sequence to a tuple of floats; convenience for callers."""
    return tuple(float(v) for v in values)
