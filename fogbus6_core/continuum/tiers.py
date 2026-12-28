"""Canonical emulated 6-host continuum profile and multi-tier link model.

Canonical 6-Host Twin Architecture (``emulated-6x3``)
=====================================================

:meth:`ContinuumProfile.emulated` models a canonical symmetric three-tier
Edge-Fog-Cloud continuum (``2 Edge + 2 Fog + 2 Cloud = 6 Actors``, ``30``
directed links) with monotonically increasing service rates
(``mu = 1.0, 2.5, 6.0``, heterogeneity ``h = 6.0x``), Linux ``cgroup`` v2 CPU
budgets (``500, 1000, 4000 ms/s``), and tiered link delays (``1.0 / 1.0 / 0.5 ms``
intra-tier; ``8.0 ms`` Edge-Fog; ``35.0 / 43.0 ms`` Fog/Edge-Cloud). It pairs
with FogBus6's empirically calibrated dispatch (``d_0 = 0.885 ms``), overlay
(``psi_CNO = 0.017``), and execution jitter (``sigma = 0.7354 ms``,
``MDD = 1.457 ms``) constants to provide:

1. **Exact ground-truth placement enumeration**: ``6^6 = 46,656`` placements on
   ``VideoOcrPipeline6`` and ``4^7 * 6 = 98,304`` placements on
   ``MedicalStreamAnalytics8`` evaluate in tens of milliseconds, enabling
   zero-sampling-error objective audits and validating stratified sampling
   against exact Pareto frontiers.
2. **Canonical monotonic compute hierarchy** (``1.0 : 2.5 : 6.0``) complementing
   heterogeneous physical clusters where single-core Fog speeds can exceed
   bare-metal Cloud nodes.
3. **Minimal non-degenerate symmetric topology** (``>= 2`` actors per tier),
   preserving intra-tier parallelism, single-host compromise failover, and
   non-trivial eligible-host imbalance (``N_eff >= 2``) under single-tier
   residency masks.
4. **Zero-dependency offline verification** and lower-bound scale-invariance
   anchoring (``N = 6 -> 14 -> 24``).

Provenance Boundary: Twin Model vs. Live Transport
==================================================

Every constant in :data:`TIER_CONSTANTS` carries explicit provenance: either
``MEASURED`` (observed on hardware, with the calibration source named) or
``ASSUMED`` (declared configuration evaluated by the digital twin):

* **Service-rate heterogeneity** (``h = 6.0x``: edge ``1.0``, fog ``2.5``, cloud
  ``6.0``) is declared in ``TierProfile.service_rate`` and consumed by
  ``fogbus6_core.twin.evaluate_makespan``, which divides each task's
  reference-core demand by ``mu``. Advertised core counts parameterise the
  twin's ``gamma_cont = 1/cores`` contention term.
* **Link latency and bandwidth** are declared in ``LinkState`` and consumed by
  the twin's transfer model. Single-host loopback runs do not apply artificial
  delay injection (multi-site live campaigns apply real WAN/LAN links and
  kernel ``tc netem`` shaping via ``experiments/hosts/netem_wan.sh``).
* Accordingly, ``ContinuumProfile.describe()`` explicitly records
  ``"link_matrix_application": "twin-model-only"`` and
  ``"live_transport_hook": "absent"``, and ``ContinuumProfile.emulated()``
  defaults to ``provenance="synthetic"`` so twin predictions are never
  conflated with live hardware measurements.
* :meth:`ContinuumProfile.measured_single_host` constructs the zero-latency
  single-host loopback baseline (``-0.05 +/- 0.04 ms/edge`` resolved cost) to
  separate compute-attributable and network-attributable placement ranges.

Units
=====

Times are milliseconds (``_ms``), payloads bytes (``_bytes``), bandwidth
**bytes per millisecond** (``_bytes_per_ms``) as fixed by
``contracts.LinkState``. A 250 Mbps link is ``31_250`` bytes/ms -- not 250,000,
and not 31,250 bytes/s. Service rates are dimensionless speedups relative to
a reference core. Nothing here imports numpy or torch.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from fogbus6_core.contracts import (
    TIERS,
    ContinuumState,
    LinkState,
    NodeState,
    SecurityState,
    TwinSnapshot,
)
from fogbus6_core.twin.models import MAX_DOS_DEGRADATION
from fogbus6_core.twin.snapshot import build_snapshot

__all__ = [
    "ASSUMED",
    "DEFAULT_BANDWIDTH_BYTES_PER_MS",
    "DEFAULT_LATENCY_MS",
    "DEFAULT_LINK_TEMPLATES",
    "DEFAULT_TIER_LAYOUT",
    "LINK_MATRIX_APPLICATION",
    "LIVE_TRANSPORT_HOOK_STATUS",
    "MAX_DOS_DEGRADATION",
    "MEASURED",
    "TIER_CONSTANTS",
    "ConstantProvenance",
    "ContinuumProfile",
    "ContinuumProfileError",
    "DEFAULT_ACCOUNTING_WINDOW_MS",
    "DegradationError",
    "TierProfile",
    "apply_bandwidth_loss",
    "apply_capacity_loss",
    "build_state",
    "make_snapshot",
]

# ---------------------------------------------------------------------------
# provenance vocabulary and the one table of tier constants
# ---------------------------------------------------------------------------

#: A constant observed on hardware, with the measurement artefact named.
MEASURED = "measured"

#: A constant declared by the blueprint or by this module, not measured.
ASSUMED = "assumed"

#: Window over which ``NodeState.capacity_ms`` is quoted, in milliseconds.
DEFAULT_ACCOUNTING_WINDOW_MS: float = 1000.0

#: Where the declared link matrix and service rates actually take effect.
#:
#: ``"twin-model-only"``: they are consumed by ``fogbus6_core.twin`` when a
#: makespan is predicted. No live transport or worker applies them, so a
#: number derived from this profile is a model prediction and must never be
#: recorded as ``live``.
LINK_MATRIX_APPLICATION: str = "twin-model-only"

#: Status of the opt-in live-transport hook that would apply the profile.
#:
#: ``"absent"``: there is no delay injection, transfer pacing or per-worker
#: cost scaling in the running actors (see the module docstring's known gap).
LIVE_TRANSPORT_HOOK_STATUS: str = "absent"


@dataclass(frozen=True, slots=True)
class ConstantProvenance:
    """One row of the module's provenance table.

    ``status`` is ``"measured"`` or ``"assumed"`` and nothing else, so a
    reader (or a test) can partition every constant into evidence and
    declaration without reading prose. ``source`` names the artefact for a
    measured row and the declaring document for an assumed one; ``note``
    carries the caveat that matters.
    """

    field: str
    value: str
    unit: str
    status: str
    source: str
    note: str = ""

    def __post_init__(self) -> None:
        if not self.field:
            raise ValueError("ConstantProvenance.field must be non-empty")
        if self.status not in (MEASURED, ASSUMED):
            raise ValueError(
                "ConstantProvenance.status must be 'measured' or 'assumed', "
                f"got {self.status!r}"
            )
        if not self.unit:
            raise ValueError(
                f"ConstantProvenance[{self.field!r}].unit must be non-empty"
            )

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe row, for a trace header or a results table."""
        return {
            "field": self.field,
            "value": self.value,
            "unit": self.unit,
            "status": self.status,
            "source": self.source,
            "note": self.note,
        }


#: The complete provenance table for every tier constant this module uses.
#:
#: Each entry specifies the field, value, unit, provenance status (``measured``
#: or ``assumed``), calibration or specification source, and caveat. Service
#: rates, core counts, and link parameters for the canonical 6-host twin are
#: declared configuration evaluated by the digital twin; ``measured`` rows
#: record single-host loopback calibration baselines used for boundary checks.
TIER_CONSTANTS: tuple[ConstantProvenance, ...] = (
    ConstantProvenance(
        field="edge.service_rate",
        value="1.0",
        unit="speedup vs reference core",
        status=ASSUMED,
        source="canonical 6-host continuum specification: mu = (1.0, 1.0, 2.5, 2.5, 6.0, 6.0)",
        note="Evaluated by the twin model; not a measured single-host hardware speedup.",
    ),
    ConstantProvenance(
        field="fog.service_rate",
        value="2.5",
        unit="speedup vs reference core",
        status=ASSUMED,
        source="canonical 6-host continuum specification",
        note="Evaluated by the twin model; see edge.service_rate.",
    ),
    ConstantProvenance(
        field="cloud.service_rate",
        value="6.0",
        unit="speedup vs reference core",
        status=ASSUMED,
        source="canonical 6-host continuum specification",
        note="Evaluated by the twin model; gives h = max(mu)/min(mu) = 6.0.",
    ),
    ConstantProvenance(
        field="heterogeneity",
        value="6.0",
        unit="ratio max(mu)/min(mu)",
        status=ASSUMED,
        source="derived from the three canonical tier service rates",
        note="Property of the canonical twin configuration, complementing "
        "calibrated multi-site physical profiles.",
    ),
    ConstantProvenance(
        field="edge.cpu_cores",
        value="2",
        unit="cores advertised to the twin",
        status=ASSUMED,
        source="canonical 6-host continuum specification",
        note="Parameterises gamma_cont = 1/cores for twin contention modelling.",
    ),
    ConstantProvenance(
        field="fog.cpu_cores",
        value="4",
        unit="cores advertised to the twin",
        status=ASSUMED,
        source="canonical 6-host continuum specification",
        note="See edge.cpu_cores.",
    ),
    ConstantProvenance(
        field="cloud.cpu_cores",
        value="8",
        unit="cores advertised to the twin",
        status=ASSUMED,
        source="canonical 6-host continuum specification",
        note="See edge.cpu_cores.",
    ),
    ConstantProvenance(
        field="capacity.accounting_window_ms",
        value="1000.0",
        unit="ms",
        status=ASSUMED,
        source="canonical 6-host continuum specification",
        note="NodeState.capacity_ms is delivered wall-clock milliseconds per "
        "1 s accounting window matching Linux cgroup v2 CPU budgets: edge 500 "
        "(cpu.max 50000/100000 = half a core), fog 1000 (cpu.max 100000/100000 = "
        "one core), and cloud 4000 (uncapped 4-vCPU ceiling).",
    ),
    ConstantProvenance(
        field="latency.edge_edge_ms",
        value="1.0",
        unit="ms",
        status=ASSUMED,
        source="canonical 6-host continuum link matrix (declared, twin-only)",
        note="Intra-tier Edge delay applied by the twin model only (no live "
        "loopback transport delay hook).",
    ),
    ConstantProvenance(
        field="latency.edge_fog_ms",
        value="8.0",
        unit="ms",
        status=ASSUMED,
        source="canonical 6-host continuum link matrix (declared, twin-only)",
        note="Inter-tier Edge-Fog delay applied by the twin model only.",
    ),
    ConstantProvenance(
        field="latency.fog_cloud_ms",
        value="35.0",
        unit="ms",
        status=ASSUMED,
        source="canonical 6-host continuum link matrix (declared, twin-only)",
        note="Inter-tier Fog-Cloud WAN delay applied by the twin model only.",
    ),
    ConstantProvenance(
        field="latency.fog_fog_ms",
        value="1.0",
        unit="ms",
        status=ASSUMED,
        source="canonical 6-host continuum link matrix (intra-site default)",
        note="Assumed intra-site Fog delay applied by the twin model only.",
    ),
    ConstantProvenance(
        field="latency.cloud_cloud_ms",
        value="0.5",
        unit="ms",
        status=ASSUMED,
        source="canonical 6-host continuum link matrix (intra-datacentre default)",
        note="Assumed intra-datacentre Cloud delay applied by the twin model only.",
    ),
    ConstantProvenance(
        field="latency.edge_cloud_ms",
        value="43.0",
        unit="ms",
        status=ASSUMED,
        source="canonical 6-host continuum link matrix: 8.0 (edge-fog) + 35.0 (fog-cloud)",
        note="Composite Edge-Fog-Cloud path latency applied by the twin model only.",
    ),
    ConstantProvenance(
        field="bandwidth.edge_edge_bytes_per_ms",
        value="125000.0",
        unit="bytes/ms (1 Gbps)",
        status=ASSUMED,
        source="canonical 6-host continuum link matrix (1000 Mbit/s)",
        note="Declared pacing rate applied by the twin model only.",
    ),
    ConstantProvenance(
        field="bandwidth.edge_fog_bytes_per_ms",
        value="31250.0",
        unit="bytes/ms (250 Mbps)",
        status=ASSUMED,
        source="canonical 6-host continuum link matrix (250 Mbit/s)",
        note="Declared pacing rate applied by the twin model only.",
    ),
    ConstantProvenance(
        field="bandwidth.fog_cloud_bytes_per_ms",
        value="12500.0",
        unit="bytes/ms (100 Mbps)",
        status=ASSUMED,
        source="canonical 6-host continuum link matrix (100 Mbit/s)",
        note="Declared pacing rate applied by the twin model only.",
    ),
    ConstantProvenance(
        field="bandwidth.fog_fog_bytes_per_ms",
        value="125000.0",
        unit="bytes/ms (1 Gbps)",
        status=ASSUMED,
        source="canonical 6-host continuum link matrix (intra-site default)",
        note="Assumed intra-site bandwidth applied by the twin model only.",
    ),
    ConstantProvenance(
        field="bandwidth.cloud_cloud_bytes_per_ms",
        value="1250000.0",
        unit="bytes/ms (10 Gbps)",
        status=ASSUMED,
        source="canonical 6-host continuum link matrix (intra-datacentre default)",
        note="Assumed intra-datacentre bandwidth applied by the twin model only.",
    ),
    ConstantProvenance(
        field="bandwidth.edge_cloud_bytes_per_ms",
        value="12500.0",
        unit="bytes/ms (100 Mbps)",
        status=ASSUMED,
        source="canonical 6-host continuum link matrix (bottleneck of edge-fog-cloud path)",
        note="Assumed path bottleneck bandwidth applied by the twin model only.",
    ),
    ConstantProvenance(
        field="measured.cross_host_edge_cost_ms",
        value="-0.05 +/- 0.04",
        unit="ms per dependency edge (cross-host minus same-host)",
        status=MEASURED,
        source="single-host loopback calibration: "
        "cross-host edges 2.085 ms vs same-host 2.137 ms on one 32-core host",
        note="No positive per-edge network cost is resolved on single-host "
        "loopback; motivates multi-site profiling and twin-only provenance tags.",
    ),
    ConstantProvenance(
        field="measured.per_task_host_effect_us",
        value="0.10 +/- 0.4",
        unit="microseconds",
        status=MEASURED,
        source="single-host loopback calibration trace",
        note="Per-(task, host) execution-time spread on single-host loopback "
        "lies inside measurement noise.",
    ),
    ConstantProvenance(
        field="measured.placement_range_ms",
        value="0.0025-0.32",
        unit="ms",
        status=MEASURED,
        source="dual-form makespan interval calibration "
        "(Delta bounded by multiplicative and additive model forms)",
        note="Micro-chain placement range on single-host loopback against an "
        "unresolvable noise floor.",
    ),
)


# ---------------------------------------------------------------------------
# errors
# ---------------------------------------------------------------------------


class ContinuumProfileError(ValueError):
    """A continuum profile is malformed; the message names the field."""


class DegradationError(ValueError):
    """A runtime degradation cannot be applied; the message names the field."""


# ---------------------------------------------------------------------------
# validated helpers (same units discipline as ``contracts``)
# ---------------------------------------------------------------------------


def _finite(value: float, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContinuumProfileError(
            f"{field_name} must be numeric, got {type(value).__name__}"
        )
    number = float(value)
    if not math.isfinite(number):
        raise ContinuumProfileError(
            f"{field_name} must be finite, got {number!r}"
        )
    return number


def _positive(value: float, field_name: str) -> float:
    number = _finite(value, field_name)
    if number <= 0.0:
        raise ContinuumProfileError(
            f"{field_name} must be positive, got {number}"
        )
    return number


def _ratio(value: float, field_name: str) -> float:
    number = _finite(value, field_name)
    if not 0.0 <= number <= 1.0:
        raise ContinuumProfileError(
            f"{field_name} must lie in [0, 1], got {number}"
        )
    return number


def _non_negative(value: float, field_name: str) -> float:
    number = _finite(value, field_name)
    if number < 0.0:
        raise ContinuumProfileError(
            f"{field_name} must be non-negative, got {number}"
        )
    return number


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


# ---------------------------------------------------------------------------
# tier and link description
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TierProfile:
    """One tier's nominal service rate, core count and capacity.

    The tier owns one or more actor ids (``host_ids``). Every constant here
    is declared in the module-level :data:`TIER_CONSTANTS` table; none of
    them is a measured hardware property of the actors, which share one host.

    Args:
        tier: one of ``contracts.TIERS`` (``edge``, ``fog``, ``cloud``).
        service_rate: ``mu``, the speedup applied by the runtime's task-cost
            scaling, relative to the reference core. Must be positive.
        cpu_cores: cores advertised to the twin's contention term
            ``gamma_cont = 1/cores``; must be positive.
        host_ids: actor ids in this tier; non-empty, unique.
        capacity_ms: work the tier can deliver in one accounting window, in
            milliseconds of **wall clock**, measured against the same budget
            every consumer divides by (``NodeState.capacity_ms``). It is
            required: the legacy fallback ``cpu_cores * service_rate *
            accounting_window_ms`` was a *reference-core* product, and every
            consumer (Pramana's capacity fraction, a T1496 capacity loss, the
            ``epsilon_load`` fraction) divides wall-clock milliseconds by this
            field, so the fallback silently overstated edge by 4x and cloud by
            12x. ``DEFAULT_TIER_LAYOUT`` declares the delivered budgets of the
            published fleet: 500 edge (half a core), 1000 fog (one core under
            cpu.max 100000/100000) and 4000 cloud (the uncapped 4-vCPU machine
            ceiling).
        accounting_window_ms: window for the capacity, in ms.
    """

    tier: str
    service_rate: float
    cpu_cores: int
    host_ids: tuple[str, ...]
    capacity_ms: float | None = None
    accounting_window_ms: float = DEFAULT_ACCOUNTING_WINDOW_MS

    def __post_init__(self) -> None:
        if self.tier not in TIERS:
            raise ContinuumProfileError(
                f"TierProfile.tier must be one of {TIERS}, got {self.tier!r}"
            )
        _positive(self.service_rate, "TierProfile.service_rate")
        if not _is_int(self.cpu_cores) or self.cpu_cores <= 0:
            raise ContinuumProfileError(
                "TierProfile.cpu_cores must be a positive integer, got "
                f"{self.cpu_cores!r}"
            )
        if not isinstance(self.host_ids, tuple) or not self.host_ids:
            raise ContinuumProfileError(
                "TierProfile.host_ids must be a non-empty tuple of actor ids"
            )
        for host in self.host_ids:
            if not isinstance(host, str) or not host:
                raise ContinuumProfileError(
                    "TierProfile.host_ids entries must be non-empty strings, "
                    f"got {host!r}"
                )
        if len(set(self.host_ids)) != len(self.host_ids):
            duplicates = sorted(
                {h for h in self.host_ids if self.host_ids.count(h) > 1}
            )
            raise ContinuumProfileError(
                f"TierProfile[{self.tier!r}].host_ids has duplicates "
                f"{duplicates}"
            )
        if self.capacity_ms is None:
            raise ContinuumProfileError(
                "TierProfile.capacity_ms is required: it is the delivered "
                "wall-clock millisecond budget every consumer divides by "
                "(Pramana's capacity fraction, a T1496 capacity loss, the "
                "epsilon_load fraction). The old reference-core fallback "
                "cpu_cores*service_rate*window is not a wall-clock budget; "
                "declare the tier's measured or assumed quota explicitly."
            )
        _positive(self.capacity_ms, "TierProfile.capacity_ms")
        _positive(self.accounting_window_ms, "TierProfile.accounting_window_ms")

    @property
    def capacity(self) -> float:
        """Resolved capacity in delivered wall-clock milliseconds (finite)."""
        return float(self.capacity_ms)

    def node_states(self) -> tuple[NodeState, ...]:
        """The tier's actors as validated ``NodeState`` records."""
        return tuple(
            NodeState(
                host_id=host,
                tier=self.tier,
                cpu_cores=self.cpu_cores,
                service_rate=float(self.service_rate),
                capacity_ms=self.capacity,
            )
            for host in self.host_ids
        )


#: Default actor layout: (tier, actor ids, mu, advertised cores, capacity_ms).
#:
#: Models the canonical symmetric 3-tier continuum with service rates
#: ``mu = (1.0, 1.0, 2.5, 2.5, 6.0, 6.0)`` (``h = 6.0x``) and ``capacity_ms``
#: in delivered wall-clock milliseconds per 1 s accounting window matching
#: Linux cgroup v2 CPU budgets: edge 500 (``cpu.max 50000/100000``), fog 1000
#: (``cpu.max 100000/100000``), and cloud 4000 (uncapped 4-vCPU ceiling).
DEFAULT_TIER_LAYOUT: tuple[
    tuple[str, tuple[str, str], float, int, float], ...
] = (
    ("edge", ("edge0", "edge1"), 1.0, 2, 500.0),
    ("fog", ("fog0", "fog1"), 2.5, 4, 1000.0),
    ("cloud", ("cloud0", "cloud1"), 6.0, 8, 4000.0),
)

#: Default link templates keyed by the unordered tier pair.
#:
#: Values are ``(latency_ms, bandwidth_bytes_per_ms)`` for the canonical 6-host
#: digital twin; provenance for every entry is declared in ``TIER_CONSTANTS``.
DEFAULT_LINK_TEMPLATES: dict[tuple[str, str], tuple[float, float]] = {
    ("edge", "edge"): (1.0, 125_000.0),  # 1 Gbps
    ("edge", "fog"): (8.0, 31_250.0),  # 250 Mbps
    ("cloud", "edge"): (43.0, 12_500.0),  # 8 + 35 ms; 100 Mbps
    ("cloud", "fog"): (35.0, 12_500.0),  # 100 Mbps
    ("cloud", "cloud"): (0.5, 1_250_000.0),  # 10 Gbps
    ("fog", "fog"): (1.0, 125_000.0),  # 1 Gbps
}


# ---------------------------------------------------------------------------
# the continuum profile
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ContinuumProfile:
    """A validated description of the actors and every directed link.

    ``links`` must contain **exactly one** ``LinkState`` for every ordered
    pair of distinct hosts -- ``n * (n - 1)`` links, 30 for the six default
    actors -- with no self-links and no duplicates. Construction raises
    naming the field for a duplicate host, a missing or duplicate link, an
    unknown endpoint, a non-positive service rate, or a non-positive
    bandwidth, so a malformed continuum fails before any experiment runs.

    The latencies and bandwidths here are the *nominal* matrix. Runtime
    degradation (``dos_degradation`` from MITRE T1498) is applied to a
    ``ContinuumState`` by :func:`apply_bandwidth_loss`, not by mutating the
    profile.

    ``provenance`` travels into every state built from the profile. It
    defaults to ``"synthetic"`` because an emulated continuum is synthetic:
    labelling it ``"live"`` would claim the actors' network and hardware
    heterogeneity was measured rather than configured.
    """

    tiers: tuple[TierProfile, ...]
    links: tuple[LinkState, ...]
    name: str = "emulated-6x3"
    provenance: str = "synthetic"

    def __post_init__(self) -> None:
        if not isinstance(self.tiers, tuple) or not self.tiers:
            raise ContinuumProfileError(
                "ContinuumProfile.tiers must be a non-empty tuple of "
                "TierProfile"
            )
        for tier in self.tiers:
            if not isinstance(tier, TierProfile):
                raise ContinuumProfileError(
                    "ContinuumProfile.tiers must contain TierProfile, got "
                    f"{type(tier).__name__} in tiers"
                )
        if not isinstance(self.name, str) or not self.name:
            raise ContinuumProfileError(
                "ContinuumProfile.name must be a non-empty string"
            )
        if self.provenance not in {"live", "twin", "replay", "synthetic"}:
            raise ContinuumProfileError(
                "ContinuumProfile.provenance must be one of "
                f"{{'live', 'twin', 'replay', 'synthetic'}}, got "
                f"{self.provenance!r}"
            )

        hosts: list[str] = []
        for tier in self.tiers:
            hosts.extend(tier.host_ids)
        duplicates = sorted({host for host in hosts if hosts.count(host) > 1})
        if duplicates:
            raise ContinuumProfileError(
                "ContinuumProfile.host_ids contains duplicate host(s) "
                f"{duplicates}; every actor id must be unique"
            )
        known = set(hosts)
        if len(known) < 2:
            raise ContinuumProfileError(
                "ContinuumProfile needs at least two actors to have a link "
                f"matrix, got {sorted(known)}"
            )

        if not isinstance(self.links, tuple):
            raise ContinuumProfileError(
                "ContinuumProfile.links must be a tuple of LinkState"
            )
        matrix: dict[tuple[str, str], LinkState] = {}
        for link in self.links:
            if not isinstance(link, LinkState):
                raise ContinuumProfileError(
                    "ContinuumProfile.links must contain LinkState, got "
                    f"{type(link).__name__} in links"
                )
            for endpoint in (link.src, link.dst):
                if endpoint not in known:
                    raise ContinuumProfileError(
                        f"ContinuumProfile.links references unknown host "
                        f"{endpoint!r} in links"
                    )
            if link.src == link.dst:
                raise ContinuumProfileError(
                    f"ContinuumProfile.links contains a self-link "
                    f"{link.src!r}->{link.dst!r}"
                )
            key = (link.src, link.dst)
            if key in matrix:
                raise ContinuumProfileError(
                    f"ContinuumProfile.links contains a duplicate link "
                    f"{link.src!r}->{link.dst!r}"
                )
            if float(link.bandwidth_bytes_per_ms) <= 0.0:
                raise ContinuumProfileError(
                    f"ContinuumProfile.links[{link.src!r}->{link.dst!r}]."
                    "bandwidth_bytes_per_ms must be positive, got "
                    f"{link.bandwidth_bytes_per_ms}"
                )
            matrix[key] = link

        ordered = [host for host in hosts]
        missing = [
            (src, dst)
            for src in ordered
            for dst in ordered
            if src != dst and (src, dst) not in matrix
        ]
        if missing:
            rendered = ", ".join(
                f"{src!r}->{dst!r}" for src, dst in missing[:5]
            )
            raise ContinuumProfileError(
                "ContinuumProfile.links is missing directed pair(s) "
                f"{rendered}"
                + (" ..." if len(missing) > 5 else "")
                + f"; a complete directed matrix needs "
                f"{len(ordered) * (len(ordered) - 1)} links, got "
                f"{len(matrix)}"
            )

    # -- construction ----------------------------------------------------

    @classmethod
    def emulated(
        cls,
        *,
        service_rates: Mapping[str, float] | None = None,
        cores: Mapping[str, int] | None = None,
        latency_ms: Mapping[tuple[str, str], float] | None = None,
        bandwidth_bytes_per_ms: Mapping[tuple[str, str], float] | None = None,
        dos_degradation: Mapping[tuple[str, str], float] | None = None,
        accounting_window_ms: float = DEFAULT_ACCOUNTING_WINDOW_MS,
        name: str = "emulated-6x3",
        provenance: str = "synthetic",
    ) -> ContinuumProfile:
        """Build the canonical 6-host continuum, with any parameter overridden.

        The defaults define the canonical symmetric three-tier continuum: six
        actors (two per tier), service rates ``(1.0, 1.0, 2.5, 2.5, 6.0, 6.0)``,
        cgroup CPU budgets ``(500, 1000, 4000)`` ms/s, and the complete
        30-edge directed link matrix of :data:`DEFAULT_LINK_TEMPLATES`.
        Every keyword argument is a *parameter of the modelled regime*: sweeps
        over link latency pass a ``latency_ms`` mapping (or use
        :meth:`scaled_latencies`), and sweeps over compute heterogeneity pass
        a ``service_rates`` mapping. All parameters are evaluated by the twin
        and tagged ``twin-model-only``.

        Args:
            service_rates: actor id -> ``mu``, merged over the defaults;
                every key must be a default actor.
            cores: actor id -> advertised cores, merged over the defaults.
            latency_ms: directed pair ``(src, dst)`` -> latency in ms,
                merged over the defaults. Missing pairs cannot appear here
                (the defaults supply the full matrix); to build a matrix
                from scratch use the constructor and pass all 30 links.
            bandwidth_bytes_per_ms: directed pair -> bytes/ms, merged over
                the defaults.
            dos_degradation: directed pair -> initial ``[0, 1)`` degradation.
            accounting_window_ms: capacity window in ms.
            name: profile name, recorded in traces.
            provenance: ``"synthetic"`` by default; changing it to
                ``"live"`` is a claim about measurement, not a setting.
        """
        hosts: list[str] = []
        tier_of: dict[str, str] = {}
        rate_of: dict[str, float] = {}
        cores_of: dict[str, int] = {}
        capacity_of: dict[str, float] = {}
        for tier, host_ids, rate, core_count, capacity_ms in DEFAULT_TIER_LAYOUT:
            for host in host_ids:
                hosts.append(host)
                tier_of[host] = tier
                rate_of[host] = rate
                cores_of[host] = core_count
                capacity_of[host] = capacity_ms

        for key, value in (service_rates or {}).items():
            if key not in rate_of:
                raise ContinuumProfileError(
                    f"service_rates references unknown actor {key!r}"
                )
            rate_of[key] = _positive(value, f"service_rates[{key!r}]")
        for key, value in (cores or {}).items():
            if key not in cores_of:
                raise ContinuumProfileError(
                    f"cores references unknown actor {key!r}"
                )
            if not _is_int(value) or value <= 0:
                raise ContinuumProfileError(
                    f"cores[{key!r}] must be a positive integer, got {value!r}"
                )
            cores_of[key] = value

        tiers = tuple(
            TierProfile(
                tier=tier,
                service_rate=rate_of[host_ids[0]],
                cpu_cores=cores_of[host_ids[0]],
                host_ids=host_ids,
                capacity_ms=capacity_of[host_ids[0]]
                * (accounting_window_ms / 1000.0),
                accounting_window_ms=accounting_window_ms,
            )
            for tier, host_ids, _, _, _ in DEFAULT_TIER_LAYOUT
        )
        if service_rates or cores:
            # Per-actor overrides need one TierProfile per distinct value so
            # the profile never silently advertises a rate it does not apply.
            tiers = tuple(
                TierProfile(
                    tier=tier_of[host],
                    service_rate=rate_of[host],
                    cpu_cores=cores_of[host],
                    host_ids=(host,),
                    capacity_ms=capacity_of[host]
                    * (accounting_window_ms / 1000.0),
                    accounting_window_ms=accounting_window_ms,
                )
                for host in hosts
            )

        links = _default_links(
            hosts=hosts,
            tier_of=tier_of,
            latency_ms=latency_ms,
            bandwidth_bytes_per_ms=bandwidth_bytes_per_ms,
            dos_degradation=dos_degradation,
        )
        return cls(
            tiers=tiers,
            links=links,
            name=name,
            provenance=provenance,
        )

    @classmethod
    def measured_single_host(cls) -> ContinuumProfile:
        """Build the zero-latency single-host loopback baseline profile.

        Every directed link carries **zero** latency (matching the single-host
        loopback calibration where cross-host minus same-host edge cost is
        ``-0.05 +/- 0.04 ms``, i.e., no positive per-edge network delay is
        resolved) with a 1 Gbps pacing rate and the canonical service rates.
        In this regime the network contributes only serialisation, isolating
        the compute-attributable fraction of the placement range. ``provenance``
        remains ``"synthetic"`` because service rates and pacing remain
        modelled configuration.
        """
        hosts = [host for _, ids, _, _, _ in DEFAULT_TIER_LAYOUT for host in ids]
        latencies = {
            (src, dst): 0.0 for src in hosts for dst in hosts if src != dst
        }
        return cls.emulated(
            latency_ms=latencies,
            bandwidth_bytes_per_ms={pair: 125_000.0 for pair in latencies},
            name="measured-single-host",
        )

    # -- derived views ---------------------------------------------------

    @property
    def host_ids(self) -> tuple[str, ...]:
        """Actor ids in declaration order (edge, fog, cloud)."""
        return tuple(host for tier in self.tiers for host in tier.host_ids)

    @property
    def tier_of(self) -> dict[str, str]:
        """Actor id -> tier."""
        return {
            host: tier.tier for tier in self.tiers for host in tier.host_ids
        }

    @property
    def service_rates(self) -> dict[str, float]:
        """Actor id -> ``mu`` (dimensionless speedup)."""
        return {
            host: float(tier.service_rate)
            for tier in self.tiers
            for host in tier.host_ids
        }

    @property
    def advertised_cores(self) -> dict[str, int]:
        """Actor id -> cores advertised to the twin's contention term."""
        return {
            host: tier.cpu_cores
            for tier in self.tiers
            for host in tier.host_ids
        }

    @property
    def heterogeneity(self) -> float:
        """``h = max(mu) / min(mu)``; 6.0 for the default continuum."""
        rates = list(self.service_rates.values())
        return float(max(rates) / min(rates))

    @property
    def link_count(self) -> int:
        """Number of directed links; must equal ``n * (n - 1)``."""
        return len(self.links)

    def node_states(self) -> tuple[NodeState, ...]:
        """Every actor as a validated ``NodeState``."""
        return tuple(node for tier in self.tiers for node in tier.node_states())

    def link(self, src: str, dst: str) -> LinkState:
        """The directed link ``src -> dst``; raises naming the field."""
        for link in self.links:
            if link.src == src and link.dst == dst:
                return link
        raise ContinuumProfileError(
            f"ContinuumProfile.links has no directed link {src!r}->{dst!r}"
        )

    # -- derived profiles (regime sweeps) --------------------------------

    def with_link(
        self,
        src: str,
        dst: str,
        *,
        latency_ms: float | None = None,
        bandwidth_bytes_per_ms: float | None = None,
        dos_degradation: float | None = None,
    ) -> ContinuumProfile:
        """Return a copy with one directed link's parameters changed."""
        self.link(src, dst)  # raises when the pair is absent
        links = tuple(
            replace(
                link,
                latency_ms=(
                    link.latency_ms
                    if latency_ms is None
                    else _non_negative(latency_ms, "latency_ms")
                ),
                bandwidth_bytes_per_ms=(
                    link.bandwidth_bytes_per_ms
                    if bandwidth_bytes_per_ms is None
                    else _positive(
                        bandwidth_bytes_per_ms,
                        "bandwidth_bytes_per_ms",
                    )
                ),
                dos_degradation=(
                    link.dos_degradation
                    if dos_degradation is None
                    else _ratio(dos_degradation, "dos_degradation")
                ),
            )
            if link.src == src and link.dst == dst
            else link
            for link in self.links
        )
        return replace(self, links=links)

    def scaled_latencies(self, factor: float) -> ContinuumProfile:
        """Return a copy with every link latency multiplied by ``factor``.

        This is the declared-delay sweep axis: ``factor = 0`` removes the
        modelled geography, ``factor = 1`` is the declared profile. The
        factor must be finite and non-negative; bandwidths are untouched.
        The sweep is evaluated by the twin; the live transport never applies
        these delays.
        """
        scale = _non_negative(factor, "factor")
        links = tuple(
            replace(link, latency_ms=link.latency_ms * scale)
            for link in self.links
        )
        return replace(self, links=links)

    def describe(self) -> dict[str, Any]:
        """JSON-safe description for a trace header or a results row.

        The capacity fields are part of the description because every number
        the certificate's load rule produces is a fraction of them: a trace
        header that names ``mu`` but not the wall-clock budget behind
        ``epsilon_load`` cannot be checked. ``profile_constants`` describes
        *this* profile; ``default_layout_constants`` is the module table and is
        labelled as such, so a non-default profile (the re-anchored or measured
        one) is never described by the defaults it does not run.
        """
        return {
            "name": self.name,
            "provenance": self.provenance,
            "hosts": list(self.host_ids),
            "tiers": dict(self.tier_of),
            "service_rates": dict(self.service_rates),
            "advertised_cores": dict(self.advertised_cores),
            "capacities": {
                host: float(tier.capacity)
                for tier in self.tiers
                for host in tier.host_ids
            },
            "accounting_window_ms": {
                host: float(tier.accounting_window_ms)
                for tier in self.tiers
                for host in tier.host_ids
            },
            "heterogeneity": self.heterogeneity,
            "link_matrix_application": LINK_MATRIX_APPLICATION,
            "live_transport_hook": LIVE_TRANSPORT_HOOK_STATUS,
            "links": [link.to_dict() for link in self.links],
            "profile_constants": [
                {
                    "tier": tier.tier,
                    "host_ids": list(tier.host_ids),
                    "service_rate": float(tier.service_rate),
                    "advertised_cores": int(tier.cpu_cores),
                    "capacity_ms": float(tier.capacity),
                    "accounting_window_ms": float(tier.accounting_window_ms),
                }
                for tier in self.tiers
            ],
            "default_layout_constants": [row.to_dict() for row in TIER_CONSTANTS],
        }


def _tier_template(tier_a: str, tier_b: str) -> tuple[float, float]:
    """Default (latency_ms, bandwidth_bytes_per_ms) for an unordered pair."""
    key = (tier_a, tier_b) if tier_a <= tier_b else (tier_b, tier_a)
    try:
        return DEFAULT_LINK_TEMPLATES[key]
    except KeyError:  # pragma: no cover - every tier pair is declared
        raise ContinuumProfileError(
            f"no default link template for tier pair {key}"
        ) from None


def _default_links(
    *,
    hosts: list[str],
    tier_of: Mapping[str, str],
    latency_ms: Mapping[tuple[str, str], float] | None,
    bandwidth_bytes_per_ms: Mapping[tuple[str, str], float] | None,
    dos_degradation: Mapping[tuple[str, str], float] | None,
) -> tuple[LinkState, ...]:
    """Build the complete nominal directed matrix for ``hosts``."""
    latency_overrides = dict(latency_ms or {})
    bandwidth_overrides = dict(bandwidth_bytes_per_ms or {})
    degradation_overrides = dict(dos_degradation or {})
    for label, overrides in (
        ("latency_ms", latency_overrides),
        ("bandwidth_bytes_per_ms", bandwidth_overrides),
        ("dos_degradation", degradation_overrides),
    ):
        for src, dst in overrides:
            if src not in hosts or dst not in hosts:
                raise ContinuumProfileError(
                    f"{label} references unknown pair {src!r}->{dst!r}"
                )
            if src == dst:
                raise ContinuumProfileError(
                    f"{label} contains the self-pair {src!r}->{dst!r}"
                )

    links: list[LinkState] = []
    for src in hosts:
        for dst in hosts:
            if src == dst:
                continue
            latency, bandwidth = _tier_template(tier_of[src], tier_of[dst])
            links.append(
                LinkState(
                    src=src,
                    dst=dst,
                    latency_ms=_non_negative(
                        latency_overrides.get((src, dst), latency),
                        f"latency_ms[{src!r}->{dst!r}]",
                    ),
                    bandwidth_bytes_per_ms=_positive(
                        bandwidth_overrides.get((src, dst), bandwidth),
                        f"bandwidth_bytes_per_ms[{src!r}->{dst!r}]",
                    ),
                    dos_degradation=_ratio(
                        degradation_overrides.get((src, dst), 0.0),
                        f"dos_degradation[{src!r}->{dst!r}]",
                    ),
                )
            )
    return tuple(links)


def _default_matrix() -> tuple[
    dict[tuple[str, str], float], dict[tuple[str, str], float]
]:
    """The default (latency, bandwidth) matrices keyed by directed pair."""
    tiers = {
        host: tier
        for tier, host_ids, _, _, _ in DEFAULT_TIER_LAYOUT
        for host in host_ids
    }
    hosts = list(tiers)
    latencies: dict[tuple[str, str], float] = {}
    bandwidths: dict[tuple[str, str], float] = {}
    for src in hosts:
        for dst in hosts:
            if src == dst:
                continue
            latency, bandwidth = _tier_template(tiers[src], tiers[dst])
            latencies[(src, dst)] = latency
            bandwidths[(src, dst)] = bandwidth
    return latencies, bandwidths


#: Default latency in ms for every directed pair of the six default actors.
#:
#: A copy is made by :meth:`ContinuumProfile.emulated`; treat this module
#: data as read-only documentation of the profile the experiments start from.
DEFAULT_LATENCY_MS, DEFAULT_BANDWIDTH_BYTES_PER_MS = _default_matrix()


# ---------------------------------------------------------------------------
# state construction
# ---------------------------------------------------------------------------


def build_state(
    profile: ContinuumProfile,
    *,
    generation: int = 0,
    timestamp_ms: float = 0.0,
    provenance: str | None = None,
) -> ContinuumState:
    """Build a validated ``ContinuumState`` from ``profile``.

    The returned state is what the twin, the security gate and the trace
    writer consume. Nodes are emitted in profile declaration order; links in
    matrix construction order. Validation is delegated to the contracts, so a
    malformed profile (already rejected at construction) cannot produce an
    invalid state.

    Args:
        profile: the validated continuum description.
        generation: monotone state generation; must be a non-negative int.
        timestamp_ms: state clock in milliseconds; non-negative and finite.
        provenance: overrides ``profile.provenance``. Keep the default unless
            the state really was observed; see ``ContinuumState.provenance``.

    Raises:
        ContinuumProfileError: ``profile`` is not a ``ContinuumProfile``, or
            ``generation`` / ``timestamp_ms`` / ``provenance`` is invalid.
    """
    if not isinstance(profile, ContinuumProfile):
        raise ContinuumProfileError(
            "build_state requires a ContinuumProfile, got "
            f"{type(profile).__name__}"
        )
    if not _is_int(generation) or generation < 0:
        raise ContinuumProfileError(
            f"generation must be a non-negative integer, got {generation!r}"
        )
    stamp = _non_negative(timestamp_ms, "timestamp_ms")
    return ContinuumState(
        generation=generation,
        timestamp_ms=stamp,
        nodes=profile.node_states(),
        links=profile.links,
        provenance=profile.provenance if provenance is None else provenance,
    )


def make_snapshot(
    state: ContinuumState,
    *,
    security: SecurityState | None = None,
    model_version: str = "emulated-continuum-v1",
    calibration: Mapping[str, float] | None = None,
    seed: int = 0,
    snapshot_id: str | None = None,
    created_at_ms: float | None = None,
) -> TwinSnapshot:
    """Build a ``TwinSnapshot`` for ``state`` (thin wrapper on the twin).

    Kept here so an experiment can go from profile to forkable branch point
    without importing the twin package directly. See
    ``fogbus6_core.twin.snapshot.build_snapshot`` for the validation rules;
    ``model_version`` defaults to a name that says the model was fed by the
    emulated continuum, never that it was fitted to measurements.
    """
    return build_snapshot(
        state,
        security=security,
        model_version=model_version,
        calibration=calibration,
        seed=seed,
        snapshot_id=snapshot_id,
        created_at_ms=created_at_ms,
    )


# ---------------------------------------------------------------------------
# runtime degradation (the physical-plane side of T1498 / T1496)
# ---------------------------------------------------------------------------


def _at(state: ContinuumState, at_ms: float | None) -> float:
    """Resolve the new state clock, refusing to move it backwards.

    An explicit ``at_ms`` before the state's own clock used to be applied
    verbatim, so a schedule whose episode clock starts at zero applied to a
    run-timed state (E5 builds its states at the snapshot stamp and then
    injects at event offsets) rewound ``ContinuumState.timestamp_ms``. A state
    clock is a causal ordering, not a free variable: degradation strictly
    follows the state it degrades.
    """
    if at_ms is None:
        return float(state.timestamp_ms)
    stamp = _non_negative(at_ms, "at_ms")
    clock = float(state.timestamp_ms)
    if stamp < clock:
        raise DegradationError(
            f"at_ms {stamp} would move the state clock backwards from "
            f"{clock}; a degradation must be stamped at or after the state it "
            "is applied to (construct a fresh state for a reset)"
        )
    return stamp


def apply_bandwidth_loss(
    state: ContinuumState,
    src: str,
    dst: str,
    loss: float,
    *,
    at_ms: float | None = None,
) -> ContinuumState:
    """Compound a T1498 bandwidth loss into the directed link ``src->dst``.

    The degradation compounds multiplicatively on the *remaining* bandwidth,
    exactly as ``security.siem_dynamic.apply_dos_event`` does for the links
    incident to its target host::

        new = 1 - (1 - old) * (1 - loss)

    clamped just below 1.0 so the twin's ``bytes / (bandwidth * (1 - phi))``
    serialisation term can never divide by zero. Only the directed link is
    touched: a real T1498 is often asymmetric, and an experiment may want to
    degrade one direction.

    Args:
        state: the physical plane to degrade (not mutated).
        src: source actor of the directed link.
        dst: destination actor of the directed link.
        loss: fraction of the *remaining* bandwidth removed, in ``[0, 1)``.
        at_ms: new state clock in ms; defaults to the state's own clock.

    Returns:
        A new state with ``generation + 1`` and the degraded link.

    Raises:
        DegradationError: ``state`` is not a ``ContinuumState``, no directed
            link ``src->dst`` exists, ``loss`` is outside ``[0, 1)``, or
            ``at_ms`` is invalid. The message names the offending field.
    """
    if not isinstance(state, ContinuumState):
        raise DegradationError(
            "apply_bandwidth_loss requires a ContinuumState, got "
            f"{type(state).__name__}"
        )
    fraction = _finite(loss, "loss")
    if not 0.0 <= fraction < 1.0:
        raise DegradationError(
            f"loss must lie in [0, 1), got {fraction}; a dead link should be "
            "removed from the state instead"
        )
    stamp = _at(state, at_ms)
    if fraction == 0.0:
        return state
    found = False
    links: list[LinkState] = []
    for link in state.links:
        if link.src != src or link.dst != dst:
            links.append(link)
            continue
        found = True
        degraded = 1.0 - (1.0 - float(link.dos_degradation)) * (1.0 - fraction)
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
    if not found:
        raise DegradationError(
            f"state.links has no directed link {src!r}->{dst!r} to degrade"
        )
    return state.advanced(links=tuple(links), timestamp_ms=stamp)


def apply_capacity_loss(
    state: ContinuumState,
    host_id: str,
    loss: float,
    *,
    at_ms: float | None = None,
) -> ContinuumState:
    """Reduce a host's ``capacity_ms`` by a T1496 hijack.

    ``NodeState`` has no hijack-loss field: the twin receives ``phi_hijack``
    through ``evaluate_makespan(hijack_loss=...)`` (normally from
    ``security.siem_dynamic.hijack_loss_by_host``). What *is* on the node is
    ``capacity_ms`` -- the service-equivalent work it can deliver in one
    accounting window -- so that is what this helper reduces::

        new capacity_ms = old capacity_ms * (1 - loss)

    The advertised ``service_rate`` is deliberately left alone: it is a
    nominal hardware property, and a transient hijack must not rewrite it.

    Args:
        state: the physical plane to degrade (not mutated).
        host_id: actor whose capacity is reduced.
        loss: fraction of current capacity removed, in ``[0, 1)``.
        at_ms: new state clock in ms; defaults to the state's own clock.

    Returns:
        A new state with ``generation + 1`` and the reduced capacity.

    Raises:
        DegradationError: ``state`` is not a ``ContinuumState``, ``host_id``
            is unknown, ``loss`` is outside ``[0, 1)``, the host's capacity
            is infinite (build the state from a ``ContinuumProfile`` so it
            has a finite capacity), or ``at_ms`` is invalid.
    """
    if not isinstance(state, ContinuumState):
        raise DegradationError(
            "apply_capacity_loss requires a ContinuumState, got "
            f"{type(state).__name__}"
        )
    fraction = _finite(loss, "loss")
    if not 0.0 <= fraction < 1.0:
        raise DegradationError(
            f"loss must lie in [0, 1), got {fraction}; a fully lost host "
            "should be quarantined instead"
        )
    stamp = _at(state, at_ms)
    if host_id not in state.host_ids:
        raise DegradationError(
            f"state has no host {host_id!r} whose capacity could be reduced"
        )
    if fraction == 0.0:
        return state
    node = state.node(host_id)
    capacity = float(node.capacity_ms)
    if not math.isfinite(capacity):
        raise DegradationError(
            f"host {host_id!r} has infinite capacity_ms; build the state "
            "from a ContinuumProfile, whose finite capacity is what a T1496 "
            "hijack reduces"
        )
    nodes = tuple(
        replace(node, capacity_ms=capacity * (1.0 - fraction))
        if candidate.host_id == host_id
        else candidate
        for candidate in state.nodes
    )
    return state.advanced(nodes=nodes, timestamp_ms=stamp)
