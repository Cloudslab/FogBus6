"""Tests for the emulated heterogeneous continuum.

The suite is organised around the four claims the experiments depend on:

1. **The continuum is complete and validated.** Six actors in three tiers with
   the declared service rates, a complete 30-link directed matrix with no
   self-links, and a state that round-trips through the contracts. A malformed
   profile (duplicate host, missing link, non-positive rate) raises naming the
   field instead of producing a state that fails later.
2. **The regime separation exists.** W1 (the 4-task 8 microsecond chain) has a
   fused placement range of 0.027 ms; W2 (the 6-task video OCR pipeline) has
   588.75 ms. The ratio is 22,078 -- and the suite also pins the honest
   caveat: over *all* placements W1's range is 131.27 ms because the twin
   charges the declared link delays, which are a model of a distributed
   regime and not a property of these actors (the live transport never
   charges them).
3. **The compute sweep crosses the detection floor.** Scaling W1 by 227.625
   raises its fused range from 0.027 ms to the 6.07 ms single-host floor
   minimum detectable difference: below that factor placement is
   unidentifiable, above it placement matters.
4. **Attacks are reproducible and compose.** T1204.003 untrusts a host,
   T1496 raises risk and lowers effective capacity, T1498 degrades a directed
   link and raises the predicted makespan; two injections on one state show
   both effects, and the same (seed, schedule) replays exactly.

Everything is deterministic: no wall clock, no global random state. Times are
milliseconds, payloads bytes, bandwidth bytes per millisecond.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fogbus6_core.continuum import (
    ASSUMED,
    HEADER_KIND,
    MEASURED,
    S08,
    TIER_CONSTANTS,
    W1,
    W2,
    W3,
    WORKLOADS,
    ContinuumProfile,
    ContinuumProfileError,
    DegradationError,
    InjectionError,
    InjectionPlan,
    ScenarioSchedule,
    TierProfile,
    TraceFormatError,
    TraceMetrics,
    TraceRecord,
    TraceWriter,
    WorkloadError,
    apply_bandwidth_loss,
    apply_capacity_loss,
    build_state,
    get_workload,
    inject_cpu_hijack,
    inject_network_dos,
    inject_unsigned_image,
    make_snapshot,
    placement_range_ms,
    read_trace,
    scale_compute,
    twin_metrics,
    write_trace,
)
from fogbus6_core.contracts import (
    ContinuumState,
    LinkState,
    NodeState,
    SecurityState,
    load_records,
)
from fogbus6_core.security import hijack_loss_by_host
from fogbus6_core.twin import CapacityModel, TaskGraph, evaluate_makespan

PROFILE = ContinuumProfile.emulated()
HOSTS = ("edge0", "edge1", "fog0", "fog1", "cloud0", "cloud1")

#: Reference single-host baseline minimum detectable difference, milliseconds.
#:
#: On an unloaded single-host trace, micro-chain placement range was 0.0025-0.32 ms
#: against ``MDD >= 6.07 ms`` (6.07-17.68 ms depending on the design). Used here
#: only as a documented detection floor for the scale sweep; each experiment uses
#: the certificate's MDD for its own design.
PREDECESSOR_MDD_MS = 6.07


def fresh_state(*, generation: int = 0, timestamp_ms: float = 1000.0):
    """A validated default-continuum state for one test."""
    return build_state(
        PROFILE, generation=generation, timestamp_ms=timestamp_ms
    )


def fused_range_via_evaluate_makespan(workload, state) -> tuple[float, float]:
    """Min/max makespan over single-host placements, using the twin directly.

    Deliberately not the ``placement_range_ms`` helper: the tests must show
    the numbers come from ``evaluate_makespan`` on the workload's own graph.
    """
    values = []
    for host in state.host_ids:
        placement = {task: host for task in workload.tasks}
        values.append(
            evaluate_makespan(workload.graph, placement, state).makespan_ms
        )
    return min(values), max(values)


# ---------------------------------------------------------------------------
# the continuum profile
# ---------------------------------------------------------------------------


def test_default_profile_is_six_actors_across_three_tiers():
    """Exactly 6 actors, two per tier, with the declared service rates."""
    assert PROFILE.host_ids == HOSTS
    tiers = [PROFILE.tier_of[host] for host in PROFILE.host_ids]
    assert tiers == ["edge", "edge", "fog", "fog", "cloud", "cloud"]
    assert {tier: tiers.count(tier) for tier in ("edge", "fog", "cloud")} == {
        "edge": 2,
        "fog": 2,
        "cloud": 2,
    }

    rates = tuple(PROFILE.service_rates[host] for host in HOSTS)
    assert rates == (1.0, 1.0, 2.5, 2.5, 6.0, 6.0)
    assert PROFILE.heterogeneity == pytest.approx(6.0)
    assert PROFILE.heterogeneity == pytest.approx(max(rates) / min(rates))

    nodes = PROFILE.node_states()
    assert len(nodes) == 6
    assert [node.host_id for node in nodes] == list(HOSTS)
    assert all(node.tier == PROFILE.tier_of[node.host_id] for node in nodes)
    # A finite capacity is what a T1496 injection reduces.
    assert all(
        node.capacity_ms > 0.0 and node.capacity_ms < float("inf")
        for node in nodes
    )
    assert PROFILE.link_count == 6 * 5


def test_default_profile_has_complete_directed_matrix_without_self_links():
    """6 x 5 = 30 directed links, every ordered pair, no self-links."""
    pairs = {(link.src, link.dst) for link in PROFILE.links}
    assert len(pairs) == 30
    assert all(link.src != link.dst for link in PROFILE.links)
    expected = {(src, dst) for src in HOSTS for dst in HOSTS if src != dst}
    assert pairs == expected

    # The three canonical inter-tier latencies are reproduced exactly.
    assert PROFILE.link("edge0", "edge1").latency_ms == 1.0
    assert PROFILE.link("edge0", "fog0").latency_ms == 8.0
    assert PROFILE.link("fog0", "cloud0").latency_ms == 35.0
    # Bandwidth is bytes/ms as the contract fixes it: 250 Mbps is 31,250.
    assert PROFILE.link("edge0", "fog0").bandwidth_bytes_per_ms == 31_250.0
    assert PROFILE.link("fog0", "cloud0").bandwidth_bytes_per_ms == 12_500.0
    # The matrix is directed but symmetric by default; edge-cloud is the
    # declared 8 + 35 ms path composition.
    assert PROFILE.link("fog0", "edge0").latency_ms == 8.0
    assert PROFILE.link("edge0", "cloud0").latency_ms == 43.0
    with pytest.raises(ContinuumProfileError, match="no directed link"):
        PROFILE.link("edge0", "edge0")


@pytest.mark.parametrize("rate", [0.0, -1.0, float("nan"), float("inf")])
def test_profile_rejects_non_positive_service_rate(rate):
    """A non-positive rate raises naming ``service_rate``."""
    with pytest.raises(ContinuumProfileError, match="service_rate"):
        TierProfile(
            tier="edge", service_rate=rate, cpu_cores=2, host_ids=("edge0",)
        )
    with pytest.raises(ContinuumProfileError, match="service_rate"):
        ContinuumProfile.emulated(service_rates={"edge0": rate})


def test_profile_rejects_duplicate_host():
    """The same actor id in two tiers raises naming ``host_ids``."""
    with pytest.raises(ContinuumProfileError, match="duplicate host"):
        ContinuumProfile(
            tiers=(
                TierProfile("edge", 1.0, 2, ("edge0", "edge1"), capacity_ms=500.0),
                TierProfile("edge", 1.0, 2, ("edge0",), capacity_ms=500.0),
            ),
            links=PROFILE.links,
        )
    with pytest.raises(ContinuumProfileError, match="host_ids"):
        TierProfile("edge", 1.0, 2, ("edge0", "edge0"), capacity_ms=500.0)


def test_profile_rejects_missing_link_naming_the_pair():
    """Dropping one directed link raises naming the missing pair."""
    links = tuple(
        link
        for link in PROFILE.links
        if (link.src, link.dst) != ("fog0", "cloud0")
    )
    assert len(links) == 29
    with pytest.raises(ContinuumProfileError, match=r"fog0'->'cloud0"):
        ContinuumProfile(tiers=PROFILE.tiers, links=links)
    with pytest.raises(ContinuumProfileError, match="complete directed"):
        ContinuumProfile(tiers=PROFILE.tiers, links=links)


def test_profile_rejects_bad_bandwidth_cores_and_provenance():
    """Every malformed field raises with its name in the message."""
    broken = [
        LinkState(
            src=link.src,
            dst=link.dst,
            latency_ms=link.latency_ms,
            bandwidth_bytes_per_ms=0.0,
        )
        if (link.src, link.dst) == ("edge0", "fog0")
        else link
        for link in PROFILE.links
    ]
    with pytest.raises(ContinuumProfileError, match="bandwidth_bytes_per_ms"):
        ContinuumProfile(tiers=PROFILE.tiers, links=tuple(broken))

    with pytest.raises(ContinuumProfileError, match="cpu_cores"):
        TierProfile("edge", 1.0, 0, ("edge0",))
    with pytest.raises(ValueError, match="latency_ms"):
        LinkState("edge0", "fog0", -1.0, 31_250.0)
    with pytest.raises(ContinuumProfileError, match="provenance"):
        ContinuumProfile(
            tiers=PROFILE.tiers,
            links=PROFILE.links,
            provenance="observed",
        )
    with pytest.raises(ValueError, match="distinct hosts"):
        LinkState("edge0", "edge0", 1.0, 1_000.0)


def test_profile_parameters_are_configurable_per_link():
    """Latency and bandwidth are parameters, not constants in the code."""
    custom = ContinuumProfile.emulated(
        service_rates={"cloud0": 12.0},
        latency_ms={("edge0", "fog0"): 2.5},
        bandwidth_bytes_per_ms={("edge0", "fog0"): 1_000_000.0},
    )
    assert custom.heterogeneity == pytest.approx(12.0)
    assert custom.link("edge0", "fog0").latency_ms == 2.5
    assert custom.link("edge0", "fog0").bandwidth_bytes_per_ms == 1e6
    # A directed override leaves the reverse direction alone.
    assert custom.link("fog0", "edge0").latency_ms == 8.0

    narrowed = PROFILE.with_link("edge0", "edge1", latency_ms=3.0)
    assert narrowed.link("edge0", "edge1").latency_ms == 3.0
    assert narrowed.link("edge1", "edge0").latency_ms == 1.0
    with pytest.raises(ContinuumProfileError, match="no directed link"):
        PROFILE.with_link("edge0", "edge0", latency_ms=3.0)
    with pytest.raises(ContinuumProfileError, match="latency_ms"):
        PROFILE.with_link("edge0", "edge1", latency_ms=-1.0)

    removed = PROFILE.scaled_latencies(0.0)
    assert all(link.latency_ms == 0.0 for link in removed.links)
    assert removed.link_count == 30

    # The measured single-host profile charges no declared latency: the
    # measured cross-host cost is negative, so a positive cost would be an
    # assumption.
    measured = ContinuumProfile.measured_single_host()
    assert all(link.latency_ms == 0.0 for link in measured.links)
    assert measured.heterogeneity == pytest.approx(6.0)


def test_provenance_table_marks_every_constant_measured_or_assumed():
    """The honesty requirement: one table, every constant marked."""
    by_field = {row.field: row for row in TIER_CONSTANTS}
    assert len(by_field) == len(TIER_CONSTANTS)
    assert {row.status for row in TIER_CONSTANTS} == {MEASURED, ASSUMED}
    declared = (
        "edge.service_rate",
        "fog.service_rate",
        "cloud.service_rate",
        "edge.cpu_cores",
        "fog.cpu_cores",
        "cloud.cpu_cores",
        "latency.edge_edge_ms",
        "latency.edge_fog_ms",
        "latency.fog_cloud_ms",
        "bandwidth.edge_edge_bytes_per_ms",
        "bandwidth.edge_fog_bytes_per_ms",
        "bandwidth.fog_cloud_bytes_per_ms",
    )
    for field in declared:
        assert field in by_field, f"{field} is not in the provenance table"
    # The declared latencies are assumptions, and the refuting measurement is
    # recorded as measured.
    for field in ("latency.edge_fog_ms", "latency.fog_cloud_ms"):
        assert by_field[field].status == ASSUMED
    refutation = by_field["measured.cross_host_edge_cost_ms"]
    assert refutation.status == MEASURED
    assert "+/-" in refutation.value
    # describe() carries the table, so a trace header cannot omit it; the
    # module default table is labelled as such and the profile's own resolved
    # rows are described separately.
    described = PROFILE.describe()
    assert len(described["default_layout_constants"]) == len(TIER_CONSTANTS)
    assert len(described["profile_constants"]) == len(PROFILE.tiers)
    # And it declares that only the twin applies the matrix.
    assert described["link_matrix_application"] == "twin-model-only"
    assert described["live_transport_hook"] == "absent"


# ---------------------------------------------------------------------------
# state construction
# ---------------------------------------------------------------------------


def test_build_state_round_trips_through_continuum_state():
    """The built state passes contract validation and round-trips exactly."""
    state = build_state(PROFILE, generation=7, timestamp_ms=1234.5)
    assert isinstance(state, ContinuumState)
    assert state.provenance == "synthetic"
    assert state.generation == 7
    assert state.timestamp_ms == pytest.approx(1234.5)
    assert state.host_ids == HOSTS
    assert len(state.links) == 30

    payload = state.to_dict()
    assert json.loads(json.dumps(payload)) == payload
    restored = ContinuumState.from_dict(payload)
    assert restored == state
    # Delivered wall-clock capacity per window, not cores*rate*window: the
    # published fleet's four-core cloud tier and half-core edge tier.
    assert restored.node("cloud0").capacity_ms == pytest.approx(4000.0)
    assert restored.node("edge0").capacity_ms == pytest.approx(500.0)
    assert restored.link("edge0", "cloud0").latency_ms == 43.0
    assert restored.tier_of == PROFILE.tier_of

    # The contracts still reject a malformed state, so the round-trip is not
    # the only validation: construction itself is validated.
    with pytest.raises(ValueError, match="host_ids must be unique"):
        ContinuumState(
            generation=0,
            timestamp_ms=0.0,
            nodes=(state.node("edge0"), state.node("edge0")),
        )
    with pytest.raises(ContinuumProfileError, match="generation"):
        build_state(PROFILE, generation=-1)


def test_runtime_degradation_helpers_return_new_states():
    """T1498/T1496 physical degradation is applied to a copy, not in place."""
    state = build_state(PROFILE, generation=2, timestamp_ms=100.0)
    degraded = apply_bandwidth_loss(state, "edge0", "fog0", 0.5, at_ms=200.0)
    assert degraded.generation == 3
    assert degraded.timestamp_ms == pytest.approx(200.0)
    assert degraded.link("edge0", "fog0").dos_degradation == pytest.approx(0.5)
    assert state.link("edge0", "fog0").dos_degradation == pytest.approx(0.0)
    compounded = apply_bandwidth_loss(degraded, "edge0", "fog0", 0.5)
    assert compounded.link("edge0", "fog0").dos_degradation == pytest.approx(
        0.75
    )
    # A zero loss is a documented no-op that returns the same object.
    assert apply_bandwidth_loss(state, "edge0", "fog0", 0.0) is state
    with pytest.raises(DegradationError, match="loss"):
        apply_bandwidth_loss(state, "edge0", "fog0", 1.0)
    with pytest.raises(DegradationError, match="no directed link"):
        apply_bandwidth_loss(state, "edge0", "nowhere", 0.5)

    reduced = apply_capacity_loss(state, "edge0", 0.25, at_ms=300.0)
    assert reduced.node("edge0").capacity_ms == pytest.approx(
        state.node("edge0").capacity_ms * 0.75
    )
    assert reduced.timestamp_ms == pytest.approx(300.0)
    assert state.node("edge0").capacity_ms == pytest.approx(500.0)
    with pytest.raises(DegradationError, match="no host"):
        apply_capacity_loss(state, "nowhere", 0.25)
    infinite = ContinuumState(
        generation=0,
        timestamp_ms=0.0,
        nodes=(
            NodeState("edge0", "edge", 2, 1.0),
            NodeState("edge1", "edge", 2, 1.0),
        ),
        links=(
            LinkState("edge0", "edge1", 1.0, 1_000.0),
            LinkState("edge1", "edge0", 1.0, 1_000.0),
        ),
    )
    with pytest.raises(DegradationError, match="infinite capacity_ms"):
        apply_capacity_loss(infinite, "edge0", 0.25)


def test_make_snapshot_carries_state_security_and_seed():
    state = fresh_state()
    security = SecurityState(quarantined=frozenset({"edge0"}))
    snapshot = make_snapshot(state, security=security, seed=3)
    assert snapshot.state == state
    assert snapshot.security == security
    assert snapshot.seed == 3
    assert snapshot.model_version == "emulated-continuum-v1"
    assert snapshot.snapshot_id


# ---------------------------------------------------------------------------
# workloads
# ---------------------------------------------------------------------------


def test_workloads_construct_valid_task_graphs_with_expected_counts():
    """W1/W2/W3 and S08 are TaskGraphs with 4/6/8/9 tasks and 3/6/9/9 edges."""
    expected = [(W1, 4, 3), (W2, 6, 6), (W3, 8, 9), (S08, 9, 9)]
    for workload, tasks, edges in expected:
        assert isinstance(workload.graph, TaskGraph)
        assert workload.task_count == tasks
        assert len(workload.graph.tasks) == tasks
        assert len(workload.graph.edges) == edges
        assert len(workload.graph.topological_order()) == tasks
        assert set(workload.task_classes) == set(workload.tasks)
        payload = json.loads(json.dumps(workload.describe()))
        assert payload["task_count"] == tasks
        assert payload["edge_count"] == edges
        assert payload["name"] == workload.name

    # W1 is the 4-task 8 microsecond chain: no placement headroom at all.
    assert W1.shape == "serial"
    assert set(W1.graph.compute_ms.values()) == {0.008}
    # W2 spans the declared 40-250 ms compute and 50 KB-2 MB payload ranges.
    w2_compute = sorted(W2.graph.compute_ms.values())
    assert w2_compute[0] == 40.0
    assert w2_compute[-1] == 250.0
    w2_payloads = sorted(edge.bytes_uv for edge in W2.graph.edges)
    assert w2_payloads[0] == 51_200.0  # 50 KiB
    assert w2_payloads[-1] == 2_000_000.0
    # W3 is the security-constrained workload: PHI stays on premise.
    assert W3.allowed_tiers("parse_imaging") == ("edge", "fog")
    assert W3.allowed_tiers("ingest_vitals") == ("edge", "fog")
    assert W3.allowed_tiers("stream_aggregate") == (
        "edge",
        "fog",
        "cloud",
    )
    assert "cloud" not in W3.allowed_tiers("lab_risk_score")
    # W1 and W2 are unconstrained: they exercise compute and bandwidth.
    assert all(
        W2.allowed_tiers(task) == ("edge", "fog", "cloud") for task in W2.tasks
    )

    # The registry holds the three regime anchors plus the application catalogue,
    # which registers itself; S08 is the first application in it.
    assert set(WORKLOADS) == {
        "W1", "W2", "W3",          # the three regime anchors
        "S08",                     # the hand-written application
        "S09", "S10", "S15", "S46", "S47",   # the six verified applications
        "S19", "S36", "S41",       # modelled from published systems
        "S33",                     # the fan-out routing probe
        "S50", "S51",              # the public-dataset applications
    }
    assert get_workload("W2") is W2
    assert get_workload("w2") is W2
    assert get_workload("VideoOcrPipeline6") is W2
    with pytest.raises(WorkloadError, match="unknown workload"):
        get_workload("W4")
    with pytest.raises(WorkloadError, match="non-empty"):
        get_workload("")


def test_workload_tier_mask_narrows_the_feasible_set():
    """The mask removes cloud actors for PHI tasks, not the whole set."""
    state = fresh_state()
    eligible = W3.eligible_hosts(state)
    assert set(eligible["parse_imaging"]) == {"edge0", "edge1", "fog0", "fog1"}
    assert set(eligible["stream_aggregate"]) == set(HOSTS)
    assert set(W2.eligible_hosts(state)["ocr_infer"]) == set(HOSTS)

    cloud_only = ContinuumState(
        generation=0,
        timestamp_ms=0.0,
        nodes=(
            NodeState(
                host_id="cloud0",
                tier="cloud",
                cpu_cores=4,
                service_rate=6.0,
                capacity_ms=24_000.0,
            ),
            NodeState(
                host_id="cloud1",
                tier="cloud",
                cpu_cores=4,
                service_rate=6.0,
                capacity_ms=24_000.0,
            ),
        ),
        links=(
            LinkState("cloud0", "cloud1", 0.5, 1_250_000.0),
            LinkState("cloud1", "cloud0", 0.5, 1_250_000.0),
        ),
    )
    with pytest.raises(WorkloadError, match="no host"):
        W3.eligible_hosts(cloud_only)


def test_malformed_workload_raises_naming_the_field():
    """A workload edited away from its declared regime fails loudly."""
    with pytest.raises(WorkloadError, match="expected_compute_range_ms"):
        # The graph is unchanged, but the declared range no longer contains it.
        type(W1)(
            name="Broken",
            graph=W1.graph,
            task_classes=dict(W1.task_classes),
            tier_constraints=dict(W1.tier_constraints),
            expected_compute_range_ms=(1.0, 2.0),
        )
    with pytest.raises(WorkloadError, match="tier_constraints"):
        type(W1)(
            name="Broken",
            graph=W1.graph,
            task_classes=dict(W1.task_classes),
            tier_constraints={"telemetry": ("nowhere",)},
            expected_compute_range_ms=(0.008, 0.008),
        )
    with pytest.raises(WorkloadError, match="task_classes"):
        type(W1)(
            name="Broken",
            graph=W1.graph,
            task_classes={},
            tier_constraints=dict(W1.tier_constraints),
            expected_compute_range_ms=(0.008, 0.008),
        )


# ---------------------------------------------------------------------------
# the regime separation
# ---------------------------------------------------------------------------


def test_w1_placement_range_is_tiny_compared_with_w2s():
    """W1's fused range is 0.027 ms; W2's is 703.33 ms; ratio 26,375.

    Under C1 work-conserving same-wave contention and cgroup-quota ``P_eff``
    (edge ``P_eff = 1``, fog ``P_eff = 1``, cloud ``P_eff = 4``), W2's two
    parallel inference branches serialize on edge (800 ms work) and run
    without phantom contention on cloud (580 / 6 = 96.67 ms), giving a
    703.33 ms range; W3's same-wave critical work is 650 ms on both edge and
    fog, giving ``650 - 650 / 2.5 = 390.0 ms``.
    """
    state = fresh_state()
    w1_min, w1_max = fused_range_via_evaluate_makespan(W1, state)
    w2_min, w2_max = fused_range_via_evaluate_makespan(W2, state)
    w1_range = w1_max - w1_min
    w2_range = w2_max - w2_min

    assert w1_range == pytest.approx(0.02666666666666684, rel=1e-9)
    assert w2_range == pytest.approx(800.0 - 580.0 / 6.0, rel=1e-9)
    ratio = w2_range / w1_range
    assert ratio > 20_000.0
    assert ratio == pytest.approx(26375.0, rel=1e-6)

    # The helper agrees with the direct evaluation, for both workloads.
    assert placement_range_ms(W1, state).range_ms == pytest.approx(w1_range)
    assert placement_range_ms(W2, state).range_ms == pytest.approx(w2_range)
    assert placement_range_ms(W1, state).family == "fused"
    assert placement_range_ms(W1, state).network_included is False

    # The separation tracks the task-size ratio: W2's total compute is
    # 25,000x W1's, and the fused range ratio is of the same order.
    assert W2.total_compute_ms / W1.total_compute_ms == pytest.approx(25_000.0)

    # The extremes are the fastest and slowest tier, as expected.
    best = placement_range_ms(W1, state).best
    worst = placement_range_ms(W1, state).worst
    assert set(best.values()) == {"cloud0"}
    assert set(worst.values()) == {"edge0"}
    # W3's fused range is also large, and is constrained to edge/fog hosts.
    w3 = placement_range_ms(W3, state)
    assert w3.range_ms == pytest.approx(390.0, rel=1e-9)
    assert all(host.startswith(("edge", "fog")) for host in w3.best.values())
    assert w3.placements == 4


def test_all_placements_range_is_network_attributable():
    """The honest caveat: over all placements W1's range is link-dominated."""
    from fogbus6_core.twin import DISPATCH_MS

    state = fresh_state()
    fused = placement_range_ms(W1, state)
    all_family = placement_range_ms(W1, state, family="all")
    assert all_family.placements == 6**4
    assert all_family.network_included is True
    assert all_family.range_ms > 100.0
    assert all_family.range_ms == pytest.approx(131.26881781333333, rel=1e-9)
    assert all_family.range_ms > 1000.0 * fused.range_ms

    # The same all-placements family on the measured single-host profile
    # collapses to the compute scale: the declared delays are the difference.
    measured_state = build_state(
        ContinuumProfile.measured_single_host(), timestamp_ms=1000.0
    )
    measured = placement_range_ms(W1, measured_state, family="all")
    assert measured.range_ms < 0.1
    assert measured.range_ms < all_family.range_ms / 1000.0

    # W2's all-placements family is also quantified: with zero phantom
    # contention on cloud0's P_eff = 4 cores, the two parallel inference
    # branches fit cleanly on one cloud host without paying inter-host
    # transfer, so the minimum is all-cloud0 while the worst spans tiers.
    w2_all = placement_range_ms(W2, state, family="all")
    assert w2_all.placements == 6**6
    assert w2_all.range_ms > 900.0
    assert w2_all.minimum_ms == pytest.approx(
        5.0 * DISPATCH_MS + 580.0 / 6.0, rel=1e-9
    )
    assert len(set(w2_all.worst.values())) > 1


def test_placement_range_rejects_an_unbounded_family():
    """No sampling: a family above the cap raises instead of understating."""
    state = fresh_state()
    with pytest.raises(WorkloadError, match="max_placements"):
        placement_range_ms(W2, state, family="all", max_placements=100)
    with pytest.raises(WorkloadError, match="family"):
        placement_range_ms(W1, state, family="some")
    with pytest.raises(WorkloadError, match="ContinuumState"):
        placement_range_ms(W1, "not-a-state")


def test_scale_compute_moves_w1_into_the_heavy_regime():
    """W1 becomes placement-sensitive at compute factor 227.625."""
    state = fresh_state()
    base = placement_range_ms(W1, state)
    assert base.range_ms == pytest.approx(0.02666666666666684, rel=1e-9)

    at_200 = scale_compute(W1, 200.0)
    assert at_200.compute_scale == pytest.approx(200.0)
    assert at_200.graph.compute_ms["telemetry_capture"] == pytest.approx(1.6)
    assert at_200.expected_compute_range_ms == pytest.approx((1.6, 1.6))
    assert at_200.task_count == W1.task_count
    assert len(at_200.graph.edges) == len(W1.graph.edges)
    below = placement_range_ms(at_200, state)
    assert below.range_ms < PREDECESSOR_MDD_MS

    at_250 = placement_range_ms(scale_compute(W1, 250.0), state)
    assert at_250.range_ms == pytest.approx(base.range_ms * 250.0)
    assert at_250.range_ms > PREDECESSOR_MDD_MS

    # The fused range is exactly linear in the scale (dispatch cancels and a
    # serial chain has no contention siblings), so the crossing factor is
    # analytic.
    crossing = PREDECESSOR_MDD_MS / base.range_ms
    assert crossing == pytest.approx(227.625, rel=1e-9)
    just_below = placement_range_ms(scale_compute(W1, crossing * 0.99), state)
    just_above = placement_range_ms(scale_compute(W1, crossing * 1.01), state)
    assert just_below.range_ms < PREDECESSOR_MDD_MS < just_above.range_ms

    with pytest.raises(WorkloadError, match="factor"):
        scale_compute(W1, 0.0)
    with pytest.raises(WorkloadError, match="factor"):
        scale_compute(W1, float("nan"))
    with pytest.raises(WorkloadError, match="WorkloadSpec"):
        scale_compute("W1", 2.0)


# ---------------------------------------------------------------------------
# injections
# ---------------------------------------------------------------------------


def test_unsigned_image_marks_host_untrusted():
    """T1204.003 removes a host from service in both planes."""
    state = fresh_state(timestamp_ms=0.0)
    security = SecurityState()
    new_state, new_security, event = inject_unsigned_image(
        state, security, "fog0", at_ms=250.0, seed=11
    )
    assert event.technique == "T1204.003"
    assert event.target_host == "fog0"
    assert event.source.startswith("injector-mitre-")
    assert new_security.risk_of("fog0") == pytest.approx(0.9)
    assert "fog0" in new_security.unsigned_images
    assert new_security.blocked("fog0")
    assert new_state.node("fog0").signature_valid is False
    assert new_state.node("fog0").trusted is False
    assert new_state.node("fog0").quarantined is True
    assert new_state.generation == state.generation + 1
    assert new_state.timestamp_ms == pytest.approx(250.0)

    # Immutable inputs: the pre-injection views are unchanged.
    assert state.node("fog0").trusted is True
    assert security.blocked("fog0") is False
    assert security.events == ()


def test_cpu_hijack_raises_risk_and_lowers_effective_capacity():
    """T1496 raises the host's risk and cuts its capacity and service rate."""
    state = fresh_state(timestamp_ms=0.0)
    security = SecurityState()
    new_state, new_security, event = inject_cpu_hijack(
        state, security, "edge1", at_ms=500.0, severity=0.6, seed=11
    )
    assert event.technique == "T1496"
    assert event.severity == pytest.approx(0.6)
    assert new_security.risk_of("edge1") > security.risk_of("edge1")
    assert new_security.risk_of("edge1") == pytest.approx(0.6)
    assert new_state.node("edge1").risk_score == pytest.approx(0.6)

    before_capacity = state.node("edge1").capacity_ms
    assert new_state.node("edge1").capacity_ms == pytest.approx(
        before_capacity * (1.0 - 0.6)
    )
    assert new_state.node("edge1").cpu_utilization == pytest.approx(0.6)
    # The advertised rate is a tier property and is not rewritten.
    assert new_state.node("edge1").service_rate == pytest.approx(1.0)

    # The security projection and the twin's degraded rate agree.
    loss = hijack_loss_by_host(new_security)
    assert loss["edge1"] == pytest.approx(0.6)
    healthy = CapacityModel(state)
    degraded = CapacityModel(
        new_state, hijack_loss=loss, use_degraded_rate=True
    )
    assert degraded.effective_rate("edge1") == pytest.approx(
        healthy.effective_rate("edge1") * 0.4
    )
    assert degraded.effective_rate("edge0") == pytest.approx(
        healthy.effective_rate("edge0")
    )

    # The twin charges the loss: packing W2 on the hijacked host is slower.
    placement = {task: "edge1" for task in W2.tasks}
    assert (
        evaluate_makespan(
            W2.graph, placement, new_state, hijack_loss=loss
        ).makespan_ms
        > evaluate_makespan(W2.graph, placement, state).makespan_ms
    )


def test_network_dos_degrades_link_and_increases_predicted_makespan():
    """T1498 raises one directed link's degradation and costs real ms."""
    state = fresh_state(timestamp_ms=0.0)
    security = SecurityState()
    placement = {
        "video_ingest": "edge0",
        "frame_decode": "edge0",
        "object_detect": "fog0",
        "ocr_infer": "cloud0",
        "result_fusion": "fog0",
        "alert_dispatch": "fog0",
    }
    before = evaluate_makespan(W2.graph, placement, state).makespan_ms
    new_state, new_security, event = inject_network_dos(
        state,
        security,
        "edge0",
        "fog0",
        at_ms=500.0,
        degradation=0.8,
        seed=11,
    )
    assert event.technique == "T1498"
    assert new_state.link("edge0", "fog0").dos_degradation == pytest.approx(0.8)
    # Only the directed link is degraded; the reverse path is untouched.
    assert new_state.link("fog0", "edge0").dos_degradation == pytest.approx(0.0)
    assert state.link("edge0", "fog0").dos_degradation == pytest.approx(0.0)
    # Severity defaults to the degradation: one number, one policy mapping.
    assert new_security.risk_of("edge0") == pytest.approx(0.8)

    after = evaluate_makespan(W2.graph, placement, new_state).makespan_ms
    assert after > before
    assert after - before > 100.0

    # Compounding on a second hit, and validation of the bounds.
    degraded_again = apply_bandwidth_loss(
        new_state, "edge0", "fog0", 0.5, at_ms=600.0
    )
    assert degraded_again.link(
        "edge0", "fog0"
    ).dos_degradation == pytest.approx(0.9)
    with pytest.raises(InjectionError, match="degradation"):
        inject_network_dos(
            state, security, "edge0", "fog0", at_ms=0.0, degradation=1.0
        )
    with pytest.raises(InjectionError, match="to_host"):
        inject_network_dos(
            state, security, "edge0", "edge0", at_ms=0.0, degradation=0.5
        )
    with pytest.raises(InjectionError, match="host_id"):
        inject_network_dos(
            state, security, "nope", "fog0", at_ms=0.0, degradation=0.5
        )


def test_injections_compose():
    """Two injections on one state show both effects."""
    state = fresh_state(timestamp_ms=0.0)
    security = SecurityState()
    after_image, security_image, event_image = inject_unsigned_image(
        state, security, "edge0", at_ms=10.0, seed=9
    )
    after_hijack, security_hijack, event_hijack = inject_cpu_hijack(
        after_image,
        security_image,
        "fog0",
        at_ms=20.0,
        severity=0.5,
        seed=9,
    )
    after_dos, security_dos, event_dos = inject_network_dos(
        after_hijack,
        security_hijack,
        "cloud0",
        "edge1",
        at_ms=30.0,
        degradation=0.6,
        seed=9,
    )
    assert [
        event.technique for event in (event_image, event_hijack, event_dos)
    ] == ["T1204.003", "T1496", "T1498"]

    # Every effect survives: untrusted host, reduced capacity, degraded link.
    assert after_dos.node("edge0").trusted is False
    assert after_dos.node("fog0").capacity_ms == pytest.approx(
        state.node("fog0").capacity_ms * 0.5
    )
    assert after_dos.link("cloud0", "edge1").dos_degradation == pytest.approx(
        0.6
    )
    assert after_dos.generation > state.generation
    assert security_dos.risk_of("edge0") == pytest.approx(0.9)
    assert security_dos.risk_of("fog0") == pytest.approx(0.5)
    assert security_dos.risk_of("cloud0") == pytest.approx(0.6)
    assert {event.technique for event in security_dos.events} == {
        "T1204.003",
        "T1496",
        "T1498",
    }


def _apply_seeded_sequence(seed: int):
    state = fresh_state(timestamp_ms=0.0)
    security = SecurityState()
    state, security, image = inject_unsigned_image(
        state, security, "edge0", at_ms=10.0, seed=seed
    )
    state, security, hijack = inject_cpu_hijack(
        state, security, "fog0", at_ms=20.0, severity=0.5, seed=seed
    )
    state, security, dos = inject_network_dos(
        state,
        security,
        "cloud0",
        "edge1",
        at_ms=30.0,
        degradation=0.6,
        seed=seed,
    )
    return state, security, (image, hijack, dos)


def test_injections_are_reproducible_from_a_seed():
    """Same seed, same events and same state; a new seed changes only ids."""
    first = _apply_seeded_sequence(11)
    second = _apply_seeded_sequence(11)
    other = _apply_seeded_sequence(12)

    assert first[0].to_dict() == second[0].to_dict()
    assert first[1].to_dict() == second[1].to_dict()
    assert [event.event_id for event in first[2]] == [
        event.event_id for event in second[2]
    ]
    assert [event.event_id for event in first[2]] != [
        event.event_id for event in other[2]
    ]
    # The seed changes identifiers, not the physics: risks, quarantine and
    # unsigned-image sets are identical, only the event ids differ.
    assert first[0].to_dict() == other[0].to_dict()
    assert dict(first[1].risk_by_host) == dict(other[1].risk_by_host)
    assert first[1].quarantined == other[1].quarantined
    assert first[1].unsigned_images == other[1].unsigned_images
    assert [event.severity for event in first[1].events] == [
        event.severity for event in other[1].events
    ]


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (
            lambda state: inject_unsigned_image(
                state, SecurityState(), "nope", at_ms=0.0
            ),
            "host_id",
        ),
        (
            lambda state: inject_unsigned_image(
                state, SecurityState(), "edge0", at_ms=-1.0
            ),
            "at_ms",
        ),
        (
            lambda state: inject_unsigned_image(
                state, SecurityState(), "edge0", at_ms=1000.0, seed=-1
            ),
            "seed",
        ),
        (
            lambda state: inject_cpu_hijack(
                state, SecurityState(), "edge0", at_ms=0.0, severity=0.0
            ),
            "severity",
        ),
        (
            lambda state: inject_cpu_hijack(
                state, SecurityState(), "edge0", at_ms=0.0, severity=1.5
            ),
            "severity",
        ),
        (
            lambda state: inject_unsigned_image(
                state, "not-security", "edge0", at_ms=0.0
            ),
            "SecurityState",
        ),
    ],
)
def test_injections_validate_their_inputs(call, message):
    with pytest.raises(InjectionError, match=message):
        call(fresh_state())


# ---------------------------------------------------------------------------
# scenario schedules
# ---------------------------------------------------------------------------


def test_schedule_emits_the_same_injection_sequence_for_the_same_seed():
    """A randomized schedule is reproducible from its seed alone."""
    state = fresh_state()
    # The fixture runs at t = 1000 ms; the episode clock is relative, so the
    # schedule is placed on the run's timeline with an explicit base.
    first = ScenarioSchedule.randomized(
        seed=17, hosts=state.host_ids, episodes=range(8), base_ms=1000.0
    )
    second = ScenarioSchedule.randomized(
        seed=17, hosts=state.host_ids, episodes=range(8), base_ms=1000.0
    )
    other = ScenarioSchedule.randomized(
        seed=18, hosts=state.host_ids, episodes=range(8), base_ms=1000.0
    )
    assert first.plans == second.plans
    assert first.plans != other.plans
    assert first.plans, "seed 17 must schedule at least one injection"
    assert set(first.episodes) <= set(range(8))
    assert all(plan.episode in range(8) for plan in first.plans)
    assert json.loads(json.dumps(first.describe())) == first.describe()

    first_run = first.apply_all(state, SecurityState())
    second_run = second.apply_all(state, SecurityState())
    assert first_run.state.to_dict() == second_run.state.to_dict()
    assert [event.event_id for event in first_run.events] == [
        event.event_id for event in second_run.events
    ]
    assert first_run.techniques == tuple(plan.technique for plan in first.plans)


def test_scripted_schedule_emits_at_specified_episodes_in_order():
    """A scripted schedule injects at exactly the declared episode indices."""
    state = fresh_state()
    plans = (
        InjectionPlan(
            episode=0, technique="T1496", host_id="edge0", severity=0.4
        ),
        InjectionPlan(episode=2, technique="T1204.003", host_id="fog0"),
        InjectionPlan(
            episode=2,
            technique="T1498",
            host_id="cloud0",
            to_host="edge1",
            degradation=0.5,
        ),
    )
    # The fixture runs at t = 1000 ms and the episode clock is relative:
    # base_ms places episode 0 at the run clock instead of rewinding it.
    schedule = ScenarioSchedule(
        plans=plans, seed=4, episode_ms=250.0, base_ms=1000.0
    )
    assert schedule.episodes == (0, 2)
    assert schedule.plans_at(1) == ()

    first = schedule.apply(0, state, SecurityState())
    assert [event.technique for event in first.events] == ["T1496"]
    assert first.events[0].timestamp_ms == pytest.approx(1000.0)

    second = schedule.apply(2, first.state, first.security)
    assert [event.technique for event in second.events] == [
        "T1204.003",
        "T1498",
    ]
    assert {event.timestamp_ms for event in second.events} == {1500.0}

    full = schedule.apply_all(state, SecurityState())
    assert [event.technique for event in full.events] == [
        "T1496",
        "T1204.003",
        "T1498",
    ]
    # The scheduled effects are all visible at the end.
    assert (
        full.state.node("edge0").capacity_ms < state.node("edge0").capacity_ms
    )
    assert full.state.node("fog0").trusted is False
    assert full.state.link("cloud0", "edge1").dos_degradation == pytest.approx(
        0.5
    )


def test_malformed_injection_plan_and_schedule_raise():
    """A malformed plan or schedule fails at construction, naming the field."""
    with pytest.raises(InjectionError, match="severity"):
        InjectionPlan(episode=0, technique="T1496", host_id="edge0")
    with pytest.raises(InjectionError, match="to_host"):
        InjectionPlan(
            episode=0,
            technique="T1498",
            host_id="edge0",
            degradation=0.5,
        )
    with pytest.raises(InjectionError, match="degradation"):
        InjectionPlan(
            episode=0,
            technique="T1498",
            host_id="edge0",
            to_host="fog0",
        )
    with pytest.raises(InjectionError, match="technique"):
        InjectionPlan(episode=0, technique="T9999", host_id="edge0")
    with pytest.raises(InjectionError, match="episode"):
        InjectionPlan(episode=-1, technique="T1204.003", host_id="edge0")
    with pytest.raises(InjectionError, match="seed"):
        ScenarioSchedule(plans=(), seed=-1)
    with pytest.raises(InjectionError, match="episode_ms"):
        ScenarioSchedule(plans=(), episode_ms=0.0)
    with pytest.raises(InjectionError, match="host pool"):
        ScenarioSchedule.randomized(seed=1, hosts=(), episodes=range(2))


# ---------------------------------------------------------------------------
# traces
# ---------------------------------------------------------------------------


def test_trace_round_trips_and_preserves_the_provenance_tag(tmp_path: Path):
    """A trace writes a stamped header then episode rows, and reads back."""
    path = tmp_path / "trace.jsonl"
    with TraceWriter(
        path,
        provenance="synthetic",
        workload=W2.name,
        seed=5,
        created_at_ms=125.0,
        source="tests",
        detail={"profile": PROFILE.describe()},
    ) as writer:
        writer.add_episode(0, timestamp_ms=0.0, metrics={"response_ms": 101.5})
        writer.add_episode(
            1,
            timestamp_ms=1000.0,
            metrics={"response_ms": 99.5, "makespan_ms": 110.0},
        )

    trace = read_trace(path)
    assert trace.provenance == "synthetic"
    assert trace.header.workload == W2.name
    assert trace.header.seed == 5
    assert trace.header.created_at_ms == pytest.approx(125.0)
    assert (
        trace.header.detail["profile"]["link_matrix_application"]
        == "twin-model-only"
    )
    assert len(trace.records) == 2
    assert trace.at(1).metrics["response_ms"] == pytest.approx(99.5)
    assert trace.metrics()[0] == {"response_ms": 101.5}
    assert all(record.provenance == "synthetic" for record in trace.records)

    raw = load_records(path)
    assert raw[0]["kind"] == HEADER_KIND
    assert raw[0]["provenance"] == "synthetic"
    assert raw[1]["provenance"] == "synthetic"
    assert raw[1]["kind"] == "episode"

    # Provenance is preserved across a round trip, including a downgrade.
    mixed = tmp_path / "mixed.jsonl"
    with TraceWriter(mixed, provenance="live", workload=W1.name) as writer:
        writer.add_episode(0, timestamp_ms=0.0, metrics={"measured_ms": 1.0})
        writer.add_episode(
            1, timestamp_ms=1.0, metrics=twin_metrics({"predicted_ms": 2.0})
        )
    read_back = read_trace(mixed)
    assert [record.provenance for record in read_back.records] == [
        "live",
        "twin",
    ]


def test_trace_writer_refuses_to_record_without_provenance(tmp_path: Path):
    """No provenance means no trace; ``replay`` is not a trace provenance."""
    with pytest.raises(TraceFormatError, match="provenance"):
        TraceWriter(tmp_path / "unstamped.jsonl", workload=W2.name)
    with pytest.raises(TraceFormatError, match="provenance"):
        TraceWriter(
            tmp_path / "unstamped.jsonl",
            provenance="replay",
            workload=W2.name,
        )
    with pytest.raises(TraceFormatError, match="provenance"):
        TraceMetrics(values={"a": 1.0}, provenance="replay")


def test_twin_metrics_cannot_be_recorded_as_live(tmp_path: Path):
    """The gate: twin-evaluated numbers can never be stamped live."""
    delta = placement_range_ms(W2, fresh_state())
    sealed = delta.trace_metrics()
    assert sealed.provenance == "twin"

    path = tmp_path / "gate.jsonl"
    writer = TraceWriter(path, provenance="live", workload=W2.name)
    with pytest.raises(TraceFormatError, match="cannot be recorded as 'live'"):
        writer.add_episode(
            0, timestamp_ms=0.0, metrics=sealed, provenance="live"
        )
    # Forgetting the stamp is safe: the writer uses the weaker provenance.
    record = writer.add_episode(0, timestamp_ms=0.0, metrics=sealed)
    assert record.provenance == "twin"
    writer.close()
    assert read_trace(path).records[0].provenance == "twin"

    # A synthetic trace cannot lift twin metrics to a stronger claim either.
    synthetic = tmp_path / "synthetic.jsonl"
    writer = TraceWriter(synthetic, provenance="synthetic", workload=W2.name)
    record = writer.add_episode(0, timestamp_ms=0.0, metrics=sealed)
    assert record.provenance == "synthetic"
    with pytest.raises(TraceFormatError, match="cannot be recorded as 'live'"):
        writer.add_episode(
            1, timestamp_ms=1.0, metrics=sealed, provenance="live"
        )
    writer.close()


def test_trace_reader_rejects_unstamped_or_upgraded_traces(tmp_path: Path):
    """An unstamped header, a headerless file and an upgrade are refused."""
    unstamped = tmp_path / "no-stamp.jsonl"
    unstamped.write_text(
        json.dumps({"kind": HEADER_KIND, "version": 1, "workload": "W2"})
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(TraceFormatError, match="provenance"):
        read_trace(unstamped)

    headerless = tmp_path / "legacy.jsonl"
    headerless.write_text(
        json.dumps({"episode": 0, "timestamp_ms": 0.0, "metrics": {}}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(TraceFormatError, match="header"):
        read_trace(headerless)

    upgraded = tmp_path / "upgraded.jsonl"
    lines = [
        {
            "kind": HEADER_KIND,
            "version": 1,
            "provenance": "synthetic",
            "workload": "W2",
        },
        {
            "kind": "episode",
            "episode": 0,
            "timestamp_ms": 0.0,
            "provenance": "live",
            "metrics": {},
        },
    ]
    upgraded.write_text(
        "\n".join(json.dumps(line) for line in lines) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(TraceFormatError, match="never upgraded"):
        read_trace(upgraded)

    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(TraceFormatError, match="empty"):
        read_trace(empty)


def test_trace_writer_refuses_to_append_a_second_header(tmp_path: Path):
    """An existing trace is never silently re-headered."""
    path = tmp_path / "once.jsonl"
    TraceWriter(path, provenance="synthetic", workload=W1.name).close()
    assert len(load_records(path)) == 1
    with pytest.raises(TraceFormatError, match="already exists"):
        TraceWriter(path, provenance="synthetic", workload=W1.name).close()
    with TraceWriter(
        path, provenance="synthetic", workload=W1.name, overwrite=True
    ) as writer:
        writer.add_episode(0, timestamp_ms=0.0, metrics={"response_ms": 3.25})
    read_back = read_trace(path)
    assert len(read_back.records) == 1
    assert read_back.records[0].metrics["response_ms"] == pytest.approx(3.25)


def test_write_trace_convenience_round_trips_records(tmp_path: Path):
    path = tmp_path / "convenience.jsonl"
    written = write_trace(
        path,
        provenance="synthetic",
        workload=W1.name,
        episodes=[
            TraceRecord(
                episode=0,
                timestamp_ms=0.0,
                provenance="synthetic",
                metrics={"response_ms": 1.0},
            ),
            TraceRecord(
                episode=1,
                timestamp_ms=500.0,
                provenance="synthetic",
                metrics={"response_ms": 2.0},
            ),
        ],
    )
    assert written == 3  # header + two episodes
    trace = read_trace(path)
    assert [record.episode for record in trace.records] == [0, 1]
    assert trace.at(1).timestamp_ms == pytest.approx(500.0)


def test_trace_writer_does_not_write_a_partial_trace_on_error(tmp_path: Path):
    """A failing episode leaves no file claiming to be a complete trace."""
    path = tmp_path / "aborted.jsonl"
    with pytest.raises(ValueError, match="boom"):
        with TraceWriter(
            path, provenance="synthetic", workload=W1.name
        ) as writer:
            writer.add_episode(0, timestamp_ms=0.0, metrics={"a": 1.0})
            raise ValueError("boom")
    assert not path.exists()


# ---------------------------------------------------------------------------
# Continuum capacity, provenance, and injection invariants
# ---------------------------------------------------------------------------


def test_default_tier_capacities_are_the_delivered_fleet_budgets():
    """capacity_ms declares the kernel quota the fleet actually ran under.

    The published fleet's cpu.max readings are 50000/100000 (edge), 100000/100000
    (fog) and max (cloud): 500, 1000 and the uncapped 4000 ms/s machine ceiling.
    The old fog value of 2000 was twice the measured quota, so the capacity
    rule certified 70 % of the kernel budget while reporting 35 %.
    """
    from fogbus6_core.continuum import DEFAULT_TIER_LAYOUT

    layout = {
        tier: capacity for tier, _hosts, _rate, _cores, capacity in DEFAULT_TIER_LAYOUT
    }
    assert layout == {"edge": 500.0, "fog": 1000.0, "cloud": 4000.0}
    state = build_state(PROFILE)
    capacities = {host: state.node(host).capacity_ms for host in HOSTS}
    assert set(capacities.values()) == {500.0, 1000.0, 4000.0}
    assert capacities["fog0"] == pytest.approx(1000.0)
    assert capacities["cloud0"] == pytest.approx(4000.0)

    # The provenance row must not claim four budgets the fleet never had.
    row = next(
        item for item in TIER_CONSTANTS
        if item.field == "capacity.accounting_window_ms"
    )
    assert "cpu.max 100000/100000" in row.note
    assert "one core" in row.note
    assert "two-core" not in row.note


def test_tier_capacity_requires_an_explicit_wall_clock_budget():
    """Capacity must be explicitly declared rather than derived from a fallback.

    The fallback returned ``cpu_cores * service_rate * window``, a
    reference-core product, while every consumer divides wall-clock
    milliseconds by this field: 4x too large on edge and 12x on cloud.
    """
    with pytest.raises(ContinuumProfileError, match="capacity_ms"):
        TierProfile(tier="edge", service_rate=1.0, cpu_cores=2, host_ids=("edge0",))
    explicit = TierProfile(
        tier="fog",
        service_rate=2.5,
        cpu_cores=4,
        host_ids=("fog0",),
        capacity_ms=1000.0,
    )
    assert explicit.capacity == 1000.0
    assert explicit.capacity != explicit.cpu_cores * explicit.service_rate * 1000.0
    assert explicit.node_states()[0].capacity_ms == 1000.0


def test_describe_carries_the_capacity_and_window_it_describes():
    """A trace header must state the per-host budget, not the module defaults."""
    reanchored = ContinuumProfile(
        tiers=(
            TierProfile(
                tier="edge",
                service_rate=0.5,
                cpu_cores=2,
                host_ids=("edge0",),
                capacity_ms=420.0,
                accounting_window_ms=2000.0,
            ),
            TierProfile(
                tier="cloud",
                service_rate=8.0,
                cpu_cores=8,
                host_ids=("cloud0",),
                capacity_ms=8000.0,
                accounting_window_ms=2000.0,
            ),
        ),
        links=(
            LinkState("edge0", "cloud0", 43.0, 12_500.0),
            LinkState("cloud0", "edge0", 43.0, 12_500.0),
        ),
        name="reanchored-test",
    )
    described = reanchored.describe()
    assert described["capacities"] == {"edge0": 420.0, "cloud0": 8000.0}
    assert described["accounting_window_ms"] == {
        "edge0": 2000.0,
        "cloud0": 2000.0,
    }
    nodes = {node.host_id: node for node in reanchored.node_states()}
    for host, capacity in described["capacities"].items():
        assert capacity == nodes[host].capacity_ms
    # The profile's own rows are described, and the module table is labelled
    # as the *default* table rather than passed off as this profile's.
    profile_rows = {
        row["tier"]: row for row in described["profile_constants"]
    }
    assert profile_rows["edge"]["capacity_ms"] == 420.0
    assert profile_rows["cloud"]["service_rate"] == 8.0
    assert len(described["default_layout_constants"]) == len(TIER_CONSTANTS)


def test_duplicate_injections_keep_their_own_event_records():
    """Two identical injections must not collapse into one event record.

    Event ids were a hash of (technique, seed, host, stamp, discriminator), so
    two T1496 plans on the same host at the same severity in one episode got
    one id; ``SecurityState.with_event`` dropped the duplicate while both
    capacity losses and both risk increments were applied.
    """
    state = fresh_state(timestamp_ms=0.0)
    plans = (
        InjectionPlan(episode=0, technique="T1496", host_id="edge0", severity=0.2),
        InjectionPlan(episode=0, technique="T1496", host_id="edge0", severity=0.2),
    )
    outcome = ScenarioSchedule(plans=plans, seed=5, episode_ms=1000.0).apply(
        0, state, SecurityState()
    )
    assert len(outcome.events) == 2
    assert len(outcome.security.events) == 2
    assert len({event.event_id for event in outcome.events}) == 2
    # Both effects applied: risk is the sum, capacity compounds.
    assert outcome.security.risk_of("edge0") == pytest.approx(0.4)
    assert outcome.state.node("edge0").capacity_ms == pytest.approx(
        state.node("edge0").capacity_ms * (1.0 - 0.2) * (1.0 - 0.2)
    )


def test_injection_event_ids_discriminate_the_effect():
    """The event id must cover the severity that changes the effect."""
    security = SecurityState()
    state = fresh_state(timestamp_ms=0.0)
    first_state, first_security, first = inject_cpu_hijack(
        state, security, "edge0", at_ms=10.0, severity=0.2
    )
    second_state, second_security, second = inject_cpu_hijack(
        state, security, "edge0", at_ms=10.0, severity=0.6
    )
    assert first.event_id != second.event_id
    assert first_security.risk_of("edge0") == pytest.approx(0.2)
    assert second_security.risk_of("edge0") == pytest.approx(0.6)
    assert first_state.node("edge0").capacity_ms != second_state.node(
        "edge0"
    ).capacity_ms

    # The occurrence discriminator is explicit for direct callers too.
    _, _, third = inject_cpu_hijack(
        state, security, "edge0", at_ms=10.0, severity=0.2, sequence=1
    )
    assert third.event_id != first.event_id


def test_every_scheduled_injection_survives_in_the_event_log():
    """Schedule-wide event preservation invariant over randomized seeds."""
    state = fresh_state(timestamp_ms=0.0)
    for seed in range(12):
        schedule = ScenarioSchedule.randomized(
            seed=seed,
            hosts=state.host_ids,
            episodes=range(4),
            episode_ms=100.0,
        )
        outcome = schedule.apply_all(state, SecurityState())
        assert len(outcome.security.events) == len(outcome.events)
        assert len({event.event_id for event in outcome.events}) == len(
            outcome.events
        )


def test_schedule_refuses_to_rewind_a_run_timed_state():
    """An episode clock that starts at zero must not rewind a live state."""
    state = fresh_state(timestamp_ms=1000.0)
    plans = (
        InjectionPlan(episode=0, technique="T1496", host_id="edge0", severity=0.4),
        InjectionPlan(episode=1, technique="T1496", host_id="edge0", severity=0.4),
    )
    without_base = ScenarioSchedule(plans=plans, seed=3, episode_ms=250.0)
    with pytest.raises(InjectionError, match="backwards"):
        without_base.apply(0, state, SecurityState())

    with_base = ScenarioSchedule(
        plans=plans, seed=3, episode_ms=250.0, base_ms=1000.0
    )
    first = with_base.apply(0, state, SecurityState())
    assert first.state.timestamp_ms == pytest.approx(1000.0)
    assert first.events[0].timestamp_ms == pytest.approx(1000.0)
    second = with_base.apply(1, first.state, first.security)
    assert second.state.timestamp_ms == pytest.approx(1250.0)
    assert with_base.describe()["base_ms"] == 1000.0


def test_degradation_refuses_to_rewind_the_state_clock():
    """The physical degradation helpers enforce monotonic state time."""
    state = fresh_state(timestamp_ms=1000.0)
    with pytest.raises(DegradationError, match="backwards"):
        apply_bandwidth_loss(state, "edge0", "fog0", 0.5, at_ms=999.0)
    with pytest.raises(DegradationError, match="backwards"):
        apply_capacity_loss(state, "edge0", 0.5, at_ms=0.0)
    same = apply_capacity_loss(state, "edge0", 0.5, at_ms=1000.0)
    assert same.timestamp_ms == pytest.approx(1000.0)
    forward = apply_bandwidth_loss(state, "edge0", "fog0", 0.5, at_ms=1500.0)
    assert forward.timestamp_ms == pytest.approx(1500.0)
