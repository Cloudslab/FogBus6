"""Tests for ``fogbus6_core.pramana``: certificate, gate and synthesiser.

The suite is organised around the claims the certificate exists to make, not
around its functions:

1. **``kappa = 0`` and ``rho = 1.0`` by construction** for a pure-physical
   reward, on every DAG shape, because the reward is a monotone decreasing
   function of the physical cost and the sign convention is explicitly the
   opposite one.
2. **The reward audit reacts** when shaping terms are added: ``kappa`` rises,
   ``rho`` falls, and both equal hand-computed values on a three-placement case
   small enough to do on paper.
3. **The twin's contention fix reaches the certificate**: an uncalibrated
   degenerate ``independent`` DAG has ``Delta == 0`` exactly with contention
   disabled and a strictly positive range with it enabled.
4. **``Delta`` is an interval.** The two model forms that fit placement-only data
   are evaluated separately; on the deployed 8 us workload they reproduce the
   published ``0.0025 ms`` and ``0.29 ms``, and a certificate whose bounds
   straddle the detection floor says ``undetermined`` instead of passing.
5. **MDD arithmetic is checkable**: the Bonferroni-z value matches its closed
   form by hand, it falls as ``n_samples`` rises, and the studentized-range
   quantile matches published table values.
6. **``Y_shield`` is measured, not assumed**: 1.0 when capacities are ample and
   below 1.0 when the strict bound cannot be met, with the imbalance reading
   reported separately (and never silently substituted).
7. **The gate routes and refuses**: the micro micro-DAG fuses, a compute-heavy
   DAG does not, the measured latency is recorded, and no placement ever lands
   on an untrusted host.
8. **The synthesiser round-trips**: every grid point is a valid
   ``TaskGraph``/``ContinuumState`` pair and ``N**T`` is what the report says.

Times are milliseconds, payloads bytes, bandwidth bytes per millisecond.
"""

from __future__ import annotations

import json
import math
import time

import pytest

from fogbus6_core.contracts import (
    CertificateReport,
    ContinuumState,
    ControlSpec,
    LinkState,
    NodeState,
    RoutingMode,
    SecurityVerdict,
    TwinSnapshot,
)
from fogbus6_core.intelligence.verifier_loop import CertificatePolicy
from fogbus6_core.pramana import (
    ACTORS_PER_TIER,
    COMPUTE_MS,
    DISPATCH_SCALE_MS,
    HETEROGENEITIES,
    KAPPA_UNBOUNDED,
    SHAPES,
    SHIPPED_REWARD_WEIGHTS,
    TASK_COUNTS,
    TIER_LATENCY_MS,
    TRANSFER_BYTES,
    CertificationError,
    GateError,
    NoTrustedActorError,
    PlacementMetrics,
    PlacementSpaceError,
    PramanaGate,
    WorkloadPoint,
    bonferroni_z_mdd,
    build_workload,
    certify,
    certify_objective,
    evaluate_placement_ms,
    feasible_hosts,
    grid,
    grid_size,
    minimum_detectable_difference,
    reward_cost_terms,
    shield_feasibility,
    studentized_range_cdf,
    studentized_range_mdd,
    studentized_range_quantile,
)
from fogbus6_core.twin import (
    DEFAULT_PARAMS,
    DISPATCH_MS,
    ModelParams,
    Task,
    TaskGraph,
    build_snapshot,
    evaluate_makespan,
)
from fogbus6_core.twin.models import Edge

# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

#: The trace-fitted service rates of the deployed four-actor micro continuum
#: ("service rates 0.945-1.019", h = 1.078). Rounded to three decimals, which
#: gives a multiplicative-form range of 0.002459 ms.
MICRO_RATES = (0.945, 0.982, 1.001, 1.019)
MICRO_HOSTS = tuple(f"edge{index}" for index in range(4))

#: The deployed micro-DAG: four tasks of 8 us of work each, in a chain.
MICRO_COMPUTE_MS = 0.008


def _nodes(
    hosts: tuple[str, ...],
    *,
    tier: str = "edge",
    rates: tuple[float, ...] | None = None,
    cores: int = 4,
    queue_ms: float = 0.0,
    trusted: bool = True,
    capacity_ms: float = math.inf,
) -> tuple[NodeState, ...]:
    resolved = rates if rates is not None else (1.0,) * len(hosts)
    return tuple(
        NodeState(
            host_id=host,
            tier=tier,
            cpu_cores=cores,
            service_rate=rate,
            queue_backlog_ms=queue_ms,
            signature_valid=trusted,
            capacity_ms=capacity_ms,
        )
        for host, rate in zip(hosts, resolved, strict=True)
    )


def _links(
    hosts: tuple[str, ...], *, latency_ms: float = 0.0, bandwidth: float = 125_000.0
) -> tuple[LinkState, ...]:
    return tuple(
        LinkState(
            src=src,
            dst=dst,
            latency_ms=latency_ms,
            bandwidth_bytes_per_ms=bandwidth,
        )
        for src in hosts
        for dst in hosts
        if src != dst
    )


def micro_state() -> ContinuumState:
    """Co-located four-actor continuum: zero-latency, zero-payload links.

    Zero-latency links plus zero-byte dependencies make the transfer term
    identically zero, which is the configuration in which the *host effect* can
    be measured on its own. It is also the single-host configuration baseline data
    came from: its model priced every cross-host transfer at zero, which is why
    its placement range was 0.0025 ms rather than a transfer-dominated number.
    """
    return ContinuumState(
        generation=1,
        timestamp_ms=1_000.0,
        nodes=_nodes(MICRO_HOSTS, rates=MICRO_RATES),
        links=_links(MICRO_HOSTS),
    )


def micro_snapshot() -> TwinSnapshot:
    return build_snapshot(micro_state(), snapshot_id="snap-micro")


def micro_graph(tasks: int = 4, compute_ms: float = MICRO_COMPUTE_MS) -> TaskGraph:
    return TaskGraph.chain(
        [f"t{index}" for index in range(tasks)], compute_ms, edge_bytes=0.0
    )


def equal_rate_state(count: int = 2, *, cores: int = 4) -> ContinuumState:
    """``count`` identical actors: the fixture on which ``h = 1`` holds exactly."""
    hosts = tuple(f"edge{index}" for index in range(count))
    return ContinuumState(
        generation=1,
        timestamp_ms=1_000.0,
        nodes=_nodes(hosts, cores=cores),
        links=_links(hosts, latency_ms=1.0),
    )


def cross_tier_state(*, trusted: tuple[str, ...] | None = None) -> ContinuumState:
    """The canonical 6-host continuum: two actors per tier, h = 6.

    Rates are ``(1.0, 1.0, 2.5, 2.5, 6.0, 6.0)`` and the link prices are the canonical
    injected values (edge-edge 1 ms/1 Gbps, edge-fog 8 ms/250 Mbps, fog-cloud
    35 ms/100 Mbps); the edge-cloud pair is derived, and the same-tier fog/cloud
    pairs are declared modelling values (see the synthesiser's tables).
    """
    hosts = ("edge0", "edge1", "fog0", "fog1", "cloud0", "cloud1")
    rates = {"edge0": 1.0, "edge1": 1.0, "fog0": 2.5, "fog1": 2.5,
             "cloud0": 6.0, "cloud1": 6.0}
    tiers = {host: host.rstrip("0123456789") for host in hosts}
    latency = {
        ("edge", "edge"): 1.0,
        ("edge", "fog"): 8.0,
        ("fog", "cloud"): 35.0,
    }
    bandwidth = {
        ("edge", "edge"): 125_000.0,
        ("edge", "fog"): 31_250.0,
        ("fog", "cloud"): 12_500.0,
        ("edge", "cloud"): 12_500.0,
        ("fog", "fog"): 125_000.0,
        ("cloud", "cloud"): 125_000.0,
    }

    def pair(src: str, dst: str) -> tuple[str, str]:
        first, second = tiers[src], tiers[dst]
        if first == second:
            return (first, first)
        if (first, second) in latency:
            return (first, second)
        if (second, first) in latency:
            return (second, first)
        return ("edge", "cloud")

    allowed = set(trusted) if trusted is not None else set(hosts)
    nodes = tuple(
        NodeState(
            host_id=host,
            tier=tiers[host],
            cpu_cores=4,
            service_rate=rates[host],
            signature_valid=host in allowed,
        )
        for host in hosts
    )
    links = tuple(
        LinkState(
            src=src,
            dst=dst,
            latency_ms=latency.get(pair(src, dst), 43.0),
            bandwidth_bytes_per_ms=bandwidth[pair(src, dst)],
        )
        for src in hosts
        for dst in hosts
        if src != dst
    )
    return ContinuumState(
        generation=1, timestamp_ms=1_000.0, nodes=nodes, links=links
    )


def physical_spec(**overrides) -> ControlSpec:
    payload = dict(
        spec_id="spec-physical",
        weights_physical={"response": 1.0},
        time_scale_ms=1_000.0,
    )
    payload.update(overrides)
    return ControlSpec(**payload)


# ---------------------------------------------------------------------------
# 1. the by-construction claim: kappa = 0 and rho = 1.0 for a pure-physical spec
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("tasks", [4, 8])
def test_pure_physical_spec_is_by_construction_aligned(shape, tasks):
    """``kappa = 0`` and ``rho = 1.0`` on *any* graph: the D2 audit passes.

    ``kappa = 0`` is structural: with no shaping weights ``C_shape`` is
    identically 0, so its spread is 0 whatever the placements do. ``rho = 1.0``
    is the sign convention: ``C_phys`` is an increasing function of ``J`` and the
    reward is ``B - C_phys``, so ``sgn(dR) = -sgn(dJ)`` on every comparable pair.
    A test that only showed this for one shape would not distinguish the
    convention from an artefact of the fixture, hence the parametrisation.
    """
    point = build_workload(
        shape=shape,
        tasks=tasks,
        actors_per_tier=1,
        heterogeneity=2.0,
        transfer_bytes=64.0,
        compute_ms=1.0,
    )
    snapshot = build_snapshot(point.state, snapshot_id="snap-by-construction")
    report = certify(
        point.graph,
        snapshot,
        physical_spec(),
        sigma_ep_ms=0.05,
        n_samples=8,
    )
    assert report.kappa == 0.0
    assert report.rho == 1.0
    assert report.detail["objective"]["kappa_unbounded"] is False
    assert report.detail["objective"]["comparable_pairs"] > 0
    assert report.detail["objective"]["concordant_pairs"] == (
        report.detail["objective"]["comparable_pairs"]
    )
    # D2 passes, so a failure (if any) must come from D1 or the shield.
    assert not any("kappa" in failure for failure in report.failures)
    assert not any("rho" in failure for failure in report.failures)


# ---------------------------------------------------------------------------
# 2. the audit reacts: kappa rises and rho falls, with hand-computed values
# ---------------------------------------------------------------------------


def _metric(
    makespan: float, imbalance: float, overload: float
) -> PlacementMetrics:
    """A synthetic placement row, so the reward arithmetic is fully explicit."""
    return PlacementMetrics(
        placement={"t0": "h0"},
        makespan_ms=makespan,
        processing_ms=makespan,
        network_ms=0.0,
        load_imbalance=imbalance,
        overload_ratio=overload,
    )


def test_kappa_and_rho_match_hand_computed_values():
    """Three placements, two rewards, all four numbers computed on paper.

    ``C_phys = log1p(J/1000)`` with ``J = 10, 20, 30`` and a deliberately
    *inverted* shaping term (the fastest placement carries the largest
    imbalance), so the reward stops ranking placements the way the objective
    does:

    * physical only: ``spread(C_shape) = 0`` so ``kappa = 0``; every pair is
      concordant, so ``rho = 6/6 = 1``.
    * with ``imbalance = 1.0, overload = 0.5``:
      ``C_shape = 2.5, 0.0, 1.0`` and ``spread(C_phys) = log(31/11)``, hence
      ``kappa = 2.5 / log(31/11) = 2.412...``; the reward differences flip sign
      on four of the six ordered pairs, so ``rho = 2/6``.
    """
    rows = (
        _metric(10.0, imbalance=2.0, overload=1.0),
        _metric(20.0, imbalance=0.0, overload=0.0),
        _metric(30.0, imbalance=1.0, overload=0.0),
    )
    pure = certify_objective(physical_spec(time_scale_ms=1.0), rows)
    assert pure.kappa == 0.0
    assert pure.rho == 1.0
    assert pure.comparable == 6
    assert pure.concordant == 6
    assert pure.discordant == 0
    assert pure.considered == 6

    shaped_spec = physical_spec(
        time_scale_ms=1.0,
        weights_shaping={"imbalance": 1.0, "overload": 0.5},
    )
    shaped = certify_objective(shaped_spec, rows)
    expected_kappa = 2.5 / math.log(31.0 / 11.0)
    assert shaped.spread_physical == pytest.approx(math.log(31.0 / 11.0), rel=1e-12)
    assert shaped.spread_shaping == pytest.approx(2.5, rel=1e-12)
    assert shaped.kappa == pytest.approx(expected_kappa, rel=1e-12)
    assert shaped.kappa > pure.kappa
    assert shaped.comparable == 6
    assert shaped.concordant == 2
    assert shaped.discordant == 4
    assert shaped.rho == pytest.approx(2.0 / 6.0, rel=1e-12)
    assert shaped.rho < pure.rho
    # The tie accounting partitions the ordered-pair set cleanly:
    # considered == comparable + tied_objective (reward ties on distinct J are
    # counted inside comparable as non-concordant).
    assert shaped.considered == shaped.comparable + shaped.tied_objective
    assert shaped.tied_objective == 0
    assert shaped.tied_reward == 0
    assert shaped.to_dict()["literal_rho_ties_as_disagreements"] == pytest.approx(
        shaped.rho, rel=1e-12
    )
    # E2 reads the decomposition from the same record without re-evaluating.
    assert shaped.costs[1][2] == pytest.approx(0.0, abs=1e-12)
    assert shaped.shaping_share > 0.0
    assert shaped.mean_shaping == pytest.approx((2.5 + 0.0 + 1.0) / 3.0, rel=1e-12)


def test_shaping_weights_change_the_verdict_of_a_real_certificate():
    """The same workload is certified clean and then rejected by shaping terms."""
    point = build_workload(
        shape="independent",
        tasks=4,
        actors_per_tier=1,
        heterogeneity=2.0,
        transfer_bytes=0.0,
        compute_ms=100.0,
    )
    snapshot = build_snapshot(point.state, snapshot_id="snap-shaping")
    clean = certify(
        point.graph, snapshot, physical_spec(), sigma_ep_ms=0.5, n_samples=8
    )
    shaped = certify(
        point.graph,
        snapshot,
        physical_spec(weights_shaping={"imbalance": 50.0}),
        sigma_ep_ms=0.5,
        n_samples=8,
    )
    assert clean.kappa == 0.0 and clean.rho == 1.0
    assert shaped.kappa > 1.0
    assert shaped.passed is False
    assert any("shaping dominance" in failure for failure in shaped.failures)


# ---------------------------------------------------------------------------
# 3. the twin's contention fix reaches the certificate
# ---------------------------------------------------------------------------


def test_independent_dag_range_is_zero_without_contention():
    """Single-host flat-rate degeneracy, reproduced exactly as a negative control.

    ``independent-T8`` at ``h = 1``: with the contention term disabled every
    placement has the same makespan, so ``Delta == 0`` under **both** model
    forms (the additive form also has nothing to attach: ``r_j == 1`` for every
    host). This is the 72-point degeneracy the E3 grid was built on, and the
    certificate must still be able to see it.
    """
    graph = TaskGraph.independent([f"t{index}" for index in range(8)], 10.0)
    # Two actors rather than four keeps the space at 2**8 = 256 placements while
    # keeping T = 8; the degeneracy is a property of the graph
    # and the rate vector, not of the actor count.
    state = equal_rate_state(2)
    snapshot = build_snapshot(state, snapshot_id="snap-degenerate")
    report = certify(
        graph,
        snapshot,
        physical_spec(),
        sigma_ep_ms=0.5,
        n_samples=8,
        params=ModelParams(contention_enabled=False),
    )
    assert report.delta_lower_ms == 0.0
    assert report.delta_upper_ms == 0.0
    assert report.detail["delta"]["multiplicative_rate_ms"] == 0.0
    assert report.detail["delta"]["additive_overhead_ms"] == 0.0
    assert report.separable is False
    assert report.detail["separation"] == "none"
    assert any("below the detection floor" in f for f in report.failures)


def test_independent_dag_range_is_positive_with_contention():
    """The same fixture with contention enabled: ``Delta > 0`` under both forms.

    This is the gate that proves the twin fix reaches the certificate rather than
    stopping at the twin: the only difference from the test above is
    ``contention_enabled``, and it is the difference between ``Delta == 0`` and a
    strictly positive range.
    """
    graph = TaskGraph.independent([f"t{index}" for index in range(8)], 10.0)
    state = equal_rate_state(2)
    snapshot = build_snapshot(state, snapshot_id="snap-contended")
    report = certify(
        graph, snapshot, physical_spec(), sigma_ep_ms=0.5, n_samples=8
    )
    assert report.delta_lower_ms > 0.0
    assert report.delta_upper_ms > 0.0
    assert report.detail["delta"]["multiplicative_rate_ms"] > 0.0
    # With every rate equal there is no additive host effect, so the additive
    # form's range is exactly the contention range too.
    assert report.detail["delta"]["additive_overhead_ms"] > 0.0
    assert report.detail["delta"]["rate_heterogeneity"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 4. the two model forms: the published 0.0025 ms vs 0.29 ms
# ---------------------------------------------------------------------------


def test_two_forms_reproduce_the_published_micro_ranges():
    """``Delta`` is 0.0025 ms under one form and 0.28 ms under the other.

    Multiplicative rates scale only the 8 us task compute ("Delta = 4 x 8 us x
    0.0766 = 0.0025 ms"), whereas additive host offsets scale the per-task
    dispatch overhead ("4 x 0.073 ~ 0.29 ms"). Both are computed from the twin's
    constants over the same placement set and reported as the interval
    ``[0.00246, 0.277]`` ms.
    """
    report = certify(
        micro_graph(),
        micro_snapshot(),
        physical_spec(),
        sigma_ep_ms=0.1,
        n_samples=8,
        alternative_form="additive",
    )
    detail = report.detail["delta"]
    assert detail["multiplicative_rate_ms"] == pytest.approx(
        0.002459097257919929, rel=1e-9
    )
    assert detail["additive_overhead_ms"] == pytest.approx(
        0.27713293650793647, rel=1e-9
    )
    assert report.delta_lower_ms == detail["multiplicative_rate_ms"]
    assert report.delta_upper_ms == detail["additive_overhead_ms"]
    assert report.delta_basis == "bounded"
    assert detail["lower_basis"] == "model_multiplicative_rate"
    assert detail["upper_basis"] == "model_additive_overhead"
    # The two model forms differ by more than two orders of magnitude on micro-tasks.
    assert detail["interval_width_ratio"] > 100.0
    expected_per_task = DISPATCH_MS * (max(MICRO_RATES) / min(MICRO_RATES) - 1.0)
    assert detail["per_task_host_spread_ms"] == pytest.approx(
        expected_per_task, rel=1e-12
    )
    # Times four tasks on the chain this is the additive form's whole range, and
    # it is the same order as the trace-fitted 0.0733 ms/task -- which is why the
    # two published numbers are one number seen two ways.
    assert detail["additive_overhead_ms"] == pytest.approx(
        4.0 * expected_per_task, rel=1e-12
    )
    assert 0.05 < detail["per_task_host_spread_ms"] < 0.08


def test_two_forms_agree_when_compute_matches_the_dispatch_scale():
    """The forms coincide exactly at ``c = delta_disp * max(mu)``.

    Both forms charge a per-task cost ``K / mu_j`` -- ``K = c`` for the
    multiplicative form, ``K = delta_disp * max(mu)`` for the additive one -- so
    their ranges are equal exactly when those coefficients are, i.e. at
    ``c = delta_disp * max(mu)``. Verify that boundary rather than asserting a
    vague "they behave the same at large compute": the whole point is *where*
    the ambiguity lives.
    """
    rates = (0.8, 0.9, 1.0, 1.1)
    hosts = tuple(f"edge{index}" for index in range(4))
    state = ContinuumState(
        generation=1,
        timestamp_ms=1_000.0,
        nodes=_nodes(hosts, rates=rates),
        links=_links(hosts),
    )
    snapshot = build_snapshot(state, snapshot_id="snap-crossover")
    crossover_ms = DISPATCH_MS * max(rates)
    graph = TaskGraph.chain(
        [f"t{index}" for index in range(4)], crossover_ms, edge_bytes=0.0
    )
    report = certify(
        graph,
        snapshot,
        physical_spec(),
        sigma_ep_ms=1.0,
        n_samples=8,
        alternative_form="additive",
    )
    detail = report.detail["delta"]
    assert detail["multiplicative_rate_ms"] > 0.0
    assert detail["additive_overhead_ms"] == pytest.approx(
        detail["multiplicative_rate_ms"], rel=1e-12
    )
    assert detail["interval_width_ratio"] == pytest.approx(1.0, rel=1e-12)


def host_effect_state() -> ContinuumState:
    """Three co-located actors whose rates span ``h = 2`` geometrically.

    ``mu = (2**-0.5, 1, 2**0.5)`` and every link costs exactly zero, so the only
    placement-dependent quantities are the host effect under test and the
    contention term. Isolating them is what lets the two model forms be compared
    without a transfer term that is shared by both and would mask the difference.
    """
    hosts = ("edge0", "edge1", "edge2")
    return ContinuumState(
        generation=1,
        timestamp_ms=1_000.0,
        nodes=_nodes(hosts, rates=(2**-0.5, 1.0, 2**0.5)),
        links=_links(hosts),
    )


@pytest.mark.parametrize(
    "compute_ms, expected_lower_basis",
    [
        (1.0, "model_multiplicative_rate"),
        (10.0, "model_additive_overhead"),
        (100.0, "model_additive_overhead"),
    ],
)
def test_compute_dominant_workloads_give_the_same_verdict_under_both_forms(
    compute_ms, expected_lower_basis
):
    """Above the dispatch scale the *verdict* stops depending on the form.

    The two ranges are not numerically equal there -- and cannot be, as the
    crossover test shows -- but both clear the detection floor by more than an
    order of magnitude, so ``separable`` holds under either form and the interval
    stops straddling the threshold. The bound ordering also flips at the
    crossover ``c = delta_disp * max(mu) = 1.25 ms``: below it the additive form
    predicts the larger range, above it the multiplicative form does. Both facts
    are asserted, because "compute size separates the models" is only true as a
    statement about the *verdict*, not about the numbers.
    """
    snapshot = build_snapshot(host_effect_state(), snapshot_id="snap-compute")
    graph = TaskGraph.chain(
        [f"t{index}" for index in range(4)], compute_ms, edge_bytes=0.0
    )
    report = certify(
        graph,
        snapshot,
        physical_spec(),
        sigma_ep_ms=0.05,
        n_samples=8,
        alternative_form="additive",
    )
    detail = report.detail["delta"]
    assert min(
        detail["multiplicative_rate_ms"], detail["additive_overhead_ms"]
    ) > 10.0 * report.mdd_ms
    assert detail["lower_basis"] == expected_lower_basis
    assert report.separable is True
    assert report.detail["separation"] == "separable"


def test_equal_service_rates_collapse_the_interval():
    """``h = 1`` means no host heterogeneity to attribute, so the forms agree.

    With every rate equal, the multiplicative form divides the service time by 1
    and the additive form's host factor is 1, so the two recurrences are the same
    arithmetic: the interval collapses to a point and the ambiguity disappears.
    The range is then whatever the transfer and contention terms produce, which is
    the regime the deployed micro-DAG is in.
    """
    for compute_ms in (COMPUTE_MS[0], COMPUTE_MS[-1]):
        point = build_workload(
            shape="serial",
            tasks=4,
            actors_per_tier=1,
            heterogeneity=1.0,
            transfer_bytes=64.0,
            compute_ms=compute_ms,
        )
        report = certify(
            point.graph,
            build_snapshot(point.state, snapshot_id="snap-h1"),
            physical_spec(),
            sigma_ep_ms=0.1,
            n_samples=8,
        )
        detail = report.detail["delta"]
        assert detail["interval_width_ratio"] == pytest.approx(1.0, rel=1e-12)
        assert detail["per_task_host_spread_ms"] == 0.0
        assert report.delta_upper_ms > 0.0
    heterogeneous = build_workload(
        shape="serial",
        tasks=4,
        actors_per_tier=1,
        heterogeneity=2.0,
        transfer_bytes=0.0,
        compute_ms=COMPUTE_MS[0],
    )
    report = certify(
        heterogeneous.graph,
        build_snapshot(heterogeneous.state, snapshot_id="snap-h2"),
        physical_spec(),
        sigma_ep_ms=0.1,
        n_samples=8,
    )
    assert report.detail["delta"]["interval_width_ratio"] > 1.0


# ---------------------------------------------------------------------------
# 5. separability: the interval that straddles the floor says "undetermined"
# ---------------------------------------------------------------------------


def test_interval_straddling_the_floor_is_not_separable_and_says_undetermined():
    """``delta_lower < mdd < delta_upper`` must not pass, and must explain why.

    ``sigma_ep = 0.1 ms`` puts the floor at 0.1401 ms, between the two bounds of
    the micro workload under the legacy additive form. ``separable`` uses the
    lower bound by contract, so the verdict is a failure -- but the failure has
    to name the ambiguity rather than report "no headroom", because the upper
    bound says the opposite.
    """
    report = certify(
        micro_graph(),
        micro_snapshot(),
        physical_spec(),
        sigma_ep_ms=0.1,
        n_samples=8,
        alternative_form="additive",
    )
    assert report.delta_lower_ms < report.mdd_ms < report.delta_upper_ms
    assert report.separable is False
    # A certificate whose lower bound does not clear the floor must not pass when
    # D1 is required -- that is the whole point of reporting an interval.
    assert not report.passed
    assert any("undetermined" in failure for failure in report.failures)
    assert report.detail["separation"] == "undetermined"
    undetermined = [
        failure
        for failure in report.failures
        if "separability is undetermined" in failure
    ]
    assert len(undetermined) == 1
    message = undetermined[0]
    assert "model_multiplicative_rate" in message
    assert "model_additive_overhead" in message
    assert "compute sweep" in message
    assert "lies entirely below" not in message


def test_micro_workload_is_certified_at_a_tight_enough_floor():
    """With a small enough ``sigma_ep`` the same workload certifies cleanly."""
    report = certify(
        micro_graph(),
        micro_snapshot(),
        physical_spec(),
        sigma_ep_ms=0.001,
        n_samples=8,
        alternative_form="additive",
    )
    assert report.mdd_ms == pytest.approx(0.0014007926090564842, rel=1e-9)
    assert report.separable is True
    assert report.detail["separation"] == "separable"
    assert report.passed is True
    assert report.failures == ()
    # The certificate must be acceptable to the verifier loop's own policy, or
    # the loop would silently reject it while the report says "passed".
    assert CertificatePolicy().violations(report) == []


# ---------------------------------------------------------------------------
# 6. MDD arithmetic
# ---------------------------------------------------------------------------


def test_mdd_matches_the_hand_computed_bonferroni_value():
    """``(z_{1-a/2m} + z_{1-b}) * sigma * sqrt(2/n_s)``, checked by hand."""
    from statistics import NormalDist

    normal = NormalDist()
    sigma = 2.0
    n_samples = 8
    expected_z = (normal.inv_cdf(1.0 - 0.05 / 2.0) + normal.inv_cdf(0.8)) * (
        sigma * math.sqrt(2.0 / n_samples)
    )
    value, detail = bonferroni_z_mdd(
        sigma_ms=sigma, n_samples=n_samples, policies=2
    )
    assert value == pytest.approx(expected_z, rel=1e-15)
    assert detail["comparisons"] == 1.0
    report = minimum_detectable_difference(sigma_ep_ms=sigma, n_samples=8)
    assert report.mdd_ms == pytest.approx(2.80158521811, rel=1e-10)
    assert report.statistic == "both"
    assert report.decides == "bonferroni_z"
    # The studentized-range form is strictly larger at finite degrees of freedom:
    # q(0.95; 2, 14) > sqrt(2) * z_{0.975}, and both carry the same power term.
    assert report.studentized_range_ms > report.mdd_ms
    assert report.degrees_of_freedom == 14


def test_mdd_falls_as_samples_per_placement_rise():
    values = [
        minimum_detectable_difference(sigma_ep_ms=1.0, n_samples=n).mdd_ms
        for n in (2, 4, 8, 16, 64, 256)
    ]
    assert values == sorted(values, reverse=True)
    assert values[0] > values[-1]
    # The two forms move together, so reporting both cannot hide a trend.
    range_values = [
        minimum_detectable_difference(
            sigma_ep_ms=1.0, n_samples=n
        ).studentized_range_ms
        for n in (2, 4, 8, 16, 64, 256)
    ]
    assert range_values == sorted(range_values, reverse=True)


def test_mdd_grows_with_sigma_and_policies():
    base = minimum_detectable_difference(sigma_ep_ms=1.0, n_samples=8)
    wider = minimum_detectable_difference(sigma_ep_ms=2.0, n_samples=8)
    assert wider.mdd_ms == pytest.approx(2.0 * base.mdd_ms, rel=1e-12)
    more = minimum_detectable_difference(
        sigma_ep_ms=1.0, n_samples=8, policies=5
    )
    assert more.mdd_ms > base.mdd_ms
    assert more.comparisons == 10
    assert more.studentized_range_ms > more.mdd_ms


def test_sigma_seed_is_recorded_as_absent_rather_than_assumed_measured():
    absent = minimum_detectable_difference(sigma_ep_ms=1.0, n_samples=8)
    assert absent.sigma_seed_source == "absent"
    assert absent.optimistic_sigma_seed is True
    supplied = minimum_detectable_difference(
        sigma_ep_ms=1.0, n_samples=8, sigma_seed_ms=1.0
    )
    assert supplied.sigma_seed_source == "pilot"
    assert supplied.optimistic_sigma_seed is False
    assert supplied.sigma_ms == pytest.approx(math.sqrt(2.0), rel=1e-15)
    assert supplied.mdd_ms > absent.mdd_ms


def test_studentized_range_quantile_matches_published_table_values():
    """Validate the quadrature against three-decimal published values.

    The 3-decimal table is the resolution published by Harter (1960) and
    reproduced in every standard text; agreement to 5e-4 relative is therefore
    the table's rounding limit, not this implementation's accuracy (halving the
    probability grid moves the answer by ~1e-4). The ``df = inf`` case at ``k = 2``
    is analytic: ``q = sqrt(2) * z_{1-alpha/2}``.
    """
    from statistics import NormalDist

    normal = NormalDist()
    exact = math.sqrt(2.0) * normal.inv_cdf(0.975)
    assert exact == pytest.approx(2.771808, abs=1e-6)
    assert studentized_range_quantile(0.95, 2, math.inf) == pytest.approx(
        exact, rel=1e-4
    )
    table = {
        (3, math.inf): 3.314,
        (4, math.inf): 3.633,
        (2, 10): 3.151,
        (3, 10): 3.877,
        (4, 20): 3.958,
    }
    for (groups, degrees), published in table.items():
        got = studentized_range_quantile(0.95, groups, degrees)
        assert got == pytest.approx(published, rel=5e-4), (
            f"q(0.95; k={groups}, df={degrees}) = {got!r}, table {published}"
        )
    # Monotone in both arguments, which is what makes the two reported MDD
    # statistics a consistent pair rather than two unrelated numbers.
    assert studentized_range_quantile(0.95, 5, 20) > studentized_range_quantile(
        0.95, 4, 20
    )
    assert studentized_range_quantile(0.95, 4, 10) > studentized_range_quantile(
        0.95, 4, 1000
    )
    assert studentized_range_cdf(0.0, 4, 10) == 0.0
    with pytest.raises(CertificationError):
        studentized_range_quantile(0.95, 1, 10)
    with pytest.raises(CertificationError):
        studentized_range_mdd(sigma_ms=1.0, n_samples=1, policies=2)


def test_mdd_rejects_a_design_with_no_within_cell_variance():
    with pytest.raises(CertificationError, match="n_samples must be >= 2"):
        minimum_detectable_difference(sigma_ep_ms=1.0, n_samples=1)
    with pytest.raises(CertificationError, match="policies"):
        minimum_detectable_difference(sigma_ep_ms=1.0, n_samples=8, policies=1)
    with pytest.raises(CertificationError, match="sigma_ep_ms"):
        minimum_detectable_difference(sigma_ep_ms=-1.0, n_samples=8)


# ---------------------------------------------------------------------------
# 7. Y_shield
# ---------------------------------------------------------------------------


def test_shield_yield_is_one_when_capacity_is_ample():
    point = build_workload(
        shape="serial",
        tasks=4,
        actors_per_tier=2,
        heterogeneity=2.0,
        transfer_bytes=0.0,
        compute_ms=0.1,
    )
    report = certify(
        point.graph,
        build_snapshot(point.state, snapshot_id="snap-ample"),
        physical_spec(),
        sigma_ep_ms=0.01,
        n_samples=8,
        shield_yield_rule="capacity",
    )
    assert report.shield_yield == 1.0
    assert report.detail["shield"]["strict_misses"] == []
    assert report.detail["shield"]["fallback_applied"] is False


def test_shield_yield_falls_below_one_when_the_bound_cannot_be_met():
    """A capacity budget too small for the request must bind at every step.

    With ``capacity_ms = 1.0`` on every actor and 4 tasks of 1 ms of work, each
    task alone already consumes a whole actor's budget, so the projected
    utilisation is at least 1.0 > ``epsilon_load = 0.05`` on every host at every
    step and the yield is 0.0. The failure must then blame the bound, not the
    policy.
    """
    hosts = ("edge0", "edge1")
    state = ContinuumState(
        generation=1,
        timestamp_ms=1_000.0,
        nodes=_nodes(hosts, capacity_ms=1.0),
        links=_links(hosts, latency_ms=1.0),
    )
    graph = TaskGraph.chain([f"t{index}" for index in range(4)], 1.0)
    spec = physical_spec(epsilon_load=0.05)
    report = certify(
        graph, build_snapshot(state, snapshot_id="snap-tight"), spec,
        sigma_ep_ms=0.01,
        n_samples=8,
        shield_yield_rule="capacity",
        shield_yield_min=0.95,
    )
    assert report.shield_yield == 0.0
    assert len(report.detail["shield"]["strict_misses"]) == 4
    assert report.detail["shield"]["load_normalisation"] == "capacity_fraction"
    assert any(
        "strict capacity bound" in failure for failure in report.failures
    )
    shield = shield_feasibility(graph, build_snapshot(state), spec)
    # The least-loaded candidate carries the task's own 1 ms of service on a
    # 1 ms budget: a utilisation of exactly 1.0.
    assert min(shield.load_min_per_step) == pytest.approx(1.0, rel=1e-12)


def test_shield_reports_which_load_normalisation_it_used():
    """``epsilon_load`` means two different things without a declared budget.

    The blueprint's ``L_j = (q_j + demand) / mu_j`` is a service time, so a ratio
    threshold is only a capacity fraction when the demands are capacity
    fractions. Declaring ``capacity_ms`` turns it into a real utilisation.
    ``load_normalisation`` records which one every certificate used.
    """
    graph = TaskGraph.chain([f"t{index}" for index in range(2)], 10.0)
    bare = ContinuumState(
        generation=1, timestamp_ms=1_000.0, nodes=_nodes(("edge0",)),
    )
    budgeted = ContinuumState(
        generation=1,
        timestamp_ms=1_000.0,
        nodes=_nodes(("edge0",), capacity_ms=1_000.0),
    )
    bare_shield = shield_feasibility(graph, build_snapshot(bare), physical_spec())
    budgeted_shield = shield_feasibility(
        graph, build_snapshot(budgeted), physical_spec()
    )
    assert bare_shield.load_normalisation == "service_ms_per_unit_rate"
    assert bare_shield.load_min_per_step[0] == pytest.approx(10.0, rel=1e-12)
    assert budgeted_shield.load_normalisation == "capacity_fraction"
    assert budgeted_shield.load_min_per_step[0] == pytest.approx(0.01, rel=1e-12)
    mixed = ContinuumState(
        generation=1,
        timestamp_ms=1_000.0,
        nodes=(
            _nodes(("edge0",), capacity_ms=1_000.0)[0],
            _nodes(("edge1",))[0],
        ),
    )
    with pytest.raises(CertificationError, match="capacity_ms"):
        shield_feasibility(graph, build_snapshot(mixed), physical_spec())


def test_imbalance_reading_is_reported_and_never_silently_substituted():
    """The CoV reading is structurally unsatisfiable at the first placement.

    ``C_load`` of a vector with one non-zero entry out of ``N`` is
    ``sqrt(N-1)``: 1.41 for three actors, 1.73 for four, 2.24 for six.
    ``epsilon_load`` is a ratio in ``[0, 1]``, so the strict set under *that*
    criterion is empty at ``k = 1`` for every policy and every workload with at
    least two actors.
    That is the naive "bound on 1.5%-9.4% of steps" failure mode, and this test
    pins it as a property of the criterion while showing that the reported
    ``Y_shield`` is the capacity reading, not this one.
    """
    point = build_workload(
        shape="serial",
        tasks=4,
        actors_per_tier=1,
        heterogeneity=2.0,
        transfer_bytes=0.0,
        compute_ms=0.1,
    )
    shield = shield_feasibility(
        point.graph, build_snapshot(point.state), physical_spec()
    )
    assert shield.steps == 4
    assert shield.yield_fraction == 1.0
    assert shield.imbalance_yield_fraction < 1.0
    assert shield.imbalance_strict_misses[0] == 1
    # Three actors: C_load of a vector with one non-zero entry is sqrt(3 - 1).
    assert shield.c_load_min_per_step[0] == pytest.approx(
        math.sqrt(2.0), rel=1e-9
    )
    payload = shield.to_dict()
    assert payload["imbalance_rule"].startswith("imbalance rule")
    assert "sqrt(N-1)" in payload["imbalance_rule"]
    assert payload["fallback_applied"] is False


# ---------------------------------------------------------------------------
# 8. the gate
# ---------------------------------------------------------------------------


def gate_spec() -> ControlSpec:
    return ControlSpec(
        spec_id="spec-gate",
        weights_physical={"response": 1.0},
        epsilon_sec=0.25,
        iteration=7,
    )


MICRO_GATE_GRAPH = TaskGraph.chain(
    [f"t{index}" for index in range(4)], MICRO_COMPUTE_MS, edge_bytes=65_536.0
)
HEAVY_GATE_GRAPH = TaskGraph.independent(
    [f"t{index}" for index in range(8)], 100.0
)


def test_gate_routes_the_micro_dag_to_the_fused_fast_path():
    snapshot = build_snapshot(cross_tier_state(), snapshot_id="snap-gate-micro")
    gate = PramanaGate()
    action = gate.decide(
        MICRO_GATE_GRAPH, snapshot, spec=gate_spec(), mdd_online_ms=0.5
    )
    assert action.mode == RoutingMode.FUSED_FAST_PATH
    assert action.security_verdict == SecurityVerdict.ALLOW
    assert action.policy_version == 7
    assert len(action.placement.hosts_used()) == 1
    decision = action.gate_decision
    # Fused mode charges one dispatch for the whole DAG, which is the saving.
    assert decision["fused_ms"] == pytest.approx(0.8901, rel=1e-3)
    assert decision["best_local_ms"] > decision["fused_ms"]
    assert decision["dispatch_saving_ms"] == pytest.approx(
        DISPATCH_MS * 3.0, rel=1e-12
    )
    # Two dispatch modes per verified actor, plus the four distributed
    # constructions: round-robin, load-greedy, the capacity-aware placement over
    # the fastest actors, and the chain-balancing fork-join placement.
    assert decision["evaluations"] == 2 * 6 + 4
    # The decision is provably the twin's: re-evaluate the returned placement.
    if action.mode == RoutingMode.FUSED_FAST_PATH:
        recomputed = evaluate_placement_ms(
            MICRO_GATE_GRAPH,
            dict(action.placement.assignment),
            snapshot,
            dispatch_mode="fused",
        )
        assert recomputed == pytest.approx(decision["fused_ms"], rel=1e-12)


def test_gate_routes_a_compute_heavy_dag_to_the_shielded_drl_path():
    snapshot = build_snapshot(cross_tier_state(), snapshot_id="snap-gate-heavy")
    gate = PramanaGate()
    action = gate.decide(
        HEAVY_GATE_GRAPH, snapshot, spec=gate_spec(), mdd_online_ms=0.5
    )
    assert action.mode == RoutingMode.TWIN_SHIELDED_DRL
    assert action.gate_decision["delta_hat_ms"] > action.gate_decision[
        "mdd_online_ms"
    ]
    assert action.gate_decision["fused_ms"] > action.gate_decision[
        "best_physical_ms"
    ]
    # The returned reference placement is the one whose makespan was reported.
    recomputed = evaluate_placement_ms(
        HEAVY_GATE_GRAPH, dict(action.placement.assignment), snapshot
    )
    assert recomputed == pytest.approx(
        action.gate_decision["best_greedy_ms"], rel=1e-12
    )


def test_gate_latency_is_measured_and_inside_its_budget():
    """Measure the router and record the number instead of asserting a claim.

    The blueprint claims ``< 1 ms``. That is not asserted here because it depends
    on the machine; what is asserted is a generous 5 ms ceiling plus that the
    number is *reported* in ``gate_decision["elapsed_ms"]`` for every decision,
    and the measured mean is printed so the artefact carries it.
    """
    snapshot = build_snapshot(cross_tier_state(), snapshot_id="snap-gate-timing")
    gate = PramanaGate()
    for graph, label in ((MICRO_GATE_GRAPH, "micro"), (HEAVY_GATE_GRAPH, "heavy")):
        samples = []
        for _ in range(50):
            started = time.perf_counter()
            action = gate.decide(
                graph, snapshot, spec=gate_spec(), mdd_online_ms=0.5
            )
            samples.append((time.perf_counter() - started) * 1000.0)
            assert action.gate_decision["elapsed_ms"] > 0.0
        mean_ms = sum(samples) / len(samples)
        worst_ms = max(samples)
        print(
            f"\nPramanaGate {label}: mean {mean_ms:.3f} ms, "
            f"max {worst_ms:.3f} ms over {len(samples)} decisions "
            f"(reported elapsed {action.gate_decision['elapsed_ms']:.3f} ms)"
        )
        assert mean_ms < 5.0, f"{label} mean {mean_ms:.3f} ms exceeds 5 ms"
        assert worst_ms < 25.0


def test_gate_refuses_to_place_when_no_actor_is_trusted():
    state = cross_tier_state(trusted=())
    snapshot = build_snapshot(state, snapshot_id="snap-gate-untrusted")
    gate = PramanaGate()
    with pytest.raises(NoTrustedActorError) as caught:
        gate.decide(
            MICRO_GATE_GRAPH, snapshot, spec=gate_spec(), mdd_online_ms=0.5
        )
    assert caught.value.security_verdict == SecurityVerdict.DENY_NO_ACTOR
    assert isinstance(caught.value, GateError)


def test_gate_never_places_on_an_untrusted_host():
    """Two trusted actors out of six: every decision stays inside them.

    Both routing modes are exercised, and the returned placement -- not just the
    reported cost -- is checked against the verified set.
    """
    trusted = ("edge0", "fog0")
    snapshot = build_snapshot(
        cross_tier_state(trusted=trusted), snapshot_id="snap-gate-partial"
    )
    gate = PramanaGate()
    for graph in (MICRO_GATE_GRAPH, HEAVY_GATE_GRAPH):
        action = gate.decide(
            graph, snapshot, spec=gate_spec(), mdd_online_ms=0.5
        )
        assert set(action.placement.hosts_used()) <= set(trusted)
    with pytest.raises(GateError, match="not security-verified"):
        gate.decide(
            MICRO_GATE_GRAPH,
            snapshot,
            spec=gate_spec(),
            mdd_online_ms=0.5,
            fused_host="cloud0",
        )


def test_gate_decision_record_has_the_documented_keys():
    """Every decision carries the numbers the claim is audited against.

    ``GATE_DECISION_KEYS`` is the contract between the router and the E1
    harness; a decision that silently dropped ``elapsed_ms`` or ``delta_hat_ms``
    would make the paper's routing claim unverifiable from the artefacts.
    """
    from fogbus6_core.pramana.online_gate import GATE_DECISION_KEYS

    snapshot = build_snapshot(cross_tier_state(), snapshot_id="snap-keys")
    action = PramanaGate().decide(
        MICRO_GATE_GRAPH, snapshot, spec=gate_spec(), mdd_online_ms=0.5
    )
    assert set(action.gate_decision) == set(GATE_DECISION_KEYS)
    for key, value in action.gate_decision.items():
        assert isinstance(value, float), f"{key} is {type(value).__name__}"
    assert action.gate_decision["mdd_online_ms"] == 0.5


def test_gate_pin_forces_a_specific_fused_host():
    """A pinned ``fused_host`` is honoured when legal and rejected when not."""
    snapshot = build_snapshot(cross_tier_state(), snapshot_id="snap-pin")
    gate = PramanaGate()
    action = gate.decide(
        MICRO_GATE_GRAPH,
        snapshot,
        spec=gate_spec(),
        mdd_online_ms=0.5,
        fused_host="fog0",
    )
    assert action.placement.hosts_used() == ("fog0",)
    assert action.gate_decision["fused_ms"] == pytest.approx(
        evaluate_placement_ms(
            MICRO_GATE_GRAPH,
            {"t0": "fog0", "t1": "fog0", "t2": "fog0", "t3": "fog0"},
            snapshot,
            dispatch_mode="fused",
        ),
        rel=1e-12,
    )


def test_gate_routes_on_the_mdd_threshold_when_fused_is_not_cheaper():
    """The first arm of the rule is the threshold, and it is independent.

    On a workload where the fused single-host cost is *worse* than the best
    distributed placement, the routing decision is decided only by
    ``Delta_hat < MDD_online``; moving the threshold across ``Delta_hat`` must
    flip the mode. This pins the OR in Section 4.2's rule rather than just the
    fused-cost comparison.
    """
    snapshot = build_snapshot(cross_tier_state(), snapshot_id="snap-threshold")
    gate = PramanaGate()
    action = gate.decide(
        HEAVY_GATE_GRAPH, snapshot, spec=gate_spec(), mdd_online_ms=0.5
    )
    assert action.mode == RoutingMode.TWIN_SHIELDED_DRL
    delta_hat = action.gate_decision["delta_hat_ms"]
    assert action.gate_decision["fused_ms"] > action.gate_decision[
        "best_physical_ms"
    ]
    flipped = gate.decide(
        HEAVY_GATE_GRAPH,
        snapshot,
        spec=gate_spec(),
        mdd_online_ms=delta_hat * 1.01,
    )
    assert flipped.mode == RoutingMode.FUSED_FAST_PATH


def test_gate_rejects_an_untrusted_fused_pin_and_bad_inputs():
    snapshot = build_snapshot(cross_tier_state(), snapshot_id="snap-gate-errors")
    gate = PramanaGate()
    for bad_mdd in (-1.0, math.nan, "0.5"):
        with pytest.raises(GateError):
            gate.decide(
                MICRO_GATE_GRAPH,
                snapshot,
                spec=gate_spec(),
                mdd_online_ms=bad_mdd,
            )
    with pytest.raises(GateError):
        gate.decide(
            "not a graph", snapshot, spec=gate_spec(), mdd_online_ms=0.5
        )
    with pytest.raises(GateError):
        PramanaGate(maximum_evaluations=2)


# ---------------------------------------------------------------------------
# 9. the synthesizer round-trip
# ---------------------------------------------------------------------------


def test_every_grid_point_is_a_valid_graph_state_pair():
    points = list(grid())
    assert len(points) == grid_size()
    assert len(points) == (
        len(SHAPES)
        * len(TASK_COUNTS)
        * len(ACTORS_PER_TIER)
        * len(HETEROGENEITIES)
        * len(TRANSFER_BYTES)
        * len(COMPUTE_MS)
    )
    for point in points:
        assert isinstance(point, WorkloadPoint)
        assert len(point.graph.tasks) == point.tasks
        assert point.state.provenance == "synthetic"
        assert len(point.state.nodes) == 3 * point.actors_per_tier
        # Every directed link exists, because the twin refuses to guess a missing
        # one and a cross-tier placement would otherwise raise MissingLinkError.
        expected_links = point.actors * (point.actors - 1)
        assert len(point.state.links) == expected_links
        for source in point.state.host_ids:
            for sink in point.state.host_ids:
                if source != sink:
                    assert point.state.has_link(source, sink)
        rates = [node.service_rate for node in point.state.nodes]
        assert max(rates) / min(rates) == pytest.approx(
            point.heterogeneity, rel=1e-12
        )
        # N**T before masking, which is what the certificate enumerates or samples.
        assert point.placement_space_size == point.actors**point.tasks
        payload = point.describe()
        json.dumps(payload)
        assert payload["placement_space_size"] == point.actors**point.tasks
        assert TIER_LATENCY_MS[("edge", "fog")] == 8.0


def test_synthesizer_covers_the_dispatch_scale():
    """The compute axis must contain the per-task dispatch scale, both ends.

    The two host-effect model forms are separated by task size, so a grid whose
    ``c`` axis missed the dispatch cost could not measure the ambiguity. The
    check is explicit: the grid holds at least one ``c`` inside the 0.885-2.26 ms
    dispatch window and at least one on either side of it.
    """
    low, high = DISPATCH_SCALE_MS
    inside = [c for c in COMPUTE_MS if low <= c <= high]
    below = [c for c in COMPUTE_MS if c < low]
    above = [c for c in COMPUTE_MS if c > high]
    assert inside, f"no compute grid point inside [{low}, {high}] ms"
    assert below and above
    assert min(COMPUTE_MS) <= MICRO_COMPUTE_MS * 1.3
    point = build_workload(
        shape="serial",
        tasks=4,
        actors_per_tier=1,
        heterogeneity=1.0,
        transfer_bytes=0.0,
        compute_ms=inside[0],
    )
    assert point.compute_to_dispatch_ratio >= DISPATCH_SCALE_MS[0] / low
    assert point.describe()["crossover_within_dispatch_window"] is True


def test_synthesizer_shapes_have_the_expected_structure():
    edges = {}
    for shape in SHAPES:
        point = build_workload(
            shape=shape,
            tasks=8,
            actors_per_tier=1,
            heterogeneity=1.0,
            transfer_bytes=64.0,
            compute_ms=1.0,
        )
        edges[shape] = len(point.graph.edges)
        if shape == "serial":
            assert all(
                len(point.graph.children(task)) <= 1
                for task in point.graph.task_names
            )
            assert point.critical_path_length() == 8
        elif shape == "independent":
            assert point.graph.edges == ()
            assert point.critical_path_length() == 1
        elif shape == "diamond":
            assert point.graph.children("t00") == ("t01", "t02")
            assert point.graph.parents("t07") == ("t01", "t02")
        else:
            assert point.critical_path_length() < point.tasks
    assert edges["independent"] == 0
    assert edges["serial"] == 7
    assert all(
        count > 0 for shape, count in edges.items() if shape != "independent"
    )


def test_synthesizer_rejects_out_of_domain_axes():
    good = dict(
        shape="serial",
        tasks=4,
        actors_per_tier=1,
        heterogeneity=1.0,
        transfer_bytes=0.0,
        compute_ms=1.0,
    )
    for bad in (
        {"shape": "grid"},
        {"tasks": 1},
        {"actors_per_tier": 0},
        {"heterogeneity": 0.5},
        {"transfer_bytes": -1.0},
        {"compute_ms": 0.0},
        {"cores": 0},
    ):
        with pytest.raises(ValueError):
            build_workload(**{**good, **bad})


def test_synthesizer_output_runs_through_the_certificate():
    """A grid point, its twin evaluation and its certificate fit together."""
    point = build_workload(
        shape="layered",
        tasks=6,
        actors_per_tier=1,
        heterogeneity=4.0,
        transfer_bytes=65_536.0,
        compute_ms=0.1,
    )
    snapshot = build_snapshot(point.state, snapshot_id="snap-deep")
    report = certify(
        point.graph, snapshot, physical_spec(), sigma_ep_ms=0.5, n_samples=8
    )
    assert report.samples == point.placement_space_size  # 3**6, under the cap
    assert report.detail["placement_set"]["sampled"] is False
    assert report.delta_upper_ms > 0.0
    assert report.passed is True
    CertificateReport.from_dict(report.to_dict())


# ---------------------------------------------------------------------------
# 10. the certificate's machinery: feasibility, sampling, pinning, determinism
# ---------------------------------------------------------------------------


def test_feasible_hosts_applies_trust_and_tier_mask():
    state = cross_tier_state(trusted=("edge0", "fog0", "cloud0"))
    snapshot = build_snapshot(state, snapshot_id="snap-feasible")
    graph = TaskGraph.chain([f"t{index}" for index in range(2)], 1.0)
    feasibility = feasible_hosts(graph, snapshot, physical_spec())
    assert feasibility.verified_hosts == ("edge0", "fog0", "cloud0")
    assert feasibility.rejected["edge1"] == "deny_signature"
    assert feasibility.space_size == 9

    masked = feasible_hosts(
        graph,
        snapshot,
        physical_spec(tier_mask={"t0": ("fog",), "*": ("edge", "cloud")}),
    )
    # "*" is the fallback for every task without its own key.
    assert masked.hosts_by_task["t0"] == ("fog0",)
    assert masked.hosts_by_task["t1"] == ("edge0", "cloud0")

    # A class-keyed mask applies once the caller supplies the classes ...
    applied = feasible_hosts(
        graph,
        snapshot,
        physical_spec(tier_mask={"hipaa": ("cloud",)}),
        task_classes={"t0": "hipaa"},
    )
    assert applied.hosts_by_task["t0"] == ("cloud0",)
    assert applied.hosts_by_task["t1"] == ("edge0", "fog0", "cloud0")

    # ... and fails closed when it matches nothing, rather than certifying a
    # security constraint that would never be enforced.
    with pytest.raises(CertificationError, match="silently unenforced"):
        feasible_hosts(
            graph, snapshot, physical_spec(tier_mask={"hipaa": ("cloud",)})
        )

    high_risk = build_snapshot(
        state,
        security=__import__(
            "fogbus6_core.contracts", fromlist=["SecurityState"]
        ).SecurityState(risk_by_host={"fog0": 0.9}),
        snapshot_id="snap-risk",
    )
    with_risk = feasible_hosts(graph, high_risk, physical_spec())
    assert with_risk.rejected["fog0"] == "deny_risk"
    edge_only = build_snapshot(
        cross_tier_state(trusted=("edge0", "edge1")), snapshot_id="snap-edge"
    )
    with pytest.raises(CertificationError, match="tier_mask"):
        feasible_hosts(
            graph,
            edge_only,
            physical_spec(tier_mask={"t0": ("fog",), "t1": ("cloud",)}),
        )
    with pytest.raises(CertificationError, match="no security-verified actor"):
        feasible_hosts(
            graph,
            build_snapshot(cross_tier_state(trusted=())),
            physical_spec(),
        )


def test_sampling_is_flagged_when_the_space_exceeds_the_limit():
    hosts = tuple(f"edge{index}" for index in range(8))
    state = ContinuumState(
        generation=1, timestamp_ms=1_000.0, nodes=_nodes(hosts), links=_links(hosts)
    )
    snapshot = build_snapshot(state, snapshot_id="snap-sampled")
    graph = TaskGraph.independent([f"t{index}" for index in range(5)], 1.0)
    with pytest.raises(PlacementSpaceError, match="placement_sample_limit"):
        certify(
            graph,
            snapshot,
            physical_spec(),
            sigma_ep_ms=0.1,
            n_samples=8,
            placement_sample_limit=None,
        )
    report = certify(
        graph,
        snapshot,
        physical_spec(),
        sigma_ep_ms=0.1,
        n_samples=8,
        placement_sample_limit=64,
        rng_seed=3,
    )
    sampling = report.detail["placement_set"]["sampling"]
    assert sampling is not None
    assert sampling["sampled"] == 64
    assert sampling["space_size"] == 8**5
    assert "understate" in sampling["note"]
    assert report.samples == 64
    # Same seed, same sample, same certificate: the artefact is reproducible.
    again = certify(
        graph,
        snapshot,
        physical_spec(),
        sigma_ep_ms=0.1,
        n_samples=8,
        placement_sample_limit=64,
        rng_seed=3,
    )
    assert (
        again.delta_lower_ms,
        again.delta_upper_ms,
        again.kappa,
        again.rho,
    ) == (report.delta_lower_ms, report.delta_upper_ms, report.kappa, report.rho)


def test_delta_basis_can_be_pinned_or_measured_and_says_which():
    snapshot = micro_snapshot()
    spec = physical_spec()
    bounded = certify(
        micro_graph(), snapshot, spec, sigma_ep_ms=0.1, n_samples=8
    )
    multiplicative = certify(
        micro_graph(),
        snapshot,
        spec,
        sigma_ep_ms=0.1,
        n_samples=8,
        delta_basis="model_multiplicative_rate",
    )
    assert multiplicative.delta_basis == "model_multiplicative_rate"
    assert multiplicative.delta_lower_ms == bounded.detail["delta"][
        "multiplicative_rate_ms"
    ]
    assert multiplicative.delta_lower_ms == multiplicative.delta_upper_ms
    assert multiplicative.detail["delta"]["pinned_form"] == (
        "model_multiplicative_rate"
    )
    additive = certify(
        micro_graph(),
        snapshot,
        spec,
        sigma_ep_ms=0.1,
        n_samples=8,
        delta_basis="model_additive_overhead",
    )
    assert additive.delta_lower_ms == bounded.detail["delta"][
        "additive_overhead_ms"
    ]
    measured = certify(
        micro_graph(),
        snapshot,
        spec,
        sigma_ep_ms=0.1,
        n_samples=8,
        delta_override_ms=0.3,
    )
    assert measured.delta_basis == "measured"
    assert (measured.delta_lower_ms, measured.delta_upper_ms) == (0.3, 0.3)
    interval = certify(
        micro_graph(),
        snapshot,
        spec,
        sigma_ep_ms=0.1,
        n_samples=8,
        delta_override_ms=(0.26, 0.32),
    )
    assert (interval.delta_lower_ms, interval.delta_upper_ms) == (0.26, 0.32)
    with pytest.raises(CertificationError, match="conflict|measured"):
        certify(
            micro_graph(),
            snapshot,
            spec,
            sigma_ep_ms=0.1,
            n_samples=8,
            delta_override_ms=0.3,
            delta_basis="model_additive_overhead",
        )
    with pytest.raises(CertificationError, match="delta_override_ms"):
        certify(
            micro_graph(),
            snapshot,
            spec,
            sigma_ep_ms=0.1,
            n_samples=8,
            delta_override_ms=-1.0,
        )


def test_unbounded_kappa_is_reported_as_a_flagged_sentinel():
    """``spread_physical == 0 < spread_shaping`` yields ``KAPPA_UNBOUNDED``; ``0/0`` yields ``0.0``.

    On an independent DAG over two equal-rate actors with contention disabled,
    every placement has the exact same makespan (``spread_physical == 0``),
    while the imbalance shaping term varies between 0.0 (balanced) and 1.0
    (concentrated), so ``kappa = 1/0 = +inf`` is reported via the sentinel
    ``KAPPA_UNBOUNDED`` and flagged in ``failures``. By contrast, a single-actor
    cluster has ``spread_physical == 0`` and ``spread_shaping == 0`` (``0/0``),
    which resolves cleanly to ``kappa == 0.0`` with ``kappa_unbounded is False``.
    """
    state = equal_rate_state(2)
    graph = TaskGraph.independent(["t0", "t1"], 10.0)
    report = certify(
        graph,
        build_snapshot(state, snapshot_id="snap-unbounded-kappa"),
        physical_spec(weights_shaping={"imbalance": 1.0}),
        sigma_ep_ms=0.1,
        n_samples=8,
        params=ModelParams(contention_enabled=False),
    )
    assert report.kappa == KAPPA_UNBOUNDED
    assert report.detail["objective"]["kappa_unbounded"] is True
    assert report.rho == 0.0
    assert report.detail["objective"]["rho_defined"] is False
    assert any("unbounded" in failure for failure in report.failures)
    assert any("rho is undefined" in failure for failure in report.failures)
    assert report.delta_lower_ms == 0.0 and report.delta_upper_ms == 0.0

    # Single actor: 0/0 spread resolves to kappa = 0.0 (not unbounded).
    single_state = ContinuumState(
        generation=1,
        timestamp_ms=1_000.0,
        nodes=_nodes(("edge0",), rates=(1.0,)),
    )
    single_report = certify(
        TaskGraph.chain(["t0", "t1"], 1.0),
        build_snapshot(single_state, snapshot_id="snap-single"),
        physical_spec(weights_shaping={"imbalance": 1.0}),
        sigma_ep_ms=0.1,
        n_samples=8,
    )
    assert single_report.kappa == 0.0
    assert single_report.detail["objective"]["kappa_unbounded"] is False
    assert single_report.rho == 0.0
    assert single_report.detail["objective"]["rho_defined"] is False
    assert not any("unbounded" in failure for failure in single_report.failures)
    assert any("rho is undefined" in failure for failure in single_report.failures)
    assert single_report.delta_lower_ms == 0.0 and single_report.delta_upper_ms == 0.0


def test_reward_weights_replace_the_spec_and_unknown_terms_raise():
    physical, shaping = reward_cost_terms(
        physical_spec(), SHIPPED_REWARD_WEIGHTS
    )
    assert physical == {"response": 1.0, "processing": 0.15, "network": 0.20}
    assert shaping == {"imbalance": 0.25, "overload": 0.5}
    with pytest.raises(CertificationError, match="unknown reward term"):
        reward_cost_terms(physical_spec(), {"latency_penalty": 1.0})
    with pytest.raises(CertificationError, match="non-negative"):
        reward_cost_terms(physical_spec(), {"response": -1.0})
    # The shipped reward, audited end to end on the micro workload, is shaping
    # dominated: that is the misalignment the FogBus6 certificate exists to catch, and the
    # certificate has to see it. ``log1p`` compresses a 3.5 ms physical spread to
    # ~4e-5 while the load terms still move by O(1), so kappa is in the 1e4 range
    # -- matching the unshaped-vs-shaped scale of ~9.5e4.
    report = certify(
        micro_graph(),
        micro_snapshot(),
        physical_spec(),
        sigma_ep_ms=0.1,
        n_samples=8,
        reward_weights=SHIPPED_REWARD_WEIGHTS,
    )
    assert report.detail["objective"]["shaping_weights"] == {
        "imbalance": 0.25,
        "overload": 0.5,
    }
    assert report.detail["objective"]["mean_shaping_cost"] > 0.0
    assert report.kappa > 1e3
    assert report.rho < 0.90
    assert report.passed is False
    assert any("shaping dominance" in failure for failure in report.failures)
    assert any("ordinal alignment" in failure for failure in report.failures)
    # The same workload certified against the pure-physical reward passes D2.
    pure = certify(
        micro_graph(), micro_snapshot(), physical_spec(),
        sigma_ep_ms=0.1, n_samples=8,
    )
    assert pure.kappa == 0.0 and pure.rho == 1.0


def test_certificate_thresholds_agree_with_the_verifier_policy():
    """The duplicated acceptance constants must not drift.

    ``certificate.py`` cannot import the verifier loop (the loop injects the
    certifier), so the thresholds are declared twice. This test is the reason
    that duplication is safe.
    """
    policy = CertificatePolicy()
    from fogbus6_core.pramana.certificate import (
        KAPPA_MAX,
        RHO_MIN,
        SHIELD_YIELD_MIN,
    )

    assert policy.kappa_max == KAPPA_MAX
    assert policy.rho_min == RHO_MIN
    assert policy.shield_yield_min == SHIELD_YIELD_MIN
    assert policy.require_separable is True


def test_certify_rejects_malformed_inputs_by_name():
    snapshot = micro_snapshot()
    spec = physical_spec()
    with pytest.raises(CertificationError, match="TaskGraph"):
        certify("graph", snapshot, spec, sigma_ep_ms=0.1, n_samples=8)
    with pytest.raises(CertificationError, match="TwinSnapshot"):
        certify(micro_graph(), "snapshot", spec, sigma_ep_ms=0.1, n_samples=8)
    with pytest.raises(CertificationError, match="ControlSpec"):
        certify(micro_graph(), snapshot, "spec", sigma_ep_ms=0.1, n_samples=8)
    with pytest.raises(CertificationError, match="n_samples"):
        certify(micro_graph(), snapshot, spec, sigma_ep_ms=0.1, n_samples=1)
    with pytest.raises(CertificationError, match="rng_seed"):
        certify(micro_graph(), snapshot, spec, sigma_ep_ms=0.1, n_samples=8,
                rng_seed=-1)
    with pytest.raises(CertificationError, match="delta_basis"):
        certify(micro_graph(), snapshot, spec, sigma_ep_ms=0.1, n_samples=8,
                delta_basis="gaussian")
    with pytest.raises(CertificationError, match="ModelParams"):
        certify(micro_graph(), snapshot, spec, sigma_ep_ms=0.1, n_samples=8,
                params="defaults")


def test_certificate_report_round_trips_and_carries_the_audit_trail():
    report = certify(
        micro_graph(),
        micro_snapshot(),
        physical_spec(),
        sigma_ep_ms=0.1,
        n_samples=8,
    )
    payload = report.to_dict()
    json.dumps(payload)
    restored = CertificateReport.from_dict(payload)
    assert restored.to_dict() == payload
    for key in (
        "delta",
        "mdd",
        "objective",
        "shield",
        "placement_set",
        "feasibility",
        "separation",
        "thresholds",
        "cost",
        "verdict",
    ):
        assert key in report.detail
    assert report.detail["mdd"]["bonferroni_z_ms"] == report.mdd_ms
    assert report.detail["mdd"]["studentized_range_q_ms"] > 0.0
    assert report.mdd_statistic == "both"
    assert report.detail["placement_set"]["evaluated"] == 256
    assert DEFAULT_PARAMS.dispatch_ms == DISPATCH_MS
    # The load and security percentiles the blueprint's Section 4.4 asks the
    # certificate to report are present and well formed.
    assert set(report.load_percentiles) == {"p50", "p90"}
    assert set(report.security_percentiles) == {"p50", "p90"}


def test_certify_objective_is_the_documented_decomposition():
    """``certify`` and ``certify_objective`` must agree on the same rows."""
    report = certify(
        micro_graph(),
        micro_snapshot(),
        physical_spec(),
        sigma_ep_ms=1.0,
        n_samples=8,
    )
    objective = report.detail["objective"]
    assert objective["placements"] == 256
    assert objective["pairs_considered"] == 256 * 255
    # Every pair of distinct placements of a tightly packed 4-task chain has a
    # different makespan, so every pair is comparable and concordant.
    # Permuting which of two equal-rate hosts runs which task leaves the
    # makespan unchanged, so some pairs are genuinely tied in J; they are dropped
    # from the denominator instead of being scored as disagreements.
    assert objective["comparable_pairs"] > 0.9 * objective["pairs_considered"]
    assert objective["concordant_pairs"] == objective["comparable_pairs"]
    assert objective["pairs_tied_objective"] > 0
    assert objective["pairs_considered"] == (
        objective["comparable_pairs"] + objective["pairs_tied_objective"]
    )
    assert objective["mean_physical_cost"] > 0.0
    assert objective["mean_shaping_cost"] == 0.0
    assert objective["shaping_share"] == 0.0


def test_twin_evaluation_matches_a_direct_makespan_call():
    """``placement_metrics`` must not change the physics it reports."""
    point = build_workload(
        shape="diamond",
        tasks=6,
        actors_per_tier=1,
        heterogeneity=2.0,
        transfer_bytes=1_024.0,
        compute_ms=5.0,
    )
    graph = point.graph
    placement = {
        task: point.state.host_ids[index % point.actors]
        for index, task in enumerate(graph.task_names)
    }
    report = evaluate_makespan(graph, placement, point.state)
    metrics = __import__(
        "fogbus6_core.pramana", fromlist=["placement_metrics"]
    ).placement_metrics(graph, placement, report, point.state)
    assert metrics.makespan_ms == pytest.approx(report.makespan_ms, rel=1e-12)
    assert metrics.processing_ms == pytest.approx(
        sum(report.compute_ms.values()), rel=1e-12
    )
    assert metrics.network_ms == pytest.approx(
        report.transfer_total_ms, rel=1e-12
    )
    assert metrics.load_imbalance >= 0.0
    assert 0.0 <= metrics.overload_ratio <= 1.0
    # A hand-built graph with the twin's own Task/Edge records is equivalent.
    rebuilt = TaskGraph(
        tasks=tuple(
            Task(name, graph.compute_ms[name]) for name in graph.task_names
        ),
        edges=tuple(
            Edge(edge.src, edge.dst, edge.bytes_uv) for edge in graph.edges
        ),
    )
    again = evaluate_makespan(rebuilt, placement, point.state)
    assert again.makespan_ms == pytest.approx(report.makespan_ms, rel=1e-12)


# ---------------------------------------------------------------------------
# D1's candidate family, and the three shield-yield rules
# ---------------------------------------------------------------------------


def test_candidate_family_changes_the_d1_verdict():
    """D1 must be evaluated over the action set the certified controller has.

    Over the full feasible set the micro workload looks identifiable, because
    splitting a serial chain pays the declared link latencies. Over the fused
    family -- single-actor placements, which is what a fused fast path chooses
    within -- the same workload is unidentifiable. Both statements are true; only
    the second is about the controller that will actually run.
    """
    from fogbus6_core.continuum import (
        ContinuumProfile,
        build_state,
        get_workload,
        make_snapshot,
    )
    from fogbus6_core.intelligence.symbolic_advisor import (
        SymbolicAutoTunerPlugin,
    )

    snapshot = make_snapshot(build_state(ContinuumProfile.emulated()))
    spec = SymbolicAutoTunerPlugin().default_spec()
    graph = get_workload("W1").graph

    full = certify(
        graph, snapshot, spec, sigma_ep_ms=0.7343, n_samples=4,
        candidate_family="all", require_separable=False,
    )
    fused = certify(
        graph, snapshot, spec, sigma_ep_ms=0.7343, n_samples=4,
        candidate_family="fused", require_separable=False,
    )

    # The fused family is a subset, so its range cannot exceed the full range.
    assert fused.delta_upper_ms <= full.delta_upper_ms + 1e-9
    # And on this workload the two disagree about identifiability.
    assert full.separable is True
    assert fused.separable is False
    # The fused family has at most one placement per host.
    assert fused.samples <= 6


def test_candidate_family_is_validated():
    from fogbus6_core.continuum import (
        ContinuumProfile,
        build_state,
        get_workload,
        make_snapshot,
    )
    from fogbus6_core.intelligence.symbolic_advisor import (
        SymbolicAutoTunerPlugin,
    )

    snapshot = make_snapshot(build_state(ContinuumProfile.emulated()))
    with pytest.raises(CertificationError, match="candidate_family"):
        certify(
            get_workload("W1").graph,
            snapshot,
            SymbolicAutoTunerPlugin().default_spec(),
            sigma_ep_ms=0.7,
            n_samples=4,
            candidate_family="whatever",
        )


def test_the_three_shield_yield_rules_disagree_and_only_one_binds():
    """The blueprint's two rules are vacuous; the normalised one is not.

    * ``imbalance`` bounds a statistic that peaks at sqrt(N-1) > 1 while the
      bound is restricted to [0, 1], so it can never be met: yield 0.00.
    * ``capacity`` compares utilisation against an accounting window that dwarfs a
      micro-task's demand, so it is always met: yield 1.00, vacuous.
    * ``normalised`` is in [0, 1], is met from the second placement step, and is
      the only one whose value carries information.
    """
    from fogbus6_core.continuum import (
        ContinuumProfile,
        build_state,
        get_workload,
        make_snapshot,
    )
    from fogbus6_core.intelligence.symbolic_advisor import (
        SymbolicAutoTunerPlugin,
    )

    snapshot = make_snapshot(build_state(ContinuumProfile.emulated()))
    spec = SymbolicAutoTunerPlugin().default_spec()
    graph = get_workload("W1").graph
    def yield_under(rule: str, epsilon_load: float) -> float:
        report = certify(
            graph, snapshot, spec.__class__(**{
                **{name: getattr(spec, name) for name in spec.__dataclass_fields__},
                "epsilon_load": epsilon_load,
            }),
            sigma_ep_ms=0.7, n_samples=4,
            shield_yield_rule=rule, require_separable=False,
        )
        return report.shield_yield

    assert yield_under("imbalance", 0.65) == pytest.approx(0.0)
    assert yield_under("capacity", 0.65) == pytest.approx(1.0)

    # Only the normalised rule responds to the bound, and it does so monotonically.
    measured = [yield_under("normalised", eps) for eps in (0.35, 0.50, 0.65, 1.00)]
    assert measured == sorted(measured), measured
    assert measured[0] == pytest.approx(0.0)
    assert all(0.0 < value < 1.0 for value in measured[1:3]), measured
    assert measured[-1] == pytest.approx(1.0)


def test_shield_yield_rule_is_validated():
    from fogbus6_core.continuum import (
        ContinuumProfile,
        build_state,
        make_snapshot,
    )
    from fogbus6_core.intelligence.symbolic_advisor import (
        SymbolicAutoTunerPlugin,
    )

    with pytest.raises(CertificationError, match="shield_yield_rule"):
        certify(
            build_workload(
                shape="serial", tasks=2, actors_per_tier=1, heterogeneity=1.0,
                transfer_bytes=0.0, compute_ms=0.1,
            ).graph,
            make_snapshot(build_state(ContinuumProfile.emulated())),
            SymbolicAutoTunerPlugin().default_spec(),
            sigma_ep_ms=0.7,
            n_samples=4,
            shield_yield_rule="vibes",
        )


def test_default_shield_threshold_is_opt_in():
    """A threshold chosen before seeing the distribution is not a threshold."""
    from fogbus6_core.intelligence.verifier_loop import CertificatePolicy
    from fogbus6_core.pramana.certificate import SHIELD_YIELD_MIN

    assert SHIELD_YIELD_MIN == 0.0
    assert CertificatePolicy().shield_yield_min == SHIELD_YIELD_MIN


def test_the_reported_yield_and_the_verdict_use_the_same_statistic():
    """A report must not contradict its own reason string.

    The shield condition verdict, reported yield, and failure message must all
    be computed from the same configured ``shield_yield_rule``.
    """
    from fogbus6_core.continuum import (
        ContinuumProfile,
        build_state,
        get_workload,
        make_snapshot,
    )
    from fogbus6_core.intelligence.symbolic_advisor import (
        SymbolicAutoTunerPlugin,
    )

    snapshot = make_snapshot(build_state(ContinuumProfile.emulated()))
    spec = SymbolicAutoTunerPlugin().default_spec()
    graph = get_workload("W1").graph

    for rule in ("imbalance", "capacity", "normalised"):
        report = certify(
            graph, snapshot, spec, sigma_ep_ms=0.7, n_samples=4,
            shield_yield_rule=rule, shield_yield_min=0.5,
            require_separable=False,
        )
        named = [f for f in report.failures if "Y_shield" in f]
        if report.shield_yield < 0.5:
            assert named, (rule, report.shield_yield, report.failures)
            assert f"{report.shield_yield:.4g}" in named[0], named[0]
        else:
            assert not named, (rule, report.shield_yield, named)


# ---------------------------------------------------------------------------
# 9. Certification and routing invariant regression tests
#
# Pins fused family intersection, empty mask fail-closed, capacity-normalised
# overload ratio, MDD between-run scaling, additive-form host scaling,
# deciding-rule evidence consistency, and genuinely distributed plan pricing.
# ---------------------------------------------------------------------------


def test_fused_candidate_family_is_the_per_task_intersection():
    """A fused placement is admissible only if EVERY task may run there.

    The family used to be the union of the per-task candidate lists, so on a
    heterogeneous residency mask the certificate graded single-host placements the
    mask forbids. Here ``t0`` may run on edge/fog and ``t1`` on fog/cloud, so the
    only legal fused hosts are the fog pair; the old union would have graded six.
    """
    from fogbus6_core.pramana.certificate import _fused_family_hosts

    state = cross_tier_state()
    snapshot = build_snapshot(state, snapshot_id="snap-fused-intersection")
    graph = TaskGraph.chain(["t0", "t1"], 1.0)
    spec = physical_spec(
        tier_mask={"t0": ("edge", "fog"), "t1": ("fog", "cloud")}
    )
    feasibility = feasible_hosts(graph, snapshot, spec)
    assert set(feasibility.hosts_by_task["t0"]) == {
        "edge0", "edge1", "fog0", "fog1",
    }
    assert set(feasibility.hosts_by_task["t1"]) == {
        "fog0", "fog1", "cloud0", "cloud1",
    }
    # The union (the old, wrong family) would be all six verified hosts.
    union = {
        host
        for options in feasibility.hosts_by_task.values()
        for host in options
    }
    assert len(union) == 6
    assert _fused_family_hosts(feasibility) == ("fog0", "fog1")

    fused = certify(
        graph, snapshot, spec, sigma_ep_ms=0.5, n_samples=4,
        candidate_family="fused",
    )
    # One graded placement per host both tasks are permitted on -- the mask cannot
    # be violated by a family the certificate graded.
    assert fused.samples == 2
    # The full family is larger, so the two families must not agree.
    every = certify(
        graph, snapshot, spec, sigma_ep_ms=0.5, n_samples=4,
        candidate_family="all",
    )
    assert every.samples == 16
    assert fused.samples < every.samples


def test_fused_candidate_family_fails_closed_when_no_host_is_permitted_everywhere():
    """An empty fused family is an error, not a one-host fallback."""
    state = cross_tier_state()
    snapshot = build_snapshot(state, snapshot_id="snap-fused-empty")
    graph = TaskGraph.chain(["t0", "t1"], 1.0)
    spec = physical_spec(tier_mask={"t0": ("edge",), "t1": ("cloud",)})
    with pytest.raises(CertificationError, match="fused candidate family is empty"):
        certify(
            graph, snapshot, spec, sigma_ep_ms=0.5, n_samples=4,
            candidate_family="fused",
        )
    # The same mask is a valid *full* family: it is only the single-host action
    # set that is empty.
    every = certify(
        graph, snapshot, spec, sigma_ep_ms=0.5, n_samples=4,
        candidate_family="all",
    )
    assert every.samples == 4


def test_fused_family_on_a_masked_workload_excludes_forbidden_actors():
    """W3's PHI mask forbids cloud, so its fused family is the four edge/fog hosts.

    With same-wave concurrent siblings (wave 1 sum 225 ms, wave 2 sum 350 ms,
    entry 30 ms, exit 45 ms -> total 650 ms), cgroup-quota effective parallelism
    (``P_eff = 1.0`` on both ``edge`` at 500 ms/s and ``fog`` at 1000 ms/s),
    single-startup fusion accounting, and the default Amdahl partial-scaling
    bracket (``eta=0.50, mu_ref=1.0``), the masked four-host intersection family
    reports ``[195.0, 390.0]`` ms (replacing the earlier cross-wave antichain
    ``[317.50, 460.00]`` ms), and the legacy additive form with single-startup
    fusion reports ``[3.6 * DISPATCH_MS, 390.0]`` ms (``3.18515625`` ms, from
    ``r_edge - r_fog = 6.0/1.0 - 6.0/2.5 = 3.6`` times one fused startup).
    """
    from dataclasses import replace

    from fogbus6_core.continuum import (
        ContinuumProfile,
        build_state,
        get_workload,
        make_snapshot,
    )
    from fogbus6_core.intelligence.symbolic_advisor import (
        SymbolicAutoTunerPlugin,
    )

    snapshot = make_snapshot(build_state(ContinuumProfile.emulated()))
    workload = get_workload("W3")
    base = SymbolicAutoTunerPlugin().default_spec()
    spec = replace(base, tier_mask=dict(workload.tier_constraints))
    report = certify(
        workload.graph,
        snapshot,
        spec,
        task_classes=workload.task_classes,
        sigma_ep_ms=0.7343,
        n_samples=4,
        candidate_family="fused",
        require_separable=False,
    )
    assert report.samples == 4
    assert report.delta_lower_ms == pytest.approx(195.0, rel=1e-6)
    assert report.delta_upper_ms == pytest.approx(390.0, rel=1e-6)
    assert report.detail["delta"]["lower_basis"] == "model_amdahl_partial"
    assert report.detail["delta"]["upper_basis"] == "model_multiplicative_rate"
    assert report.detail["delta"]["fused_single_startup"] is True

    additive = certify(
        workload.graph,
        snapshot,
        spec,
        task_classes=workload.task_classes,
        sigma_ep_ms=0.7343,
        n_samples=4,
        candidate_family="fused",
        alternative_form="additive",
        require_separable=False,
    )
    assert additive.samples == 4
    assert additive.delta_lower_ms == pytest.approx(3.6 * DISPATCH_MS, rel=1e-6)
    assert additive.delta_upper_ms == pytest.approx(390.0, rel=1e-6)


def test_empty_tier_allow_list_fails_closed():
    """An explicitly empty allow-list is a constraint, not 'no mask'.

    ``tier_mask`` resolution used an ``or`` chain, so ``()`` (falsy) fell through
    to the class key, the wildcard or 'every verified host' -- the strictest mask
    an operator can write silently permitted any placement.
    """
    state = cross_tier_state()
    snapshot = build_snapshot(state, snapshot_id="snap-empty-mask")
    graph = TaskGraph.chain(["t0", "t1"], 1.0)
    # Task-keyed empty allow-list.
    with pytest.raises(CertificationError, match="empty tier allow-list"):
        feasible_hosts(graph, snapshot, physical_spec(tier_mask={"t0": ()}))
    # A wildcard must not rescue an explicitly empty task key.
    with pytest.raises(CertificationError, match="empty tier allow-list"):
        feasible_hosts(
            graph,
            snapshot,
            physical_spec(tier_mask={"t0": (), "*": ("edge", "cloud")}),
        )
    # Class-keyed empty allow-list.
    with pytest.raises(CertificationError, match="empty tier allow-list"):
        feasible_hosts(
            graph,
            snapshot,
            physical_spec(tier_mask={"phi": ()}),
            task_classes={"t0": "phi"},
        )
    # No mask at all still leaves every verified host permitted.
    open_mask = feasible_hosts(graph, snapshot, physical_spec(tier_mask={}))
    assert open_mask.space_size == 36
    assert open_mask.hosts_by_task["t0"] == tuple(open_mask.verified_hosts)


def test_overload_ratio_is_a_capacity_fraction_not_a_millisecond_test():
    """'Overloaded' means above the actor's budget, not above one millisecond.

    ``projected_loads`` returns service milliseconds; comparing them against the
    hard-coded 1.0 made a 2 ms task on a 500 ms budget an overloaded host. The
    capacity normalisation is the certificate's own, and a state without declared
    capacities keeps the rate-normalised reading.
    """
    from fogbus6_core.pramana import placement_metrics

    capacity_state = ContinuumState(
        generation=1,
        timestamp_ms=1_000.0,
        nodes=(
            NodeState(
                host_id="edge0", tier="edge", cpu_cores=4,
                service_rate=1.0, capacity_ms=500.0,
            ),
        ),
        links=(),
    )
    light = TaskGraph.chain(["t0"], 2.0)
    light_report = evaluate_makespan(light, {"t0": "edge0"}, capacity_state)
    light_metrics = placement_metrics(
        light, {"t0": "edge0"}, light_report, capacity_state
    )
    # 2 ms of service is 0.4% of a 500 ms budget: not an overload.
    assert light_metrics.overload_ratio == 0.0

    heavy = TaskGraph.chain(["t0"], 600.0)
    heavy_report = evaluate_makespan(heavy, {"t0": "edge0"}, capacity_state)
    heavy_metrics = placement_metrics(
        heavy, {"t0": "edge0"}, heavy_report, capacity_state
    )
    assert heavy_metrics.overload_ratio == 1.0

    rate_state = ContinuumState(
        generation=1,
        timestamp_ms=1_000.0,
        nodes=_nodes(("edge0",), rates=(1.0,)),
        links=(),
    )
    rate_report = evaluate_makespan(light, {"t0": "edge0"}, rate_state)
    rate_metrics = placement_metrics(
        light, {"t0": "edge0"}, rate_report, rate_state
    )
    # No capacity declared: the rate-normalised service time is compared to 1.0,
    # exactly as before, so the fix does not move rate-normalised states.
    assert rate_metrics.overload_ratio == 1.0


def test_sigma_seed_enters_the_cell_mean_error_once():
    """The between-run component is not divided by ``n_samples`` again.

    The documented scale is ``s = sqrt(sigma_seed**2 + sigma_ep**2 / n_s)`` and
    each MDD is ``(quantile term) * sqrt(2) * s``. The old formula multiplied the
    *combined* within-run sigma by ``sqrt(2/n_s)``, shrinking ``sigma_seed`` by
    ``n_s``; with no pilot the floor must be byte-identical to the old one.
    """
    from statistics import NormalDist

    normal = NormalDist()
    sigma_ep, n_samples, sigma_seed = 1.0, 8, 1.0
    z_total = normal.inv_cdf(1.0 - 0.05 / 2.0) + normal.inv_cdf(0.8)
    supplied = minimum_detectable_difference(
        sigma_ep_ms=sigma_ep, n_samples=n_samples, sigma_seed_ms=sigma_seed
    )
    sigma_cell = math.sqrt(sigma_seed**2 + sigma_ep**2 / n_samples)
    assert supplied.sigma_cell_mean_ms == pytest.approx(sigma_cell, rel=1e-15)
    assert supplied.mdd_ms == pytest.approx(
        z_total * math.sqrt(2.0) * sigma_cell, rel=1e-12
    )
    # The studentized-range form is built on the same cell-mean scale.
    assert supplied.studentized_range_ms == pytest.approx(
        (supplied.q_alpha / math.sqrt(2.0) + supplied.z_beta)
        * math.sqrt(2.0)
        * sigma_cell,
        rel=1e-12,
    )
    # The earlier formula divided the seed term by n_samples as well.
    per_sample = z_total * math.sqrt(2.0 / n_samples) * math.sqrt(
        sigma_ep**2 + sigma_seed**2
    )
    assert supplied.mdd_ms > per_sample
    # No pilot: the within-placement floor is unchanged, exactly.
    absent = minimum_detectable_difference(
        sigma_ep_ms=sigma_ep, n_samples=n_samples
    )
    direct, _ = bonferroni_z_mdd(sigma_ms=sigma_ep, n_samples=n_samples, policies=2)
    assert absent.mdd_ms == pytest.approx(direct, rel=1e-12)
    assert absent.optimistic_sigma_seed is True


def _heterogeneous_verified_snapshot():
    """Three equal-tier actors, the fastest of which fails the security plane.

    Rates 1.0 / 2.5 / 6.0 so the additive form's ``r_max`` is visible: over the
    verified pair it is 2.5, over every node in the state it is 6.0.
    """
    hosts = ("h0", "h1", "h2")
    nodes = tuple(
        NodeState(
            host_id=host,
            tier="edge",
            cpu_cores=4,
            service_rate=rate,
            signature_valid=host != "h2",
        )
        for host, rate in zip(hosts, (1.0, 2.5, 6.0), strict=True)
    )
    state = ContinuumState(
        generation=1,
        timestamp_ms=1_000.0,
        nodes=nodes,
        links=_links(hosts, latency_ms=1.0),
    )
    return build_snapshot(state, snapshot_id="snap-scale-hosts"), nodes


def test_additive_form_scale_ignores_security_rejected_hosts():
    """A rejected actor cannot set ``r_max``/``r_min`` for feasible placements."""
    snapshot, nodes = _heterogeneous_verified_snapshot()
    graph = TaskGraph.chain(["t0", "t1"], 4.0)
    spec = physical_spec()
    report = certify(graph, snapshot, spec, sigma_ep_ms=0.5, n_samples=4)
    delta = report.detail["delta"]
    assert report.detail["feasibility"]["hosts_rejected"]["h2"] == "deny_signature"
    # Over every node the scale would be 6.0/1.0; over the feasible set it is 2.5.
    assert delta["rate_max"] == pytest.approx(2.5, rel=1e-15)
    assert delta["rate_min"] == pytest.approx(1.0, rel=1e-15)
    assert delta["rate_scale_hosts"] == ["h0", "h1"]


def test_overhead_scale_reaches_the_additive_form():
    """The per-task scale in form B is ``overhead_scale_ms``, not ``dispatch_ms``.

    The default is the fitted 0.884765625 ms; a caller evaluating the later 2.26 ms
    session must see form B's range (and the reported identified quantity) scale by
    the same factor. Before the fix only ``per_task_host_spread_ms`` moved, so the
    interval and the number describing it disagreed.
    """
    snapshot, _ = _heterogeneous_verified_snapshot()
    graph = TaskGraph.chain(["t0", "t1"], 4.0)
    spec = physical_spec()
    default = certify(graph, snapshot, spec, sigma_ep_ms=0.5, n_samples=4)
    supplied = certify(
        graph, snapshot, spec, sigma_ep_ms=0.5, n_samples=4,
        overhead_scale_ms=2.26,
    )
    factor = 2.26 / DISPATCH_MS
    for key in ("additive_overhead_ms", "per_task_host_spread_ms"):
        base = default.detail["delta"][key]
        moved = supplied.detail["delta"][key]
        assert base > 0.0, key
        assert moved == pytest.approx(base * factor, rel=1e-12), key
    assert supplied.detail["delta"]["overhead_scale_ms"] == pytest.approx(
        2.26, rel=1e-15
    )


def test_shield_failure_evidence_comes_from_the_deciding_rule():
    """The diagnosis must cite the rule whose yield failed.

    The default rule is the normalised one, whose strict bound is missed at every
    step of W1 at ``epsilon_load = 0.35``, while the capacity rule misses none. The
    old message was built from the capacity arrays, so it said the bound was
    unreachable at 0 of 4 steps and then concluded no policy could satisfy it.
    """
    from fogbus6_core.continuum import (
        ContinuumProfile,
        build_state,
        get_workload,
        make_snapshot,
    )
    from fogbus6_core.intelligence.symbolic_advisor import (
        SymbolicAutoTunerPlugin,
    )

    snapshot = make_snapshot(build_state(ContinuumProfile.emulated()))
    spec = SymbolicAutoTunerPlugin().default_spec()
    graph = get_workload("W1").graph
    report = certify(
        graph,
        snapshot,
        spec,
        sigma_ep_ms=0.7,
        n_samples=4,
        shield_yield_rule="normalised",
        shield_yield_min=0.15,
        require_separable=False,
    )
    assert report.shield_yield == 0.0
    assert report.detail["shield"]["strict_misses"] == []
    named = [failure for failure in report.failures if "Y_shield" in failure]
    assert named, report.failures
    message = named[0]
    evidence = report.detail["shield_yield_deciding_rule"]
    assert evidence["rule"] == "normalised"
    # The evidence is the normalised walk's: 4 missed steps out of 4 ...
    assert list(evidence["strict_misses"]) == [1, 2, 3, 4]
    assert "unreachable at 4 of 4 task steps" in message
    assert "normalised" in message
    # ... not the capacity rule's zero misses.
    assert "unreachable at 0 of" not in message
    # The imbalance rule's own failure cites its own statistic and miss list.
    imbalance = certify(
        graph,
        snapshot,
        spec,
        sigma_ep_ms=0.7,
        n_samples=4,
        shield_yield_rule="imbalance",
        shield_yield_min=0.15,
        require_separable=False,
    )
    imbalance_message = [
        failure for failure in imbalance.failures if "Y_shield" in failure
    ][0]
    assert "C_load" in imbalance_message
    assert len(imbalance.detail["shield_yield_deciding_rule"][
        "strict_misses"
    ]) == 4


def test_imbalance_minimum_is_taken_over_the_candidate_set():
    """The imbalance rule's statistic is the minimum over candidates.

    Two actors, rates 2.5 and 1.0, two 4 ms tasks on a chain. At the second step
    the capacity-argmin host is the faster one (``L = 3.2`` vs ``4.0``), but the
    spread-out placement has the smaller ``C_load`` (0.43 vs 1.0). The old rule
    read ``C_load`` at the capacity-argmin host, so it reported both steps as
    misses; the strict set is in fact non-empty at the second step.
    """
    hosts = ("h0", "h1")
    state = ContinuumState(
        generation=1,
        timestamp_ms=1_000.0,
        nodes=_nodes(hosts, rates=(2.5, 1.0)),
        links=_links(hosts, latency_ms=1.0),
    )
    snapshot = build_snapshot(state, snapshot_id="snap-c-load-min")
    graph = TaskGraph.chain(["t0", "t1"], 4.0)
    spec = physical_spec(epsilon_load=0.5)
    report = shield_feasibility(graph, snapshot, spec)
    assert report.c_load_argmin_per_step == ("h0", "h0")
    assert report.c_load_min_per_step[0] == pytest.approx(1.0, rel=1e-12)
    assert report.c_load_min_per_step[1] == pytest.approx(
        3.0 / 7.0, rel=1e-12
    )
    # Minimum over candidates: the second step's strict set is non-empty.
    assert report.imbalance_yield_fraction == pytest.approx(0.5, rel=1e-15)
    assert report.imbalance_strict_misses == (1,)
    # The capacity rule (the walk's own choice) is unchanged by this fix.
    assert report.yield_fraction == 0.0
    assert report.load_min_per_step == (
        pytest.approx(1.6, rel=1e-12),
        pytest.approx(3.2, rel=1e-12),
    )


def test_certificate_records_what_a_sampled_run_needs_to_replay():
    """Seed, family and deciding rule are in ``detail["replay"]``, and the
    recorded seed regenerates the graded placement set."""
    from fogbus6_core.pramana.certificate import _decode_index

    hosts = tuple(f"edge{index}" for index in range(8))
    state = ContinuumState(
        generation=1, timestamp_ms=1_000.0, nodes=_nodes(hosts), links=_links(hosts)
    )
    snapshot = build_snapshot(state, snapshot_id="snap-replay")
    graph = TaskGraph.independent([f"t{index}" for index in range(5)], 1.0)
    spec = physical_spec()
    seed = 7
    limit = 64
    report = certify(
        graph, snapshot, spec, sigma_ep_ms=0.1, n_samples=8,
        placement_sample_limit=limit, rng_seed=seed,
        candidate_family="all", shield_yield_rule="capacity",
        sampling_strategy="uniform",
    )
    replay = report.detail["replay"]
    assert replay["rng_seed"] == seed
    assert replay["candidate_family"] == "all"
    assert replay["shield_yield_rule"] == "capacity"
    assert replay["sampling_strategy"] == "uniform"
    assert report.detail["placement_set"]["rng_seed"] == seed
    assert report.detail["placement_set"]["sampling"]["rng_seed"] == seed
    assert report.detail["placement_set"]["sampling"]["strategy"] == "uniform"
    # Regenerate the draw from the recorded parameters and re-price it.
    import random as _random

    space = report.detail["placement_set"]["space_size"]
    indices = sorted(
        _random.Random(replay["rng_seed"]).sample(range(space), limit)
    )
    options = [
        feasible_hosts(graph, snapshot, spec).hosts_by_task[task]
        for task in graph.task_names
    ]
    placements = [
        _decode_index(index, graph.task_names, options) for index in indices
    ]
    values = [
        evaluate_makespan(graph, placement, snapshot.state).makespan_ms
        for placement in placements
    ]
    assert report.detail["delta"]["multiplicative_rate_ms"] == pytest.approx(
        max(values) - min(values), rel=1e-12
    )


def test_best_distributed_plan_spans_more_than_one_host():
    """The distributed baseline is a distributed placement, not the single-host plan.

    ``PramanaGate.decide`` reports ``best_physical_ms = min(best_greedy_ms,
    best_local_ms)``, and on every shipped workload the single-host standard plan
    wins that minimum. A driver that prices ``best_physical_ms`` as "always
    distribute" therefore prices a fused placement. The new entry point returns the
    best construction whose tasks span at least two actors.
    """
    from fogbus6_core.pramana import best_distributed_plan

    snapshot = build_snapshot(
        cross_tier_state(), snapshot_id="snap-distributed-plan"
    )
    graph = TaskGraph.chain(["t0", "t1", "t2"], 20.0)
    spec = physical_spec()
    gate = PramanaGate()
    action = gate.decide(graph, snapshot, spec=spec, mdd_online_ms=50.0)
    single_host = float(action.gate_decision["best_physical_ms"])
    plan = gate.best_distributed_plan(graph, snapshot, spec=spec)
    # The plan is genuinely distributed ...
    assert len(plan.hosts_used) >= 2
    assert set(plan.placement.values()) == set(plan.hosts_used)
    # ... and the single-host plan is cheaper because it avoids cross-host hops.
    assert plan.makespan_ms > single_host
    # The module-level entry point is the same call.
    wrapper = best_distributed_plan(gate, graph, snapshot, spec=spec)
    assert wrapper.makespan_ms == pytest.approx(plan.makespan_ms, rel=1e-15)
    # Every task sits on a host the security plane and the tier mask permit.
    masked = physical_spec(
        tier_mask={"t0": ("edge", "fog"), "t1": ("fog", "cloud"), "t2": ("edge",)}
    )
    feasibility = feasible_hosts(graph, snapshot, masked)
    masked_plan = gate.best_distributed_plan(graph, snapshot, spec=masked)
    assert len(masked_plan.hosts_used) >= 2
    for task, host in masked_plan.placement.items():
        assert host in feasibility.hosts_by_task[task]
    # A one-actor baseline is refused rather than silently substituted.
    single = build_snapshot(
        cross_tier_state(trusted=("edge0",)), snapshot_id="snap-one-actor"
    )
    with pytest.raises(GateError, match="no genuinely distributed plan"):
        gate.best_distributed_plan(graph, single, spec=spec)
    with pytest.raises(GateError, match="minimum_hosts"):
        gate.best_distributed_plan(
            graph, snapshot, spec=spec, minimum_hosts=1
        )


def test_positive_form_b_and_directional_policy_gain():
    """Form B task durations stay strictly positive and Definition 4 is directional."""
    from fogbus6_core.pramana.certificate import (
        _additive_form_state,
        net_policy_gain,
    )

    state = ContinuumState(
        generation=1,
        timestamp_ms=0.0,
        nodes=_nodes(("e0", "f0", "c0"), rates=(0.17, 1.40, 8.00)),
        links=_links(("e0", "f0", "c0")),
    )
    _state_b, override_b, r_min, r_max = _additive_form_state(
        state, DEFAULT_PARAMS, overhead_scale_ms=DEFAULT_PARAMS.dispatch_ms
    )
    assert r_min == pytest.approx(0.17)
    assert r_max == pytest.approx(8.00)
    for host_id, delta_h in override_b.items():
        assert delta_h >= 0.0, f"offset negative on {host_id}: {delta_h}"
        t_disp = DEFAULT_PARAMS.dispatch_ms + 0.008 + delta_h
        assert t_disp > DEFAULT_PARAMS.dispatch_ms > 0.0

    # Policy slower than baseline must yield negative gain (never wrapped in abs()).
    d_bad, net_bad = net_policy_gain(
        makespan_pi_ms=158.0,
        makespan_baseline_ms=63.5,
        decision_pi_ms=15.0,
        decision_baseline_ms=0.35,
    )
    assert d_bad == pytest.approx(-94.5)
    assert net_bad == pytest.approx(-94.5 - 14.65)
    assert net_bad < 0.0

    d_good, net_good = net_policy_gain(
        makespan_pi_ms=45.0,
        makespan_baseline_ms=54.5,
        decision_pi_ms=0.70,
        decision_baseline_ms=0.35,
    )
    assert d_good == pytest.approx(9.5)
    assert net_good == pytest.approx(9.15)


def test_top1_regret_and_structural_gate_bypass_and_failover():
    """Top-1 regret, O(1) gate bypass, queue-gated shield, and bounded failover."""
    from fogbus6_core.contracts import Action, Placement, SecurityState
    from fogbus6_core.scheduler import TwinShield
    from fogbus6_core.security import admit_with_failover

    snapshot = build_snapshot(cross_tier_state(), snapshot_id="snap-rev")
    graph = TaskGraph.chain(["t0", "t1", "t2", "t3"], 25.0, edge_bytes=8192.0)

    phys = ControlSpec(
        spec_id="phys-resp",
        weights_physical={"response": 1.0},
        weights_shaping={},
    )
    rep_phys = certify(graph, snapshot, phys, sigma_ep_ms=0.7354, n_samples=4)
    assert rep_phys.detail["objective"]["top1_regret_ms"] == pytest.approx(0.0)

    heavy = ControlSpec(
        spec_id="heavy-shape",
        weights_physical={"response": 1.0},
        weights_shaping={"imbalance": 10.0, "overload": 10.0},
    )
    rep_heavy = certify(
        graph,
        snapshot,
        heavy,
        sigma_ep_ms=0.7354,
        n_samples=4,
        max_top1_regret_ms=1.457,
    )
    assert rep_heavy.detail["objective"]["top1_regret_ms"] > 1.457
    assert any("top-1 makespan regret" in f for f in rep_heavy.failures)

    # O(1) structural bypass skips all TwinBackend evaluations on large graphs.
    big_graph = TaskGraph.chain([f"v{i}" for i in range(40)], 10.0, edge_bytes=1024.0)
    gate = PramanaGate(max_fused_tasks=32)
    bypassed = gate.decide(big_graph, snapshot, spec=phys, mdd_online_ms=1.457)
    assert bypassed.mode == RoutingMode.TWIN_SHIELDED_DRL
    assert bypassed.gate_decision["structural_bypass"] == 1.0
    assert bypassed.gate_decision["evaluations"] == 0.0

    # Queue-gated TwinShield admits all safe hosts when idle and binds when queued.
    idle_shield = TwinShield(snapshot.state, phys, queue_gate_ms=5.0)
    d1 = idle_shield.decide("t0", {"prev": "cloud0"}, {"prev": 25.0, "t0": 25.0})
    assert "cloud0" in d1.admissible and d1.strict is True
    queued_nodes = tuple(
        NodeState(
            host_id=n.host_id,
            tier=n.tier,
            cpu_cores=n.cpu_cores,
            service_rate=n.service_rate,
            queue_backlog_ms=50.0,
            signature_valid=n.signature_valid,
            capacity_ms=n.capacity_ms,
        )
        for n in snapshot.state.nodes
    )
    queued_state = ContinuumState(
        generation=2,
        timestamp_ms=10.0,
        nodes=queued_nodes,
        links=snapshot.state.links,
    )
    busy_shield = idle_shield.with_state(queued_state)
    assert busy_shield._max_sec_backlog_ms > 5.0

    # Bounded 1-shot live-state failover reroutes when target is quarantined.
    initial_action = Action(
        mode=RoutingMode.FUSED_FAST_PATH,
        placement=Placement({"t0": "cloud0", "t1": "cloud0", "t2": "cloud0", "t3": "cloud0"}),
    )
    compromised_sec = SecurityState(quarantined=frozenset({"cloud0"}))
    outcome = admit_with_failover(
        initial_action,
        snapshot.state,
        compromised_sec,
        snapshot=snapshot,
        reroute_fn=lambda st, sec: Action(
            mode=RoutingMode.FUSED_FAST_PATH,
            placement=Placement({"t0": "fog0", "t1": "fog0", "t2": "fog0", "t3": "fog0"}),
        ),
    )
    assert outcome.allowed is True
    assert outcome.rerouted is True
    assert outcome.retries == 1
    assert outcome.committed is not None
    assert outcome.committed.placement.hosts_used() == ("fog0",)


# ---------------------------------------------------------------------------
# 11. Heteroscedastic gate scaling and stratified sampling tests
# ---------------------------------------------------------------------------


def test_online_gate_mdd_ms_and_workload_scaled_floor():
    """Exact single-shot heteroscedastic online MDD_gate and workload scaling."""
    from statistics import NormalDist

    from fogbus6_core.pramana import (
        normal_quantile,
        online_gate_mdd_ms,
        workload_scaled_gate_mdd_ms,
    )

    nd = NormalDist()
    expected_hetero = (nd.inv_cdf(1.0 - 0.05 / 2.0) + nd.inv_cdf(0.80)) * math.hypot(
        0.7354, 6.88
    )
    got_hetero = online_gate_mdd_ms(sigma_fused_ms=0.7354, sigma_dist_ms=6.88)
    assert got_hetero == pytest.approx(expected_hetero, rel=1e-12)
    assert got_hetero == pytest.approx(19.384705, rel=1e-5)
    assert normal_quantile(0.975) == nd.inv_cdf(0.975)

    # Zero noise returns 0.0; one-sided noise stays strictly positive.
    assert online_gate_mdd_ms(sigma_fused_ms=0.0, sigma_dist_ms=0.0) == 0.0
    assert online_gate_mdd_ms(sigma_fused_ms=1.0, sigma_dist_ms=0.0) > 0.0
    assert online_gate_mdd_ms(sigma_fused_ms=0.0, sigma_dist_ms=1.0) > 0.0

    # Family-wise multiplicity raises the threshold monotonically.
    nc14 = online_gate_mdd_ms(
        sigma_fused_ms=0.7354, sigma_dist_ms=6.88, n_comparisons=14
    )
    assert nc14 > got_hetero

    # Equal-variance single-shot matches bonferroni_z_mdd scaled to n_s = 1.
    mdd_ns4, _ = bonferroni_z_mdd(sigma_ms=0.7354, n_samples=4, policies=2)
    mdd_ns1 = online_gate_mdd_ms(sigma_fused_ms=0.7354, sigma_dist_ms=0.7354)
    assert mdd_ns1 == pytest.approx(mdd_ns4 * 2.0, rel=1e-12)

    # Workload-scaled heteroscedastic floor scales smoothly with predicted makespan.
    ws_small = workload_scaled_gate_mdd_ms(10.0, 12.0)
    ws_large = workload_scaled_gate_mdd_ms(150.0, 180.0)
    assert ws_large > ws_small > 0.0
    expected_ws = online_gate_mdd_ms(
        sigma_fused_ms=0.35 + 0.035 * 150.0,
        sigma_dist_ms=0.55 + 0.085 * 180.0,
    )
    assert ws_large == pytest.approx(expected_ws, rel=1e-12)
    # Negative predictions clamp to 0.0 -> sigma0 baseline floor.
    assert workload_scaled_gate_mdd_ms(-5.0, -2.0) == pytest.approx(
        online_gate_mdd_ms(sigma_fused_ms=0.35, sigma_dist_ms=0.55), rel=1e-12
    )

    # Input validation.
    for bad_kwargs in (
        {"sigma_fused_ms": -0.1, "sigma_dist_ms": 1.0},
        {"sigma_fused_ms": 1.0, "sigma_dist_ms": -0.1},
        {"sigma_fused_ms": math.nan, "sigma_dist_ms": 1.0},
        {"sigma_fused_ms": 1.0, "sigma_dist_ms": 1.0, "alpha": 0.0},
        {"sigma_fused_ms": 1.0, "sigma_dist_ms": 1.0, "alpha": 1.0},
        {"sigma_fused_ms": 1.0, "sigma_dist_ms": 1.0, "power": 0.0},
        {"sigma_fused_ms": 1.0, "sigma_dist_ms": 1.0, "n_comparisons": 0},
        {"sigma_fused_ms": True, "sigma_dist_ms": 1.0},
    ):
        with pytest.raises(GateError):
            online_gate_mdd_ms(**bad_kwargs)
    with pytest.raises(GateError):
        workload_scaled_gate_mdd_ms(math.inf, 10.0)
    with pytest.raises(GateError):
        workload_scaled_gate_mdd_ms(10.0, 10.0, rel_sigma_dist=-0.1)


def test_amdahl_partial_scaling_and_single_startup_fusion():
    """T_amd bracket, eta=1 recovery, w_u scaling, and 1x fused startup."""
    from fogbus6_core.continuum import (
        ContinuumProfile,
        build_state,
        get_workload,
        make_snapshot,
    )
    from fogbus6_core.intelligence.symbolic_advisor import (
        SymbolicAutoTunerPlugin,
    )
    from fogbus6_core.pramana import FORM_AMDAHL, FORM_MULTIPLICATIVE

    snap = micro_snapshot()
    spec = physical_spec()

    # Default bounded interval pairs FORM_MULTIPLICATIVE with FORM_AMDAHL.
    rep = certify(
        micro_graph(tasks=4, compute_ms=10.0),
        snap,
        spec,
        sigma_ep_ms=0.1,
        n_samples=8,
    )
    d = rep.detail["delta"]
    assert rep.delta_basis == "bounded"
    assert d["alternative_form"] == "amdahl"
    assert d["lower_basis"] == FORM_AMDAHL
    assert d["upper_basis"] == FORM_MULTIPLICATIVE
    assert d["amdahl_partial_ms"] == pytest.approx(
        0.50 * d["multiplicative_rate_ms"], rel=1e-12
    )
    assert "additive_overhead_ms" in d and d["additive_overhead_ms"] > 0.0

    # At eta = 1.0, T_amd recovers T_mult identically.
    rep_eta1 = certify(
        micro_graph(tasks=4, compute_ms=10.0),
        snap,
        spec,
        sigma_ep_ms=0.1,
        n_samples=8,
        amdahl_eta=1.0,
    )
    d1 = rep_eta1.detail["delta"]
    assert d1["amdahl_partial_ms"] == pytest.approx(
        d1["multiplicative_rate_ms"], rel=1e-12
    )
    assert d1["interval_width_ratio"] == pytest.approx(1.0, rel=1e-12)

    # Inter-host range under T_amd scales proportionally with task work w_u.
    rep_20 = certify(
        micro_graph(tasks=4, compute_ms=20.0),
        snap,
        spec,
        sigma_ep_ms=0.1,
        n_samples=8,
    )
    assert rep_20.detail["delta"]["amdahl_partial_ms"] == pytest.approx(
        2.0 * d["amdahl_partial_ms"], rel=1e-12
    )

    # Pinning FORM_AMDAHL produces a point certificate with delta_basis="model_amdahl_partial".
    pinned_amd = certify(
        micro_graph(tasks=4, compute_ms=10.0),
        snap,
        spec,
        sigma_ep_ms=0.1,
        n_samples=8,
        delta_basis=FORM_AMDAHL,
    )
    assert pinned_amd.delta_basis == FORM_AMDAHL
    assert pinned_amd.delta_lower_ms == pinned_amd.delta_upper_ms
    assert pinned_amd.delta_lower_ms == pytest.approx(
        d["amdahl_partial_ms"], rel=1e-12
    )
    assert pinned_amd.detail["delta"]["pinned_form"] == FORM_AMDAHL

    # Single-container fusion charges container startup 1x (not 4x or 6x).
    emu_snap = make_snapshot(build_state(ContinuumProfile.emulated()))
    base_spec = SymbolicAutoTunerPlugin().default_spec()
    w1_fused = certify(
        get_workload("W1").graph,
        emu_snap,
        base_spec,
        sigma_ep_ms=0.7354,
        n_samples=4,
        candidate_family="fused",
        require_separable=False,
    )
    w1_d = w1_fused.detail["delta"]
    assert w1_d["fused_single_startup"] is True
    # 4 tasks x 0.008 ms, rates 1..6: mult = 0.032*(1 - 1/6) = 0.026667 ms, amd(0.5) = 0.013333 ms.
    assert w1_fused.delta_lower_ms == pytest.approx(0.032 * (5.0 / 6.0) * 0.5, rel=1e-9)
    assert w1_fused.delta_upper_ms == pytest.approx(0.032 * (5.0 / 6.0), rel=1e-9)
    assert w1_fused.separable is False
    # Even under legacy additive form, fused startup is charged ONCE (4.424 ms), not 4x (17.70 ms).
    expected_single_startup_add = DISPATCH_MS * (6.0 / 1.0 - 1.0)
    assert w1_d["additive_overhead_ms"] == pytest.approx(
        expected_single_startup_add, rel=1e-12
    )

    # Same single-startup invariant on a 6-task serial chain (1x instead of 6x).
    chain6 = TaskGraph.chain([f"c{i}" for i in range(6)], 0.008, edge_bytes=256.0)
    chain6_fused = certify(
        chain6,
        emu_snap,
        base_spec,
        sigma_ep_ms=0.7354,
        n_samples=4,
        candidate_family="fused",
        alternative_form="additive",
        require_separable=False,
    )
    assert chain6_fused.detail["delta"]["additive_overhead_ms"] == pytest.approx(
        expected_single_startup_add, rel=1e-12
    )

    # Validation checks.
    with pytest.raises(CertificationError, match="alternative_form"):
        certify(micro_graph(), snap, spec, sigma_ep_ms=0.1, n_samples=8, alternative_form="cubic")
    with pytest.raises(CertificationError, match="amdahl_eta"):
        certify(micro_graph(), snap, spec, sigma_ep_ms=0.1, n_samples=8, amdahl_eta=0.0)
    with pytest.raises(CertificationError, match="amdahl_mu_ref"):
        certify(micro_graph(), snap, spec, sigma_ep_ms=0.1, n_samples=8, amdahl_mu_ref=-1.0)


def test_eligible_host_imbalance_alignment():
    """Objective imbalance excludes masked-out zero-load actors when enabled."""
    from fogbus6_core.pramana import placement_metrics

    state = cross_tier_state()
    snap = build_snapshot(state, snapshot_id="snap-elig-imb")
    graph = TaskGraph.independent(["t0", "t1"], 10.0)
    spec = physical_spec(
        tier_mask={"*": ("fog",)},
        weights_shaping={"imbalance": 1.0},
    )
    balanced_placement = {"t0": "fog0", "t1": "fog1"}
    ms_rep = evaluate_makespan(graph, balanced_placement, state)

    # Over eligible hosts {fog0, fog1}, a 50/50 split has exactly 0.0 imbalance;
    # over all 6 hosts, 4 excluded zero-load hosts induce raw CoV = sqrt(4/2) = sqrt(2),
    # or normalized iota = sqrt(2/5) under imbalance_scale="normalized" (default).
    m_elig = placement_metrics(
        graph, balanced_placement, ms_rep, state, eligible_hosts=("fog0", "fog1")
    )
    m_all_norm = placement_metrics(graph, balanced_placement, ms_rep, state)
    m_all_raw = placement_metrics(
        graph, balanced_placement, ms_rep, state, imbalance_scale="raw_cov"
    )
    assert m_elig.load_imbalance == pytest.approx(0.0, abs=1e-12)
    assert m_all_norm.load_imbalance == pytest.approx(math.sqrt(2.0 / 5.0), rel=1e-12)
    assert m_all_raw.load_imbalance == pytest.approx(math.sqrt(2.0), rel=1e-12)

    rep_elig = certify(
        graph,
        snap,
        spec,
        sigma_ep_ms=0.1,
        n_samples=8,
        normalize_imbalance_over_eligible=True,
        require_separable=False,
    )
    rep_all_norm = certify(
        graph,
        snap,
        spec,
        sigma_ep_ms=0.1,
        n_samples=8,
        normalize_imbalance_over_eligible=False,
        require_separable=False,
    )
    rep_all_raw = certify(
        graph,
        snap,
        spec,
        sigma_ep_ms=0.1,
        n_samples=8,
        normalize_imbalance_over_eligible=False,
        imbalance_scale="raw_cov",
        require_separable=False,
    )
    obj_elig = rep_elig.detail["objective"]
    obj_all_norm = rep_all_norm.detail["objective"]
    obj_all_raw = rep_all_raw.detail["objective"]
    assert obj_elig["eligible_hosts"] == ["fog0", "fog1"]
    assert obj_elig["normalize_imbalance_over_eligible"] is True
    assert obj_elig["imbalance_scale"] == "normalized"
    assert obj_all_raw["imbalance_scale"] == "raw_cov"
    assert "H_elig" in obj_elig["imbalance_definition"]
    assert "iota_elig" in obj_elig["imbalance_definition"]
    assert "legacy ReinFog" in obj_all_raw["imbalance_definition"]
    assert "overload_definition" in obj_elig
    # Under eligible-host normalization (|H_elig| = 2, sqrt(1) = 1), balanced
    # (fog0, fog1) has 0.0 and concentrated (fog0, fog0) has 1.0 -> spread = 1.0;
    # over all 6 hosts normalized spread is 1.0 - sqrt(2/5) and raw_cov spread is
    # sqrt(5) - sqrt(2).
    assert obj_elig["spread_shaping"] == pytest.approx(1.0, rel=1e-12)
    assert obj_all_norm["spread_shaping"] == pytest.approx(
        1.0 - math.sqrt(2.0 / 5.0), rel=1e-12
    )
    assert obj_all_raw["spread_shaping"] == pytest.approx(
        math.sqrt(5.0) - math.sqrt(2.0), rel=1e-12
    )


def test_m1_imbalance_scale_cluster_size_invariance_and_raw_cov_ratio():
    """M1: normalized iota_elig is invariant across N in {6, 14, 24} and scales by sqrt(|H_elig|-1) vs raw_cov."""
    from fogbus6_core.pramana import placement_metrics

    graph = TaskGraph.chain(["t0", "t1", "t2", "t3"], 20.0, edge_bytes=4096.0)
    spec_imb = physical_spec(weights_shaping={"imbalance": 0.25})

    one_hot_norm_values = []
    one_hot_raw_values = []
    for n_hosts in (6, 14, 24):
        hosts = tuple(f"h{i:02d}" for i in range(n_hosts))
        rates = tuple(1.0 + 0.5 * (i % 3) for i in range(n_hosts))
        st = ContinuumState(
            generation=1,
            timestamp_ms=0.0,
            nodes=_nodes(hosts, tier="fog", rates=rates, capacity_ms=4000.0),
            links=_links(hosts, latency_ms=1.0, bandwidth=125_000.0),
        )
        snap = build_snapshot(st, snapshot_id=f"snap-n{n_hosts}")
        one_hot_pl = {t: hosts[0] for t in graph.task_names}
        ms_rep = evaluate_makespan(graph, one_hot_pl, st)
        pm_norm = placement_metrics(
            graph, one_hot_pl, ms_rep, st, eligible_hosts=hosts, imbalance_scale="normalized"
        )
        pm_raw = placement_metrics(
            graph, one_hot_pl, ms_rep, st, eligible_hosts=hosts, imbalance_scale="raw_cov"
        )
        one_hot_norm_values.append(pm_norm.load_imbalance)
        one_hot_raw_values.append(pm_raw.load_imbalance)
        assert pm_norm.load_imbalance == pytest.approx(1.0, rel=1e-12)
        assert pm_raw.load_imbalance == pytest.approx(math.sqrt(n_hosts - 1), rel=1e-12)

        rep_norm = certify(
            graph,
            snap,
            spec_imb,
            sigma_ep_ms=0.7354,
            n_samples=4,
            placement_sample_limit=256,
            rng_seed=7,
            require_separable=False,
            imbalance_scale="normalized",
        )
        rep_raw = certify(
            graph,
            snap,
            spec_imb,
            sigma_ep_ms=0.7354,
            n_samples=4,
            placement_sample_limit=256,
            rng_seed=7,
            require_separable=False,
            imbalance_scale="raw_cov",
        )
        scale_factor = math.sqrt(n_hosts - 1)
        assert rep_norm.detail["objective"]["imbalance_scale"] == "normalized"
        assert rep_raw.detail["objective"]["imbalance_scale"] == "raw_cov"
        assert rep_norm.detail["replay"]["imbalance_scale"] == "normalized"
        assert rep_raw.detail["replay"]["imbalance_scale"] == "raw_cov"
        assert rep_raw.detail["objective"]["spread_shaping"] == pytest.approx(
            rep_norm.detail["objective"]["spread_shaping"] * scale_factor,
            rel=1e-12,
        )
        assert rep_raw.kappa == pytest.approx(rep_norm.kappa * scale_factor, rel=1e-12)

    assert all(val == pytest.approx(1.0, rel=1e-12) for val in one_hot_norm_values)
    assert one_hot_raw_values == pytest.approx(
        [math.sqrt(5.0), math.sqrt(13.0), math.sqrt(23.0)], rel=1e-12
    )

    with pytest.raises(CertificationError, match="imbalance_scale"):
        certify(
            graph,
            micro_snapshot(),
            spec_imb,
            sigma_ep_ms=0.1,
            n_samples=4,
            imbalance_scale="zscore",
        )


def test_stratified_sampling_101_task_14_host_frontier_and_regret():
    """Stratified sampling finds the Fog/Cloud frontier on a 101-task, 14-host DAG."""
    from fogbus6_core.pramana.certificate import (
        _additive_form_state,
        _evaluate_certify_batch,
        _placement_matrix,
    )

    # 14-host heterogeneous continuum:
    # 4 slow Pi-4B (mu=0.17), 4 Pi-5B (mu=0.60), 2 Fog (mu=1.40), 4 Cloud (mu=0.85).
    host_specs = [
        ("edge_pi4_0", "edge", 0.17),
        ("edge_pi4_1", "edge", 0.17),
        ("edge_pi4_2", "edge", 0.17),
        ("edge_pi4_3", "edge", 0.17),
        ("edge_pi5_0", "edge", 0.60),
        ("edge_pi5_1", "edge", 0.60),
        ("edge_pi5_2", "edge", 0.60),
        ("edge_pi5_3", "edge", 0.60),
        ("fog0", "fog", 1.40),
        ("fog1", "fog", 1.40),
        ("cloud0", "cloud", 0.85),
        ("cloud1", "cloud", 0.85),
        ("cloud2", "cloud", 0.85),
        ("cloud3", "cloud", 0.85),
    ]
    nodes = tuple(
        NodeState(
            host_id=h,
            tier=t,
            cpu_cores=4,
            service_rate=r,
            capacity_ms=2_000.0,
        )
        for h, t, r in host_specs
    )
    tier_of = {h: t for h, t, _ in host_specs}
    pair_lat = {
        ("edge", "edge"): 1.0,
        ("edge", "fog"): 2.0,
        ("fog", "edge"): 2.0,
        ("fog", "fog"): 0.5,
        ("fog", "cloud"): 5.0,
        ("cloud", "fog"): 5.0,
        ("edge", "cloud"): 7.0,
        ("cloud", "edge"): 7.0,
        ("cloud", "cloud"): 1.0,
    }
    links = tuple(
        LinkState(
            src=src,
            dst=dst,
            latency_ms=pair_lat[(tier_of[src], tier_of[dst])],
            bandwidth_bytes_per_ms=125_000.0,
        )
        for src, _, _ in host_specs
        for dst, _, _ in host_specs
        if src != dst
    )
    state14 = ContinuumState(
        generation=1, timestamp_ms=0.0, nodes=nodes, links=links
    )
    snap14 = build_snapshot(state14, snapshot_id="snap-14host-stratified")

    # 101-task fork-join DAG: entry -> 10 branches of 10 tasks (1 + 100 = 101).
    tasks = [Task("entry", 10.0)]
    edges = []
    for b in range(10):
        prev = "entry"
        for s in range(10):
            name = f"b{b}_t{s}"
            tasks.append(Task(name, 10.0))
            edges.append(Edge(prev, name, 4096.0))
            prev = name
    graph101 = TaskGraph(tasks=tuple(tasks), edges=tuple(edges))
    assert len(graph101.tasks) == 101

    heavy_shaped = ControlSpec(
        spec_id="heavy-shaped-stratified",
        weights_physical={"response": 1.0},
        weights_shaping={"imbalance": 10.0, "overload": 10.0},
    )

    rep_strat = certify(
        graph101,
        snap14,
        heavy_shaped,
        sigma_ep_ms=0.7354,
        n_samples=4,
        placement_sample_limit=1500,
        rng_seed=42,
        sampling_strategy="stratified",
    )
    rep_unif = certify(
        graph101,
        snap14,
        heavy_shaped,
        sigma_ep_ms=0.7354,
        n_samples=4,
        placement_sample_limit=1500,
        rng_seed=42,
        sampling_strategy="uniform",
    )

    assert rep_strat.samples == 1500
    assert rep_unif.samples == 1500

    # Stratum metadata and unbiased rho_uniform_stratum are recorded.
    s_info = rep_strat.detail["placement_set"]["sampling"]
    assert s_info["strategy"] == "stratified"
    assert s_info["strata"]["strategy"] == "stratified"
    assert s_info["anchor"] > 0
    assert s_info["frontier"] > 0
    assert s_info["extreme"] > 0
    assert s_info["uniform"] >= 750
    assert (
        s_info["anchor"] + s_info["frontier"] + s_info["extreme"] + s_info["uniform"]
        == 1500
    )
    assert s_info["rho_uniform_stratum"] is not None
    assert rep_strat.detail["objective"]["rho_uniform_stratum"] == pytest.approx(
        s_info["rho_uniform_stratum"], rel=1e-12
    )
    assert rep_strat.detail["objective"]["regret_top1_ms"] == pytest.approx(
        rep_strat.detail["objective"]["top1_regret_ms"], rel=1e-12
    )

    # Compare the actual frontier (min makespan) discovered by stratified vs uniform.
    feas14 = feasible_hosts(graph101, snap14, heavy_shaped)
    _, ov_b, _, _ = _additive_form_state(
        state14, DEFAULT_PARAMS, overhead_scale_ms=DEFAULT_PARAMS.dispatch_ms
    )
    mat_s, _ = _placement_matrix(
        graph101, feas14, state14,
        placement_sample_limit=1500, rng_seed=42, sampling_strategy="stratified",
    )
    mat_u, _ = _placement_matrix(
        graph101, feas14, state14,
        placement_sample_limit=1500, rng_seed=42, sampling_strategy="uniform",
    )
    ms_s = _evaluate_certify_batch(graph101, mat_s, state14, ov_b, DEFAULT_PARAMS)[0]
    ms_u = _evaluate_certify_batch(graph101, mat_u, state14, ov_b, DEFAULT_PARAMS)[0]

    # Stratified avoids Pi-4B bottlenecks and discovers a drastically lower frontier makespan
    # as well as the true all-on-Pi-4B same-wave worst case (~3009.73 ms vs ~736 ms uniform,
    # >4x ratio without the earlier cross-wave antichain double-counting inflation).
    assert float(ms_s.min()) < 0.55 * float(ms_u.min())
    assert float(ms_s.max()) > 3.5 * float(ms_u.max())
    # Stratified exposes high top-1 regret (~46.45 ms vs ~40.00 ms uniform under
    # same-wave contention) and high kappa on the misaligned heavy-shaping spec.
    assert rep_strat.detail["objective"]["regret_top1_ms"] > 40.0
    assert (
        rep_strat.detail["objective"]["regret_top1_ms"]
        > rep_unif.detail["objective"]["regret_top1_ms"]
    )
    assert rep_strat.kappa > 1.0
    assert rep_strat.passed is False

    # Deterministic replay for stratified strategy.
    rep_strat_again = certify(
        graph101,
        snap14,
        heavy_shaped,
        sigma_ep_ms=0.7354,
        n_samples=4,
        placement_sample_limit=1500,
        rng_seed=42,
        sampling_strategy="stratified",
    )
    assert rep_strat_again.detail["replay"]["sampling_strategy"] == "stratified"
    assert (
        rep_strat_again.delta_lower_ms,
        rep_strat_again.delta_upper_ms,
        rep_strat_again.kappa,
        rep_strat_again.rho,
        rep_strat_again.detail["objective"]["regret_top1_ms"],
    ) == (
        rep_strat.delta_lower_ms,
        rep_strat.delta_upper_ms,
        rep_strat.kappa,
        rep_strat.rho,
        rep_strat.detail["objective"]["regret_top1_ms"],
    )

    with pytest.raises(CertificationError, match="sampling_strategy"):
        certify(
            graph101,
            snap14,
            heavy_shaped,
            sigma_ep_ms=0.7354,
            n_samples=4,
            placement_sample_limit=64,
            sampling_strategy="halton",
        )


# ---------------------------------------------------------------------------
# 12. Exact piecewise hull, hysteresis, and memory-fit guard tests
# ---------------------------------------------------------------------------


def _brute_force_amdahl_delta_grid(
    graph: TaskGraph,
    state: ContinuumState,
    spec: ControlSpec,
    *,
    params: ModelParams,
    etas: list[float],
    amdahl_mu_ref: float = 1.0,
    fused_dispatch: bool = False,
) -> tuple[float, float, list[float]]:
    """Independent brute-force evaluator of Delta(eta) across an explicit eta grid."""
    import numpy as np

    from fogbus6_core.pramana.certificate import (
        _additive_form_state,
        _evaluate_certify_batch,
        _placement_matrix,
    )

    feas = feasible_hosts(graph, build_snapshot(state, snapshot_id="bf"), spec)
    matrix, _ = _placement_matrix(
        graph,
        feas,
        state,
        placement_sample_limit=None,
        rng_seed=0,
        candidate_family="fused" if fused_dispatch else "all",
        params=params,
    )
    _, ov_b, _, _ = _additive_form_state(
        state, params, overhead_scale_ms=params.dispatch_ms
    )
    deltas: list[float] = []
    for eta in etas:
        _, ms_amd, *_ = _evaluate_certify_batch(
            graph,
            matrix,
            state,
            ov_b,
            params,
            fused_dispatch=fused_dispatch,
            amdahl_eta=float(eta),
            amdahl_mu_ref=amdahl_mu_ref,
        )
        deltas.append(float(np.max(ms_amd) - np.min(ms_amd)))
    return min(deltas), max(deltas), deltas


def test_r3_c1_counterexample1_interior_zero_minimum():
    """C1 Counterexample 1: serial chain with interior crossing Delta(0.80) == 0.0.

    u1 -> u2 with w1 = w2 = 20 ms, mu_ref = 1, Fog mu = 1.0, Edge mu = 0.5,
    link(edge -> fog) = 16 ms, cno_overhead = 0, contention_enabled = False,
    masks u1:{edge}, u2:{edge, fog}. Endpoint evaluations give Delta(0.5)=6.00 ms
    and Delta(1.0)=4.00 ms, while at interior eta=0.80 both placements have
    identical makespan (Delta(0.80)=0.00 ms), so exact envelope reports
    delta_lower_ms == 0.0 (separable is False) and delta_upper_ms == 6.0.
    """
    import numpy as np

    nodes = (
        NodeState(
            host_id="fog0",
            tier="fog",
            cpu_cores=4,
            service_rate=1.0,
            queue_backlog_ms=0.0,
        ),
        NodeState(
            host_id="edge0",
            tier="edge",
            cpu_cores=4,
            service_rate=0.5,
            queue_backlog_ms=0.0,
        ),
    )
    links = (
        LinkState(
            src="edge0",
            dst="fog0",
            latency_ms=16.0,
            bandwidth_bytes_per_ms=125_000.0,
        ),
        LinkState(
            src="fog0",
            dst="edge0",
            latency_ms=16.0,
            bandwidth_bytes_per_ms=125_000.0,
        ),
    )
    state = ContinuumState(
        generation=1, timestamp_ms=0.0, nodes=nodes, links=links
    )
    snap = build_snapshot(state, snapshot_id="snap-amdahl-ce1")
    graph = TaskGraph(
        tasks=(Task("u1", 20.0), Task("u2", 20.0)),
        edges=(Edge("u1", "u2", 0.0),),
    )
    spec = physical_spec(
        tier_mask={"u1": ("edge",), "u2": ("edge", "fog")},
    )
    params = ModelParams(cno_overhead=0.0, contention_enabled=False)
    report = certify(
        graph,
        snap,
        spec,
        sigma_ep_ms=0.5,
        n_samples=8,
        params=params,
        amdahl_eta=0.50,
        amdahl_mu_ref=1.0,
    )
    delta_d = report.detail["delta"]
    assert delta_d["amdahl_partial_ms"] == pytest.approx(6.0, rel=1e-12)
    assert delta_d["multiplicative_rate_ms"] == pytest.approx(4.0, rel=1e-12)
    assert report.delta_lower_ms == 0.0
    assert report.delta_upper_ms == pytest.approx(6.0, rel=1e-12)
    assert report.separable is False
    assert delta_d["lower_basis"] == "model_amdahl_envelope"
    assert delta_d["upper_basis"] == "model_amdahl_partial"

    # Cross-check against brute-force 10,001-point grid (includes eta=0.80 exactly).
    etas = np.linspace(0.5, 1.0, 10_001)
    s_edge = (1.0 - etas) + etas / 0.5
    s_fog = (1.0 - etas) + etas / 1.0
    j_ee = 2.0 * params.dispatch_ms + 40.0 * s_edge
    j_ef = 2.0 * params.dispatch_ms + 20.0 * s_edge + 16.0 + 20.0 * s_fog
    grid_delta = np.abs(j_ee - j_ef)
    assert report.delta_lower_ms == pytest.approx(float(np.min(grid_delta)), abs=1e-12)
    assert report.delta_upper_ms == pytest.approx(float(np.max(grid_delta)), abs=1e-12)


def test_r3_c1_counterexample2_fork_join_interior_maximum_matches_dense_grid():
    """C1 Counterexample 2: 3-task fork-join with strict interior maximum of Delta(eta).

    Uses w=(10.57, 82.07, 76.32) ms and 4 hosts mu=(1.063, 1.908, 0.943, 1.309)
    where parallel branch crossover in the fastest placement creates a strict
    interior maximum exceeding max(Delta(0.5), Delta(1.0)), verified against a
    10,001-point brute-force grid to < 1e-9.
    """
    import numpy as np

    w = (10.57, 82.07, 76.32)
    mu = (1.063, 1.908, 0.943, 1.309)
    hosts = ("h0", "h1", "h2", "h3")
    tiers = ("fog", "cloud", "edge", "fog")
    # Choose lat(h2->h1) so the two branches cross at exact grid point eta* = 0.75.
    eta_star = 0.75
    s1_star = (1.0 - eta_star) + eta_star / mu[1]
    s2_star = (1.0 - eta_star) + eta_star / mu[2]
    lat_21 = w[1] * s1_star - w[0] * s2_star
    lat_matrix = [
        [0.0, 5.0, 5.0, 5.0],
        [5.0, 0.0, 5.0, 120.0],
        [5.0, lat_21, 0.0, 5.0],
        [5.0, 5.0, 5.0, 0.0],
    ]
    nodes = tuple(
        NodeState(
            host_id=hosts[i],
            tier=tiers[i],
            cpu_cores=4,
            service_rate=mu[i],
            queue_backlog_ms=0.0,
        )
        for i in range(4)
    )
    links = tuple(
        LinkState(
            src=hosts[i],
            dst=hosts[j],
            latency_ms=lat_matrix[i][j],
            bandwidth_bytes_per_ms=125_000.0,
        )
        for i in range(4)
        for j in range(4)
        if i != j
    )
    state = ContinuumState(
        generation=1, timestamp_ms=0.0, nodes=nodes, links=links
    )
    snap = build_snapshot(state, snapshot_id="snap-amdahl-ce2")
    graph = TaskGraph(
        tasks=(Task("u0", w[0]), Task("u1", w[1]), Task("u2", w[2])),
        edges=(Edge("u0", "u2", 0.0), Edge("u1", "u2", 0.0)),
    )
    spec = physical_spec(
        tier_mask={"u0": ("edge",), "u1": ("fog", "cloud"), "u2": ("fog", "cloud")},
    )
    params = ModelParams(cno_overhead=0.0, contention_enabled=False)
    report = certify(
        graph,
        snap,
        spec,
        sigma_ep_ms=0.5,
        n_samples=8,
        params=params,
        amdahl_eta=0.50,
        amdahl_mu_ref=1.0,
    )
    d = report.detail["delta"]
    endpoint_max = max(d["multiplicative_rate_ms"], d["amdahl_partial_ms"])
    assert report.delta_upper_ms > endpoint_max + 4.0
    assert d["upper_basis"] == "model_amdahl_envelope"

    # Brute-force 10,001-point dense grid over [0.5, 1.0].
    etas = np.linspace(0.5, 1.0, 10_001)
    s = np.asarray([(1.0 - etas) + etas / m for m in mu], dtype=np.float64)
    placements = [(2, a1, a2) for a1 in (0, 1, 3) for a2 in (0, 1, 3)]
    j_mat = np.empty((len(placements), etas.size), dtype=np.float64)
    disp = params.dispatch_ms
    for row_i, (a0, a1, a2) in enumerate(placements):
        b0 = disp + w[0] * s[a0] + lat_matrix[a0][a2]
        b1 = disp + w[1] * s[a1] + lat_matrix[a1][a2]
        j_mat[row_i] = np.maximum(b0, b1) + disp + w[2] * s[a2]
    grid_delta = np.max(j_mat, axis=0) - np.min(j_mat, axis=0)
    grid_min = float(np.min(grid_delta))
    grid_max = float(np.max(grid_delta))
    assert abs(report.delta_lower_ms - grid_min) < 1e-9
    assert abs(report.delta_upper_ms - grid_max) < 1e-9

    # Also test unmasked 4-host fork-join with contention, queues, and cno_overhead.
    rng = np.random.default_rng(7)
    raw_m = rng.uniform(0.0, 120.0, size=(4, 4))
    sym_lat = 0.5 * (raw_m + raw_m.T)
    np.fill_diagonal(sym_lat, 0.0)
    queues = (8.5, 22.0, 1.5, 14.0)
    nodes_u = tuple(
        NodeState(
            host_id=hosts[i],
            tier="edge",
            cpu_cores=1,
            service_rate=mu[i],
            queue_backlog_ms=queues[i],
        )
        for i in range(4)
    )
    links_u = tuple(
        LinkState(
            src=hosts[i],
            dst=hosts[j],
            latency_ms=float(sym_lat[i, j]),
            bandwidth_bytes_per_ms=125_000.0,
        )
        for i in range(4)
        for j in range(4)
        if i != j
    )
    state_u = ContinuumState(
        generation=1, timestamp_ms=0.0, nodes=nodes_u, links=links_u
    )
    snap_u = build_snapshot(state_u, snapshot_id="snap-amdahl-ce2-unmasked")
    params_u = ModelParams(cno_overhead=0.1, contention_enabled=True)
    rep_u = certify(
        graph,
        snap_u,
        physical_spec(),
        sigma_ep_ms=0.5,
        n_samples=8,
        params=params_u,
        amdahl_eta=0.50,
        amdahl_mu_ref=1.0,
    )
    bf_min, bf_max, _ = _brute_force_amdahl_delta_grid(
        graph,
        state_u,
        physical_spec(),
        params=params_u,
        etas=np.linspace(0.5, 1.0, 201).tolist(),
    )
    # Exact envelope must bracket every grid point and be tight within step*slope.
    assert rep_u.delta_lower_ms <= bf_min + 1e-11
    assert rep_u.delta_upper_ms >= bf_max - 1e-11
    assert abs(rep_u.delta_lower_ms - bf_min) < 0.1
    assert abs(rep_u.delta_upper_ms - bf_max) < 0.1

    # Fused dispatch path also computes the exact envelope cleanly.
    rep_fused = certify(
        graph,
        snap_u,
        physical_spec(),
        sigma_ep_ms=0.5,
        n_samples=8,
        params=params_u,
        candidate_family="fused",
        require_separable=False,
    )
    bf_fmin, bf_fmax, _ = _brute_force_amdahl_delta_grid(
        graph,
        state_u,
        physical_spec(),
        params=params_u,
        etas=np.linspace(0.5, 1.0, 201).tolist(),
        fused_dispatch=True,
    )
    assert rep_fused.delta_lower_ms <= bf_fmin + 1e-11
    assert rep_fused.delta_upper_ms >= bf_fmax - 1e-11
    assert abs(rep_fused.delta_lower_ms - bf_fmin) < 0.05
    assert abs(rep_fused.delta_upper_ms - bf_fmax) < 0.05


def test_r3_c6_zero_load_eligible_imbalance_guard():
    """C6: mean_l == 0.0 with LOAD_IMBALANCE_OFFSET == 0.0 returns imbalance 0.0; mean_l < 0 raises."""
    import numpy as np

    from fogbus6_core.pramana import placement_metrics
    from fogbus6_core.pramana.certificate import (
        _additive_form_state,
        _evaluate_certify_batch,
        _normalised_imbalance,
    )

    # Scalar helper: all-zero eligible loads -> 0.0 (both scales).
    assert _normalised_imbalance({"h0": 0.0, "h1": 0.0}) == 0.0
    assert _normalised_imbalance(
        {"h0": 0.0, "h1": 0.0}, imbalance_scale="raw_cov"
    ) == 0.0
    assert (
        _normalised_imbalance(
            {"h0": 0.0, "h1": 0.0, "h2": 10.0}, eligible_hosts=("h0", "h1")
        )
        == 0.0
    )
    # Negative mean still raises CertificationError.
    with pytest.raises(CertificationError, match="load imbalance is undefined"):
        _normalised_imbalance({"h0": -1.0, "h1": 0.0})

    # Batch evaluator: row placing all tasks outside eligible_indices on idle cluster.
    hosts = ("h0", "h1", "h2")
    state = ContinuumState(
        generation=1,
        timestamp_ms=0.0,
        nodes=_nodes(hosts, rates=(1.0, 1.0, 1.0)),
        links=_links(hosts, latency_ms=1.0),
    )
    graph = TaskGraph.chain(["t0", "t1"], 5.0)
    _, ov_b, _, _ = _additive_form_state(
        state, DEFAULT_PARAMS, overhead_scale_ms=DEFAULT_PARAMS.dispatch_ms
    )
    # Row 0: both tasks on h2 (outside eligible_indices=[0, 1]) -> mean_l == 0.0.
    # Row 1: both tasks on h0 (inside eligible_indices=[0, 1]) -> imbalance == 1.0.
    # Row 2: one on h0, one on h1 -> imbalance == 0.0.
    matrix = np.asarray([[2, 2], [0, 0], [0, 1]], dtype=np.int32)
    elig_idx = np.asarray([0, 1], dtype=np.int64)
    _, _, _, _, _, imb_norm, _ = _evaluate_certify_batch(
        graph,
        matrix,
        state,
        ov_b,
        DEFAULT_PARAMS,
        eligible_indices=elig_idx,
        normalize_imbalance_over_eligible=True,
        imbalance_scale="normalized",
    )
    assert imb_norm[0] == 0.0
    assert imb_norm[1] == pytest.approx(1.0, rel=1e-12)
    assert imb_norm[2] == pytest.approx(0.0, abs=1e-12)

    # placement_metrics scalar path with all tasks placed outside eligible_hosts.
    pl_out = {"t0": "h2", "t1": "h2"}
    ms_rep = evaluate_makespan(graph, pl_out, state)
    pm = placement_metrics(
        graph, pl_out, ms_rep, state, eligible_hosts=("h0", "h1")
    )
    assert pm.load_imbalance == 0.0


def test_r3_m9_zero_over_zero_kappa_and_constant_reward_ties():
    """m9: 0/0 kappa is 0.0 (not unbounded), and reward ties on distinct J count as non-concordant."""
    # 1. Zero physical spread and zero shaping spread -> kappa == 0.0, kappa_unbounded is False.
    tied_rows = (
        _metric(10.0, imbalance=0.25, overload=0.0),
        _metric(10.0, imbalance=0.25, overload=0.0),
    )
    cond_00 = certify_objective(
        physical_spec(weights_shaping={"imbalance": 1.0}), tied_rows
    )
    assert cond_00.spread_physical == 0.0
    assert cond_00.spread_shaping == 0.0
    assert cond_00.kappa == 0.0
    assert cond_00.kappa_unbounded is False

    # 2. Zero physical spread and positive shaping spread -> kappa_unbounded is True.
    unbounded_rows = (
        _metric(10.0, imbalance=0.0, overload=0.0),
        _metric(10.0, imbalance=1.0, overload=0.0),
    )
    cond_inf = certify_objective(
        physical_spec(weights_shaping={"imbalance": 1.0}), unbounded_rows
    )
    assert cond_inf.spread_physical == 0.0
    assert cond_inf.spread_shaping == pytest.approx(1.0, rel=1e-12)
    assert cond_inf.kappa == KAPPA_UNBOUNDED
    assert cond_inf.kappa_unbounded is True

    # 3. Constant shaped reward across placements with distinct J -> rho == 0.0 (fails alignment).
    # Construct shaping imbalance = 10.0 - log1p(J / 1.0) so total cost == 10.0 identically.
    js = (10.0, 20.0, 30.0, 40.0)
    const_rows = tuple(
        _metric(j, imbalance=10.0 - math.log1p(j), overload=0.0) for j in js
    )
    cond_const = certify_objective(
        physical_spec(time_scale_ms=1.0, weights_shaping={"imbalance": 1.0}),
        const_rows,
    )
    assert cond_const.considered == 12
    assert cond_const.tied_objective == 0
    assert cond_const.comparable == 12
    assert cond_const.concordant == 0
    assert cond_const.discordant == 12
    assert cond_const.rho_defined is True
    assert cond_const.rho == 0.0
    assert cond_const.top_decile_rho == 0.0
    assert cond_const.considered == cond_const.comparable + cond_const.tied_objective

    # Also test constant-zero reward via zero physical+shaping weights end-to-end in certify().
    state = cross_tier_state()
    snap = build_snapshot(state, snapshot_id="snap-r3-const-reward")
    graph = TaskGraph.chain(["t0", "t1"], 20.0)
    rep_const = certify(
        graph,
        snap,
        physical_spec(weights_physical={"response": 0.0}),
        sigma_ep_ms=0.5,
        n_samples=8,
        require_separable=False,
    )
    assert rep_const.kappa == 0.0
    assert rep_const.detail["objective"]["kappa_unbounded"] is False
    assert rep_const.rho == 0.0
    assert rep_const.detail["objective"]["rho_defined"] is True
    assert rep_const.passed is False
    assert any("ordinal alignment" in f for f in rep_const.failures)

    # 4. Partial reward tie: J = (10, 20, 30), total cost = (10.0, 10.0, 11.0) -> 4/6 concordant.
    partial_rows = (
        _metric(10.0, imbalance=10.0 - math.log1p(10.0), overload=0.0),
        _metric(20.0, imbalance=10.0 - math.log1p(20.0), overload=0.0),
        _metric(30.0, imbalance=11.0 - math.log1p(30.0), overload=0.0),
    )
    cond_partial = certify_objective(
        physical_spec(time_scale_ms=1.0, weights_shaping={"imbalance": 1.0}),
        partial_rows,
    )
    assert cond_partial.considered == 6
    assert cond_partial.tied_objective == 0
    assert cond_partial.tied_reward == 2
    assert cond_partial.tied_both == 0
    assert cond_partial.comparable == 6
    assert cond_partial.concordant == 4
    assert cond_partial.discordant == 2
    assert cond_partial.rho == pytest.approx(4.0 / 6.0, rel=1e-12)


def test_r3_c5_one_sided_directional_quantile_gate_mdd():
    """C5: one_sided_alpha option in online_gate_mdd_ms and workload_scaled_gate_mdd_ms."""
    from statistics import NormalDist

    from fogbus6_core.pramana import (
        online_gate_mdd_ms,
        workload_scaled_gate_mdd_ms,
    )

    nd = NormalDist()
    # one_sided_alpha=0.025 matches conservative default (alpha=0.05 -> alpha/2 = 0.025).
    default_mdd = online_gate_mdd_ms(sigma_fused_ms=0.7354, sigma_dist_ms=6.88)
    os_025 = online_gate_mdd_ms(
        sigma_fused_ms=0.7354, sigma_dist_ms=6.88, one_sided_alpha=0.025
    )
    assert os_025 == pytest.approx(default_mdd, rel=1e-15)

    # one_sided_alpha=0.05 uses z_{0.95} = 1.6448536... instead of z_{0.975} = 1.9599640...
    os_05 = online_gate_mdd_ms(
        sigma_fused_ms=0.7354, sigma_dist_ms=6.88, one_sided_alpha=0.05
    )
    expected_05 = (nd.inv_cdf(0.95) + nd.inv_cdf(0.80)) * math.hypot(
        0.7354, 6.88
    )
    assert os_05 == pytest.approx(expected_05, rel=1e-15)
    assert os_05 < os_025

    # Multiplicity with one_sided_alpha divides by n_comparisons (not 2 * n_comparisons).
    os_05_m14 = online_gate_mdd_ms(
        sigma_fused_ms=0.7354,
        sigma_dist_ms=6.88,
        n_comparisons=14,
        one_sided_alpha=0.05,
    )
    expected_05_m14 = (
        nd.inv_cdf(1.0 - 0.05 / 14.0) + nd.inv_cdf(0.80)
    ) * math.hypot(0.7354, 6.88)
    assert os_05_m14 == pytest.approx(expected_05_m14, rel=1e-15)

    # workload_scaled_gate_mdd_ms forwards one_sided_alpha faithfully.
    ws_def = workload_scaled_gate_mdd_ms(100.0, 140.0)
    ws_025 = workload_scaled_gate_mdd_ms(
        100.0, 140.0, one_sided_alpha=0.025
    )
    ws_05 = workload_scaled_gate_mdd_ms(100.0, 140.0, one_sided_alpha=0.05)
    assert ws_025 == pytest.approx(ws_def, rel=1e-15)
    assert ws_05 == pytest.approx(
        online_gate_mdd_ms(
            sigma_fused_ms=0.35 + 0.035 * 100.0,
            sigma_dist_ms=0.55 + 0.085 * 140.0,
            one_sided_alpha=0.05,
        ),
        rel=1e-15,
    )
    assert ws_05 < ws_025

    # Invalid one_sided_alpha values raise GateError.
    for bad in (0.0, 1.0, -0.05, 1.5, math.nan, math.inf, True, "0.05"):
        with pytest.raises(GateError, match="one_sided_alpha"):
            online_gate_mdd_ms(
                sigma_fused_ms=1.0, sigma_dist_ms=1.0, one_sided_alpha=bad
            )
        with pytest.raises(GateError, match="one_sided_alpha"):
            workload_scaled_gate_mdd_ms(10.0, 20.0, one_sided_alpha=bad)


# ---------------------------------------------------------------------------
# 13. Component 1 (C1, C2, m1, default MDD_gate, realized_mode_gain_ms)
# ---------------------------------------------------------------------------


def test_scalar_vs_vectorized_parity_across_representative_workloads():
    """C1 parity: scalar evaluate_makespan matches vectorized _evaluate_certify_batch (<1e-12).

    Covers W1, W2, W3, S08, S33, and S36 on the 6-host emulated twin (and on a
    queued variant exercising request-level fused entry queue wait) in both
    standard and fused modes (including fused_single_worker=True).
    """
    import random

    import numpy as np

    from fogbus6_core.continuum import (
        ContinuumProfile,
        build_state,
        get_workload,
    )
    from fogbus6_core.pramana.certificate import (
        _additive_form_state,
        _evaluate_certify_batch,
        placement_metrics,
    )

    base_state = build_state(ContinuumProfile.emulated())
    queued_state = ContinuumState(
        generation=2,
        timestamp_ms=100.0,
        nodes=tuple(
            NodeState(
                host_id=n.host_id,
                tier=n.tier,
                cpu_cores=n.cpu_cores,
                service_rate=n.service_rate,
                queue_backlog_ms=12.5 + 3.0 * idx,
                signature_valid=n.signature_valid,
                quarantined=n.quarantined,
                capacity_ms=n.capacity_ms,
            )
            for idx, n in enumerate(base_state.nodes)
        ),
        links=base_state.links,
        provenance="synthetic",
    )
    rng = random.Random(20261225)
    host_ids = base_state.host_ids
    host_to_idx = {h: i for i, h in enumerate(host_ids)}

    for workload_id in ("W1", "W2", "W3", "S08", "S33", "S36"):
        wl = get_workload(workload_id)
        graph = wl.graph
        tasks = graph.task_names
        elig_map = wl.eligible_hosts(base_state)
        elig_hosts = tuple(
            h for h in host_ids if any(h in elig_map[t] for t in tasks)
        )
        elig_idx = np.asarray([host_to_idx[h] for h in elig_hosts], dtype=np.int64)
        shared_hosts = tuple(
            h for h in host_ids if all(h in elig_map[t] for t in tasks)
        )

        for state in (base_state, queued_state):
            _, ov_b, _, _ = _additive_form_state(
                state, DEFAULT_PARAMS, overhead_scale_ms=DEFAULT_PARAMS.dispatch_ms
            )

            # 1. Standard mode: all shared single-host + 12 diverse multi-host placements.
            std_placements: list[dict[str, str]] = [
                {t: h for t in tasks} for h in shared_hosts
            ]
            for _ in range(12):
                std_placements.append(
                    {t: rng.choice(elig_map[t]) for t in tasks}
                )
            mat_std = np.asarray(
                [[host_to_idx[pl[t]] for t in tasks] for pl in std_placements],
                dtype=np.int32,
            )
            ms_a, ms_amd, _, proc_a, net_a, imb_a, ov_a = _evaluate_certify_batch(
                graph,
                mat_std,
                state,
                ov_b,
                DEFAULT_PARAMS,
                fused_dispatch=False,
                amdahl_eta=1.0,
                eligible_indices=elig_idx,
            )
            for row_i, pl in enumerate(std_placements):
                rep = evaluate_makespan(
                    graph, pl, state, params=DEFAULT_PARAMS, dispatch_mode="standard"
                )
                pm = placement_metrics(
                    graph, pl, rep, state, eligible_hosts=elig_hosts
                )
                assert float(ms_a[row_i]) == pytest.approx(
                    rep.makespan_ms, rel=1e-12, abs=1e-12
                )
                assert float(ms_amd[row_i]) == pytest.approx(
                    rep.makespan_ms, rel=1e-12, abs=1e-12
                )
                assert float(proc_a[row_i]) == pytest.approx(
                    pm.processing_ms, rel=1e-12, abs=1e-12
                )
                assert float(net_a[row_i]) == pytest.approx(
                    pm.network_ms, rel=1e-12, abs=1e-12
                )
                assert float(imb_a[row_i]) == pytest.approx(
                    pm.load_imbalance, rel=1e-12, abs=1e-12
                )
                assert float(ov_a[row_i]) == pytest.approx(
                    pm.overload_ratio, rel=1e-12, abs=1e-12
                )

            # 2. Fused mode: both default and fused_single_worker=True.
            fused_placements = [{t: h for t in tasks} for h in shared_hosts]
            mat_fused = np.asarray(
                [[host_to_idx[pl[t]] for t in tasks] for pl in fused_placements],
                dtype=np.int32,
            )
            for sw in (False, True):
                p = ModelParams(fused_single_worker=sw)
                ms_f, ms_f_amd, _, proc_f, net_f, _, _ = _evaluate_certify_batch(
                    graph,
                    mat_fused,
                    state,
                    ov_b,
                    p,
                    fused_dispatch=True,
                    amdahl_eta=1.0,
                    eligible_indices=elig_idx,
                )
                for row_i, pl in enumerate(fused_placements):
                    rep_f = evaluate_makespan(
                        graph, pl, state, params=p, dispatch_mode="fused"
                    )
                    pm_f = placement_metrics(
                        graph, pl, rep_f, state, eligible_hosts=elig_hosts
                    )
                    assert float(ms_f[row_i]) == pytest.approx(
                        rep_f.makespan_ms, rel=1e-12, abs=1e-12
                    )
                    assert float(ms_f_amd[row_i]) == pytest.approx(
                        rep_f.makespan_ms, rel=1e-12, abs=1e-12
                    )
                    assert float(proc_f[row_i]) == pytest.approx(
                        pm_f.processing_ms,
                        rel=1e-12,
                        abs=1e-12,
                    )
                    assert float(net_f[row_i]) == pytest.approx(
                        rep_f.transfer_total_ms, rel=1e-12, abs=1e-12
                    )


def test_c2_reviewer_two_branch_mixed_slope_dc_counterexample():
    """Two-branch mixed-slope fork-join 1D difference-of-convex counterexample.

    On ``[0.50, 1.00]``:
        ``J_eta(a1) = max(20 + 20*eta, 49 - 20*eta)``
        ``J_eta(a2) = 48.5 - 18*eta``
    Endpoint differences are ``Delta(0.50) = 0.5`` and ``Delta(1.00) = 9.5``,
    while at interior ``eta = 0.75`` both placements equal ``35.0`` so
    ``Delta(0.75) = 0.0``. Verifies both the PWL primitives directly and
    end-to-end ``certify()`` / ``_amdahl_range_envelope`` recover exact
    ``(min=0.0, max=9.5)`` and never miss ``eta = 0.75``.
    """
    import numpy as np

    from fogbus6_core.pramana.certificate import (
        _pwl_min,
        _upper_envelope_lines,
    )

    eta_lo, eta_hi = 0.50, 1.00
    j1_pwl = _upper_envelope_lines([(20.0, 20.0), (49.0, -20.0)], eta_lo, eta_hi)
    j2_pwl = [(eta_lo, eta_hi, 48.5, -18.0)]
    m_hi = _upper_envelope_lines(
        [(20.0, 20.0), (49.0, -20.0), (48.5, -18.0)], eta_lo, eta_hi
    )
    m_lo = _pwl_min(j1_pwl, j2_pwl)

    # Evaluate M(eta) - m(eta) across all merged breakpoints.
    pts = sorted(
        {eta_lo, eta_hi}
        | {seg[0] for seg in m_hi}
        | {seg[1] for seg in m_hi}
        | {seg[0] for seg in m_lo}
        | {seg[1] for seg in m_lo}
    )
    assert any(abs(x - 0.75) < 1e-12 for x in pts)

    def _eval_pwl(pwl, x):
        for x0, x1, a, b in pwl:
            if x0 - 1e-12 <= x <= x1 + 1e-12:
                return a + b * x
        raise AssertionError(x)

    diffs = {x: _eval_pwl(m_hi, x) - _eval_pwl(m_lo, x) for x in pts}
    assert min(diffs.values()) == pytest.approx(0.0, abs=1e-12)
    assert max(diffs.values()) == pytest.approx(9.5, abs=1e-12)
    assert _eval_pwl(m_hi, 0.75) - _eval_pwl(m_lo, 0.75) == pytest.approx(0.0, abs=1e-12)

    # Realize J_eta(a1) and J_eta(a2) exactly as a 3-task fork-join in certify():
    # u1 on e0 (w1=4, mu=2/13 -> 4 + 22*eta), u2 on f0 (w2=36, mu=2 -> 36 - 18*eta),
    # join (w=4) on j1 (mu=2 -> 4 - 2*eta) or j2 (mu=1 -> 4).
    # a1 (join->j1): max((4+22e)+12+(4-2e), (36-18e)+9+(4-2e)) = max(20+20e, 49-20e).
    # a2 (join->j2): max((4+22e)+0+4, (36-18e)+8.5+4) = 48.5 - 18e on [0.5, 1.0].
    nodes = (
        NodeState("e0", "edge", cpu_cores=4, service_rate=2.0 / 13.0),
        NodeState("f0", "fog", cpu_cores=4, service_rate=2.0),
        NodeState("j1", "cloud", cpu_cores=4, service_rate=2.0),
        NodeState("j2", "cloud", cpu_cores=4, service_rate=1.0),
    )
    lat = {
        ("e0", "j1"): 12.0,
        ("e0", "j2"): 0.0,
        ("f0", "j1"): 9.0,
        ("f0", "j2"): 8.5,
    }
    links = tuple(
        LinkState(
            src=a.host_id,
            dst=b.host_id,
            latency_ms=lat.get((a.host_id, b.host_id), 0.0),
            bandwidth_bytes_per_ms=125_000.0,
        )
        for a in nodes
        for b in nodes
        if a.host_id != b.host_id
    )
    state = ContinuumState(generation=1, timestamp_ms=0.0, nodes=nodes, links=links)
    snap = build_snapshot(state, snapshot_id="snap-c2-counterexample")
    graph = TaskGraph(
        tasks=(Task("u1", 4.0), Task("u2", 36.0), Task("join", 4.0)),
        edges=(Edge("u1", "join", 0.0), Edge("u2", "join", 0.0)),
    )
    spec = physical_spec(
        tier_mask={"u1": ("edge",), "u2": ("fog",), "join": ("cloud",)}
    )
    params = ModelParams(
        dispatch_ms=0.0, cno_overhead=0.0, contention_enabled=False
    )
    rep = certify(
        graph,
        snap,
        spec,
        sigma_ep_ms=0.1,
        n_samples=8,
        params=params,
        amdahl_eta=0.50,
        amdahl_mu_ref=1.0,
    )
    d = rep.detail["delta"]
    assert d["amdahl_partial_ms"] == pytest.approx(0.5, abs=1e-12)
    assert d["multiplicative_rate_ms"] == pytest.approx(9.5, abs=1e-12)
    assert rep.delta_lower_ms == pytest.approx(0.0, abs=1e-12)
    assert rep.delta_upper_ms == pytest.approx(9.5, abs=1e-12)
    assert rep.separable is False
    assert d["lower_basis"] == "model_amdahl_envelope"

    # Cross-check against dense 10,001-point grid including eta = 0.75 exactly.
    etas = np.linspace(0.50, 1.00, 10_001)
    j1_grid = np.maximum(20.0 + 20.0 * etas, 49.0 - 20.0 * etas)
    j2_grid = 48.5 - 18.0 * etas
    delta_grid = np.abs(j1_grid - j2_grid)
    assert rep.delta_lower_ms == pytest.approx(float(np.min(delta_grid)), abs=1e-12)
    assert rep.delta_upper_ms == pytest.approx(float(np.max(delta_grid)), abs=1e-12)


def test_m1_overload_ratio_cluster_size_invariance():
    """m1: _overload_ratio and vectorized overload_arr are invariant to ineligible hosts."""
    import numpy as np

    from fogbus6_core.pramana import placement_metrics
    from fogbus6_core.pramana.certificate import (
        _additive_form_state,
        _evaluate_certify_batch,
        _overload_ratio,
    )

    graph = TaskGraph.independent(["t0", "t1"], 300.0)
    spec = physical_spec(
        tier_mask={"*": ("fog",)},
        weights_shaping={"overload": 1.0},
    )

    # 2 eligible fog hosts (capacity_ms = 500 ms, mu = 1.0) plus 0, 4, 10, 20 idle cloud hosts.
    # Packing both tasks on fog0 gives L_fog0 = 600 > 500 (overloaded), L_fog1 = 0 -> 1/2 = 0.5.
    # Splitting across fog0, fog1 gives L = 300 <= 500 -> 0/2 = 0.0.
    kappas = []
    spreads = []
    for extra_cloud in (0, 4, 10, 20):
        fog_nodes = (
            NodeState("fog0", "fog", cpu_cores=4, service_rate=1.0, capacity_ms=500.0),
            NodeState("fog1", "fog", cpu_cores=4, service_rate=1.0, capacity_ms=500.0),
        )
        cloud_nodes = tuple(
            NodeState(
                f"cloud{i}", "cloud", cpu_cores=8, service_rate=6.0, capacity_ms=4000.0
            )
            for i in range(extra_cloud)
        )
        nodes = fog_nodes + cloud_nodes
        hosts = tuple(n.host_id for n in nodes)
        state = ContinuumState(
            generation=1,
            timestamp_ms=0.0,
            nodes=nodes,
            links=_links(hosts, latency_ms=1.0),
        )
        snap = build_snapshot(state, snapshot_id=f"snap-ov-{extra_cloud}")
        packed = {"t0": "fog0", "t1": "fog0"}
        split = {"t0": "fog0", "t1": "fog1"}

        # Direct _overload_ratio with eligible_hosts ignores idle cloud hosts.
        loads_packed = {h: (600.0 if h == "fog0" else 0.0) for h in hosts}
        caps = {n.host_id: n.capacity_ms for n in nodes}
        assert _overload_ratio(
            loads_packed, caps, eligible_hosts=("fog0", "fog1")
        ) == pytest.approx(0.5, rel=1e-12)

        # Scalar placement_metrics with eligible_hosts matches exactly.
        rep_p = evaluate_makespan(graph, packed, state)
        pm_p = placement_metrics(
            graph, packed, rep_p, state, eligible_hosts=("fog0", "fog1")
        )
        assert pm_p.overload_ratio == pytest.approx(0.5, rel=1e-12)

        rep_s = evaluate_makespan(graph, split, state)
        pm_s = placement_metrics(
            graph, split, rep_s, state, eligible_hosts=("fog0", "fog1")
        )
        assert pm_s.overload_ratio == pytest.approx(0.0, abs=1e-12)

        # Vectorized _evaluate_certify_batch matches scalar placement_metrics identically.
        _, ov_b, _, _ = _additive_form_state(
            state, DEFAULT_PARAMS, overhead_scale_ms=DEFAULT_PARAMS.dispatch_ms
        )
        mat = np.asarray([[0, 0], [0, 1]], dtype=np.int32)
        elig_idx = np.asarray([0, 1], dtype=np.int64)
        *_, ov_arr = _evaluate_certify_batch(
            graph, mat, state, ov_b, DEFAULT_PARAMS, eligible_indices=elig_idx
        )
        assert ov_arr[0] == pytest.approx(0.5, rel=1e-12)
        assert ov_arr[1] == pytest.approx(0.0, abs=1e-12)

        # End-to-end certify() shaping spread and kappa are strictly invariant.
        cert = certify(
            graph, snap, spec, sigma_ep_ms=0.5, n_samples=8, require_separable=False
        )
        kappas.append(cert.kappa)
        spreads.append(cert.detail["objective"]["spread_shaping"])

    assert all(s == pytest.approx(0.5, rel=1e-12) for s in spreads)
    assert all(k == pytest.approx(kappas[0], rel=1e-12) for k in kappas)


def test_gate_default_workload_scaled_mdd_and_realized_mode_gain():
    """PramanaGate.decide(..., mdd_online_ms=None) uses MDD_gate(W) and realized_mode_gain_ms."""
    from fogbus6_core.continuum import (
        ContinuumProfile,
        build_state,
        get_workload,
    )
    from fogbus6_core.pramana import (
        realized_mode_gain_ms,
        workload_scaled_gate_mdd_ms,
    )

    state = build_state(ContinuumProfile.emulated())
    snapshot = build_snapshot(state, snapshot_id="snap-gate-default-mdd")
    spec = gate_spec()
    gate = PramanaGate()

    # 1. Default mdd_online_ms=None on micro chain (W1) -> computes MDD_gate(W) and routes fused.
    w1 = get_workload("W1")
    act_w1 = gate.decide(w1.graph, snapshot, spec=spec)
    dec_w1 = act_w1.gate_decision
    expected_mdd_w1 = workload_scaled_gate_mdd_ms(
        dec_w1["fused_ms"], dec_w1["best_physical_ms"], one_sided_alpha=0.025
    )
    assert act_w1.mode == RoutingMode.FUSED_FAST_PATH
    assert dec_w1["mdd_online_ms"] == pytest.approx(expected_mdd_w1, rel=1e-12)

    # 2. Default mdd_online_ms=None on ParallelWide8 (S33) -> large mode gain routes distributed.
    s33 = get_workload("S33")
    act_s33 = gate.decide(s33.graph, snapshot, spec=spec)
    dec_s33 = act_s33.gate_decision
    expected_mdd_s33 = workload_scaled_gate_mdd_ms(
        dec_s33["fused_ms"], dec_s33["best_physical_ms"], one_sided_alpha=0.025
    )
    assert act_s33.mode == RoutingMode.TWIN_SHIELDED_DRL
    assert dec_s33["mdd_online_ms"] == pytest.approx(expected_mdd_s33, rel=1e-12)
    assert dec_s33["mode_gain_ms"] >= dec_s33["mdd_online_ms"]

    # one_sided_alpha=0.05 yields a strictly smaller threshold than default 0.025.
    act_s33_05 = gate.decide(
        s33.graph, snapshot, spec=spec, one_sided_alpha=0.05
    )
    assert act_s33_05.gate_decision["mdd_online_ms"] < dec_s33["mdd_online_ms"]
    assert act_s33_05.gate_decision["mdd_online_ms"] == pytest.approx(
        workload_scaled_gate_mdd_ms(
            act_s33_05.gate_decision["fused_ms"],
            act_s33_05.gate_decision["best_physical_ms"],
            one_sided_alpha=0.05,
        ),
        rel=1e-12,
    )

    # 3. Structural bypass with mdd_online_ms=None sets mdd_online_ms = 0.0.
    big = TaskGraph.chain([f"v{i}" for i in range(12)], 10.0)
    bypassed = PramanaGate(max_fused_tasks=4).decide(big, snapshot, spec=spec)
    assert bypassed.mode == RoutingMode.TWIN_SHIELDED_DRL
    assert bypassed.gate_decision["structural_bypass"] == 1.0
    assert bypassed.gate_decision["mdd_online_ms"] == 0.0
    assert bypassed.gate_decision["mode_gain_ms"] == math.inf

    # 4. Disjoint tier mask (no single-host feasible) with mdd_online_ms=None sets 0.0.
    disjoint_graph = TaskGraph.chain(["e_task", "c_task"], 20.0)
    disjoint_spec = ControlSpec(
        spec_id="disjoint",
        weights_physical={"response": 1.0},
        tier_mask={"e_task": ("edge",), "c_task": ("cloud",)},
    )
    disjoint_act = gate.decide(disjoint_graph, snapshot, spec=disjoint_spec)
    assert disjoint_act.mode == RoutingMode.TWIN_SHIELDED_DRL
    assert disjoint_act.gate_decision["single_host_feasible"] == 0.0
    assert disjoint_act.gate_decision["mdd_online_ms"] == 0.0

    # 5. realized_mode_gain_ms (Algorithm 1 Line 28).
    fused_pl = {t: "cloud0" for t in s33.tasks}
    dist_pl = {
        t: ("cloud0" if i < 4 else "cloud1") for i, t in enumerate(s33.tasks)
    }
    assert math.isnan(
        realized_mode_gain_ms(
            s33.graph, dist_pl, RoutingMode.TWIN_SHIELDED_DRL, None, snapshot
        )
    )
    assert (
        realized_mode_gain_ms(
            s33.graph, fused_pl, RoutingMode.FUSED_FAST_PATH, fused_pl, snapshot
        )
        == 0.0
    )
    assert (
        realized_mode_gain_ms(
            s33.graph, fused_pl, "fused", fused_pl, snapshot
        )
        == 0.0
    )
    gain = realized_mode_gain_ms(
        s33.graph, dist_pl, RoutingMode.TWIN_SHIELDED_DRL, fused_pl, snapshot
    )
    expected_gain = (
        evaluate_makespan(s33.graph, fused_pl, state, dispatch_mode="fused").makespan_ms
        - evaluate_makespan(s33.graph, dist_pl, state, dispatch_mode="standard").makespan_ms
    )
    assert gain == pytest.approx(expected_gain, abs=1e-12)
    assert gain == pytest.approx(700.0 / 6.0, rel=1e-12)


def test_conserved_physical_service_time_and_single_drain_pwl_and_fork_join():
    """Eq. 3 & Eq. 4: conserved w_u in p, single-drain queue in PWL and fork-join."""
    import numpy as np

    from fogbus6_core.pramana.certificate import (
        _additive_form_state,
        _evaluate_certify_batch,
        placement_metrics,
    )
    from fogbus6_core.pramana.online_gate import PramanaGate

    # 1. Conserved physical work p on a 4-task parallel wave on a 1-core queued host.
    wave4 = TaskGraph.independent(["w0", "w1", "w2", "w3"], 10.0)
    state_q = ContinuumState(
        generation=1,
        timestamp_ms=0.0,
        nodes=(
            NodeState("h0", "edge", cpu_cores=1, service_rate=2.0, queue_backlog_ms=12.0),
            NodeState("h1", "fog", cpu_cores=2, service_rate=4.0, queue_backlog_ms=8.0),
        ),
        links=(
            LinkState("h0", "h1", latency_ms=1.0, bandwidth_bytes_per_ms=1000.0),
            LinkState("h1", "h0", latency_ms=1.0, bandwidth_bytes_per_ms=1000.0),
        ),
    )
    params = ModelParams(dispatch_ms=1.0)
    pl_packed = {t: "h0" for t in wave4.task_names}
    rep_dist = evaluate_makespan(wave4, pl_packed, state_q, params=params, dispatch_mode="standard")
    pm_dist = placement_metrics(wave4, pl_packed, rep_dist, state_q)
    # Conserved p in dist: q_h0/mu_h0 + 4*d0 + sum(w_u)/mu_h0 = 6.0 + 4.0 + 20.0 = 30.0 (NOT inflated by 4x!).
    assert pm_dist.processing_ms == pytest.approx(30.0, rel=1e-12)

    rep_fused = evaluate_makespan(wave4, pl_packed, state_q, params=params, dispatch_mode="fused")
    pm_fused = placement_metrics(wave4, pl_packed, rep_fused, state_q)
    # Conserved p in fused: d0 + (q_h0 + sum(w_u))/mu_h0 = 1.0 + 52.0/2.0 = 27.0.
    assert pm_fused.processing_ms == pytest.approx(27.0, rel=1e-12)

    # Multi-host placement drains each distinct used host queue once.
    pl_split = {"w0": "h0", "w1": "h0", "w2": "h1", "w3": "h1"}
    rep_split = evaluate_makespan(wave4, pl_split, state_q, params=params, dispatch_mode="standard")
    pm_split = placement_metrics(wave4, pl_split, rep_split, state_q)
    # used hosts {h0, h1}: q_h0/mu_h0 + q_h1/mu_h1 = 6 + 2 = 8; 4*d0 = 4; work = 20/2 + 20/4 = 15 -> 27.0.
    assert pm_split.processing_ms == pytest.approx(27.0, rel=1e-12)

    # Vectorized _evaluate_certify_batch matches placement_metrics to 1e-12.
    _, ov_b, _, _ = _additive_form_state(state_q, params, overhead_scale_ms=params.dispatch_ms)
    mat = np.asarray([[0, 0, 0, 0], [0, 0, 1, 1]], dtype=np.int32)
    ms_a, _, _, proc_a, *_ = _evaluate_certify_batch(
        wave4, mat, state_q, ov_b, params, fused_dispatch=False
    )
    assert float(ms_a[0]) == pytest.approx(rep_dist.makespan_ms, rel=1e-12)
    assert float(ms_a[1]) == pytest.approx(rep_split.makespan_ms, rel=1e-12)
    assert float(proc_a[0]) == pytest.approx(pm_dist.processing_ms, rel=1e-12)
    assert float(proc_a[1]) == pytest.approx(pm_split.processing_ms, rel=1e-12)

    # 2. Exact Amdahl PWL envelope with non-zero host queues matches brute-force grid.
    chain_q = TaskGraph.chain(["a", "b", "c"], [10.0, 25.0, 15.0])
    snap_q = build_snapshot(state_q, snapshot_id="snap-pwl-q")
    rep_cert = certify(
        chain_q,
        snap_q,
        physical_spec(),
        sigma_ep_ms=0.5,
        n_samples=4,
        params=params,
        amdahl_eta=0.50,
    )
    bf_lo, bf_hi, _ = _brute_force_amdahl_delta_grid(
        chain_q,
        state_q,
        physical_spec(),
        params=params,
        etas=np.linspace(0.5, 1.0, 201).tolist(),
    )
    assert rep_cert.delta_lower_ms <= bf_lo + 1e-11
    assert rep_cert.delta_upper_ms >= bf_hi - 1e-11
    assert abs(rep_cert.delta_lower_ms - bf_lo) < 0.05
    assert abs(rep_cert.delta_upper_ms - bf_hi) < 0.05

    # 3. PramanaGate._fork_join single-drain queue behavior matches evaluate_makespan.
    gate = PramanaGate()
    feas = feasible_hosts(chain_q, snap_q, physical_spec())
    fj_pl = gate._fork_join(chain_q, state_q, feas.verified_hosts, feas, k=2)
    assert set(fj_pl.values()) == {"h1"}

    # 4. feasible_hosts memory.max exclusion on 1.8 GiB Edge nodes.
    mem_caps = {"h0": 1843.2, "h1": 8192.0}
    feas_mem = feasible_hosts(
        chain_q,
        snap_q,
        physical_spec(),
        task_rss_mb={"a": 2000.0, "b": 200.0, "c": 200.0},
        host_memory_max_mb=mem_caps,
    )
    assert feas_mem.hosts_by_task["a"] == ("h1",)
    assert feas_mem.hosts_by_task["b"] == ("h0", "h1")
