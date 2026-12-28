"""Gates for the action shield and the synthetic-rollout gate.

The shield's claim has two halves and both are tested here:

* it **cannot return an empty admissible set** while any actor passed the
  security mask, preventing the naive "no actor satisfies the
  bound, so allow every actor" failure;
* it **prunes at least one candidate whenever more than one is admissible**, so
  the pruning rate is 100 % by construction -- which is exactly why the paper
  must report the feasibility yield rather than the pruning rate.

The constants are pinned deliberately: the coefficient of variation of the even
``(2,1,1)`` split over three actors is 0.3536, which already exceeds the shipped
``epsilon_load = 0.35``. That single number is why a raw task-count bound
pruned on only 1.5-9.4 % of steps, and it must not drift.
"""

from __future__ import annotations

import itertools
import random

import pytest

from fogbus6_core.contracts import (
    ContinuumState,
    ControlSpec,
    LinkState,
    NodeState,
    SecurityState,
)
from fogbus6_core.scheduler import (
    ConformalDynaGate,
    TwinShield,
    load_imbalance,
    relative_imbalance,
)
from fogbus6_core.twin import TwinCalibrator

# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


def node(host: str, tier: str, rate: float = 1.0, cores: int = 4, **kw) -> NodeState:
    return NodeState(host, tier, cpu_cores=cores, service_rate=rate, **kw)


def state(*nodes: NodeState) -> ContinuumState:
    links = tuple(
        LinkState(a.host_id, b.host_id, latency_ms=1.0, bandwidth_bytes_per_ms=31_250.0)
        for a, b in itertools.permutations(nodes, 2)
    )
    return ContinuumState(generation=1, timestamp_ms=0.0, nodes=nodes, links=links)


def uniform_state(count: int = 3) -> ContinuumState:
    tiers = ["edge", "fog", "cloud"]
    return state(
        *[node(f"h{index}", tiers[index % 3], rate=1.0) for index in range(count)]
    )


def spec(**overrides) -> ControlSpec:
    payload = dict(
        spec_id="shield-test",
        weights_physical={"response": 1.0},
        epsilon_load=0.35,
        epsilon_sec=0.25,
    )
    payload.update(overrides)
    return ControlSpec(**payload)


DEMANDS = {"t0": 10.0, "t1": 10.0, "t2": 10.0, "t3": 10.0}


# ---------------------------------------------------------------------------
# the constant that explains raw-CoV shield failure
# ---------------------------------------------------------------------------


def test_even_split_already_exceeds_the_shipped_epsilon_load():
    """CoV of the ideally balanced (2,1,1) split over 3 actors is 0.3536."""
    value = load_imbalance({"a": 2.0, "b": 1.0, "c": 1.0})
    assert value == pytest.approx(0.35355339, abs=1e-6)
    assert value > 0.35, "this is why a raw task-count bound almost never bound"


def test_balanced_split_has_zero_imbalance():
    assert load_imbalance({"a": 5.0, "b": 5.0, "c": 5.0}) == pytest.approx(0.0)


def test_imbalance_is_not_clipped():
    """A grossly imbalanced projection must report how bad it is."""
    value = load_imbalance({"a": 100.0, "b": 0.0, "c": 0.0})
    assert value > 1.0


# ---------------------------------------------------------------------------
# stage 1: the security mask
# ---------------------------------------------------------------------------


def test_quarantined_host_is_never_admissible():
    s = uniform_state(3)
    shield = TwinShield(s, spec(), security=SecurityState(quarantined=frozenset({"h0"})))
    assert "h0" not in shield.security_admissible("t0")


def test_unsigned_image_host_is_never_admissible():
    s = state(
        node("good", "edge"),
        node("signed", "fog", signature_valid=False),
    )
    shield = TwinShield(s, spec())
    assert shield.security_admissible("t0") == ("good",)


def test_risk_above_epsilon_sec_is_excluded():
    s = uniform_state(3)
    security = SecurityState(risk_by_host={"h1": 0.4})
    shield = TwinShield(s, spec(epsilon_sec=0.25), security=security)
    assert "h1" not in shield.security_admissible("t0")


def test_tier_mask_is_enforced():
    s = state(node("edge0", "edge"), node("cloud0", "cloud"))
    masked = spec(tier_mask={"hipaa": ("cloud",)})
    shield = TwinShield(s, masked)
    assert shield.security_admissible("t0", task_class="hipaa") == ("cloud0",)
    # An unmasked task class is free to use any admissible tier.
    assert set(shield.security_admissible("t0", task_class="public")) == {"edge0", "cloud0"}


def test_no_admissible_actor_is_reported_not_papered_over():
    s = uniform_state(2)
    shield = TwinShield(s, spec(), security=SecurityState(quarantined=frozenset({"h0", "h1"})))
    decision = shield.decide("t0", {}, DEMANDS)
    assert decision.admissible == ()
    assert "no security-admissible" in decision.reason
    assert shield.feasibility_yield([]) == 0.0


# ---------------------------------------------------------------------------
# stage 2: the capacity bound and the fallback
# ---------------------------------------------------------------------------


def test_strict_set_binds_on_a_single_actor_continuum():
    """With one candidate the projected imbalance is zero, so the bound is met."""
    s = uniform_state(1)
    shield = TwinShield(s, spec(epsilon_load=0.05))
    decision = shield.decide("t0", {}, DEMANDS)
    assert decision.strict
    assert decision.admissible == ("h0",)


def test_the_blueprint_bound_is_unsatisfiable_without_normalisation():
    """Why the shield normalises: the raw CoV is not in [0, 1], epsilon_load is.

    The coefficient of variation of a non-negative load vector is maximised by a
    single non-zero entry, where it equals sqrt(N - 1). Placing the first task of
    any request on one of N idle actors therefore yields exactly sqrt(N - 1),
    which exceeds 1 whenever N >= 3. Since ControlSpec restricts epsilon_load to
    [0, 1], no permitted bound can ever be met at the first placement step: the
    naive raw-load rule is unsatisfiable, which is the classical
    "it never binds" failure reproduced in a new statistic.
    """
    for count, expected in ((2, 1.0), (3, 1.41421356), (4, 1.73205081), (6, 2.23606798)):
        one_loaded = {f"h{i}": (10.0 if i == 0 else 0.0) for i in range(count)}
        assert load_imbalance(one_loaded) == pytest.approx(expected)
        # Normalised, the same configuration reads 1.0 and can be bounded.
        assert relative_imbalance(one_loaded) == pytest.approx(1.0)
    assert load_imbalance({"h0": 10.0, "h1": 0.0, "h2": 0.0}) > 1.0, "exceeds epsilon_load's range"


def test_relative_imbalance_spans_zero_to_one():
    assert relative_imbalance({"a": 5.0, "b": 5.0, "c": 5.0}) == pytest.approx(0.0)
    assert relative_imbalance({"a": 5.0, "b": 0.0, "c": 0.0}) == pytest.approx(1.0)
    assert relative_imbalance({"a": 5.0}) == pytest.approx(0.0)


def test_every_candidate_ties_on_the_first_task():
    """Normalisation makes the bound satisfiable, not the first step discriminating.

    Placing the first of four equal tasks on any of three empty actors leaves
    loads (10, 0, 0) whichever actor was chosen, so every candidate scores the
    same and the strict set is empty for any epsilon below 1. The discrimination
    has to come from ranking, which is what the quantile projection does, and
    from the second task onward.
    """
    s = uniform_state(3)
    shield = TwinShield(s, spec(epsilon_load=0.9))
    decision = shield.decide("t0", {}, DEMANDS)
    assert all(
        value == pytest.approx(1.0) for value in decision.imbalance_by_host.values()
    )
    assert not decision.strict, "no candidate can satisfy a bound below 1 here"
    assert len(decision.admissible) >= 1


def test_the_bound_discriminates_from_the_second_task():
    """Once one actor carries load, the inequality separates the candidates."""
    s = uniform_state(3)
    shield = TwinShield(s, spec(epsilon_load=0.95))
    decision = shield.decide("t1", {"t0": "h0"}, DEMANDS)
    scores = decision.imbalance_by_host
    # Placing t1 on the empty host h1 or h2 balances; on h0 it doubles the pile.
    assert scores["h1"] == pytest.approx(scores["h2"])
    assert scores["h0"] > scores["h1"]


def test_empty_strict_set_falls_back_without_admitting_everything():
    """Degenerate failure mode: falling back to all actors. Must not happen."""
    s = uniform_state(3)
    shield = TwinShield(s, spec(epsilon_load=0.0))
    decision = shield.decide("t0", {"t1": "h0"}, DEMANDS)

    assert not decision.strict
    assert len(decision.admissible) >= 1, "the admissible set must never be empty"
    assert len(decision.admissible) < len(decision.imbalance_by_host), (
        "the fallback must still prune rather than admitting all actors"
    )
    assert "quantile fallback" in decision.reason


def test_admissible_set_is_never_empty_when_a_candidate_exists():
    """Property check across random states and epsilon values."""
    rng = random.Random(11)
    for _ in range(50):
        count = rng.randint(2, 5)
        nodes = [
            node(f"h{i}", rng.choice(["edge", "fog", "cloud"]),
                 rate=rng.choice([0.5, 1.0, 2.5, 6.0]),
                 cores=rng.choice([1, 2, 4, 8]))
            for i in range(count)
        ]
        s = state(*nodes)
        shield = TwinShield(s, spec(epsilon_load=rng.choice([0.0, 0.05, 0.35, 0.9])))
        partial = {"t0": rng.choice([n.host_id for n in nodes])}
        decision = shield.decide("t1", partial, DEMANDS)
        assert len(decision.admissible) >= 1


def test_shield_prunes_on_every_multi_candidate_step():
    s = uniform_state(4)
    shield = TwinShield(s, spec(epsilon_load=0.9))
    for task in ("t0", "t1", "t2", "t3"):
        decision = shield.decide(task, {}, DEMANDS)
        assert decision.active, f"shield did not prune for {task}"


def test_capacity_normalisation_prefers_the_faster_host():
    """A fast actor absorbs more work per unit of projected imbalance."""
    s = state(
        node("slow", "edge", rate=1.0),
        node("fast", "cloud", rate=6.0),
    )
    shield = TwinShield(s, spec(epsilon_load=0.95))
    partial = {"t0": "slow", "t1": "slow"}
    decision = shield.decide("t2", partial, DEMANDS)
    # Moving t2 to the fast host should leave the loads less imbalanced.
    assert decision.imbalance_by_host["fast"] < decision.imbalance_by_host["slow"]


def test_quantile_fallback_keeps_the_better_half():
    s = uniform_state(4)
    shield = TwinShield(s, spec(epsilon_load=0.0))
    decision = shield.decide("t0", {}, DEMANDS)
    kept = set(decision.admissible)
    ranked = sorted(decision.imbalance_by_host, key=lambda h: (decision.imbalance_by_host[h], h))
    expected = set(ranked[:2])
    assert kept == expected


# ---------------------------------------------------------------------------
# yield statistics
# ---------------------------------------------------------------------------


def test_feasibility_yield_counts_only_security_failures():
    s = uniform_state(3)
    shield = TwinShield(s, spec(epsilon_load=0.0))
    for task in ("t0", "t1", "t2"):
        shield.decide(task, {}, DEMANDS)
    # Capacity never emptied the set, so the yield is 1.0 even though the strict
    # bound was never met.
    assert shield.feasibility_yield([]) == pytest.approx(1.0)
    assert shield.strict_binding_rate() == pytest.approx(0.0)


def test_strict_binding_rate_is_zero_until_the_assignment_balances():
    """Two equal actors and equal demands: CoV stays 1.0 until both are loaded."""
    s = uniform_state(2)
    shield = TwinShield(s, spec(epsilon_load=0.95))
    shield.decide("t0", {}, DEMANDS)
    assert shield.strict_binding_rate() == pytest.approx(0.0)
    # Once every actor carries load the CoV drops and the strict bound is met.
    shield.decide("t1", {"t0": "h0"}, DEMANDS)
    assert shield.strict_binding_rate() == pytest.approx(0.5)


def test_statistics_reset():
    s = uniform_state(3)
    shield = TwinShield(s, spec())
    shield.decide("t0", {}, DEMANDS)
    shield.reset_statistics()
    assert shield.feasibility_yield([]) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# the conformal Dyna gate
# ---------------------------------------------------------------------------


def conformal():
    return TwinCalibrator(scope="test").conformal


def test_gate_refuses_during_warm_up():
    gate = ConformalDynaGate(conformal(), alpha=0.1, margin_ratio=0.25)
    decision = gate.decide(delta_hat_ms=1.0)
    assert not decision.admitted
    assert "warming up" in decision.reason


def test_gate_refuses_an_unbounded_placement_range():
    cal = conformal()
    for _ in range(20):
        cal.observe(10.0, 10.05)
    gate = ConformalDynaGate(cal, alpha=0.1, margin_ratio=0.25)
    decision = gate.decide(delta_hat_ms=None)
    assert not decision.admitted
    assert "no scale" in decision.reason


def test_gate_admits_when_the_twin_is_accurate_relative_to_the_range():
    cal = conformal()
    for _ in range(50):
        cal.observe(100.0, 100.05)  # 0.05 ms error
    gate = ConformalDynaGate(cal, alpha=0.1, margin_ratio=0.25)
    decision = gate.decide(delta_hat_ms=10.0)  # threshold 2.5 ms
    assert decision.admitted
    assert decision.quantile_ms is not None
    assert decision.quantile_ms <= decision.threshold_ms


def test_gate_rejects_when_the_error_is_comparable_to_the_effect():
    cal = conformal()
    for _ in range(50):
        cal.observe(100.0, 101.0)  # 1 ms error
    gate = ConformalDynaGate(cal, alpha=0.1, margin_ratio=0.25)
    # The effect is 1 ms and the twin error is ~1 ms: it cannot teach anything.
    decision = gate.decide(delta_hat_ms=1.0)
    assert not decision.admitted
    assert decision.quantile_ms > decision.threshold_ms


def test_gate_threshold_scales_with_the_margin_ratio():
    cal = conformal()
    for _ in range(50):
        cal.observe(100.0, 100.2)
    strict = ConformalDynaGate(cal, alpha=0.1, margin_ratio=0.1)
    lenient = ConformalDynaGate(cal, alpha=0.1, margin_ratio=0.9)
    delta = 1.0  # strict threshold 0.1 ms, lenient threshold 0.9 ms, error ~0.2 ms
    assert not strict.admit(delta)
    assert lenient.admit(delta)


def test_gate_rejects_invalid_configuration():
    with pytest.raises(ValueError, match="alpha"):
        ConformalDynaGate(conformal(), alpha=0.0)
    with pytest.raises(ValueError, match="margin_ratio"):
        ConformalDynaGate(conformal(), margin_ratio=2.0)


def test_gate_counts_both_outcomes():
    cal = conformal()
    for _ in range(50):
        cal.observe(100.0, 100.05)
    gate = ConformalDynaGate(cal, alpha=0.1, margin_ratio=0.25)
    gate.decide(10.0)
    gate.decide(0.01)
    assert gate.admitted == 1
    assert gate.rejected == 1


def test_gate_observing_only_real_episodes_is_the_callers_duty():
    """Feeding a synthetic prediction back as a measurement collapses the bound.

    The gate cannot detect this; the test documents the contract instead of
    pretending to enforce it.
    """
    cal = conformal()
    for _ in range(50):
        cal.observe(100.0, 100.0)  # self-consistent "measurements" of itself
    gate = ConformalDynaGate(cal, alpha=0.1, margin_ratio=0.01)
    assert gate.admit(1.0), "a twin calibrated on its own outputs admits everything"


# ---------------------------------------------------------------------------
# Shield admission, scale invariance, empty masks, and conformal finiteness
# ---------------------------------------------------------------------------


def test_one_loaded_vector_normalises_to_one_at_every_scale_and_rate():
    """The normalised statistic is scale-free without an additive denominator bias.

    ``delta0=1e-9`` biased every positive mean by ``delta0/mean``, so W1's
    0.008 ms demand made a one-loaded vector score 0.9999955 instead of 1.0 and
    the bound's mask depended on the unit the demands were reported in.
    """
    import math

    for rate in (0.5, 1.0, 2.5, 6.0):
        for scale in (1e-6, 1.0, 1e6):
            loads = {"a": 10.0 * scale / rate, "b": 0.0, "c": 0.0}
            assert relative_imbalance(loads) == 1.0
            assert load_imbalance(loads) == pytest.approx(math.sqrt(2.0))
    # The shim is accepted but ignored; a negative one is refused.
    loads = {"a": 0.008, "b": 0.0032, "c": 0.0013333333333333333}
    assert load_imbalance(loads) == load_imbalance(loads, delta0=1e-9)
    with pytest.raises(ValueError, match="delta0"):
        load_imbalance(loads, delta0=-1.0)


def test_first_step_mask_is_scale_free_on_a_heterogeneous_fleet():
    """The same demand ratios must give the same admissible set at any scale."""
    from fogbus6_core.continuum import W1, ContinuumProfile, build_state

    snapshot_state = build_state(ContinuumProfile.emulated())
    shield = TwinShield(snapshot_state, spec(), security=SecurityState())
    demands = W1.graph.compute_ms
    scaled = {task: value * 1e6 for task, value in demands.items()}
    partial: dict[str, str] = {}
    first = True
    for task in W1.graph.topological_order():
        base = shield.decide(task, partial, demands)
        other = shield.decide(task, partial, scaled)
        assert base.admissible == other.admissible
        assert base.strict == other.strict
        if first:
            # Lexicographic tie-break (iota_elig, L_h^(k)(h), host_id): every
            # candidate ties at 1.0 on the first idle step, so projected
            # service load w / mu_h deterministically retains the fastest half
            # (cloud0, cloud1, fog0) instead of ASCII-first edge0.
            assert base.admissible == ("cloud0", "cloud1", "fog0")
            assert all(value == 1.0 for value in base.imbalance_by_host.values())
            first = False
        partial[task] = base.admissible[0]


def test_admissible_hosts_equals_decide_on_a_heterogeneous_fleet():
    """admissible_hosts() and decide() must enforce the identical admission rule."""
    rng = random.Random(23)
    for _ in range(40):
        count = rng.randint(2, 6)
        nodes = [
            node(
                f"h{index}",
                rng.choice(["edge", "fog", "cloud"]),
                rate=rng.choice([0.5, 1.0, 2.5, 6.0]),
                cores=rng.choice([1, 2, 4, 8]),
                queue_backlog_ms=rng.choice([0.0, 1.0, 40.0]),
            )
            for index in range(count)
        ]
        s = state(*nodes)
        security = SecurityState(
            risk_by_host={
                candidate.host_id: rng.choice([0.0, 0.1, 0.3])
                for candidate in nodes
            },
            quarantined=frozenset(
                candidate.host_id
                for candidate in nodes
                if rng.random() < 0.15
            ),
        )
        shield = TwinShield(
            s,
            spec(epsilon_load=rng.choice([0.0, 0.05, 0.35, 0.9])),
            security=security,
        )
        demands = {
            f"t{index}": rng.choice([0.008, 1.0, 10.0, 250.0])
            for index in range(4)
        }
        partial: dict[str, str] = {}
        for task in ("t0", "t1", "t2"):
            decision = shield.decide(task, partial, demands)
            assert shield.admissible_hosts(task, partial, demands) == decision.admissible
            if rng.random() < 0.5:
                partial[task] = rng.choice([candidate.host_id for candidate in nodes])
        # The task under test is already placed: decide() moves it, not copies it.
        partial["t3"] = rng.choice([candidate.host_id for candidate in nodes])
        decision = shield.decide("t3", partial, demands)
        # decide() recorded a yield entry; compare the rule, not the record.
        assert (
            shield.admissible_hosts("t3", partial, demands)
            == decision.admissible
        )


def test_a_plan_repaired_with_the_shield_replays_as_admissible():
    """A shield-repaired distributed plan must stay inside decide()'s mask."""
    from fogbus6_core.continuum import (
        W2,
        ContinuumProfile,
        build_state,
        make_snapshot,
    )
    from fogbus6_core.pramana import PramanaGate

    snapshot = make_snapshot(build_state(ContinuumProfile.emulated()))
    control = spec()
    placement = {task: "edge0" for task in W2.tasks}
    shield = TwinShield(snapshot.state, control, security=snapshot.security)
    repaired = PramanaGate().repair_with_shield(
        W2.graph,
        snapshot,
        control,
        placement,
        shield,
        task_classes=W2.task_classes,
    )
    partial: dict[str, str] = {}
    for task in W2.graph.topological_order():
        decision = shield.decide(task, partial, W2.graph.compute_ms)
        assert repaired[task] in decision.admissible, (
            f"repaired placement puts {task!r} on {repaired[task]!r}, which "
            f"decide() excludes ({decision.admissible})"
        )
        partial[task] = repaired[task]


def test_a_present_empty_allow_list_binds_to_nothing():
    """An advertised residency mask that admits nowhere must not fall open."""
    s = uniform_state(3)
    for mask in (
        {"t0": ()},
        {"t0": (), "*": ("edge", "fog", "cloud")},
    ):
        shield = TwinShield(s, spec(tier_mask=mask))
        assert shield.security_admissible("t0") == ()
        decision = shield.decide("t0", {}, DEMANDS)
        assert decision.admissible == ()
        assert "no security-admissible" in decision.reason
        assert shield.admissible_hosts("t0", {}, DEMANDS) == ()


def test_a_missing_mask_key_is_not_a_constraint():
    """Absence of a key is not the same statement as an empty allow-list."""
    s = uniform_state(3)
    masked = spec(tier_mask={"hipaa": ("cloud",)})
    unrestricted = TwinShield(s, masked, task_classes={"t0": "public"})
    assert set(unrestricted.security_admissible("t0")) == {
        candidate.host_id for candidate in s.nodes
    }
    # The class the mask names is still bound by it.
    resolved = TwinShield(s, masked, task_classes={"t0": "hipaa"})
    assert resolved.security_admissible("t0") == ("h2",)


def test_gate_refuses_a_non_finite_scale():
    """Non-finite placement ranges must not be admitted."""
    import math

    cal = conformal()
    for _ in range(50):
        cal.observe(100.0, 100.05)
    gate = ConformalDynaGate(cal, alpha=0.1, margin_ratio=0.25)
    for bad in (math.inf, -math.inf, math.nan):
        decision = gate.decide(delta_hat_ms=bad)
        assert not decision.admitted
        assert "finite" in decision.reason
        assert decision.delta_hat_ms is None
    # A garbage object is refused too, not coerced into a scale.
    decision = gate.decide(delta_hat_ms="1.0")
    assert not decision.admitted
    assert "not a number" in decision.reason


def test_gate_refuses_an_infinite_conformal_bound():
    """An unbounded conformal quantile admits nothing."""
    cal = TwinCalibrator(scope="test").conformal
    for _ in range(20):
        cal.observe(10.0, 10.05)
    # n=20, alpha=0.01 -> ceil(21*0.99) = 21 > n: the honest answer is +inf.
    gate = ConformalDynaGate(cal, alpha=0.01, margin_ratio=0.25)
    decision = gate.decide(delta_hat_ms=1.0)
    assert not decision.admitted
    assert decision.quantile_ms is None
    assert "finite" in decision.reason
    assert gate.rejected == 1


# ---------------------------------------------------------------------------
# Eligible-host normalization (iota_elig) and formal queue_gate_ms
# ---------------------------------------------------------------------------


def _three_site_14_host_state(
    *,
    edge_rate: float = 0.5,
    fog_rate: float = 1.4,
    cloud_rate: float = 0.85,
    queue_by_host: dict[str, float] | None = None,
) -> ContinuumState:
    queues = queue_by_host or {}
    nodes = [
        node(f"edge{i}", "edge", rate=edge_rate, queue_backlog_ms=queues.get(f"edge{i}", 0.0))
        for i in range(8)
    ]
    nodes.extend(
        node(f"fog{i}", "fog", rate=fog_rate, queue_backlog_ms=queues.get(f"fog{i}", 0.0))
        for i in (1, 2)
    )
    nodes.extend(
        node(f"cloud{i}", "cloud", rate=cloud_rate, queue_backlog_ms=queues.get(f"cloud{i}", 0.0))
        for i in range(1, 5)
    )
    return state(*nodes)


def test_eligible_host_normalization_fog_mask_50_50_split_is_zero():
    """A 50/50 split on 2 Fog hosts out of 14 actors yields imbalance 0.0.

    Under global-N normalization, placing evenly across m=2 masked Fog hosts out
    of N=14 actors produced sqrt(12/26) = 0.6794 > 0.65, failing the strict bound.
    Normalizing over H_elig^(k) eliminates this artificial masked-tier penalty.
    """
    s = _three_site_14_host_state()
    control = spec(epsilon_load=0.65, tier_mask={"*": ("fog",)})
    shield = TwinShield(s, control)
    assert shield.security_admissible("t0") == ("fog1", "fog2")

    demands = {"t0": 10.0, "t1": 10.0}
    step1 = shield.decide("t0", {}, demands)
    assert step1.imbalance_by_host["fog1"] == pytest.approx(1.0)
    assert step1.imbalance_by_host["fog2"] == pytest.approx(1.0)

    step2 = shield.decide("t1", {"t0": "fog1"}, demands)
    assert step2.imbalance_by_host["fog2"] == pytest.approx(0.0)
    assert step2.imbalance_by_host["fog1"] == pytest.approx(1.0)
    assert step2.strict is True
    assert step2.admissible == ("fog2",)


def test_eligible_host_domain_keeps_prior_loaded_host_and_excludes_idle_clouds():
    """Mixed-mask trajectories retain L > 0 prior hosts while dropping idle clouds."""
    s = _three_site_14_host_state(edge_rate=1.0, fog_rate=2.0, cloud_rate=4.0)
    control = spec(
        epsilon_load=0.65,
        tier_mask={"t0": ("edge",), "t1": ("fog",)},
    )
    shield = TwinShield(s, control)
    demands = {"t0": 10.0, "t1": 10.0}

    # Task 1 placed 10.0 ms on edge0 (L_edge0 = 10.0 > 0); task 2 masks to Fog.
    # H_elig^(2) must be {edge0, fog1, fog2} (n_eff = 3), excluding idle clouds/edges.
    step2 = shield.decide("t1", {"t0": "edge0"}, demands)
    expected_norm = relative_imbalance({"edge0": 10.0, "fog1": 5.0, "fog2": 0.0})
    expected_raw = load_imbalance({"edge0": 10.0, "fog1": 5.0, "fog2": 0.0})

    assert step2.imbalance_by_host["fog1"] == pytest.approx(expected_norm)
    assert step2.imbalance_by_host["fog2"] == pytest.approx(expected_norm)
    assert step2.strict is True
    assert step2.admissible == ("fog1", "fog2")

    raw = shield.raw_imbalance_for("t1", {"t0": "edge0"}, demands, ("fog1", "fog2"))
    assert raw["fog1"] == pytest.approx(expected_raw)
    assert raw["fog2"] == pytest.approx(expected_raw)

    # Removing the 4 idle cloud hosts must produce identical scores.
    no_cloud_state = state(*[n for n in s.nodes if n.tier != "cloud"])
    no_cloud_shield = TwinShield(no_cloud_state, control)
    no_cloud_step2 = no_cloud_shield.decide("t1", {"t0": "edge0"}, demands)
    assert no_cloud_step2.imbalance_by_host == step2.imbalance_by_host


def test_queue_gate_ms_bypasses_when_eligible_queues_low_and_activates_when_high():
    """ControlSpec.queue_gate_ms gates Stage 2 on candidate-scoped backlog/rate."""
    control = spec(
        epsilon_load=0.35,
        queue_gate_ms=5.0,
        tier_mask={"*": ("fog",)},
    )
    # fog1 backlog/rate = 10.0 / 2.0 = 5.0 ms (<= 5.0 -> bypass).
    # edge0 carries huge backlog (100 ms), but is masked out of candidates.
    idle_eligible = _three_site_14_host_state(
        edge_rate=1.0,
        fog_rate=2.0,
        cloud_rate=4.0,
        queue_by_host={"fog1": 10.0, "fog2": 0.0, "edge0": 100.0},
    )
    shield = TwinShield(idle_eligible, control)
    assert shield.queue_gate_ms == pytest.approx(5.0)

    d_idle = shield.decide("t1", {"t0": "fog1"}, DEMANDS)
    assert d_idle.strict is True
    assert d_idle.admissible == ("fog1", "fog2")
    assert shield.admissible_hosts("t1", {"t0": "fog1"}, DEMANDS) == ("fog1", "fog2")

    # Once an eligible host exceeds 5.0 ms (10.2 / 2.0 = 5.1 ms > 5.0 ms), Stage 2
    # activates and prunes the overloaded candidate. Also verify with_state preserves it.
    busy_eligible = _three_site_14_host_state(
        edge_rate=1.0,
        fog_rate=2.0,
        cloud_rate=4.0,
        queue_by_host={"fog1": 10.2, "fog2": 0.0, "edge0": 0.0},
    )
    busy_shield = shield.with_state(busy_eligible)
    assert busy_shield.queue_gate_ms == pytest.approx(5.0)
    d_busy = busy_shield.decide("t1", {"t0": "fog1"}, DEMANDS)
    assert d_busy.admissible == ("fog2",)
    assert "fog1" not in d_busy.admissible

    # Explicit queue_gate_ms=0.0 overrides spec.queue_gate_ms=5.0.
    override_shield = TwinShield(idle_eligible, control, queue_gate_ms=0.0)
    assert override_shield.queue_gate_ms == 0.0
    d_override = override_shield.decide("t1", {"t0": "fog1"}, DEMANDS)
    assert d_override.admissible == ("fog2",)

    for bad in (-1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="queue_gate_ms"):
            TwinShield(idle_eligible, control, queue_gate_ms=bad)


def test_step1_idle_median_fallback_prefers_fastest_hosts_over_ascii_order():
    """M2: step-1 idle ties break by projected service load L_h^(1) = w/mu_h, not ASCII id."""
    nodes = [
        node("edge1", "edge", rate=0.1685),
        node("edge2", "edge", rate=0.1671),
        node("edge3", "edge", rate=0.1740),
        node("edge4", "edge", rate=0.1920),
        node("edge5", "edge", rate=0.5850),
        node("edge6", "edge", rate=0.5920),
        node("edge7", "edge", rate=0.6010),
        node("edge8", "edge", rate=0.6070),
        node("fog1", "fog", rate=0.9973),
        node("fog2", "fog", rate=1.0074),
        node("cloud1", "cloud", rate=0.8863),
        node("cloud2", "cloud", rate=0.7973),
        node("cloud3", "cloud", rate=0.8486),
        node("cloud4", "cloud", rate=0.8544),
    ]
    heterogeneous_14 = state(*nodes)
    control = spec(
        epsilon_load=0.35,
        queue_gate_ms=0.0,
        tier_mask={"*": ("edge", "fog")},
    )
    shield = TwinShield(heterogeneous_14, control, queue_gate_ms=0.0)
    demands = {"t0": 15.0}
    decision = shield.decide("t0", {}, demands)

    assert decision.strict is False
    assert len(decision.imbalance_by_host) == 10
    assert all(val == 1.0 for val in decision.imbalance_by_host.values())
    # Must retain fog1, fog2 and the 3 fastest Pi 5B edge boards (edge6, edge7, edge8),
    # NOT ASCII-first slow edge1..edge5.
    expected = ("edge6", "edge7", "edge8", "fog1", "fog2")
    assert decision.admissible == expected
    assert shield.admissible_hosts("t0", {}, demands) == expected
    assert "fog1" in decision.admissible and "fog2" in decision.admissible
    assert not ({"edge1", "edge2", "edge3", "edge4"} & set(decision.admissible))

    # Order of node registration in ContinuumState must not affect the result.
    reversed_shield = TwinShield(
        state(*reversed(nodes)), control, queue_gate_ms=0.0
    )
    assert reversed_shield.decide("t0", {}, demands).admissible == expected


def test_twin_shield_distributed_memory_max_enforcement_on_edge_1p8gib():
    """Stage 1 excludes hosts whose memory.max cannot fit task or co-located RSS."""
    cluster = state(
        node("edge0", "edge", rate=0.60),
        node("fog0", "fog", rate=1.00),
        node("cloud0", "cloud", rate=0.88),
    )
    control = spec(epsilon_load=0.65, queue_gate_ms=5.0)
    mem_caps = {
        "edge0": 1843.2,   # 1.8 GiB Edge board
        "fog0": 8192.0,    # 8 GiB Fog VM
        "cloud0": 16384.0, # 16 GiB Cloud VM
    }
    task_rss = {
        "heavy_infer": 2048.0,  # exceeds 1.8 GiB Edge cap alone
        "stage_a": 1000.0,      # fits Edge alone (1000 <= 1843.2)
        "stage_b": 1000.0,      # co-located stage_a + stage_b = 2000 > 1843.2
    }
    demands = {"heavy_infer": 50.0, "stage_a": 20.0, "stage_b": 20.0}
    shield = TwinShield(
        cluster,
        control,
        task_rss_mb=task_rss,
        host_memory_max_mb=mem_caps,
    )

    # Single heavy task cannot run on 1.8 GiB edge0.
    assert shield.security_admissible("heavy_infer") == ("cloud0", "fog0")
    dec_heavy = shield.decide("heavy_infer", {}, demands)
    assert "edge0" not in dec_heavy.admissible
    assert set(dec_heavy.admissible) == {"cloud0", "fog0"}

    # First 1000 MB task fits edge0; second 1000 MB task cannot co-locate on edge0.
    assert "edge0" in shield.security_admissible("stage_a")
    dec_second = shield.decide("stage_b", {"stage_a": "edge0"}, demands)
    assert "edge0" not in dec_second.admissible
    assert "edge0" not in shield.admissible_hosts("stage_b", {"stage_a": "edge0"}, demands)

    # with_state preserves memory caps and task RSS profiles.
    cloned = shield.with_state(cluster)
    assert "edge0" not in cloned.security_admissible("heavy_infer")

    with pytest.raises(ValueError, match="task_rss_mb"):
        TwinShield(cluster, control, task_rss_mb={"a": -10.0})
    with pytest.raises(ValueError, match="host_memory_max_mb"):
        TwinShield(cluster, control, host_memory_max_mb={"edge0": 0.0})
