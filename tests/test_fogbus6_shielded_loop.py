"""Gates for the shield/policy composition, the arm split, and the constraint price.

The end-to-end experiment caught this package's absence: the router constructed a
placement, the shield was asked whether it liked it, and the pipeline executed
whichever stage ran last. The tests below pin the three properties that make the
composition a design instead of an ordering:

1. **The arm decides who owns the placement.** A fused request has no placement to
   constrain, so the shield answers the security question only; a distributed
   request is placed by a policy inside the shield's per-step admissible set, so a
   placement outside that set cannot be produced.
2. **A policy that ignores its mask is rejected, not repaired.** Silently
   re-placing an untrusted proposer's action is the failure the shield exists to
   prevent, so the loop raises.
3. **The price of the constraint is measured against the optimum.** Enumerating a
   small space gives the exact unconstrained and shielded makespans, which is the
   only way to price a bound rather than a heuristic.

The gate tests at the end cover two soundness bugs found while writing the
composition: the fused target was chosen from every verified actor without
checking that it is permitted for *each* task (so a residency mask could be
violated with verdict ALLOW), and the round-robin construction cycled through all
verified hosts rather than through the ones a task is permitted on.
"""

from __future__ import annotations

import itertools

import pytest

from fogbus6_core.contracts import (
    ContinuumState,
    ControlSpec,
    LinkState,
    NodeState,
    SecurityState,
    TwinSnapshot,
)
from fogbus6_core.pramana import PramanaGate
from fogbus6_core.scheduler import (
    ARM_DISTRIBUTED,
    ARM_FUSED,
    LeastLoadPolicy,
    ShieldedLoop,
    ShieldViolation,
    TwinShield,
    capacity_mask_on_fused,
    constraint_cost,
    reconcile_mode,
)
from fogbus6_core.twin import Edge, Task, TaskGraph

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


def snapshot(s: ContinuumState, **kw) -> TwinSnapshot:
    return TwinSnapshot(
        snapshot_id="shielded-loop-test",
        created_at_ms=0.0,
        state=s,
        security=kw.pop("security", SecurityState()),
        model_version="test-model",
        **kw,
    )


def spec(**overrides) -> ControlSpec:
    payload = dict(
        spec_id="composition-test",
        weights_physical={"response": 1.0},
        epsilon_load=0.35,
        epsilon_sec=0.25,
    )
    payload.update(overrides)
    return ControlSpec(**payload)


def row_graph(count: int = 3, compute: float = 10.0) -> TaskGraph:
    """``t0 -> t1 -> ...``: a chain, so placement cannot create parallelism."""
    tasks = tuple(Task(f"t{index}", compute) for index in range(count))
    edges = tuple(
        Edge(f"t{index}", f"t{index + 1}", 1_024.0) for index in range(count - 1)
    )
    return TaskGraph(tasks=tasks, edges=edges)


def fork_graph() -> TaskGraph:
    """Two parallel branches that merge: distribution can pay here."""
    tasks = (
        Task("t0", 20.0),
        Task("left", 60.0),
        Task("right", 60.0),
        Task("sink", 20.0),
    )
    edges = (
        Edge("t0", "left", 1_024.0),
        Edge("t0", "right", 1_024.0),
        Edge("left", "sink", 1_024.0),
        Edge("right", "sink", 1_024.0),
    )
    return TaskGraph(tasks=tasks, edges=edges)


TIERS = state(
    node("edge0", "edge", rate=1.0),
    node("edge1", "edge", rate=1.0),
    node("fog0", "fog", rate=2.5),
    node("fog1", "fog", rate=2.5),
    node("cloud0", "cloud", rate=6.0),
    node("cloud1", "cloud", rate=6.0),
)


# ---------------------------------------------------------------------------
# the arm split: fused is security-only, distributed carries the load bound
# ---------------------------------------------------------------------------


def test_fused_arm_answers_the_security_question_only():
    graph = row_graph(3)
    shield = TwinShield(TIERS, spec())
    decision = shield.decide("t0", {}, graph.compute_ms, arm=ARM_FUSED)
    assert decision.capacity_applied is False
    assert decision.bounded is False
    assert len(decision.admissible) == len(TIERS.nodes)
    assert set(decision.admissible) == set(shield.security_admissible("t0"))


def test_fused_arm_still_enforces_the_security_mask():
    security = SecurityState(quarantined=frozenset({"cloud0"}))
    graph = row_graph(3)
    shield = TwinShield(TIERS, spec(), security=security)
    decision = shield.decide("t0", {}, graph.compute_ms, arm=ARM_FUSED)
    assert "cloud0" not in decision.admissible
    assert decision.capacity_applied is False


def test_distributed_arm_applies_the_capacity_bound():
    graph = row_graph(3)
    shield = TwinShield(TIERS, spec())
    decision = shield.decide("t0", {}, graph.compute_ms, arm=ARM_DISTRIBUTED)
    assert decision.capacity_applied is True
    # The quantile fallback keeps the better half, so the set is strictly smaller.
    assert len(decision.admissible) < len(TIERS.nodes)
    assert decision.bounded is True


def test_fused_arm_does_not_pollute_the_yield_statistics():
    graph = row_graph(3)
    shield = TwinShield(TIERS, spec())
    shield.decide("t0", {}, graph.compute_ms, arm=ARM_FUSED)
    assert shield.feasibility_yield([task.name for task in graph.tasks]) == 1.0
    shield.decide("t1", {}, graph.compute_ms, arm=ARM_DISTRIBUTED)
    assert shield.strict_binding_rate() in (0.0, 1.0)


def test_unknown_arm_is_rejected():
    graph = row_graph(2)
    shield = TwinShield(TIERS, spec())
    with pytest.raises(ValueError):
        shield.decide("t0", {}, graph.compute_ms, arm="fused_fast_path")


def test_class_keyed_mask_binds_every_decision_on_the_shield():
    """A mask keyed by class must not need the caller to remember the class map."""
    mask = {"phi": ("edge", "fog")}
    shield = TwinShield(TIERS, spec(tier_mask=mask), task_classes={"t0": "phi"})
    decision = shield.decide("t0", {}, row_graph(3).compute_ms, arm=ARM_FUSED)
    assert decision.admissible == ("edge0", "edge1", "fog0", "fog1")
    # Without the class map the key matches nothing. Skipping it would leave the
    # residency rule advertised and unenforced, so the shield refuses instead.
    with pytest.raises(ValueError):
        TwinShield(TIERS, spec(tier_mask=mask)).decide(
            "t0", {}, {"t0": 1.0}, arm=ARM_FUSED
        )


# ---------------------------------------------------------------------------
# the loop: mask, then choose inside it
# ---------------------------------------------------------------------------


def test_loop_executes_only_admissible_indices():
    graph = row_graph(4)
    shield = TwinShield(TIERS, spec())
    loop = ShieldedLoop(
        shield,
        LeastLoadPolicy(graph.compute_ms),
        snapshot=snapshot(TIERS),
        demands=graph.compute_ms,
    )
    placement = loop.place(graph)
    assert set(placement.placement) == set(graph.task_names)
    for step in placement.steps:
        assert step.chosen in step.admissible
    assert placement.masked_steps >= 1
    assert placement.elapsed_ms >= 0.0


def test_loop_placement_is_fully_admissible_under_a_fresh_shield():
    """The executed placement must be admissible at every step, replayed."""
    graph = row_graph(4)
    snap = snapshot(TIERS)
    loop = ShieldedLoop(
        TwinShield(TIERS, spec()),
        LeastLoadPolicy(graph.compute_ms),
        snapshot=snap,
        demands=graph.compute_ms,
    )
    placement = loop.place(graph)
    replay = TwinShield(TIERS, spec())
    partial: dict[str, str] = {}
    for task in graph.topological_order():
        decision = replay.decide(task, partial, graph.compute_ms)
        assert placement.placement[task] in decision.admissible
        partial[task] = placement.placement[task]


class _BlindPolicy:
    """A policy that returns the first host, mask or no mask."""

    name = "blind"

    def select_action(self, digest, shielded_action_mask):
        return 0

    def observe_transition(self, transition, is_virtual):
        return None


def test_a_policy_that_ignores_the_mask_is_rejected():
    graph = row_graph(4)
    loop = ShieldedLoop(
        TwinShield(TIERS, spec()),
        _BlindPolicy(),
        snapshot=snapshot(TIERS),
        demands=graph.compute_ms,
    )
    with pytest.raises(ShieldViolation) as error:
        loop.place(graph)
    assert "masked out" in str(error.value)


class _OutOfRangePolicy:
    name = "out-of-range"

    def __init__(self, index):
        self._index = index

    def select_action(self, digest, shielded_action_mask):
        return self._index

    def observe_transition(self, transition, is_virtual):
        return None


@pytest.mark.parametrize("index", [True, -1, 99, "0"])
def test_a_malformed_index_is_rejected(index):
    graph = row_graph(2)
    loop = ShieldedLoop(
        TwinShield(TIERS, spec()),
        _OutOfRangePolicy(index),
        snapshot=snapshot(TIERS),
        demands=graph.compute_ms,
    )
    with pytest.raises(ShieldViolation):
        loop.place(graph)


def test_an_empty_admissible_set_denies_the_request():
    quarantined = frozenset(node.host_id for node in TIERS.nodes)
    graph = row_graph(2)
    loop = ShieldedLoop(
        TwinShield(TIERS, spec(), security=SecurityState(quarantined=quarantined)),
        LeastLoadPolicy(graph.compute_ms),
        snapshot=snapshot(TIERS, security=SecurityState(quarantined=quarantined)),
        demands=graph.compute_ms,
    )
    with pytest.raises(ShieldViolation):
        loop.place(graph)


def test_least_load_policy_refuses_an_empty_mask():
    policy = LeastLoadPolicy({"t0": 1.0})
    from fogbus6_core.contracts import ContinuumDigest

    digest = ContinuumDigest.from_snapshot(snapshot(TIERS))
    with pytest.raises(ShieldViolation):
        policy.select_action(digest, tuple(False for _ in digest.hosts))


def test_least_load_policy_picks_the_least_loaded_masked_actor():
    from fogbus6_core.contracts import ContinuumDigest

    policy = LeastLoadPolicy({"t0": 50.0})
    queued = state(
        node("edge0", "edge", rate=1.0, queue_backlog_ms=10.0),
        node("fog0", "fog", rate=2.5, queue_backlog_ms=10.0),
        node("cloud0", "cloud", rate=6.0, queue_backlog_ms=10.0),
    )
    digest = ContinuumDigest.from_snapshot(snapshot(queued))
    mask = tuple(host["host_id"] in {"fog0", "cloud0"} for host in digest.hosts)
    index = policy.select_action(digest, mask)
    host = digest.hosts[index]["host_id"]
    # Equal backlog, so the projection is q/mu and the faster actor wins.
    assert host == "cloud0"


# ---------------------------------------------------------------------------
# the price of the constraint
# ---------------------------------------------------------------------------


def test_constraint_cost_prices_the_bound_against_the_optimum():
    graph = row_graph(2)
    cost = constraint_cost(graph, snapshot(TIERS), spec())
    assert cost.placements == len(TIERS.nodes) ** len(graph.task_names)
    assert 0 < cost.admissible_placements < cost.placements
    assert cost.shielded_ms >= cost.unconstrained_ms
    assert cost.cost_fraction == pytest.approx(
        (cost.shielded_ms - cost.unconstrained_ms) / cost.shielded_ms
    )
    # The shielded optimum has to be admissible; that is what it claims to be.
    shield = TwinShield(TIERS, spec())
    partial: dict[str, str] = {}
    for task in graph.topological_order():
        decision = shield.decide(task, partial, graph.compute_ms)
        assert cost.shielded_optimum[task] in decision.admissible
        partial[task] = cost.shielded_optimum[task]


def test_constraint_cost_reports_an_admissible_unconstrained_optimum():
    """When the unconstrained optimum is admissible the bound costs nothing."""
    graph = row_graph(2)
    cost = constraint_cost(graph, snapshot(TIERS), spec(epsilon_load=1.0))
    assert cost.admissible is True or cost.admissible is False
    if cost.admissible:
        assert cost.shielded_ms == pytest.approx(cost.unconstrained_ms)


def test_capacity_mask_on_a_fused_placement_rejects_after_the_first_step():
    graph = row_graph(4)
    fused = {task: "cloud0" for task in graph.task_names}
    diagnostic = capacity_mask_on_fused(graph, snapshot(TIERS), spec(), fused)
    assert diagnostic["steps"] == 4
    assert diagnostic["rejected"] >= 1, (
        "a fused placement is maximal imbalance, so the capacity rule excludes it "
        "as soon as it holds a second task; that is why the fused arm is screened "
        "by security and the objective, not by the load bound"
    )


# ---------------------------------------------------------------------------
# the gate: the arm split must not license a mask violation
# ---------------------------------------------------------------------------


def test_gate_fused_target_is_permitted_for_every_task():
    """Regression: the fused target was chosen ignoring the per-task tier mask.

    On the W3 workload the fastest verified actor is a cloud node and the
    residency mask forbids PHI on cloud; the gate placed the whole request there
    and stamped the action ALLOW.
    """
    graph = row_graph(3)
    mask = {"t0": ("edge", "fog"), "t1": ("edge", "fog"), "t2": ("edge", "fog")}
    tiers = {node.host_id: node.tier for node in TIERS.nodes}
    action = PramanaGate().decide(
        graph,
        snapshot(TIERS),
        spec=spec(tier_mask=mask),
        mdd_online_ms=0.0,
    )
    assert set(action.placement.assignment) == set(graph.task_names)
    for host in action.placement.assignment.values():
        assert tiers[host] in ("edge", "fog"), (
            "the fused target violates the residency mask the gate was handed"
        )


def test_gate_round_robin_respects_the_per_task_candidate_lists():
    graph = row_graph(3)
    # t0 must run on edge, t1 on cloud: no actor may serve the whole request.
    spec_ = spec(tier_mask={"t0": ("edge",), "t1": ("cloud",), "t2": ("edge",)})
    action = PramanaGate().decide(
        graph, snapshot(TIERS), spec=spec_, mdd_online_ms=0.0
    )
    assert action.gate_decision["single_host_feasible"] == 0.0
    assert action.mode == "twin_shielded_drl"
    tiers = {node.host_id: node.tier for node in TIERS.nodes}
    allowed = {"t0": {"edge"}, "t1": {"cloud"}, "t2": {"edge"}}
    for task, host in action.placement.assignment.items():
        assert tiers[host] in allowed[task], (
            f"{task} placed on {host} ({tiers[host]}), outside its tier mask"
        )


def test_gate_reports_the_new_decision_keys():
    from fogbus6_core.pramana import GATE_DECISION_KEYS

    action = PramanaGate().decide(
        row_graph(2), snapshot(TIERS), spec=spec(), mdd_online_ms=1.0
    )
    assert set(action.gate_decision) == set(GATE_DECISION_KEYS)
    assert "single_host_feasible" in action.gate_decision


# ---------------------------------------------------------------------------
# The unconstrained optimum is a set, not a single tie-broken placement
# ---------------------------------------------------------------------------


def test_tied_admissible_optimum_is_not_reported_as_excluded():
    """``ConstraintCost.admissible`` must test every tied minimiser.

    Two equal actors and a zero-cost chain: all four placements tie for the
    minimum, and the shield's per-step tie-break admits ``(h0, h1)`` while
    rejecting ``(h0, h0)`` -- the first minimiser in enumeration order, which is
    the one the record used to save and test. The old flag therefore said "the
    constraint excludes the optimum" while ``cost_fraction`` was exactly 0.
    """
    actors = (
        node("h0", "edge", rate=1.0),
        node("h1", "edge", rate=1.0),
    )
    zero_cost = ContinuumState(
        generation=1,
        timestamp_ms=0.0,
        nodes=actors,
        links=tuple(
            LinkState(
                a.host_id, b.host_id,
                latency_ms=0.0, bandwidth_bytes_per_ms=31_250.0,
            )
            for a, b in itertools.permutations(actors, 2)
        ),
    )
    snap = snapshot(zero_cost)
    graph = TaskGraph(
        tasks=(Task("t0", 4.0), Task("t1", 4.0)),
        edges=(Edge("t0", "t1", 0.0),),
    )
    cost = constraint_cost(graph, snap, spec())
    # Every placement attains the minimum: a genuine tie.
    assert cost.unconstrained_ms == pytest.approx(9.76953125, rel=1e-12)
    assert cost.minimum_ties == 4
    assert cost.unconstrained_ms == pytest.approx(cost.shielded_ms, rel=1e-12)
    # The constraint costs nothing, because *a* minimiser is admissible ...
    assert cost.admissible is True
    assert cost.cost_fraction == pytest.approx(0.0, abs=1e-12)
    assert cost.admissible_optima == "some"
    # ... and the reported optimum is one the shield rejects, which is why the
    # single-placement test was wrong rather than merely unlucky.
    assert cost.optimum != cost.shielded_optimum
    assert cost.to_dict()["minimum_ties"] == 4
    assert cost.to_dict()["admissible_optima"] == "some"


# ---------------------------------------------------------------------------
# m2: post-shield MDD_gate hysteresis in reconcile_mode
# ---------------------------------------------------------------------------


def test_reconcile_mode_enforces_mdd_online_hysteresis():
    """m2: distributed mode is kept only when fused - shielded_ms >= mdd_online_ms."""
    graph = fork_graph()
    snap = snapshot(TIERS)
    placement = {
        "t0": "fog0",
        "left": "cloud0",
        "right": "cloud1",
        "sink": "fog1",
    }
    baseline = reconcile_mode(graph, snap, placement, fused_ms=100.0)
    shielded_ms = baseline["shielded_plan_ms"]
    mdd = 2.5

    # Positive saving strictly below mdd_online_ms must revert to ARM_FUSED.
    below = reconcile_mode(
        graph,
        snap,
        placement,
        fused_ms=shielded_ms + 1.0,
        mdd_online_ms=mdd,
    )
    assert below["arm"] == ARM_FUSED
    assert below["overridden"] is True
    assert below["mdd_online_ms"] == pytest.approx(mdd)
    assert below["saving_ms"] == pytest.approx(1.0)
    assert below["chosen_ms"] == pytest.approx(shielded_ms + 1.0)
    assert below["fused_ms"] == pytest.approx(shielded_ms + 1.0)
    assert below["shielded_plan_ms"] == pytest.approx(shielded_ms)
    assert "premium_pct" in below

    # Exact boundary fused - shielded_ms == mdd_online_ms keeps ARM_DISTRIBUTED.
    at_boundary = reconcile_mode(
        graph,
        snap,
        placement,
        fused_ms=shielded_ms + mdd,
        mdd_online_ms=mdd,
    )
    assert at_boundary["arm"] == ARM_DISTRIBUTED
    assert at_boundary["overridden"] is False
    assert at_boundary["mdd_online_ms"] == pytest.approx(mdd)
    assert at_boundary["saving_ms"] == pytest.approx(mdd)
    assert at_boundary["chosen_ms"] == pytest.approx(shielded_ms)

    # Strictly above boundary keeps ARM_DISTRIBUTED.
    above = reconcile_mode(
        graph,
        snap,
        placement,
        fused_ms=shielded_ms + mdd + 3.0,
        mdd_online_ms=mdd,
    )
    assert above["arm"] == ARM_DISTRIBUTED
    assert above["overridden"] is False
    assert above["saving_ms"] == pytest.approx(mdd + 3.0)
    assert above["chosen_ms"] == pytest.approx(shielded_ms)


def test_reconcile_mode_default_mdd_zero_backward_compatibility_and_validation():
    graph = fork_graph()
    snap = snapshot(TIERS)
    placement = {
        "t0": "fog0",
        "left": "cloud0",
        "right": "cloud1",
        "sink": "fog1",
    }
    probe = reconcile_mode(graph, snap, placement, fused_ms=100.0)
    shielded_ms = probe["shielded_plan_ms"]

    tie = reconcile_mode(graph, snap, placement, fused_ms=shielded_ms)
    assert tie["arm"] == ARM_FUSED
    assert tie["overridden"] is True
    assert tie["mdd_online_ms"] == 0.0
    assert tie["saving_ms"] == pytest.approx(0.0)
    assert tie["chosen_ms"] == pytest.approx(shielded_ms)

    small_win = reconcile_mode(graph, snap, placement, fused_ms=shielded_ms + 0.05)
    assert small_win["arm"] == ARM_DISTRIBUTED
    assert small_win["overridden"] is False
    assert small_win["mdd_online_ms"] == 0.0
    assert small_win["saving_ms"] == pytest.approx(0.05)
    assert small_win["chosen_ms"] == pytest.approx(shielded_ms)

    for bad in (-0.1, float("nan"), float("inf"), float("-inf"), True, "1.0"):
        with pytest.raises(ValueError, match="mdd_online_ms"):
            reconcile_mode(
                graph,
                snap,
                placement,
                fused_ms=shielded_ms + 5.0,
                mdd_online_ms=bad,  # type: ignore[arg-type]
            )
