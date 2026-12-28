"""Contract tests for `fogbus6_core.contracts`.

These are the contract gates that every runtime component depends on. They are
deliberately hostile: each test either round-trips a record through JSON, or
asserts that a malformed record is rejected at construction. A contract that
silently accepts an impossible state is worse than no contract, because the
certificate would then be issued over it.
"""

from __future__ import annotations

import json
import math

import pytest

from fogbus6_core.contracts import (
    MITRE_TECHNIQUES,
    SCHEMA_VERSION,
    TIERS,
    Action,
    CanonicalTransition,
    CertificateReport,
    ContinuumDigest,
    ContinuumState,
    ControlSpec,
    LinkState,
    NodeState,
    Placement,
    RoutingMode,
    SecurityEvent,
    SecurityState,
    SecurityVerdict,
    TwinSnapshot,
)

# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


def node(host_id: str = "edge0", tier: str = "edge", **kwargs) -> NodeState:
    defaults = dict(cpu_cores=4, service_rate=1.0)
    defaults.update(kwargs)
    return NodeState(host_id=host_id, tier=tier, **defaults)


def state(**kwargs) -> ContinuumState:
    nodes = kwargs.pop(
        "nodes",
        (
            node("edge0", "edge", service_rate=1.0),
            node("fog0", "fog", service_rate=2.5),
            node("cloud0", "cloud", service_rate=6.0),
        ),
    )
    return ContinuumState(
        generation=kwargs.pop("generation", 1),
        timestamp_ms=kwargs.pop("timestamp_ms", 1000.0),
        nodes=tuple(nodes),
        links=kwargs.pop(
            "links",
            (
                LinkState("edge0", "fog0", latency_ms=8.0, bandwidth_bytes_per_ms=31_250.0),
                LinkState("fog0", "cloud0", latency_ms=35.0, bandwidth_bytes_per_ms=12_500.0),
            ),
        ),
        **kwargs,
    )


def snapshot(**kwargs) -> TwinSnapshot:
    return TwinSnapshot(
        snapshot_id=kwargs.pop("snapshot_id", "snap-1"),
        created_at_ms=kwargs.pop("created_at_ms", 1000.0),
        state=kwargs.pop("state", state()),
        **kwargs,
    )


def spec(**kwargs) -> ControlSpec:
    defaults = dict(
        spec_id="spec-1",
        weights_physical={"response": 1.0, "network": 0.2},
    )
    defaults.update(kwargs)
    return ControlSpec(**defaults)


def report(**kwargs) -> CertificateReport:
    defaults = dict(
        spec_id="spec-1",
        snapshot_id="snap-1",
        passed=True,
        kappa=0.0,
        rho=1.0,
        shield_yield=1.0,
        delta_lower_ms=0.02,
        delta_upper_ms=0.32,
        mdd_ms=0.13,
        delta_basis="bounded",
        mdd_statistic="both",
    )
    defaults.update(kwargs)
    return CertificateReport(**defaults)


# ---------------------------------------------------------------------------
# node and state
# ---------------------------------------------------------------------------


def test_node_round_trips():
    original = node("edge0", "edge", cpu_utilization=0.4, risk_score=0.25, capacity_ms=500.0)
    restored = NodeState.from_dict(original.to_dict())
    assert restored == original


def test_node_rejects_unknown_tier():
    with pytest.raises(ValueError, match="tier"):
        node("edge0", "datacentre")


def test_node_rejects_out_of_range_ratio():
    with pytest.raises(ValueError, match="cpu_utilization"):
        node(cpu_utilization=1.5)


def test_node_rejects_nonpositive_service_rate():
    with pytest.raises(ValueError, match="service_rate"):
        node(service_rate=0.0)


def test_node_capacity_infinity_survives_json():
    original = node(capacity_ms=math.inf)
    payload = original.to_dict()
    assert payload["capacity_ms"] is None
    assert NodeState.from_dict(payload) == original


def test_node_trusted_reflects_signature_and_quarantine():
    assert node().trusted
    assert not node(signature_valid=False).trusted
    assert not node(quarantined=True).trusted


def test_link_rejects_self_loop():
    with pytest.raises(ValueError, match="distinct"):
        LinkState("edge0", "edge0", latency_ms=1.0, bandwidth_bytes_per_ms=1.0)


def test_link_rejects_full_degradation():
    with pytest.raises(ValueError, match="dos_degradation"):
        LinkState("edge0", "fog0", latency_ms=1.0, bandwidth_bytes_per_ms=1.0, dos_degradation=1.0)


def test_state_round_trips():
    original = state()
    restored = ContinuumState.from_dict(original.to_dict())
    assert restored == original


def test_state_rejects_duplicate_hosts():
    with pytest.raises(ValueError, match="unique"):
        state(nodes=(node("edge0"), node("edge0", "fog")))


def test_state_rejects_dangling_link():
    with pytest.raises(ValueError, match="unknown host"):
        state(links=(LinkState("edge0", "nope", latency_ms=1.0, bandwidth_bytes_per_ms=1.0),))


def test_state_advanced_bumps_generation():
    original = state()
    moved = original.advanced(timestamp_ms=2000.0)
    assert moved.generation == original.generation + 1
    assert moved.timestamp_ms == 2000.0
    assert original.generation == 1  # parent untouched


def test_state_lookups_and_trusted_hosts():
    s = state()
    assert s.node("fog0").tier == "fog"
    assert s.link("edge0", "fog0").latency_ms == 8.0
    assert s.has_link("fog0", "cloud0")
    assert not s.has_link("cloud0", "fog0")
    assert set(s.trusted_hosts) == {"edge0", "fog0", "cloud0"}
    assert s.tier_of["cloud0"] == "cloud"
    with pytest.raises(KeyError):
        s.node("missing")


def test_state_with_node_replaces():
    s = state()
    updated = s.with_node(node("fog0", "fog", service_rate=9.0))
    assert updated.node("fog0").service_rate == 9.0
    assert updated.generation == s.generation + 1
    assert len(updated.nodes) == len(s.nodes)


# ---------------------------------------------------------------------------
# security plane
# ---------------------------------------------------------------------------


def test_security_event_round_trips():
    event = SecurityEvent(
        event_id="evt-1",
        timestamp_ms=1200.0,
        technique="T1496",
        target_host="fog0",
        severity=0.6,
        detail="cpu 98%",
    )
    assert SecurityEvent.from_dict(event.to_dict()) == event


def test_security_event_rejects_unknown_technique():
    with pytest.raises(ValueError, match="technique"):
        SecurityEvent("evt-1", 1.0, "T9999", "fog0", 0.5)


def test_security_event_vocabulary_matches_mitre_table():
    for technique in ("T1204.003", "T1496", "T1498"):
        assert technique in MITRE_TECHNIQUES


def test_security_state_accumulates_risk():
    base = SecurityState()
    first = base.with_event(SecurityEvent("e1", 10.0, "T1496", "fog0", 0.3))
    second = first.with_event(SecurityEvent("e2", 20.0, "T1496", "fog0", 0.2))
    assert second.risk_of("fog0") == pytest.approx(0.5)
    assert second.risk_of("edge0") == 0.0


def test_security_state_quarantines_on_high_severity():
    result = SecurityState().with_event(SecurityEvent("e1", 10.0, "T1204.003", "edge0", 0.8))
    assert "edge0" in result.quarantined
    assert result.blocked("edge0")


def test_security_state_event_deduplicates():
    once = SecurityState().with_event(SecurityEvent("e1", 10.0, "T1496", "fog0", 0.1))
    twice = once.with_event(SecurityEvent("e1", 11.0, "T1496", "fog0", 0.1))
    assert len(twice.events) == 1


def test_security_state_round_trips():
    original = SecurityState().with_event(SecurityEvent("e1", 10.0, "T1498", "cloud0", 0.5))
    assert SecurityState.from_dict(original.to_dict()) == original


def test_security_state_rejects_out_of_range_risk():
    with pytest.raises(ValueError, match="risk_by_host"):
        SecurityState(risk_by_host={"fog0": 2.0})


# ---------------------------------------------------------------------------
# twin
# ---------------------------------------------------------------------------


def test_snapshot_round_trips():
    original = snapshot(model_version="twin-3", calibration={"alpha": 0.25}, seed=7)
    assert TwinSnapshot.from_dict(original.to_dict()) == original


def test_snapshot_fork_is_isolated():
    parent = snapshot()
    child = parent.fork(snapshot_id="snap-2", state=parent.state.advanced())
    assert child.snapshot_id == "snap-2"
    assert child.state.generation == parent.state.generation + 1
    assert parent.snapshot_id == "snap-1"


def test_snapshot_hosts_mirror_state():
    s = snapshot()
    assert s.hosts == s.state.host_ids


# ---------------------------------------------------------------------------
# control spec
# ---------------------------------------------------------------------------


def test_spec_round_trips():
    original = spec(weights_shaping={"imbalance": 0.25}, tier_mask={"hipaa": ("cloud",)})
    assert ControlSpec.from_dict(original.to_dict()) == original


def test_spec_rejects_empty_physical_weights():
    with pytest.raises(ValueError, match="weights_physical"):
        spec(weights_physical={})


def test_spec_rejects_negative_weight():
    with pytest.raises(ValueError, match="weights_shaping"):
        spec(weights_shaping={"imbalance": -1.0})


def test_spec_rejects_unknown_tier_mask_entry():
    with pytest.raises(ValueError, match="tier_mask"):
        spec(tier_mask={"hipaa": ("mars",)})


def test_spec_rejects_out_of_range_epsilon():
    with pytest.raises(ValueError, match="epsilon_load"):
        spec(epsilon_load=1.4)


def test_spec_masses_sum_weights():
    s = spec(weights_physical={"a": 1.0, "b": 0.5}, weights_shaping={"i": 0.25})
    assert s.physical_mass == pytest.approx(1.5)
    assert s.shaping_mass == pytest.approx(0.25)


def test_spec_queue_gate_ms_defaults_and_round_trips():
    default_spec = spec()
    assert default_spec.queue_gate_ms == 0.0

    gated = spec(queue_gate_ms=5.0)
    payload = gated.to_dict()
    assert payload["queue_gate_ms"] == 5.0
    assert ControlSpec.from_dict(payload) == gated

    # Backward compatibility: legacy serialized specs omitting queue_gate_ms
    # default to 0.0 on deserialization.
    legacy_payload = {
        key: value
        for key, value in default_spec.to_dict().items()
        if key != "queue_gate_ms"
    }
    restored = ControlSpec.from_dict(legacy_payload)
    assert restored.queue_gate_ms == 0.0
    assert restored == default_spec


def test_spec_rejects_invalid_queue_gate_ms():
    for bad in (-0.1, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="queue_gate_ms"):
            spec(queue_gate_ms=bad)
    with pytest.raises(ValueError, match="queue_gate_ms"):
        spec(queue_gate_ms="5.0")  # type: ignore[arg-type]
    bad_payload = {**spec().to_dict(), "queue_gate_ms": -2.5}
    with pytest.raises(ValueError, match="queue_gate_ms"):
        ControlSpec.from_dict(bad_payload)


# ---------------------------------------------------------------------------
# certificate report
# ---------------------------------------------------------------------------


def test_report_round_trips():
    original = report(
        failures=("kappa",),
        passed=False,
        load_percentiles={"p50": 0.2, "p90": 0.4},
        samples=1728,
    )
    assert CertificateReport.from_dict(original.to_dict()) == original


def test_report_rejects_inverted_interval():
    with pytest.raises(ValueError, match="delta_lower_ms"):
        report(delta_lower_ms=1.0, delta_upper_ms=0.5)


def test_report_rejects_unknown_basis():
    with pytest.raises(ValueError, match="delta_basis"):
        report(delta_basis="vibes")


def test_report_requires_failure_names_when_unsuccessful():
    with pytest.raises(ValueError, match="failed condition"):
        report(passed=False)


def test_report_separable_uses_lower_bound():
    # The whole point of reporting an interval: clearing the floor with the
    # upper bound alone is not evidence that placement is resolvable.
    assert not report(delta_lower_ms=0.02, delta_upper_ms=0.9, mdd_ms=0.13).separable
    assert report(delta_lower_ms=0.5, delta_upper_ms=0.9, mdd_ms=0.13).separable


# ---------------------------------------------------------------------------
# action plane
# ---------------------------------------------------------------------------


def test_placement_round_trips():
    original = Placement({"t0": "edge0", "t1": "fog0"})
    assert Placement.from_dict(original.to_dict()) == original
    assert original.hosts_used() == ("edge0", "fog0")


def test_placement_rejects_empty():
    with pytest.raises(ValueError, match="at least one task"):
        Placement({})


def test_action_round_trips():
    original = Action(
        mode=RoutingMode.FUSED_FAST_PATH,
        placement=Placement({"t0": "edge0"}),
        gate_decision={"delta_ms": 0.02, "mdd_ms": 0.13},
    )
    assert Action.from_dict(original.to_dict()) == original


def test_action_rejects_unknown_mode():
    with pytest.raises(ValueError, match="mode"):
        Action(mode="magic", placement=Placement({"t0": "edge0"}))


def test_action_rejects_allow_plus_deny_prefix():
    with pytest.raises(ValueError, match="deny_"):
        Action(
            mode=RoutingMode.FUSED_FAST_PATH,
            placement=Placement({"t0": "edge0"}),
            security_verdict="maybe",
        )


def test_transition_round_trips():
    original = CanonicalTransition(
        transition_id="tr-1",
        snapshot_id="snap-1",
        action=Action(mode=RoutingMode.TWIN_SHIELDED_DRL, placement=Placement({"t0": "fog0"})),
        reward=0.5,
        done=False,
        response_time_ms=15.6,
        is_virtual=True,
        fidelity_error_ms=0.4,
        metrics={"load_imbalance": 0.2},
    )
    assert CanonicalTransition.from_dict(original.to_dict()) == original


def test_transition_rejects_negative_latency():
    with pytest.raises(ValueError, match="response_time_ms"):
        CanonicalTransition(
            transition_id="tr-1",
            snapshot_id="snap-1",
            action=Action(mode=RoutingMode.FUSED_FAST_PATH, placement=Placement({"t0": "edge0"})),
            reward=0.0,
            done=True,
            response_time_ms=-1.0,
        )


# ---------------------------------------------------------------------------
# digest
# ---------------------------------------------------------------------------


def test_digest_from_snapshot_is_json_serialisable():
    d = ContinuumDigest.from_snapshot(snapshot(), recent_response_ms={"p50": 15.6})
    payload = json.loads(json.dumps(d.to_dict()))
    assert payload["snapshot_id"] == "snap-1"
    assert len(payload["hosts"]) == 3
    assert payload["hosts"][0]["tier"] in TIERS


def test_digest_carries_security_summary():
    s = snapshot(security=SecurityState(quarantined=frozenset({"fog0"}), risk_by_host={"fog0": 0.9}))
    d = ContinuumDigest.from_snapshot(s)
    assert d.security_summary["quarantined"] == ["fog0"]
    assert d.security_summary["max_risk"] == pytest.approx(0.9)


def test_digest_round_trips():
    d = ContinuumDigest.from_snapshot(snapshot())
    assert ContinuumDigest.from_dict(d.to_dict()) == d


def test_digest_rejects_empty_hosts():
    with pytest.raises(ValueError, match="at least one host"):
        ContinuumDigest(
            snapshot_id="s",
            created_at_ms=0.0,
            generation=0,
            hosts=(),
            links=(),
            security_summary={},
            model_version="m",
        )


# ---------------------------------------------------------------------------
# whole-record integration
# ---------------------------------------------------------------------------


def test_full_chain_from_state_to_transition():
    """The pipeline the runtime performs, expressed only in contracts."""
    s = state()
    event = SecurityEvent("evt-1", 1010.0, "T1496", "fog0", 0.8)
    security = SecurityState().with_event(event)
    snap = TwinSnapshot("snap-9", 1010.0, s, security=security, model_version="twin-1")

    assert "fog0" not in snap.state.trusted_hosts or "fog0" in security.quarantined
    assert snap.state.node("fog0").trusted  # node's own flag is untouched
    assert security.blocked("fog0")  # the security plane blocks it

    action = Action(
        mode=RoutingMode.FUSED_FAST_PATH,
        placement=Placement({"t0": "edge0", "t1": "edge0"}),
        gate_decision={"delta_ms": 0.0025, "mdd_ms": 0.13},
        security_verdict=SecurityVerdict.DENY_QUARANTINE,
    )
    transition = CanonicalTransition(
        transition_id="tr-1",
        snapshot_id=snap.snapshot_id,
        action=action,
        reward=0.0,
        done=True,
        response_time_ms=4.5,
    )

    for record in (s, security, snap, action, transition, report()):
        restored = type(record).from_dict(json.loads(json.dumps(record.to_dict())))
        assert restored == record


# ---------------------------------------------------------------------------
# Contract validation, schema versioning, and immutability invariants
# ---------------------------------------------------------------------------


def test_node_rejects_an_invalid_capacity():
    """Pramana divides by capacity_ms, so an invalid value must not construct.

    ``capacity_ms`` was the only numeric NodeState field with no validation;
    ``+inf`` is the declared "no capacity declared" sentinel and stays legal,
    but negative, zero, NaN and -inf are refused at the contract boundary.
    """
    for bad in (-5.0, 0.0, float("nan"), float("-inf")):
        with pytest.raises(ValueError, match="capacity_ms"):
            node(capacity_ms=bad)
    # Non-numeric input is refused too.
    with pytest.raises(ValueError, match="capacity_ms"):
        node(capacity_ms="nan")
    # The sentinel and a positive finite budget survive.
    assert node(capacity_ms=math.inf).capacity_ms == math.inf
    assert node(capacity_ms=500.0).capacity_ms == 500.0


def test_snapshot_rejects_security_hosts_absent_from_the_state():
    """A security key naming no actor must be rejected rather than read as zero risk."""
    with pytest.raises(ValueError, match="risk_by_host.*EDGE0"):
        snapshot(security=SecurityState(risk_by_host={"EDGE0": 0.9}))
    with pytest.raises(ValueError, match="quarantined.*edge-0"):
        snapshot(security=SecurityState(quarantined=frozenset({"edge-0"})))
    with pytest.raises(ValueError, match="unsigned_images"):
        snapshot(security=SecurityState(unsigned_images=frozenset({"edge-0"})))
    with pytest.raises(ValueError, match="events target"):
        snapshot(
            security=SecurityState(
                events=(SecurityEvent("e1", 10.0, "T1496", "edge-0", 0.2),)
            )
        )
    # Known hosts are accepted, with or without a score.
    snap = snapshot(
        security=SecurityState(
            risk_by_host={"fog0": 0.4}, quarantined=frozenset({"edge0"})
        )
    )
    assert snap.security.risk_of("fog0") == pytest.approx(0.4)
    assert snap.security.risk_of("cloud0") == 0.0


def test_digest_trusted_is_the_combined_plane():
    """The digest must not report trusted:true while the security plane blocks.

    ``node.trusted`` is node-local; the digest's ``trusted`` and the snapshot's
    ``safe_hosts`` are the combined predicate, and a quarantine or unsigned
    image in either plane must win.
    """
    snap = snapshot(
        security=SecurityState(
            quarantined=frozenset({"fog0"}),
            unsigned_images=frozenset({"edge0"}),
        )
    )
    assert snap.state.node("fog0").trusted is True  # node's own flags are clean
    assert snap.safe_hosts == ("cloud0",)
    digest = ContinuumDigest.from_snapshot(snap)
    trusted = {host["host_id"]: host["trusted"] for host in digest.hosts}
    assert trusted == {"edge0": False, "fog0": False, "cloud0": True}
    assert "fog0" in digest.security_summary["quarantined"]


def test_from_dict_requires_a_schema_version():
    """Deserialisation requires an explicit matching schema_version."""
    payload = node("edge0", "edge", capacity_ms=500.0).to_dict()
    assert payload["schema_version"] == SCHEMA_VERSION
    for broken in (
        {k: v for k, v in payload.items() if k != "schema_version"},
        {**payload, "schema_version": SCHEMA_VERSION + 1},
        {**payload, "schema_version": "1"},
    ):
        with pytest.raises(ValueError, match="schema_version"):
            NodeState.from_dict(broken)
    assert NodeState.from_dict(payload) == node("edge0", "edge", capacity_ms=500.0)


def test_from_dict_refuses_missing_authority_fields():
    """A partial record must fail closed instead of defaulting to allow."""
    node_payload = node("edge0", "edge").to_dict()
    for field in ("signature_valid", "quarantined"):
        broken = {k: v for k, v in node_payload.items() if k != field}
        with pytest.raises(ValueError, match=field):
            NodeState.from_dict(broken)

    state_payload = state().to_dict()
    broken_state = {k: v for k, v in state_payload.items() if k != "provenance"}
    with pytest.raises(ValueError, match="provenance"):
        ContinuumState.from_dict(broken_state)

    security_payload = SecurityState(risk_by_host={"fog0": 0.1}).to_dict()
    for field in ("risk_by_host", "quarantined", "unsigned_images"):
        broken = {k: v for k, v in security_payload.items() if k != field}
        with pytest.raises(ValueError, match=field):
            SecurityState.from_dict(broken)

    action_payload = Action(
        mode=RoutingMode.FUSED_FAST_PATH, placement=Placement({"t0": "edge0"})
    ).to_dict()
    broken_action = {
        k: v for k, v in action_payload.items() if k != "security_verdict"
    }
    with pytest.raises(ValueError, match="security_verdict"):
        Action.from_dict(broken_action)

    transition = CanonicalTransition(
        transition_id="tr-1",
        snapshot_id="snap-1",
        action=Action(
            mode=RoutingMode.FUSED_FAST_PATH,
            placement=Placement({"t0": "edge0"}),
        ),
        reward=0.0,
        done=True,
        response_time_ms=1.0,
    ).to_dict()
    broken_transition = {k: v for k, v in transition.items() if k != "is_virtual"}
    with pytest.raises(ValueError, match="is_virtual"):
        CanonicalTransition.from_dict(broken_transition)

    snapshot_payload = snapshot().to_dict()
    broken_snapshot = {k: v for k, v in snapshot_payload.items() if k != "security"}
    with pytest.raises(ValueError, match="security"):
        TwinSnapshot.from_dict(broken_snapshot)


def test_frozen_records_own_the_irreducible_copy_of_their_mappings():
    """Frozen records copy their mappings into read-only views rather than aliasing.

    A plugin handed a record must not be able to change it, and a fork must not
    share a mutable field with its parent. The records now copy their mapping
    fields and expose read-only views.
    """
    risks = {"edge0": 0.1}
    security = SecurityState(risk_by_host=risks)
    spec_weights = {"response": 1.0}
    spec = ControlSpec(spec_id="s", weights_physical=spec_weights)
    mask = {"hipaa": ("cloud",)}
    spec_masked = ControlSpec(
        spec_id="s2", weights_physical={"response": 1.0}, tier_mask=mask
    )
    calibration = {"alpha": 0.25}
    parent = snapshot(calibration=calibration)
    assignment = {"t0": "edge0"}
    placement = Placement(assignment)
    gate_decision = {"delta_ms": 0.02}
    action = Action(mode=RoutingMode.TWIN_SHIELDED_DRL, placement=placement,
                    gate_decision=gate_decision)

    # Mutating the caller's dict after construction does not move the record.
    risks["edge0"] = 0.99
    spec_weights["response"] = 9.0
    mask["hipaa"] = ("edge",)
    calibration["alpha"] = 9.0
    assignment["t0"] = "cloud0"
    gate_decision["delta_ms"] = 9.0

    assert security.risk_of("edge0") == pytest.approx(0.1)
    assert spec.weights_physical["response"] == 1.0
    assert spec_masked.tier_mask["hipaa"] == ("cloud",)
    assert parent.calibration["alpha"] == 0.25
    assert placement.assignment["t0"] == "edge0"
    assert action.gate_decision["delta_ms"] == pytest.approx(0.02)
    assert action.placement.assignment["t0"] == "edge0"

    # And the field itself has no item assignment.
    with pytest.raises(TypeError):
        security.risk_by_host["edge0"] = 0.9  # type: ignore[index]
    with pytest.raises(TypeError):
        spec.weights_physical["response"] = 2.0  # type: ignore[index]
    with pytest.raises(TypeError):
        parent.calibration["alpha"] = 2.0  # type: ignore[index]
    with pytest.raises(AttributeError):
        security.risk_by_host = {}  # type: ignore[misc]

    # A fork inherits the immutable view, not the caller's dict.
    child = parent.fork(snapshot_id="child")
    calibration["alpha"] = 5.0
    assert child.calibration["alpha"] == 0.25
    assert child == parent.fork(snapshot_id="child")
