"""Tests for the live commit-time revalidation (``ValidAtDispatch`` on dispatch).

The gate's job is to refuse when the target became unsafe, and to refuse when
it cannot see the security plane at all. These tests pin both, plus the load
implied by the live node construction and the mode handling.
"""

from __future__ import annotations

import pytest

from fogbus6_core.contracts import SecurityState


class MockCPU:
    """Production's CPU exposes ``cores`` (``utils.types.hostProfiles.cpu``).

    Production CPU objects expose ``cores`` (not ``.total``), so the mock
    mirrors the live attribute read by ``nodes_from_actors``.
    """

    def __init__(self, cores):
        self.cores = cores
        self.frequency = 2400.0


class MockResources:
    def __init__(self, cores):
        self.cpu = MockCPU(cores)


class MockActor:
    def __init__(self, hostID, tier, cores=4):
        self.hostID = hostID
        self.tier = tier
        self.actorResources = MockResources(cores)


class MockRegistered:
    def __init__(self, actors):
        self.actors = {actor.hostID: actor for actor in actors}


class MockRegistry:
    def __init__(self, actors):
        self.registeredManager = MockRegistered(actors)


ACTORS = [
    MockActor("edge-a", "edge", 2),
    MockActor("fog-a", "fog", 4),
    MockActor("cloud-a", "cloud", 8),
]


def _module(master_utils):
    # Import after master_utils so the framework's `utils` package is loaded.
    from utils.master.security import live_precommit

    return live_precommit


def test_nodes_carry_the_delivered_capacities(master_utils):
    lp = _module(master_utils)
    nodes = lp.nodes_from_actors(ACTORS)
    by_tier = {node.tier: node for node in nodes}
    assert by_tier["edge"].capacity_ms == pytest.approx(500.0)
    assert by_tier["fog"].capacity_ms == pytest.approx(1000.0)
    assert by_tier["cloud"].capacity_ms == pytest.approx(4000.0)
    assert by_tier["cloud"].cpu_cores == 8


def test_unlabelled_actor_is_refused(master_utils):
    lp = _module(master_utils)
    with pytest.raises(lp.LivePrecommitError):
        lp.nodes_from_actors([MockActor("mystery", None)])


def test_no_security_feed_fails_closed(master_utils):
    lp = _module(master_utils)
    gate = lp.LivePrecommitGate(feed=None, mode=lp.MODE_AUDIT)
    decision = gate.check({"t1": "edge-a"}, ACTORS)
    assert decision.allowed is False
    assert decision.verdict == lp.VERDICT_NO_LIVE_STATE
    assert decision.state_available is False


def test_quarantined_target_is_denied(master_utils):
    lp = _module(master_utils)
    security = SecurityState(quarantined=frozenset({"fog-a"}))
    gate = lp.LivePrecommitGate(
        feed=lambda: security, mode=lp.MODE_AUDIT)
    decision = gate.check({"t1": "fog-a"}, ACTORS)
    assert decision.allowed is False
    assert decision.verdict == "deny_quarantine"
    assert decision.state_available is True
    assert decision.elapsed_ms >= 0.0


def test_clean_state_is_allowed_and_timed(master_utils):
    lp = _module(master_utils)
    security = SecurityState(risk_by_host={"edge-a": 0.01})
    gate = lp.LivePrecommitGate(
        feed=lambda: security, mode=lp.MODE_AUDIT)
    decision = gate.check({"t1": "edge-a", "t2": "fog-a"}, ACTORS)
    assert decision.allowed is True
    assert decision.verdict == "allow"
    assert decision.elapsed_ms >= 0.0


def test_unknown_mode_is_a_configuration_error(master_utils, monkeypatch):
    lp = _module(master_utils)
    monkeypatch.setenv(lp.PRECOMMIT_MODE_ENV, "sometimes")
    with pytest.raises(lp.LivePrecommitError):
        lp.mode_from_env()


def test_audit_is_off_by_default(master_utils, monkeypatch):
    lp = _module(master_utils)
    monkeypatch.delenv(lp.PRECOMMIT_MODE_ENV, raising=False)
    assert lp.audit_decision(MockRegistry(ACTORS), object(),
                             {"t1": "edge-a"}) is None


def test_audit_returns_a_decision_without_blocking(master_utils, monkeypatch):
    lp = _module(master_utils)
    monkeypatch.setenv(lp.PRECOMMIT_MODE_ENV, lp.MODE_AUDIT)
    decision = lp.audit_decision(MockRegistry(ACTORS), object(),
                                 {"t1": "edge-a"})
    assert decision is not None
    assert decision.allowed is False  # no feed configured in this test
    assert decision.verdict == lp.VERDICT_NO_LIVE_STATE


def _recorder():
    class Recorder:
        def __init__(self):
            self.sent = []
            self.lines = []
            self.debugLogger = self

        def info(self, *a, **k):
            self.lines.append(("info", a))

        def warning(self, *a, **k):
            self.lines.append(("warning", a))

        def error(self, *a, **k):
            self.lines.append(("error", a))

        def sendMessage(self, **kwargs):
            self.sent.append(kwargs)

    return Recorder()


def _registry_stub(basic, mode, mode_error=None):
    from utils.master.registry.base import Registry

    class Stub:
        auditPrecommit = Registry.auditPrecommit
        precommitRefusal = Registry.precommitRefusal
        _precommitNotChecked = Registry._precommitNotChecked

    stub = Stub()
    stub.basicComponent = basic
    stub._precommitMode = mode
    stub._precommitModeError = mode_error
    return stub


def _user(task_names=("t1",)):
    application = type("A", (), {"taskNameList": list(task_names)})()
    return type("U", (), {
        "nameLogPrinting": "u1", "application": application})()


def test_enforcement_refuses_only_in_enforce_mode(master_utils, tmp_path):
    from utils.master.security.live_precommit import PrecommitDecision

    user = _user()
    denied = PrecommitDecision(
        allowed=False, verdict="deny_quarantine", reasons=("r",),
        elapsed_ms=0.004, state_available=True)

    stub = _registry_stub(_recorder(), "enforce")
    assert stub.precommitRefusal(user, denied) is True
    assert stub.basicComponent.sent[0]["messageSubType"].value == "securityDenied"

    stub = _registry_stub(_recorder(), "audit")
    assert stub.precommitRefusal(user, denied) is False
    assert stub.basicComponent.sent == []

    assert stub.precommitRefusal(user, None) is False


class ActorsLike:
    """Mimic the registry collection's integer indexing (KeyError at the end)."""

    def __init__(self, actors):
        self.dict = {actor.hostID: actor for actor in actors}

    def __getitem__(self, key):
        if isinstance(key, int):
            raise KeyError(key)
        return self.dict[key]

    def __iter__(self):
        return iter(self.dict)


def test_registry_collection_is_unwrapped(master_utils):
    lp = _module(master_utils)
    nodes = lp.nodes_from_actors(ActorsLike(ACTORS))
    assert {node.host_id for node in nodes} == {"edge-a", "fog-a", "cloud-a"}


def test_audit_never_raises(master_utils, monkeypatch):
    lp = _module(master_utils)

    class Exploding:
        mode = "audit"

        def check(self, *a, **k):
            raise RuntimeError("boom")

    monkeypatch.setattr(lp, "LivePrecommitGate", lambda mode: Exploding())
    stub = _registry_stub(_recorder(), "audit")
    monkeypatch.setenv("PRECOMMIT_MODE", "audit")
    decision = stub.auditPrecommit(_user(), [(0, "edge-a")])
    assert decision is not None
    assert decision.allowed is False
    assert decision.checked is False
    assert decision.verdict == "not_checked"
    # The failure is explicit in the log, not a silent dispatch path.
    assert any(
        level == "error" and "checked=false" in str(args[0])
        for level, args in stub.basicComponent.lines)


def test_duplicate_host_entries_are_collapsed(master_utils):
    lp = _module(master_utils)
    duplicated = [
        MockActor("edge-a", "edge"),
        MockActor("edge-a", "edge"),
        MockActor("fog-a", "fog"),
    ]
    nodes = lp.nodes_from_actors(duplicated)
    assert [node.host_id for node in nodes] == ["edge-a", "fog-a"]


# ---------------------------------------------------------------------------
# Live state reflects current registrations, not stale backing-map keys
# ---------------------------------------------------------------------------


class LiveRegistrationCollection:
    """Mimic ``RegisteredActors``: live set + a backing map that keeps stale keys.

    The real ``_setitem`` stores each actor under several keys, including the
    actor object itself, and ``_delitem`` never removes that object key. A
    deregistered actor therefore stays reachable through ``dict.values()``
    while it has left ``allItems``.
    """

    def __init__(self):
        self.dict = {}
        self.allItems = set()

    def add(self, actor):
        self.dict[actor.hostID] = actor
        self.dict[actor] = actor
        self.allItems.add(actor)

    def remove(self, actor):
        self.dict.pop(actor.hostID, None)
        self.allItems.discard(actor)
        # The object key is left behind, exactly like RegisteredActors._delitem.

    def copyAll(self):
        return list(self.allItems)


def test_deregistered_actor_is_not_certified(master_utils):
    lp = _module(master_utils)
    collection = LiveRegistrationCollection()
    kept = MockActor("edge-a", "edge", 2)
    departed = MockActor("fog-a", "fog", 4)
    collection.add(kept)
    collection.add(departed)
    collection.remove(departed)

    nodes = lp.nodes_from_actors(collection)
    assert [node.host_id for node in nodes] == ["edge-a"]
    assert "fog-a" not in {node.host_id for node in nodes}

    # A placement naming the departed host is denied as an absent actor, and
    # the verdict is reachable without a security feed.
    gate = lp.LivePrecommitGate(feed=None, mode=lp.MODE_ENFORCE)
    decision = gate.check({"t1": "edge-a", "t2": "fog-a"}, collection)
    assert decision.allowed is False
    assert decision.verdict == "deny_no_actor"
    assert "fog-a" in " ".join(decision.reasons)


def test_reconnect_reports_the_current_registration(master_utils):
    lp = _module(master_utils)
    collection = LiveRegistrationCollection()
    old = MockActor("edge-a", "edge", 2)
    collection.add(old)
    collection.remove(old)
    new = MockActor("edge-a", "fog", 8)
    collection.add(new)

    nodes = lp.nodes_from_actors(collection)
    assert len(nodes) == 1
    assert nodes[0].host_id == "edge-a"
    # The current registration, not the stale one (edge/2) that the backing
    # map still holds under its actor-object key.
    assert nodes[0].tier == "fog"
    assert nodes[0].cpu_cores == 8
    assert nodes[0].capacity_ms == pytest.approx(1000.0)


def test_phantom_host_from_the_backing_map_is_refused(master_utils):
    """The backing-map walk admitted hosts the registry no longer had."""
    lp = _module(master_utils)
    collection = LiveRegistrationCollection()
    phantom = MockActor("cloud-x", "cloud", 8)
    collection.dict[phantom.hostID] = phantom
    collection.dict[phantom] = phantom  # a leftover object key, not in allItems

    with pytest.raises(lp.LivePrecommitError):
        lp.nodes_from_actors(collection)


# ---------------------------------------------------------------------------
# Live node CPU cores come from the registered CPU's ``cores`` attribute
# ---------------------------------------------------------------------------


def test_cpu_cores_come_from_the_registered_cpu(master_utils):
    from utils.types import CPU, ActorResources

    lp = _module(master_utils)
    actor = MockActor("cloud-a", "cloud")
    actor.actorResources = ActorResources(cpu=CPU(cores=8, frequency=2400.0))

    nodes = lp.nodes_from_actors([actor])
    assert nodes[0].cpu_cores == 8

    zero = MockActor("zero-a", "cloud")
    zero.actorResources = ActorResources(cpu=CPU(cores=0, frequency=2400.0))
    with pytest.raises(lp.LivePrecommitError):
        lp.nodes_from_actors([zero])

    missing = MockActor("mystery-a", "cloud")
    missing.actorResources = type(
        "Resources", (), {"cpu": type("CPU", (), {})()})()
    with pytest.raises(lp.LivePrecommitError):
        lp.nodes_from_actors([missing])


# ---------------------------------------------------------------------------
# The precommit check's own cost is measured and reported separately
# ---------------------------------------------------------------------------


def test_check_cost_excludes_state_build_and_feed(master_utils):
    import time as _time

    lp = _module(master_utils)
    security = SecurityState(risk_by_host={"edge-a": 0.01})

    def slow_feed():
        _time.sleep(0.03)
        return security

    gate = lp.LivePrecommitGate(feed=slow_feed, mode=lp.MODE_AUDIT)
    decision = gate.check({"t1": "edge-a"}, ACTORS)
    assert decision.allowed is True
    assert decision.checked is True
    assert decision.feed_ms >= 25.0
    assert decision.check_ms < 25.0
    assert decision.elapsed_ms >= decision.feed_ms
    assert decision.elapsed_ms == pytest.approx(
        decision.build_ms + decision.feed_ms + decision.check_ms, abs=1.0)
    # The check is the paper's quantity; the gate's end-to-end time is not.
    assert decision.check_ms < decision.elapsed_ms


# ---------------------------------------------------------------------------
# Only hosts named in the placement are validated, so spectators cannot veto
# ---------------------------------------------------------------------------


def test_unlabelled_spectator_does_not_decide_another_hosts_placement(
    master_utils,
):
    lp = _module(master_utils)
    spectator = MockActor("spare", None)
    actors = [*ACTORS, spectator]
    security = SecurityState(risk_by_host={"edge-a": 0.01})
    gate = lp.LivePrecommitGate(feed=lambda: security, mode=lp.MODE_AUDIT)

    decision = gate.check({"t1": "edge-a"}, actors)
    assert decision.allowed is True
    assert decision.verdict == "allow"

    # A placement that does name the unlabelled host still fails closed, and
    # only that placement: the other hosts' requests are unaffected.
    with pytest.raises(lp.LivePrecommitError):
        gate.check({"t1": "spare"}, actors)
    assert gate.check({"t1": "fog-a"}, actors).allowed is True


# ---------------------------------------------------------------------------
# A check that cannot run is a refusal in enforce mode and an explicit
# "not checked" in audit mode -- never None and never an allow.
# ---------------------------------------------------------------------------


def test_strict_mode_parse(master_utils, monkeypatch):
    lp = _module(master_utils)
    import utils.master.registry.base as base

    monkeypatch.delenv(lp.PRECOMMIT_MODE_ENV, raising=False)
    assert lp.mode_from_env() == lp.MODE_OFF
    assert base.precommitModeFromEnv() == base.PRECOMMIT_MODE_OFF

    monkeypatch.setenv(lp.PRECOMMIT_MODE_ENV, "  ENFORCE ")
    assert lp.mode_from_env() == lp.MODE_ENFORCE
    assert base.precommitModeFromEnv() == base.PRECOMMIT_MODE_ENFORCE

    monkeypatch.setenv(lp.PRECOMMIT_MODE_ENV, "")
    assert lp.mode_from_env() == lp.MODE_OFF

    monkeypatch.setenv(lp.PRECOMMIT_MODE_ENV, "enforced")
    with pytest.raises(lp.LivePrecommitError):
        lp.mode_from_env()
    with pytest.raises(base.PrecommitModeError):
        base.precommitModeFromEnv()

    # The mirrored constants must not drift apart.
    assert tuple(lp.MODES) == tuple(base.PRECOMMIT_MODES)


class _ExplodingGate:
    mode = "enforce"

    def check(self, *a, **k):
        raise RuntimeError("cannot build the live state")


def _failure_path(master_utils, monkeypatch, mode):
    lp = _module(master_utils)
    monkeypatch.setattr(lp, "LivePrecommitGate", lambda mode: _ExplodingGate())
    monkeypatch.setenv(lp.PRECOMMIT_MODE_ENV, mode)
    basic = _recorder()
    stub = _registry_stub(basic, mode)
    decision = stub.auditPrecommit(_user(), [(0, "edge-a")])
    refused = stub.precommitRefusal(_user(), decision)
    return decision, refused, basic


def test_build_failure_refuses_in_enforce_mode(master_utils, monkeypatch):
    decision, refused, basic = _failure_path(
        master_utils, monkeypatch, "enforce")
    assert decision is not None
    assert decision.allowed is False
    assert decision.checked is False
    assert refused is True
    assert basic.sent, "enforce must tell the user the request was refused"
    assert basic.sent[0]["data"]["checked"] is False


def test_build_failure_is_logged_not_checked_in_audit_mode(
    master_utils, monkeypatch
):
    decision, refused, basic = _failure_path(
        master_utils, monkeypatch, "audit")
    assert decision is not None
    assert decision.allowed is False
    assert decision.checked is False
    assert decision.verdict == "not_checked"
    assert refused is False  # audit mode never blocks dispatch
    assert basic.sent == []
    assert any(
        level == "error" and "checked=false" in str(args[0])
        for level, args in basic.lines)
    # no artifact can read the failure as an allow
    assert decision.to_dict()["allowed"] is False
    assert decision.to_dict()["checked"] is False


def test_invalid_mode_fails_closed(master_utils, monkeypatch):
    lp = _module(master_utils)
    monkeypatch.setenv(lp.PRECOMMIT_MODE_ENV, "enforse")
    basic = _recorder()
    stub = _registry_stub(basic, None, mode_error="bad mode")
    decision = stub.auditPrecommit(_user(), [(0, "edge-a")])
    assert decision.checked is False
    assert decision.allowed is False
    assert stub.precommitRefusal(_user(), decision) is True


def test_missing_fogbus6_core_is_not_checked_not_allowed(
    master_utils, monkeypatch
):
    """Missing fogbus6_core fails closed as not_checked rather than allowing."""
    import sys

    import utils.master.security as security_package

    monkeypatch.delitem(
        sys.modules, "utils.master.security.live_precommit", raising=False)
    monkeypatch.delattr(
        security_package, "live_precommit", raising=False)
    monkeypatch.setitem(sys.modules, "fogbus6_core", None)
    for name in list(sys.modules):
        if name.startswith("fogbus6_core."):
            monkeypatch.delitem(sys.modules, name, raising=False)

    basic = _recorder()
    stub = _registry_stub(basic, "enforce")
    decision = stub.auditPrecommit(_user(), [(0, "edge-a")])
    assert decision.checked is False
    assert decision.allowed is False
    assert "fogbus6_core" in decision.reason
    assert stub.precommitRefusal(_user(), decision) is True
    assert any(
        level == "error" and "checked=false" in str(args[0])
        for level, args in basic.lines)


def test_off_mode_returns_none_and_never_imports_the_gate(
    master_utils, monkeypatch
):
    monkeypatch.setenv("PRECOMMIT_MODE", "off")
    stub = _registry_stub(_recorder(), "off")
    assert stub.auditPrecommit(_user(), [(0, "edge-a")]) is None
