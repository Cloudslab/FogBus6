"""Tests for the FixedHost forced-placement policy.

The forced-tier arm is only evidence if the placement is actually forced: a
policy that silently falls back to another actor would report a per-tier
measurement that mixed tiers. These tests pin the three failure modes (no
target, unknown target, mask-forbidden target) and the happy path, including
the fused stage-intersection case.
"""

from __future__ import annotations

import pytest


class MockCPU:
    def __init__(self, total):
        self.total = total


class MockResources:
    def __init__(self, total):
        self.cpu = MockCPU(total)


class MockActor:
    def __init__(self, hostID, tier, cpu_total=4):
        self.hostID = hostID
        self.domainName = "d1"
        self.tier = tier
        self.actorResources = MockResources(cpu_total)


class MockApplication:
    def __init__(self, tasks, tierMask=None, stageTaskNames=()):
        self.taskNameList = list(tasks)
        self.tierMask = tierMask or {}
        self.stageTaskNames = list(stageTaskNames)


class MockUser:
    name = "user-1"
    domainName = "d1"

    def __init__(self, application):
        self.application = application


def _policy(master_utils, **kwargs):
    # Import after master_utils so ``utils`` is the master copy, then the policy
    # module imports tierMask from it.
    from sec_conec_policy.policies.fixed_host import FixedHostScheduler

    return FixedHostScheduler(isContainerMode=False, **kwargs)


def test_fixed_host_pins_every_task(master_utils):
    scheduler = _policy(master_utils, fixedHostTarget="host-b")
    actors = [MockActor("host-a", "edge"), MockActor("host-b", "fog")]
    decision = scheduler._schedule(
        user=MockUser(MockApplication(["t1", "t2"])), allActors=actors)

    assert decision.indexSequence == ["1", "1"]
    assert decision.indexToHostID == {"1": "host-b"}


def test_fixed_host_reads_the_environment(master_utils, monkeypatch):
    monkeypatch.setenv("FIXED_HOST_TARGET", "host-a")
    scheduler = _policy(master_utils)
    actors = [MockActor("host-a", "edge"), MockActor("host-b", "fog")]
    decision = scheduler._schedule(
        user=MockUser(MockApplication(["t1"])), allActors=actors)

    assert decision.indexSequence == ["0"]
    assert decision.indexToHostID == {"0": "host-a"}


def test_fixed_host_requires_a_target(master_utils, monkeypatch):
    monkeypatch.delenv("FIXED_HOST_TARGET", raising=False)
    with pytest.raises(ValueError):
        _policy(master_utils)


def test_unknown_target_raises(master_utils):
    from sec_conec_policy.policies.fixed_host import FixedHostUnavailable

    scheduler = _policy(master_utils, fixedHostTarget="host-z")
    actors = [MockActor("host-a", "edge")]
    with pytest.raises(FixedHostUnavailable):
        scheduler._schedule(
            user=MockUser(MockApplication(["t1"])), allActors=actors)


def test_mask_forbids_the_target(master_utils):
    from sec_conec_policy.policies.fixed_host import FixedHostUnavailable

    scheduler = _policy(master_utils, fixedHostTarget="host-b")
    actors = [MockActor("host-a", "edge"), MockActor("host-b", "cloud")]
    app = MockApplication(["camera-capture"], tierMask={"camera": ("edge",)})

    with pytest.raises(FixedHostUnavailable):
        scheduler._schedule(user=MockUser(app), allActors=actors)

    # The same mask still admits the edge actor, so the policy pins there.
    edge_scheduler = _policy(master_utils, fixedHostTarget="host-a")
    decision = edge_scheduler._schedule(user=MockUser(app), allActors=actors)
    assert decision.indexToHostID == {"0": "host-a"}


def test_fused_request_intersects_stage_masks(master_utils):
    from sec_conec_policy.policies.fixed_host import FixedHostUnavailable

    scheduler = _policy(master_utils, fixedHostTarget="host-b")
    actors = [MockActor("host-a", "edge"), MockActor("host-b", "cloud")]
    # A fused S08 request runs stages confined to edge/fog, so a cloud pin is
    # refused even though the fused task's own name matches no class.
    app = MockApplication(
        ["s08-fused"],
        tierMask={"camera": ("edge", "fog"), "alert": ("edge", "fog", "cloud")},
        stageTaskNames=["camera-capture", "camera-alert"])

    with pytest.raises(FixedHostUnavailable):
        scheduler._schedule(user=MockUser(app), allActors=actors)


def test_fixed_host_is_registered(master_utils):
    from sec_conec_policy.builtin import register_builtin_schedulers
    from sec_conec_policy.registry import get_scheduler

    register_builtin_schedulers()
    scheduler = get_scheduler("FixedHost", isContainerMode=False,
                              fixedHostTarget="host-a")
    assert scheduler is not None
    assert scheduler.name == "FixedHost"
