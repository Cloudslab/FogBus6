"""Tests for the per-task forced-placement policy.

The tier grid is only evidence if each cell's placement is what the cell says it
is. These tests pin the failure modes that would otherwise turn a forced cell
into an unforced one: no mapping file, a mapping that omits a task, a host that
is not registered, and a host the residency mask forbids. The happy path checks
that two tasks can be sent to different hosts in one decision.
"""

from __future__ import annotations

import json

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
    def __init__(self, tasks, tierMask=None, stageTaskNames=(), label=""):
        self.taskNameList = list(tasks)
        self.tierMask = tierMask or {}
        self.stageTaskNames = list(stageTaskNames)
        self.label = label


class MockUser:
    name = "user-1"
    domainName = "d1"

    def __init__(self, application):
        self.application = application


def _policy(master_utils, path):
    # Import after master_utils so ``utils`` is the master copy, then the policy
    # module imports tierMask from it.
    from sec_conec_policy.policies.forced_placement import (
        ForcedPlacementScheduler,
    )

    return ForcedPlacementScheduler(
        isContainerMode=False, forcedPlacementFile=str(path))


def _write(path, mapping):
    path.write_text(json.dumps(mapping))
    return path


def test_forced_placement_sends_each_task_to_its_own_host(
        master_utils, tmp_path):
    path = _write(tmp_path / "placement.json",
                  {"t1": "host-a", "t2": "host-b"})
    scheduler = _policy(master_utils, path)
    actors = [MockActor("host-a", "edge"), MockActor("host-b", "fog")]

    decision = scheduler._schedule(
        user=MockUser(MockApplication(["t1", "t2"])), allActors=actors)

    assert decision.indexSequence == ["0", "1"]
    assert decision.indexToHostID == {"0": "host-a", "1": "host-b"}


def test_forced_placement_reads_the_file_again_for_every_decision(
        master_utils, tmp_path):
    """One master runs a whole sweep; the driver rewrites the mapping."""
    path = _write(tmp_path / "placement.json",
                  {"t1": "host-a", "t2": "host-a"})
    scheduler = _policy(master_utils, path)
    actors = [MockActor("host-a", "edge"), MockActor("host-b", "fog")]
    user = MockUser(MockApplication(["t1", "t2"]))

    first = scheduler._schedule(user=user, allActors=actors)
    _write(path, {"t1": "host-b", "t2": "host-a"})
    second = scheduler._schedule(user=user, allActors=actors)

    assert first.indexSequence == ["0", "0"]
    assert second.indexSequence == ["1", "0"]


def test_forced_placement_requires_a_mapping(master_utils, tmp_path):
    from sec_conec_policy.policies.forced_placement import (
        ForcedPlacementUnavailable,
    )

    scheduler = _policy(master_utils, tmp_path / "absent.json")
    with pytest.raises(ForcedPlacementUnavailable):
        scheduler._schedule(
            user=MockUser(MockApplication(["t1"])),
            allActors=[MockActor("host-a", "edge")])


def test_forced_placement_requires_every_task(master_utils, tmp_path):
    from sec_conec_policy.policies.forced_placement import (
        ForcedPlacementUnavailable,
    )

    path = _write(tmp_path / "placement.json", {"t1": "host-a"})
    scheduler = _policy(master_utils, path)
    with pytest.raises(ForcedPlacementUnavailable) as raised:
        scheduler._schedule(
            user=MockUser(MockApplication(["t1", "t2"])),
            allActors=[MockActor("host-a", "edge")])
    assert "t2" in str(raised.value)


def test_forced_placement_rejects_an_unregistered_host(master_utils, tmp_path):
    from sec_conec_policy.policies.forced_placement import (
        ForcedPlacementUnavailable,
    )

    path = _write(tmp_path / "placement.json", {"t1": "host-ghost"})
    scheduler = _policy(master_utils, path)
    with pytest.raises(ForcedPlacementUnavailable) as raised:
        scheduler._schedule(
            user=MockUser(MockApplication(["t1"])),
            allActors=[MockActor("host-a", "edge")])
    assert "not registered" in str(raised.value)


def test_forced_placement_respects_the_residency_mask(master_utils, tmp_path):
    from sec_conec_policy.policies.forced_placement import (
        ForcedPlacementUnavailable,
    )

    path = _write(tmp_path / "placement.json", {"camera-capture": "host-a"})
    scheduler = _policy(master_utils, path)
    application = MockApplication(
        ["camera-capture"], tierMask={"camera": ("fog",)})
    # An actor of the permitted tier is registered, so the mask itself is
    # satisfiable; the forced host is the one the mask excludes.
    with pytest.raises(ForcedPlacementUnavailable) as raised:
        scheduler._schedule(
            user=MockUser(application),
            allActors=[MockActor("host-a", "edge"), MockActor("host-b", "fog")])
    assert "not admissible" in str(raised.value)


def test_the_name_the_fleet_passes_resolves_to_this_policy(master_utils):
    """``--schedulerName ForcedPlacement`` must resolve, not exit as invalid.

    The registry's fallback discovery imports ``policies.<registered name>``,
    while this module's file is snake_case, so discovery by name alone misses
    it. The builtin import list is what makes the name resolvable at master
    startup; without it the master logs "invalid scheduler name" and exits, and
    the arm dies before its first request.
    """
    from sec_conec_policy.builtin import register_builtin_schedulers
    from sec_conec_policy.registry import get_scheduler

    register_builtin_schedulers()
    scheduler = get_scheduler(
        "ForcedPlacement",
        isContainerMode=False,
        knownMasters=set(),
        minimumActors=1,
        basicComponent=None,
        populationSize=4,
        generationNum=1,
        estimationThreadNum=1,
    )

    assert scheduler is not None
    assert scheduler.name == "ForcedPlacement"


def test_forced_placement_matches_a_labelled_task_name(master_utils, tmp_path):
    """The master hands the policy label-suffixed task names.

    ``_registerUser`` copies the application ``withLabel``, which renames every
    task ``"<name>-<label>"``; a mapping written against the application's own
    names would otherwise match nothing and every request would be refused.
    """
    path = _write(tmp_path / "placement.json",
                  {"NaiveFormula0": "host-a", "NaiveFormula1": "host-b"})
    scheduler = _policy(master_utils, path)
    actors = [MockActor("host-a", "edge"), MockActor("host-b", "fog")]
    application = MockApplication(
        ["NaiveFormula0-N/A", "NaiveFormula1-N/A"], label="N/A")

    decision = scheduler._schedule(
        user=MockUser(application), allActors=actors)

    assert decision.indexSequence == ["0", "1"]
    assert decision.indexToHostID == {"0": "host-a", "1": "host-b"}
