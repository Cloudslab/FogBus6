"""Contract tests for the researcher policy interface.

Proves the C4 fix: a ~20-line custom policy subclassing SchedulerPolicy and
implementing only ``_schedule`` (plus two stubs) produces a valid ``Decision``
with the ``{task-position index: hostID}`` mapping, and is selectable through
the master factory ``initSchedulerByName``.
"""

from __future__ import annotations


class MockCPU:
    def __init__(self, total):
        self.total = total


class MockResources:
    def __init__(self, total):
        self.cpu = MockCPU(total)


class MockActor:
    def __init__(self, hostID, cpu_total):
        self.hostID = hostID
        self.domainName = "d1"
        self.actorResources = MockResources(cpu_total)


class MockApplication:
    taskNameList = ["t1", "t2"]


class MockUser:
    name = "user-1"
    domainName = "d1"
    application = MockApplication()


def test_sample_policy_produces_decision(master_utils):
    # import inside the test: triggers registration + needs fake dotenv first
    from sec_conec_policy.base import Decision
    from sec_conec_policy.registry import get_scheduler

    light = MockActor("host-a", 2)
    heavy = MockActor("host-b", 8)
    sched = get_scheduler("least_loaded", isContainerMode=False)
    assert sched is not None
    assert sched.name == "least_loaded"

    decision = sched._schedule(user=MockUser(), allActors=[light, heavy])
    assert isinstance(decision, Decision)
    # Least-loaded sends every task to the lighter host. The Decision shape
    # mirrors the built-in simple policies (Random/RoundRobin):
    #   indexSequence[i] = chosen actor index for task i
    #   indexToHostID    = {str(actor index): hostID}
    assert decision.indexSequence == ["0", "0"]
    assert decision.indexToHostID == {"0": "host-a"}


def test_sample_policy_selectable_via_master_factory(master_utils):
    from utils.master.scheduler.tools.initSchedulerByName import (
        initSchedulerByName,
    )

    sched = initSchedulerByName(
        knownMasters=set(),
        minimumActors=1,
        schedulerName="least_loaded",
        basicComponent=None,
        isContainerMode=False,
        parsedArgs=None,
    )
    assert sched is not None
    assert sched.name == "least_loaded"
    assert hasattr(sched, "_schedule")
    assert hasattr(sched, "getBestMaster")
    assert hasattr(sched, "prepareScaler")
