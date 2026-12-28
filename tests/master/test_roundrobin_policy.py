"""SchedulerRoundRobinPolicy._schedule: the task-only sequence, and no estimate.

``_schedule`` used to call ``estimateCost``, which builds a full ``Estimator``
from ``master``/``systemPerformance`` kwargs. Two things were wrong with that.
The estimate is meaningless for a round-robin policy (there is no objective), and
it is impossible for this one: ``Estimator.estimateCost`` takes the NSGA
chromosome convention of one entry per task plus two for the user's entry and exit
actors, while round-robin must produce a task-only sequence because the decision
consumer iterates ``indexSequence`` and indexes ``taskNameList[i]``.

The live consequence was not a bad number but a hang: on the FogBus2 deployment
the estimator raised ``Individual length (2) is not correct (4)`` inside
``_registerUser``, registration aborted, no decision was queued, and every request
timed out. These tests pin both halves -- the sequence shape and the absence of an
estimate -- so the seam cannot come back.
"""

from __future__ import annotations


class _MockApplication:
    taskNameList = ["t1", "t2", "t3", "t4"]


class _MockUser:
    domainName = "d1"
    application = _MockApplication()


class _MockActor:
    def __init__(self, hostID):
        self.hostID = hostID
        self.domainName = "d1"


def test_roundrobin_cycles_actors(master_utils):
    import utils.master.scheduler.policies.schedulerRoundRobinPolicy as rp

    sched = rp.SchedulerRoundRobinPolicy(isContainerMode=False)
    d = sched._schedule(
        user=_MockUser(), allActors=[_MockActor("h0"), _MockActor("h1")]
    )
    # 4 tasks over 2 actors: 0,1,0,1
    assert d.indexSequence == ["0", "1", "0", "1"]
    assert d.indexToHostID == {"0": "h0", "1": "h1"}


def test_roundrobin_schedules_without_an_estimator(master_utils):
    """The hang: ``_schedule`` needed no kwargs, and the estimate raised anyway."""
    import utils.master.scheduler.policies.schedulerRoundRobinPolicy as rp

    sched = rp.SchedulerRoundRobinPolicy(isContainerMode=False)
    d = sched._schedule(user=_MockUser(), allActors=[_MockActor("h0")])
    # One actor, four tasks: every task on index 0.
    assert d.indexSequence == ["0", "0", "0", "0"]
    assert d.indexToHostID == {"0": "h0"}
    # No objective is estimated, so the Decision default is what a caller sees.
    assert d.cost == -1


def test_roundrobin_sequence_is_task_only(master_utils):
    """The consumer indexes taskNameList by sequence position, so no padding."""
    import utils.master.scheduler.policies.schedulerRoundRobinPolicy as rp

    sched = rp.SchedulerRoundRobinPolicy(isContainerMode=False)
    d = sched._schedule(
        user=_MockUser(), allActors=[_MockActor("h0"), _MockActor("h1")]
    )
    assert len(d.indexSequence) == len(_MockApplication.taskNameList)
