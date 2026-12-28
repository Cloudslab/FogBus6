"""SchedulerRandomPolicy._schedule: decision shape + the documented
off-by-one."""

from __future__ import annotations

import pytest


class _MockApplication:
    taskNameList = ["t1", "t2"]


class _MockUser:
    domainName = "d1"
    application = _MockApplication()


class _MockActor:
    def __init__(self, hostID):
        self.hostID = hostID
        self.domainName = "d1"


def test_random_policy_produces_valid_decision(master_utils, monkeypatch):
    import utils.master.scheduler.policies.schedulerRandomPolicy as rp
    from utils.master.scheduler.types.decision import Decision

    # pin randint to the low bound for determinism
    monkeypatch.setattr(rp, "randint", lambda a, b: a)
    sched = rp.SchedulerRandomPolicy(isContainerMode=False)
    d = sched._schedule(
        user=_MockUser(), allActors=[_MockActor("h0"), _MockActor("h1")]
    )

    assert isinstance(d, Decision)
    assert len(d.indexSequence) == 2
    for i in d.indexSequence:
        assert int(i) in (0, 1)
    assert d.indexToHostID == {"0": "h0"}


def test_random_policy_index_sequence_length_matches_tasks(
    master_utils, monkeypatch
):
    import utils.master.scheduler.policies.schedulerRandomPolicy as rp

    monkeypatch.setattr(rp, "randint", lambda a, b: 0)
    sched = rp.SchedulerRandomPolicy(isContainerMode=False)
    d = sched._schedule(
        user=_MockUser(), allActors=[_MockActor("h0"), _MockActor("h1")]
    )
    assert len(d.indexSequence) == len(_MockUser.application.taskNameList)


def test_random_policy_empty_actors_is_guarded(master_utils):
    """The off-by-one at schedulerRandomPolicy.py:47 was fixed (randint(0,
    actorsNum-1)). The framework guards empty actors in BaseScheduler.schedule
    before calling _schedule, so _schedule with no actors is a misuse — it now
    raises ValueError from randint(0, -1) rather than an IndexError."""
    import utils.master.scheduler.policies.schedulerRandomPolicy as rp

    sched = rp.SchedulerRandomPolicy(isContainerMode=False)
    with pytest.raises(ValueError):
        sched._schedule(user=_MockUser(), allActors=[])
