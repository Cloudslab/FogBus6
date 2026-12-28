"""Decision-consumption fixes: prettyDecision handles both Decision shapes.

Random/RoundRobin produce {actorIndex: hostID} + indexSequence per task; NSGA
produces a per-task list of hostIDs. prettyDecision must resolve both.
"""

from __future__ import annotations

from unittest.mock import MagicMock


class _MockUser:
    taskNameList = ["t0", "t1"]


def _registered(host_id="h1"):
    actor = MagicMock()
    actor.nameLogPrinting = "Actor-1"
    return {host_id: actor}


def test_pretty_decision_dict_shape(master_utils):
    from utils.master.registry.tools.prettyDecision import prettyDecision
    from utils.master.scheduler.types.decision import Decision

    d = Decision(
        user=_MockUser(),
        indexSequence=["0", "0"],
        indexToHostID={"0": "h1"},
        schedulingTime=0.0,
    )
    out = prettyDecision(d, _registered())
    assert "Actor-1" in out
    assert "t0" in out


def test_pretty_decision_list_shape(master_utils):
    from utils.master.registry.tools.prettyDecision import prettyDecision
    from utils.master.scheduler.types.decision import Decision

    d = Decision(
        user=_MockUser(),
        indexSequence=[0, 0],
        indexToHostID=["h1", "h1"],
        schedulingTime=0.0,
    )
    out = prettyDecision(d, _registered())
    assert "Actor-1" in out
