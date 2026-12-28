"""Decision (scheduler/types/decision.py): toDict shape + hostIDSequence."""

from __future__ import annotations


class _MockUser:
    name = "u1"
    domainName = "d1"

    def toDict(self):
        return {"name": self.name, "domainName": self.domainName}


def test_decision_to_dict_shape(master_utils):
    from utils.master.scheduler.types.decision import Decision

    d = Decision(
        user=_MockUser(),
        indexSequence=["0", "1"],
        indexToHostID={"0": "h0", "1": "h1"},
        schedulingTime=12.5,
    )

    out = d.toDict()
    assert out["indexSequence"] == ["0", "1"]
    assert out["indexToHostID"] == {"0": "h0", "1": "h1"}
    assert out["schedulingTime"] == 12.5
    assert out["cost"] == -1
    assert out["evaluationRecord"] == []
    assert out["user"]["name"] == "u1"


def test_decision_host_id_sequence_maps_index_to_host(master_utils):
    from utils.master.scheduler.types.decision import Decision

    d = Decision(
        user=_MockUser(),
        indexSequence=["0", "1", "2"],
        indexToHostID={"0": "h0", "1": "h1", "2": "h0"},
        schedulingTime=0.0,
    )
    # returns the {task-index: hostID} mapping itself
    assert d.hostIDSequence() == {"0": "h0", "1": "h1", "2": "h0"}
