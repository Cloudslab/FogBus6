"""OHNSGA constructor-level test (a full _schedule runs the GA + writes
record.json)."""

from __future__ import annotations

from unittest.mock import MagicMock


def test_ohnsga_constructor_forwarded(master_utils):
    from utils.master.scheduler.policies.nsga.ohnsga import OHNSGA

    sched = OHNSGA(
        knownMasters=set(),
        minimumActors=2,
        generationNum=10,
        populationSize=20,
        basicComponent=MagicMock(),
        estimationThreadNum=2,
        isContainerMode=False,
    )

    assert sched.name == "OHNSGA"
    assert sched.populationSize == 20
    assert sched.generationNum == 10
    assert sched.minimumActors == 2
    assert sched.historyRatio == 0.5
    assert sched.A == (0.1, 1)
    assert sched.B == (0.1, 1)
    assert sched.decisionHistory == {}
