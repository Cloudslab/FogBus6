"""Abstract-contract tests for master-side base classes.

The master base classes use plain ``@abstractmethod`` without an ``ABCMeta``
metaclass, so Python permits direct instantiation. Each test instantiates the
base directly and asserts the abstract contract:

- ``raise``-style bodies (logger database, scheduler) raise
  ``NotImplementedError`` with the documented arguments;
- ``pass``-style stubs (application database) return ``None``.

Concrete helpers (scheduler waiting counter, ``filter_actor``, and the
``Application`` repr) are exercised for their real behavior.
"""

from __future__ import annotations

import pytest

# ---------------------------------------------------------------------------
# utils.master.scheduler.base.BaseScheduler
# ---------------------------------------------------------------------------


class _Actor:
    """Minimal stand-in exposing only what ``filter_actor`` reads."""

    def __init__(self, name, domainName):
        self.name = name
        self.domainName = domainName


def test_scheduler_abstract_methods_raise_not_implemented(master_utils):
    from utils.master.scheduler.base import BaseScheduler

    scheduler = BaseScheduler(schedulerName="sched-1", isContainerMode=True)
    assert scheduler.name == "sched-1"
    assert scheduler.isContainerMode is True
    assert scheduler.readWaitingCount() == 0

    with pytest.raises(NotImplementedError):
        scheduler._schedule()
    with pytest.raises(NotImplementedError):
        scheduler.getBestMaster()
    with pytest.raises(NotImplementedError):
        scheduler.prepareScaler()


def test_scheduler_filter_actor_filters_by_domain(master_utils):
    from utils.master.scheduler.base import BaseScheduler

    a1 = _Actor("a1", "d1")
    a2 = _Actor("a2", "d1")
    a3 = _Actor("a3", "d2")
    assert BaseScheduler.filter_actor("d1", [a1, a2, a3]) == [a1, a2]
    assert BaseScheduler.filter_actor("d2", [a1, a2, a3]) == [a3]
    assert BaseScheduler.filter_actor("d3", [a1, a2, a3]) == []


def test_scheduler_waiting_counter_roundtrip(master_utils):
    from utils.master.scheduler.base import BaseScheduler

    scheduler = BaseScheduler()
    scheduler.joinWaiting()
    scheduler.joinWaiting()
    assert scheduler.readWaitingCount() == 2
    scheduler.leaveWaiting()
    assert scheduler.readWaitingCount() == 1


# ---------------------------------------------------------------------------
# utils.master.logger.database.base.BaseDatabase
# ---------------------------------------------------------------------------


def test_logger_database_abstract_methods_raise_not_implemented(master_utils):
    from utils.master.logger.database.base import BaseDatabase

    db = BaseDatabase()

    with pytest.raises(NotImplementedError):
        db.writeImages("h1", [])
    with pytest.raises(NotImplementedError):
        db.readImages("h1")
    with pytest.raises(NotImplementedError):
        db.writeRunningContainers("h1", ["c1"])
    with pytest.raises(NotImplementedError):
        db.readRunningContainers("h1")
    with pytest.raises(NotImplementedError):
        db.writeCPU("h1", None)
    with pytest.raises(NotImplementedError):
        db.readCPU("h1")
    with pytest.raises(NotImplementedError):
        db.writeMemory("h1", None)
    with pytest.raises(NotImplementedError):
        db.readMemory("h1")
    with pytest.raises(NotImplementedError):
        db.writeDataRate("s", "d", 1.0)
    with pytest.raises(NotImplementedError):
        db.readDataRate("s", "d")
    with pytest.raises(NotImplementedError):
        db.writeDelay("s", "d", 1.0)
    with pytest.raises(NotImplementedError):
        db.readDelay("s", "d")
    with pytest.raises(NotImplementedError):
        db.writeLatency("s", "d", 1.0)
    with pytest.raises(NotImplementedError):
        db.readLatency("s", "d")
    with pytest.raises(NotImplementedError):
        db.writePacketSize("s", "d", 1.0)
    with pytest.raises(NotImplementedError):
        db.readPacketSize("s", "d")
    with pytest.raises(NotImplementedError):
        db.writeProcessingTime("nc", None)
    with pytest.raises(NotImplementedError):
        db.readProcessingTime("nc")
    with pytest.raises(NotImplementedError):
        db.writeResponseTime("nc", 1.0)
    with pytest.raises(NotImplementedError):
        db.readResponseTime("nc")
    with pytest.raises(NotImplementedError):
        db.readAllImages()
    with pytest.raises(NotImplementedError):
        db.readAllRunningContainers()
    with pytest.raises(NotImplementedError):
        db.readAllResources()
    with pytest.raises(NotImplementedError):
        db.readAllSystemPerformance()


# ---------------------------------------------------------------------------
# utils.master.application.database.base.BaseDatabase
# ---------------------------------------------------------------------------


def test_application_database_abstract_stubs_are_noops(master_utils):
    from utils.master.application.database.base import BaseDatabase

    db = BaseDatabase()
    # these four bodies are `pass` stubs: calling them succeeds and returns None
    assert db.readTasks() is None
    assert db.writeTask("t1") is None
    assert db.readApplications() is None
    assert db.writeApplication("app1") is None


# ---------------------------------------------------------------------------
# utils.master.application.base.Application repr
# ---------------------------------------------------------------------------


def test_application_repr_with_and_without_label(master_utils):
    from utils.master.application.base import Application

    plain = Application(name="app1", tasksWithDependency={}, entryTasks=[])
    assert repr(plain) == "Application(name = app1)"

    labelled = Application(
        name="app1", tasksWithDependency={}, entryTasks=[], label="v2"
    )
    assert repr(labelled) == "Application(name = app1-v2)"
