"""Tests for the scheduler policy registry (sec_conec_policy.registry).

Imports of framework code are done inside each test so the ``fake_env``
fixture is active before ``utils`` is loaded.
"""

from __future__ import annotations


def test_register_get_unregister_roundtrip():
    from sec_conec_policy.registry import (
        get_scheduler,
        register_scheduler,
        unregister_scheduler,
    )

    @register_scheduler("test_policy")
    class Dummy:
        pass

    try:
        assert get_scheduler("test_policy") is not None
        assert get_scheduler("test_policy").name == "test_policy"
    finally:
        unregister_scheduler("test_policy")

    assert get_scheduler("test_policy") is None


def test_unknown_scheduler_returns_none(fake_env):
    from sec_conec_policy.registry import get_scheduler

    assert get_scheduler("no_such_policy_xyz", isContainerMode=False) is None


def test_builtin_schedulers_are_registered(master_utils):
    from sec_conec_policy.builtin import register_builtin_schedulers
    from sec_conec_policy.registry import _SCHEDULERS

    register_builtin_schedulers()
    for name in ("Random", "RoundRobin", "OHNSGA", "NSGA2", "NSGA3"):
        assert name in _SCHEDULERS, f"builtin scheduler missing: {name}"


def test_builtin_factory_builds_random(master_utils):
    from utils.master.scheduler.tools.initSchedulerByName import (
        initSchedulerByName,
    )

    sched = initSchedulerByName(
        knownMasters=set(),
        minimumActors=1,
        schedulerName="Random",
        basicComponent=None,
        isContainerMode=False,
        parsedArgs=None,
    )
    assert sched is not None
    assert sched.name == "Random"


def test_factory_builds_all_builtins(master_utils):
    from unittest.mock import MagicMock

    from utils.master.scheduler.tools.initSchedulerByName import (
        initSchedulerByName,
    )

    for name in ("Random", "RoundRobin", "OHNSGA", "NSGA2", "NSGA3"):
        sched = initSchedulerByName(
            knownMasters=set(),
            minimumActors=1,
            schedulerName=name,
            basicComponent=MagicMock(),
            isContainerMode=False,
            parsedArgs=None,
        )
        assert sched is not None, name
        assert sched.name == name


def test_auto_discovery_imports_policy_by_name(master_utils):
    from sec_conec_policy.registry import get_scheduler

    # 'least_loaded' is not pre-registered until policies/least_loaded.py is
    # imported; get_scheduler auto-imports it on lookup
    sched = get_scheduler("least_loaded", isContainerMode=False)
    assert sched is not None
    assert sched.name == "least_loaded"


def test_invalid_name_returns_none(master_utils):
    from utils.master.scheduler.tools.initSchedulerByName import (
        initSchedulerByName,
    )

    sched = initSchedulerByName(
        knownMasters=set(),
        minimumActors=1,
        schedulerName="definitely_not_a_scheduler",
        basicComponent=None,
        isContainerMode=False,
        parsedArgs=None,
    )
    assert sched is None
