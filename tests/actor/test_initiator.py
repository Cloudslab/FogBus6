"""Actor initiator: MasterInitiator arg building + pure helpers."""

from __future__ import annotations

from unittest.mock import MagicMock

_BASE36 = "0123456789abcdefghijklmnopqrstuvwxyz"


def _master_initiator(utils_importer):
    utils_importer("actor")
    from utils.actor.initiator.master import MasterInitiator

    initiator = MasterInitiator(
        basicComponent=MagicMock(), isContainerMode=False
    )
    initiator.basicComponent.debugLogger.level = 10  # %d formatting
    return initiator


def test_init_master_builds_host_args(fake_env, utils_importer, monkeypatch):
    from utils.types import Component, ComponentRole

    initiator = _master_initiator(utils_importer)
    captured = {}
    monkeypatch.setattr(
        initiator, "initMasterOnHost", lambda args: captured.update(args=args)
    )

    msg = MagicMock()
    msg.data = {
        "schedulerName": "Random",
        "minimumActors": 2,
        "estimationThreadNum": 2,
    }
    me = Component(
        addr=("10.0.0.1", 5000), role=ComponentRole.MASTER, componentID="m1"
    )
    created_by = Component(
        addr=("10.0.0.2", 5001), role=ComponentRole.ACTOR, componentID="a1"
    )
    initiator.initMaster(
        me=me, createdBy=created_by, message=msg, isContainerMode=False
    )

    args = captured["args"]
    assert "--schedulerName Random" in args
    assert "--minimumActors 2" in args
    assert "--estimationThreadNum 2" in args
    assert "--bindIP 10.0.0.1" in args
    assert "--verbose 10" in args


def test_init_master_builds_container_args(
    fake_env, utils_importer, monkeypatch
):
    from utils.types import Component, ComponentRole

    initiator = _master_initiator(utils_importer)
    captured = {}
    monkeypatch.setattr(
        initiator,
        "initMasterInContainer",
        lambda imageName, containerName, args: captured.update(
            imageName=imageName, containerName=containerName, args=args
        ),
    )

    msg = MagicMock()
    msg.data = {
        "schedulerName": "RoundRobin",
        "minimumActors": 1,
        "estimationThreadNum": 4,
    }
    me = Component(
        addr=("10.0.0.1", 5000), role=ComponentRole.MASTER, componentID="m1"
    )
    created_by = Component(
        addr=("10.0.0.2", 5001), role=ComponentRole.ACTOR, componentID="a1"
    )
    initiator.initMaster(
        me=me, createdBy=created_by, message=msg, isContainerMode=True
    )

    assert captured["imageName"] == "fogbus2-master"
    assert "--containerName Master_" in captured["args"]
    assert "--schedulerName RoundRobin" in captured["args"]


def test_serialize_children_task_tokens(fake_env, utils_importer):
    utils_importer("actor")
    from utils.actor.initiator.taskExecutor import TaskExecutorInitiator

    assert TaskExecutorInitiator.serialize([]) == "None"
    assert TaskExecutorInitiator.serialize(["a", "b"]) == "a,b"


def test_covert_task_name(fake_env, utils_importer):
    utils_importer("actor")
    from utils.actor.initiator.taskExecutor import TaskExecutorInitiator

    assert TaskExecutorInitiator.covertTaskName("TaskA-3") == ("TaskA", "-3")
    # characterization: with no dash, taskName[:-1] drops the last char
    assert TaskExecutorInitiator.covertTaskName("TaskA") == ("Task", "None")


def test_hash_to_base36_is_deterministic(fake_env, utils_importer):
    utils_importer("actor")
    from utils.actor.initiator.taskExecutor import hash_to_base36

    assert hash_to_base36("Master_1720.123") == hash_to_base36(
        "Master_1720.123"
    )
    assert hash_to_base36("a") != hash_to_base36("b")
    assert all(c in _BASE36 for c in hash_to_base36("x"))
