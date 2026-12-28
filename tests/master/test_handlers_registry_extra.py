"""Last uncovered master handlers / registry / logger branches.

Complements the existing master tests by driving the remaining statements:

- messageHandler/terminationHandler.py: handleExit USER (registered and
  unknown), TASK_EXECUTOR and ACTOR deregistration branches.
- messageHandler/resourcesDiscoveryHandler.py: non-empty actors reply and the
  already-discovered early return.
- profiler/base.py: MasterProfiler construction and updateActorResources.
- registry/roles/user.py and taskExecutor.py: fromDict/toDict round-trips.
- registry/types/{task,taskWithChildren,taskLabeled,schedulingResult}.py:
  constructors, label handling, serialization, and the SchedulingResult alias.
- registry/registered/masters.py: RegisteredMasters container operations.
- logger/database/memoryDB.py: writeRunningContainers guard and readPlatform.

Two lines are genuinely unreachable and intentionally not chased: the
decorated `pass` body of LoggerManager._saveSourceDestination (the
LoopSourceDestination decorator replaces the whole function) and the
`if __name__ == '__main__'` dev block in mysqlDB.py.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _app(master_utils, task_names=("t1",)):
    from utils.master.application.base import Application
    from utils.master.application.task.dependency.base import TaskWithDependency

    tasks = {n: TaskWithDependency(n) for n in task_names}
    entry = [TaskWithDependency(task_names[0])] if task_names else []
    return Application(
        name="MyApp", tasksWithDependency=tasks, entryTasks=entry
    )


def _user(master_utils, component_id="u1", name_consistent="USER_h1"):
    from utils.master.registry.roles.user import User

    return User(
        application=_app(master_utils),
        componentID=component_id,
        addr=("1.1.1.1", 7001),
        hostID="h1",
        nameLogPrinting=f"User-{component_id}",
        nameConsistent=name_consistent,
    )


def _termination_message(master_utils, source, reason="Test reason"):
    from utils.connection import MessageReceived
    from utils.types import MessageSubSubType, MessageSubType, MessageType

    return MessageReceived(
        messageType=MessageType.TERMINATION,
        messageSubType=MessageSubType.STOP,
        messageSubSubType=MessageSubSubType.NONE,
        data={"reason": reason},
        source=source,
    )


def _termination_handler(master_utils):
    from utils.master.messageHandler.terminationHandler import (
        TerminationHandler,
    )

    basic = MagicMock()
    registry = MagicMock()
    handler = TerminationHandler(
        basicComponent=basic,
        registry=registry,
        acknowledgementHandler=MagicMock(),
    )
    return handler, basic, registry


# --------------------------------------------------------------------------- #
# messageHandler/terminationHandler.py -- handleExit branches
# --------------------------------------------------------------------------- #


def test_handle_exit_manual_interruption_skips_info_log(master_utils):
    handler, basic, registry = _termination_handler(master_utils)
    user = _user(master_utils)
    registry.registeredManager = SimpleNamespace(users=MagicMock())
    registry.registeredManager.users.__contains__.return_value = False
    result = handler.handleExit(
        _termination_message(master_utils, user, reason="Manually interrupted.")
    )
    # info log is skipped for manual interruption
    basic.debugLogger.info.assert_not_called()
    assert result.data["reason"] == "User cancelled"
    assert result.data["packetSize"] == -1


def test_handle_exit_user_registered_returns_packet_median(master_utils):
    from utils.master.registry.registered.users import RegisteredUsers
    from utils.types.basic import PairsMedian

    user = _user(master_utils)
    users = RegisteredUsers()
    users[user] = user

    handler, basic, registry = _termination_handler(master_utils)
    registry.registeredManager = SimpleNamespace(users=users)
    received = PairsMedian()
    received["USER_h1"].update(10)
    received["USER_h1"].update(20)
    received["USER_h1"].update(30)
    basic.receivedPacketSize = received

    result = handler.handleExit(_termination_message(master_utils, user))
    registry.deregisterUser.assert_called_once_with(user)
    assert result.data["packetSize"] == 20


def test_handle_exit_user_not_registered_returns_minus_one(master_utils):
    from utils.master.registry.registered.users import RegisteredUsers

    user = _user(master_utils)
    handler, basic, registry = _termination_handler(master_utils)
    registry.registeredManager = SimpleNamespace(users=RegisteredUsers())
    result = handler.handleExit(_termination_message(master_utils, user))
    registry.deregisterUser.assert_not_called()
    assert result.data["packetSize"] == -1


def test_handle_exit_task_executor_registered(master_utils):
    from utils.master.registry.registered.taskExecutors import (
        RegisteredTaskExecutors,
    )
    from utils.master.registry.roles.taskExecutor import TaskExecutor
    from utils.master.registry.types.taskLabeled import TaskLabeled

    te = TaskExecutor(
        actorID="a1",
        userID="u1",
        task=TaskLabeled.fromDict({"name": "t1", "token": "tok1", "label": ""}),
        addr=("2.2.2.2", 7002),
        hostID="h1",
        componentID="te1",
        nameLogPrinting="TE-1",
        nameConsistent="TE_h1",
    )
    task_executors = RegisteredTaskExecutors()
    task_executors[te] = te

    handler, basic, registry = _termination_handler(master_utils)
    registry.registeredManager = SimpleNamespace(taskExecutors=task_executors)
    result = handler.handleExit(_termination_message(master_utils, te))
    registry.deregisterTaskExecutor.assert_called_once_with(te)
    assert result.data["reason"] == "User cancelled"


def test_handle_exit_actor_registered(master_utils):
    from utils.master.registry.registered.actors import RegisteredActors
    from utils.master.registry.roles.actor import Actor

    actor = Actor(
        addr=("3.3.3.3", 7003),
        hostID="h1",
        componentID="a1",
        nameLogPrinting="Actor-a1",
        nameConsistent="ACTOR_h1",
    )
    actors = RegisteredActors()
    actors[actor] = actor

    handler, basic, registry = _termination_handler(master_utils)
    registry.registeredManager = SimpleNamespace(actors=actors)
    result = handler.handleExit(_termination_message(master_utils, actor))
    registry.deregisterActor.assert_called_once_with(actor)
    assert result.data["reason"] == "User cancelled"


# --------------------------------------------------------------------------- #
# messageHandler/resourcesDiscoveryHandler.py
# --------------------------------------------------------------------------- #


def test_handle_actors_addr_sends_list_when_non_empty(master_utils):
    from utils.master.messageHandler.resourcesDiscoveryHandler import (
        ResourcesDiscoveryHandler,
    )
    from utils.types import MessageSubType, MessageType

    basic = MagicMock()
    resources_discovery = MagicMock()
    resources_discovery.getRegisteredActorsAddr.return_value = {
        ("1.1.1.1", 5001),
        ("1.1.1.2", 5002),
    }
    handler = ResourcesDiscoveryHandler(
        basicComponent=basic, resourcesDiscovery=resources_discovery
    )

    source = SimpleNamespace(nameLogPrinting="Actor-1")
    result = handler.handleActorsAddr(SimpleNamespace(source=source))
    assert result is None
    basic.sendMessage.assert_called_once()
    _, kwargs = basic.sendMessage.call_args
    assert kwargs["messageType"] is MessageType.RESOURCE_DISCOVERY
    assert kwargs["messageSubType"] is MessageSubType.ACTORS_INFO
    assert set(kwargs["data"]["actorsAddrResult"]) == {
        ("1.1.1.1", 5001),
        ("1.1.1.2", 5002),
    }
    assert kwargs["destination"] is source


def test_handle_actors_addr_result_already_discovered_returns(master_utils):
    from utils.master.messageHandler.resourcesDiscoveryHandler import (
        ResourcesDiscoveryHandler,
    )

    basic = MagicMock()
    resources_discovery = MagicMock()
    resources_discovery.discovered = SimpleNamespace(actors={("1.1.1.1", 5001)})
    handler = ResourcesDiscoveryHandler(
        basicComponent=basic, resourcesDiscovery=resources_discovery
    )

    result = handler.handleActorsAddrResult(
        SimpleNamespace(
            source=SimpleNamespace(nameLogPrinting="Master-1"),
            data={"actorsAddrResult": [("1.1.1.1", 5001)]},
        )
    )
    assert result is None
    # already known -> no advertise back
    basic.debugLogger.debug.assert_not_called()
    resources_discovery.advertiseMeToActors.assert_not_called()


# --------------------------------------------------------------------------- #
# profiler/base.py -- MasterProfiler
# --------------------------------------------------------------------------- #


def test_master_profiler_init_creates_resources_profiler(master_utils):
    from utils.master.profiler.base import MasterProfiler

    basic = MagicMock()
    logger_manager = MagicMock()
    profiler = MasterProfiler(
        basicComponent=basic, loggerManager=logger_manager, minActors=2
    )
    assert profiler.minHosts == 2
    assert profiler.loggerManager is logger_manager
    assert profiler.me is not None


def test_master_profiler_update_actor_resources(master_utils):
    from utils.master.profiler.base import MasterProfiler
    from utils.master.registry.roles.actor import Actor
    from utils.types import ActorResources

    logger_manager = MagicMock()
    profiler = MasterProfiler(
        basicComponent=MagicMock(), loggerManager=logger_manager, minActors=1
    )
    actor = Actor(
        addr=("4.4.4.4", 7004),
        hostID="h1",
        componentID="a1",
        actorResources=ActorResources(),
    )

    profiler.updateActorResources(actor)
    expected_images = {actor.nameConsistent: actor.actorResources.images}
    expected_containers = {
        actor.nameConsistent: actor.actorResources.runningContainers
    }
    expected_resources = {actor.nameConsistent: actor.actorResources}
    logger_manager.mergeImages.assert_called_once_with(
        imagesToMerge=expected_images
    )
    logger_manager.mergeRunningContainers.assert_called_once_with(
        expected_containers
    )
    logger_manager.mergeResources.assert_called_once_with(expected_resources)


# --------------------------------------------------------------------------- #
# registry/roles/user.py + taskExecutor.py -- fromDict/toDict
# --------------------------------------------------------------------------- #


def test_user_from_dict_and_to_dict(master_utils):
    from utils.master.registry.roles.user import User
    from utils.types import ComponentRole

    user = User.fromDict(
        {
            "componentID": "u1",
            "addr": ("1.1.1.1", 7001),
            "name": "User-u1",
            "nameLogPrinting": "User-u1",
            "nameConsistent": "USER_h1",
            "hostID": "h1",
            "application": _app(master_utils).toDict(),
            "tokenList": ["tok1"],
        }
    )
    assert user.componentID == "u1"
    assert user.application.name == "MyApp"
    assert user.taskNameToToken == {"t1": "tok1"}

    out = user.toDict()
    assert out["role"] is ComponentRole.USER
    assert out["componentID"] == "u1"
    assert out["addr"] == ("1.1.1.1", 7001)
    assert out["application"]["name"] == "MyApp"
    assert out["tokenList"] == ["tok1"]


def test_task_executor_from_dict_and_to_dict(master_utils):
    from utils.master.registry.roles.taskExecutor import TaskExecutor

    te = TaskExecutor.fromDict(
        {
            "componentID": "te1",
            "addr": ("2.2.2.2", 7002),
            "name": "TE",
            "nameLogPrinting": "TE-1",
            "nameConsistent": "TE_h1",
            "hostID": "h1",
            "actorID": "a1",
            "userID": "u1",
            "task": {"name": "t1", "token": "tok1", "label": "L"},
            "waitTimeout": 5,
        }
    )
    assert te.actorID == "a1"
    assert te.userID == "u1"
    assert te.waitTimeout == 5
    assert te.task.nameLabeled == "t1-L"

    out = te.toDict()
    assert out["actorID"] == "a1"
    assert out["waitTimeout"] == 5
    assert out["task"] == {"name": "t1", "token": "tok1", "label": "L"}


# --------------------------------------------------------------------------- #
# registry/types -- Task / TaskWithChildren / TaskLabeled / SchedulingResult
# --------------------------------------------------------------------------- #


def test_task_roundtrip(master_utils):
    from utils.master.registry.types.task import Task

    task = Task.fromDict({"name": "t1", "token": "tok1"})
    assert task.name == "t1"
    assert task.token == "tok1"
    assert task.toDict() == {"name": "t1", "token": "tok1"}


def test_task_with_children_default_and_explicit(master_utils):
    from utils.master.registry.types.taskWithChildren import TaskWithChildren

    defaulted = TaskWithChildren("t1", "tok1")
    assert defaulted.name == "t1"
    assert defaulted.token == "tok1"
    assert defaulted.childrenTokens == set()

    explicit = TaskWithChildren("t2", "tok2", {"c1", "c2"})
    assert explicit.childrenTokens == {"c1", "c2"}


def test_task_labeled_label_suffix_and_from_dict_default(master_utils):
    from utils.master.registry.types.taskLabeled import TaskLabeled

    labeled = TaskLabeled("t1", "tok1", "L")
    assert labeled.label == "L"
    assert labeled.nameLabeled == "t1-L"

    unlabeled = TaskLabeled.fromDict({"name": "t2", "token": "tok2"})
    assert unlabeled.label == ""
    assert unlabeled.nameLabeled == "t2"
    assert unlabeled.toDict() == {"name": "t2", "token": "tok2", "label": ""}


def test_scheduling_result_is_bool_str_tuple_alias(master_utils):
    import typing

    from utils.master.registry.types.schedulingResult import SchedulingResult

    assert typing.get_origin(SchedulingResult) is tuple
    assert typing.get_args(SchedulingResult) == (bool, str)


# --------------------------------------------------------------------------- #
# registry/registered/masters.py -- RegisteredMasters
# --------------------------------------------------------------------------- #


def test_registered_masters_container_operations(master_utils):
    from utils.master.registry.registered.masters import RegisteredMasters
    from utils.master.registry.roles.master import Master

    m1 = Master(
        addr=("10.0.0.1", 5000),
        hostID="h1",
        componentID="m1",
        name="m1",
        nameLogPrinting="m1",
        nameConsistent="MASTER_h1",
    )
    m2 = Master(addr=("10.0.0.2", 5001), hostID="h2", componentID="m2")

    masters = RegisteredMasters()
    masters[m1] = m1
    assert m1 in masters
    assert "m1" in masters
    assert "MASTER_h1" in masters
    assert masters["m1"] is m1
    assert masters[m1.addr] is m1
    assert m2 not in masters


# --------------------------------------------------------------------------- #
# logger/database/memoryDB.py -- leftover guard + readPlatform
# --------------------------------------------------------------------------- #


def test_memory_db_write_running_containers_guard(master_utils):
    from utils.master.logger.database.memoryDB import MemoryDatabase

    db = MemoryDatabase()
    # non-set input is a no-op (mirrors the MySQL adapter)
    db.writeRunningContainers("h1", ["c1"])
    # empty set is a no-op
    db.writeRunningContainers("h1", set())
    assert db.readRunningContainers("h1") == set()
    db.writeRunningContainers("h1", {"c1"})
    assert db.readRunningContainers("h1") == {"c1"}


def test_memory_db_write_read_platform(master_utils):
    from utils.component.platformInfo import PlatformInfo
    from utils.master.logger.database.memoryDB import MemoryDatabase

    db = MemoryDatabase()
    platform_info = PlatformInfo(
        architecture=["64bit"], machine="x86_64", node="n1", platform_="Linux"
    )
    db.writePlatform("h1", platform_info)
    read = db.readPlatform("h1")
    assert read.machine == "x86_64"
    assert read.node == "n1"
    # absent host still yields a default (empty) PlatformInfo
    assert db.readPlatform("ghost").machine == PlatformInfo().machine
    assert db.readPlatform("ghost").node == PlatformInfo().node
