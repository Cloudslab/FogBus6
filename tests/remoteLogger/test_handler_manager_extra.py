"""remoteLogger: RemoteLoggerMessageHandler LOG dispatch chain, plus the
ContainerManager and Communicator (shared-code copies under remoteLogger).

RemoteLoggerMessageHandler is the LOG message dispatch chain: handleMessage
routes by MessageType.LOG to handleLog, which dispatches by MessageSubType
across all ten LogHandler handlers; it also routes RESOURCE_DISCOVERY to the
ResourcesDiscovery collaborator. The handler is built with real collaborators
(LogHandler + in-memory LoggerManager + a stub BasicComponent whose
sendMessage/debugLogger are MagicMocks) and each subType branch is driven with
a crafted MessageReceived.

ContainerManager is tested with a mocked docker client (from_env is stubbed so
no daemon is touched). Communicator's __init__/setName run with
BasicMessageHandler.__init__ mocked so no sockets are bound; only the
constructor/identity logic under test is exercised. The class-level
isRegistered Event is cleared per test because it is shared across instances.
"""

from __future__ import annotations

from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _handler(utils_importer):
    utils_importer("remoteLogger")
    from utils.remoteLogger.logger.manager import LoggerManager
    from utils.remoteLogger.messageHandler import RemoteLoggerMessageHandler

    lm = LoggerManager(basicComponent=MagicMock(), databaseType="Memory")
    basic = SimpleNamespace(debugLogger=MagicMock(), sendMessage=MagicMock())
    rd = SimpleNamespace(handleMessage=MagicMock())
    handler = RemoteLoggerMessageHandler(
        resourcesDiscovery=rd, basicComponent=basic, loggerManager=lm
    )
    return handler, lm, basic, rd


def _message(message_type, sub_type, sub_sub_type, data, source):
    from utils.connection import MessageReceived

    return MessageReceived(
        messageType=message_type,
        messageSubType=sub_type,
        messageSubSubType=sub_sub_type,
        data=data,
        source=source,
    )


def _source(utils_importer, addr):
    from utils.types import Component, ComponentRole

    return Component(role=ComponentRole.ACTOR, addr=addr)


def _received_message(
    data,
    *,
    role=None,
    addr=("192.168.1.5", 5000),
    host_id="h1",
    name_consistent="host-h1",
    name="host",
    message_type=None,
    sub_type=None,
    sub_sub_type=None,
):
    from utils.types import (
        Component,
        ComponentRole,
        MessageSubSubType,
        MessageSubType,
        MessageType,
    )

    if role is None:
        role = ComponentRole.ACTOR
    if message_type is None:
        message_type = MessageType.LOG
    if sub_type is None:
        sub_type = MessageSubType.NONE
    if sub_sub_type is None:
        sub_sub_type = MessageSubSubType.NONE
    source = Component(
        role=role,
        addr=addr,
        hostID=host_id,
        nameConsistent=name_consistent,
        name=name,
    )
    return _message(message_type, sub_type, sub_sub_type, data, source)


# ---------------------------------------------------------------------------
# RemoteLoggerMessageHandler: constructor wiring
# ---------------------------------------------------------------------------


def test_handler_constructor_wires_collaborators(fake_env, utils_importer):
    handler, lm, basic, rd = _handler(utils_importer)
    from utils.remoteLogger.messageHandler.logHandler import LogHandler

    assert handler.resourcesDiscovery is rd
    assert handler.basicComponent is basic
    # dispatch entry point is handed to the component
    assert basic.handleMessage == handler.handleMessage
    assert basic.handleMessage.__self__ is handler
    assert isinstance(handler.logHandler, LogHandler)
    assert handler.logHandler.basicComponent is basic
    assert handler.logHandler.debugLogger is basic.debugLogger
    assert handler.logHandler.loggerManager is lm


# ---------------------------------------------------------------------------
# RemoteLoggerMessageHandler: handleMessage routing
# ---------------------------------------------------------------------------


def test_handle_message_log_routes_to_handle_log(fake_env, utils_importer):
    handler, lm, basic, rd = _handler(utils_importer)
    from utils.types import MessageSubType

    msg = _received_message(
        {"delays": {"s": {"d": 1.5}}}, sub_type=MessageSubType.DELAYS
    )
    handler.handleMessage(msg)
    # routed through handleLog -> LogHandler.handleDelays into the manager;
    # the source's nameConsistent becomes the delay's source key
    assert lm.systemPerformance.delay == {"host-h1": {"s": {"d": 1.5}}}
    basic.sendMessage.assert_not_called()
    rd.handleMessage.assert_not_called()


def test_handle_message_resource_discovery_delegates(fake_env, utils_importer):
    handler, lm, basic, rd = _handler(utils_importer)
    from utils.types import MessageSubSubType, MessageSubType, MessageType

    msg = _message(
        MessageType.RESOURCE_DISCOVERY,
        MessageSubType.PROBE,
        MessageSubSubType.TRY,
        {},
        _source(utils_importer, addr=("192.168.1.9", 5000)),
    )
    handler.handleMessage(msg)
    rd.handleMessage.assert_called_once_with(message=msg)
    basic.sendMessage.assert_not_called()


def test_handle_message_unknown_type_no_dispatch(fake_env, utils_importer):
    handler, lm, basic, rd = _handler(utils_importer)
    from utils.types import MessageSubSubType, MessageSubType, MessageType

    msg = _message(
        MessageType.PROFILING,
        MessageSubType.TIME_DIFFERENCE,
        MessageSubSubType.NONE,
        {},
        _source(utils_importer, addr=("192.168.1.9", 5000)),
    )
    handler.handleMessage(msg)
    basic.sendMessage.assert_not_called()
    rd.handleMessage.assert_not_called()


def test_handle_message_forwards_non_none_response(fake_env, utils_importer):
    handler, lm, basic, rd = _handler(utils_importer)
    from utils.connection import MessageToSend
    from utils.remoteLogger.messageHandler import RemoteLoggerMessageHandler
    from utils.types import (
        Component,
        ComponentRole,
        MessageSubType,
        MessageType,
    )

    response = MessageToSend(
        messageType=MessageType.LOG,
        messageSubType=MessageSubType.ALL_RESOURCES_PROFILES,
        data={},
        destination=Component(role=ComponentRole.MASTER, addr=("x", 1)),
    )

    class ReturningHandler(RemoteLoggerMessageHandler):
        def handleLog(self, message):
            return response

    rh = ReturningHandler(
        resourcesDiscovery=rd, basicComponent=basic, loggerManager=lm
    )
    msg = _received_message({}, sub_type=MessageSubType.NONE)
    rh.handleMessage(msg)
    # a non-None handler result is sent back through the component
    basic.sendMessage.assert_called_once_with(messageToSend=response)


# ---------------------------------------------------------------------------
# RemoteLoggerMessageHandler: handleLog subType dispatch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sub_type_name,data,name_consistent,getter_path,expected",
    [
        (
            "MEDIAN_RECEIVED_PACKET_SIZE",
            {"sizes": {"s": {"d": 4}}},
            "h-dst",
            "systemPerformance.packetSize",
            {"h-dst": {"s": {"d": 4}}},
        ),
        (
            "RESPONSE_TIME",
            {"responseTime": 7.5},
            "h-te",
            "systemPerformance.responseTime",
            {"h-te": 7.5},
        ),
        (
            "DELAYS",
            {"delays": {"d": 2.5}},
            "h-src",
            "systemPerformance.delay",
            {"h-src": {"d": 2.5}},
        ),
        (
            "DATA_RATE_TEST",
            {"dataRate": {"s": {"d": 1.5}}},
            None,
            "systemPerformance.dataRate",
            {"s": {"d": 1.5}},
        ),
        (
            "LATENCY",
            {"latency": {"s": {"d": 3.5}}},
            None,
            "systemPerformance.latency",
            {"s": {"d": 3.5}},
        ),
    ],
)
def test_handle_log_routes_simple_metrics(
    fake_env,
    utils_importer,
    sub_type_name,
    data,
    name_consistent,
    getter_path,
    expected,
):
    handler, lm, basic, rd = _handler(utils_importer)
    from utils.types import MessageSubType

    sub_type = getattr(MessageSubType, sub_type_name)
    kwargs = {}
    if name_consistent is not None:
        kwargs["name_consistent"] = name_consistent
    msg = _received_message(data, sub_type=sub_type, **kwargs)
    handler.handleLog(msg)
    target = lm
    for part in getter_path.split("."):
        target = getattr(target, part)
    assert target == expected


def test_handle_log_routes_profiles(fake_env, utils_importer):
    handler, lm, basic, rd = _handler(utils_importer)
    from utils.remoteLogger.logger.manager import LoggerManager
    from utils.types import MessageSubType

    src = LoggerManager(basicComponent=MagicMock(), databaseType="Memory")
    src.images = {"h1": {"i1"}}
    src.runningContainers = {"h1": {"rc1"}}
    src.systemPerformance.dataRate = {"s": {"d": 1.0}}
    msg = _received_message(
        {"profiles": src.toDict()}, sub_type=MessageSubType.PROFILES
    )
    handler.handleLog(msg)
    assert lm.images == {"h1": {"i1"}}
    assert lm.runningContainers == {"h1": {"rc1"}}
    assert lm.systemPerformance.dataRate == {"s": {"d": 1.0}}


def test_handle_log_routes_request_profiles(fake_env, utils_importer):
    handler, lm, basic, rd = _handler(utils_importer)
    from utils.types import ComponentRole, MessageSubType, MessageType

    lm.images = {"h1": {"i1"}}
    msg = _received_message(
        {},
        role=ComponentRole.MASTER,
        name_consistent="master-h",
        sub_type=MessageSubType.REQUEST_PROFILES,
    )
    handler.handleLog(msg)
    basic.sendMessage.assert_called_once()
    call = basic.sendMessage.call_args
    assert call.kwargs["messageType"] is MessageType.LOG
    assert (
        call.kwargs["messageSubType"] is MessageSubType.ALL_RESOURCES_PROFILES
    )
    assert set(call.kwargs["data"]["profiles"]["allImages"]["h1"]) == {"i1"}
    assert call.kwargs["destination"] is msg.source


def test_handle_log_routes_median_processing_time(fake_env, utils_importer):
    handler, lm, basic, rd = _handler(utils_importer)
    from utils.types import MessageSubType, ProcessingTime

    pt = ProcessingTime(taskExecutorName="te1", processingTime=10)
    msg = _received_message(
        {"medianProcessTime": pt.toDict()},
        sub_type=MessageSubType.MEDIAN_PROCESSING_TIME,
        name_consistent="host-te1",
    )
    handler.handleLog(msg)
    assert lm.systemPerformance.processingTime["te1"].processingTime == 10
    assert lm.systemPerformance.processingTime["host-te1"].processingTime == 10


def test_handle_log_routes_host_resources(fake_env, utils_importer):
    handler, lm, basic, rd = _handler(utils_importer)
    from utils.component.platformInfo import PlatformInfo
    from utils.types import CPU, ActorResources, Memory, MessageSubType

    resources = ActorResources(
        cpu=CPU(
            cores=8, frequency=3000.0, utilization=0.2, utilizationPeak=0.4
        ),
        memory=Memory(maximum=2048, utilization=0.1, utilizationPeak=0.2),
        platform=PlatformInfo(
            architecture=["a"],
            machine="m",
            node="n",
            platform_="p",
            processor="pr",
            release="r",
            system="s",
            version="v",
            uname=["u"],
            systemAlias=["sa"],
        ),
    )
    msg = _received_message(
        {"actorResources": resources.toDict()},
        sub_type=MessageSubType.HOST_RESOURCES,
        name_consistent="host-h1",
    )
    handler.handleLog(msg)
    assert lm.resources["host-h1"].cpu.cores == 8
    assert lm.resources["host-h1"].memory.maximum == 2048


def test_handle_log_routes_images_and_running_containers(
    fake_env, utils_importer
):
    handler, lm, basic, rd = _handler(utils_importer)
    from utils.types import MessageSubType

    msg = _received_message(
        {"images": ["img1", "img2"], "runningContainers": ["rc1"]},
        sub_type=MessageSubType.CONTAINER_IMAGES_AND_RUNNING_CONTAINERS,
        name_consistent="host-h1",
    )
    handler.handleLog(msg)
    assert lm.images == {"host-h1": {"img1", "img2"}}
    assert lm.runningContainers == {"host-h1": {"rc1"}}


# ---------------------------------------------------------------------------
# ContainerManager (shared-code copy under remoteLogger)
# ---------------------------------------------------------------------------


def _container_manager(utils_importer, monkeypatch, container_name=""):
    utils_importer("remoteLogger")
    import docker
    from utils.container.manager import ContainerManager

    fake_client = MagicMock()
    monkeypatch.setattr(docker, "from_env", lambda: fake_client)
    basic = SimpleNamespace(debugLogger=MagicMock())
    cm = ContainerManager(basicComponent=basic, containerName=container_name)
    return cm, basic, fake_client


def test_container_manager_init_modes(fake_env, utils_importer, monkeypatch):
    cm, basic, fake_client = _container_manager(
        utils_importer, monkeypatch, container_name=""
    )
    assert cm.isContainerMode is False
    assert cm.containerName == ""
    assert cm.basicComponent is basic
    assert cm.dockerClient is fake_client

    cm2, _, fake_client2 = _container_manager(
        utils_importer, monkeypatch, container_name="my-container"
    )
    assert cm2.isContainerMode is True
    assert cm2.containerName == "my-container"
    assert cm2.dockerClient is fake_client2


def test_container_manager_try_renaming_is_noop(
    fake_env, utils_importer, monkeypatch
):
    cm, basic, fake_client = _container_manager(
        utils_importer, monkeypatch, container_name="c"
    )
    # renaming is currently disabled (overlay-network bug); the method returns
    # immediately and must never touch the docker client
    assert cm.tryRenamingContainerName("new", previousName="old") is None
    assert cm.containerName == "c"
    fake_client.containers.get.assert_not_called()


def test_container_manager_delete_existing_container(
    fake_env, utils_importer, monkeypatch
):
    cm, basic, fake_client = _container_manager(utils_importer, monkeypatch)
    container = MagicMock()
    fake_client.containers.get.return_value = container
    cm.tryDeletingContainerByName("legacy")
    fake_client.containers.get.assert_called_once_with("legacy")
    container.remove.assert_called_once()
    basic.debugLogger.warning.assert_called_once_with(
        "%s existed and has been deleted", "legacy"
    )


def test_container_manager_delete_missing_is_silent(
    fake_env, utils_importer, monkeypatch
):
    from docker.errors import APIError

    cm, basic, fake_client = _container_manager(utils_importer, monkeypatch)
    fake_client.containers.get.side_effect = APIError("not found")
    cm.tryDeletingContainerByName("ghost")
    fake_client.containers.get.assert_called_once_with("ghost")
    basic.debugLogger.warning.assert_not_called()


# ---------------------------------------------------------------------------
# Communicator (shared-code copy under remoteLogger)
# ---------------------------------------------------------------------------


def test_communicator_init_builds_components(
    fake_env, utils_importer, monkeypatch
):
    utils_importer("remoteLogger")
    from utils.component import communicator as comm_mod
    from utils.component.communicator import Communicator
    from utils.types import ComponentRole

    def _fake_bmh_init(self, **kw):
        self.role = kw["role"]
        self.addr = kw["addr"]
        self.hostID = "h1"
        self.logLevel = kw["logLevel"]
        self.serveEvent = Event()
        self.serveEvent.set()

    monkeypatch.setattr(
        comm_mod.BasicMessageHandler, "__init__", _fake_bmh_init
    )
    obj = Communicator.__new__(Communicator)
    obj.serveEvent = Event()
    obj.serveEvent.set()
    Communicator.__init__(
        obj,
        role=ComponentRole.ACTOR,
        addr=("192.168.1.5", 5000),
        portRange=(1000, 2000),
        logLevel=20,
        masterAddr=("192.168.1.1", 3000),
        remoteLoggerAddr=("192.168.1.2", 4000),
        domainName="example.com",
    )
    assert obj.me.addr == ("192.168.1.5", 5000)
    assert obj.me.role is ComponentRole.ACTOR
    assert obj.me.hostID == "h1"
    assert obj.master.role is ComponentRole.MASTER
    assert obj.master.addr == ("192.168.1.1", 3000)
    assert obj.remoteLogger.role is ComponentRole.REMOTE_LOGGER
    assert obj.remoteLogger.addr == ("192.168.1.2", 4000)
    assert obj.domainName == "example.com"


def _communicator_stub(utils_importer, role):
    from utils.component.communicator import Communicator
    from utils.types import Component

    obj = Communicator.__new__(Communicator)
    obj.role = role
    obj.componentID = "cid"
    obj.logLevel = 20
    obj.nameLogPrinting = "old"
    obj.me = Component(role=role, addr=("192.168.1.5", 5000))
    obj.renewDebugLogger = MagicMock()
    obj.isRegistered.clear()
    return obj


def test_communicator_set_name_actor_registers_when_requested(
    fake_env, utils_importer
):
    from utils.component.communicator import Communicator
    from utils.types import ComponentRole

    obj = _communicator_stub(utils_importer, ComponentRole.ACTOR)
    Communicator.setName(
        obj,
        addr=("192.168.1.6", 6000),
        name="new-name",
        componentID="cid2",
        nameLogPrinting="new-printing",
        nameConsistent="new-consistent",
        hostID="h2",
        setIsRegistered=True,
    )
    assert obj.addr == ("192.168.1.6", 6000)
    assert obj.name == "new-name"
    assert obj.nameLogPrinting == "new-printing"
    assert obj.nameConsistent == "new-consistent"
    assert obj.hostID == "h2"
    # identity is mirrored onto the Component object
    assert obj.me.addr == ("192.168.1.6", 6000)
    assert obj.me.nameLogPrinting == "new-printing"
    obj.renewDebugLogger.assert_called_once_with(
        debugLoggerName="new-printing", logLevel=20
    )
    assert obj.isRegistered.is_set()


def test_communicator_set_name_actor_no_registration(fake_env, utils_importer):
    from utils.component.communicator import Communicator
    from utils.types import ComponentRole

    obj = _communicator_stub(utils_importer, ComponentRole.ACTOR)
    Communicator.setName(
        obj,
        addr=("192.168.1.6", 6000),
        name="n",
        nameLogPrinting="nl",
        nameConsistent="nc",
        componentID="c",
        hostID="h",
        setIsRegistered=False,
    )
    assert obj.name == "n"
    # actor with setIsRegistered=False falls through without setting the event
    assert not obj.isRegistered.is_set()


def test_communicator_set_name_master_and_remote_logger_register(
    fake_env, utils_importer
):
    from utils.component.communicator import Communicator
    from utils.types import ComponentRole

    for role in (ComponentRole.MASTER, ComponentRole.REMOTE_LOGGER):
        obj = _communicator_stub(utils_importer, role)
        Communicator.setName(
            obj,
            addr=("192.168.1.6", 6000),
            name="x",
            nameLogPrinting="xl",
            nameConsistent="xc",
            componentID="cid",
            hostID="h",
        )
        # MASTER/REMOTE_LOGGER always register regardless of setIsRegistered
        assert obj.isRegistered.is_set()
