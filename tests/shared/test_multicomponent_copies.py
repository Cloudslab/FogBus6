"""Behavior tests for the per-container copies of the shared ``utils`` modules.

The shared ``utils`` package is physically copied/symlinked under each
container ``sources`` dir (master, actor, taskExecutor, remoteLogger) and is
always imported as the top-level ``utils`` package.  Coverage data is
attributed to the import path used, so to cover every copy the SAME behavior
assertions must be re-run after loading each component's copy via
``utils_importer``.  This file does exactly that for:

  - utils/component/basic.py            lifecycle, signal handlers, stop,
                                        metric uploads
  - utils/component/communicator.py     identity set / register
  - utils/container/manager.py          container rename/delete helpers
  - utils/types/component/identity.py   identity construction + setIdentities
  - utils/resourceDiscovery/resourceDiscovery.py
                                        the MASTER copy (the actor and
                                        taskExecutor copies are already
                                        covered by tests/actor and
                                        tests/task_executor)

The network/connection layer (real socket bind, thread pool, infinite
serve/handle/messageSender loops) is the external boundary of
``BasicComponent``: ``BasicMessageHandler.__init__`` is replaced by a
real-object stub (identity via Component.__init__, real PairsMedian / Event /
queues) and ``debugLogger`` is a MagicMock.  The blocking serve loop is not
exercised.
"""

from __future__ import annotations

import socket
from queue import Queue
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

COMPONENTS = ["master", "actor", "taskExecutor"]

ADDR = ("10.0.0.5", 5000)
MASTER_ADDR = ("10.0.0.6", 5000)
REMOTE_LOGGER_ADDR = ("10.0.0.7", 5000)


@pytest.fixture
def ctx(fake_env, utils_importer):
    """Load a component's utils copy fresh and return its target modules."""

    def _load(component: str):
        utils_importer(component)
        import utils.component.basic as basic
        import utils.component.communicator as communicator
        import utils.connection.basicMessageHandler as bmh
        import utils.container.manager as manager
        import utils.resourceDiscovery.resourceDiscovery as resource_discovery
        import utils.types.component.identity as identity

        return SimpleNamespace(
            component=component,
            basic=basic,
            communicator=communicator,
            manager=manager,
            bmh=bmh,
            identity=identity,
            resource_discovery=resource_discovery,
        )

    return _load


@pytest.fixture
def make_component(ctx, monkeypatch):
    """Build a real BasicComponent with the network layer stubbed out."""

    def _make(component: str, role_name: str = "ACTOR"):
        c = ctx(component)
        from utils.types import Component, ComponentRole, PairsMedian

        def fake_bmh_init(
            self,
            role,
            addr,
            logLevel,
            portRange,
            ignoreSocketError=False,
            enableTLS=False,
            certFile="",
            keyFile="",
        ):
            Component.__init__(self, role=role, addr=addr)
            self.logLevel = logLevel
            self.debugLogger = MagicMock()
            self.serveEvent = Event()
            self.serveEvent.set()
            self.receivedPacketSize = PairsMedian()
            self.delays = PairsMedian()
            self.lastTimeTestDiff = 0.0
            self.testDiffInterval = 10
            self.messagesReceivedQueue = Queue()
            self.messagesToSendQueue = Queue()
            self.conns = {}
            self.ignoreSocketError = ignoreSocketError
            self.tls_enabled = enableTLS

        monkeypatch.setattr(
            c.bmh.BasicMessageHandler, "__init__", fake_bmh_init
        )
        terminate_mock = MagicMock()
        monkeypatch.setattr(c.basic, "terminate", terminate_mock)

        kwargs = dict(
            role=ComponentRole[role_name],
            addr=ADDR,
            portRange=(1000, 2000),
            logLevel=20,
            masterAddr=MASTER_ADDR,
        )
        if component == "master":
            kwargs["remoteLoggerAddr"] = REMOTE_LOGGER_ADDR
        component_inst = c.basic.BasicComponent(**kwargs)
        component_inst.sendMessage = MagicMock()
        component_inst.debugLogger = MagicMock()
        return component_inst, terminate_mock

    return _make


# ---------------------------------------------------------------------------
# utils/component/basic.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("component", COMPONENTS)
def test_constructor_initializes_component_state(component, make_component):
    bc, _ = make_component(component)
    from utils.types import ComponentRole

    assert bc.me.role is ComponentRole.ACTOR
    assert bc.me.addr == ADDR
    assert bc.master.role is ComponentRole.MASTER
    assert bc.master.addr == MASTER_ADDR
    assert bc.platform is not None
    assert bc.exitTries == 0
    assert bc.maxExitTries == 3
    assert bc.domainName == ""
    assert not bc.isRegistered.is_set()
    assert bc.nameLogPrinting.startswith("Actor-")
    assert bc.nameConsistent == "Actor_10.0.0.5"
    if component == "master":
        assert bc.remoteLogger.role is ComponentRole.REMOTE_LOGGER
        assert bc.remoteLogger.addr == REMOTE_LOGGER_ADDR


@pytest.mark.parametrize("component", COMPONENTS)
def test_constructor_master_role_registers(component, make_component):
    bc, _ = make_component(component, role_name="MASTER")
    assert bc.isRegistered.is_set()


@pytest.mark.parametrize("component", COMPONENTS)
def test_set_name_explicit_fields_and_register(component, make_component):
    bc, _ = make_component(component)
    bc.isRegistered.clear()
    bc.setName(
        addr=("10.0.0.9", 6000),
        name="custom",
        componentID="c9",
        nameLogPrinting="logp",
        nameConsistent="cons",
        hostID="h1",
        setIsRegistered=True,
    )
    assert bc.name == "custom"
    assert bc.componentID == "c9"
    assert bc.nameLogPrinting == "logp"
    assert bc.nameConsistent == "cons"
    assert bc.hostID == "h1"
    assert bc.addr == ("10.0.0.9", 6000)
    assert bc.me.name == "custom"
    assert bc.me.addr == ("10.0.0.9", 6000)
    assert bc.isRegistered.is_set()


@pytest.mark.parametrize("component", COMPONENTS)
def test_set_name_default_regenerates_identity(component, make_component):
    bc, _ = make_component(component)
    bc.isRegistered.clear()
    bc.setName(addr=("10.0.0.9", 6000), name=None)
    assert bc.name == "Actor-?_10.0.0.9-6000"
    assert bc.nameLogPrinting == bc.name
    # nameConsistent is only rewritten when explicitly provided
    assert bc.nameConsistent == "Actor_10.0.0.5"
    assert not bc.isRegistered.is_set()


@pytest.mark.parametrize("component", COMPONENTS)
def test_signal_handler_non_master_sends_termination(component, make_component):
    bc, _ = make_component(component)
    from utils.types import ComponentRole, MessageSubType, MessageType

    bc.exitTries = 0
    bc.signalHandler(2, None)
    assert bc.exitTries == 1
    bc.sendMessage.assert_called_once()
    kwargs = bc.sendMessage.call_args.kwargs
    assert kwargs["messageType"] is MessageType.TERMINATION
    assert kwargs["messageSubType"] is MessageSubType.EXIT
    assert kwargs["data"] == {"reason": "Manually interrupted."}
    assert kwargs["destination"].role is ComponentRole.MASTER


@pytest.mark.parametrize("component", COMPONENTS)
def test_signal_handler_max_exit_tries_terminates(component, make_component):
    bc, terminate_mock = make_component(component)
    bc.exitTries = 3
    bc.signalHandler(2, None)
    terminate_mock.assert_called_once()
    bc.sendMessage.assert_not_called()


@pytest.mark.parametrize("component", COMPONENTS)
def test_signal_handler_master_role_terminates(component, make_component):
    bc, terminate_mock = make_component(component)
    from utils.types import ComponentRole

    bc.role = ComponentRole.MASTER
    bc.signalHandler(2, None)
    terminate_mock.assert_called_once()
    bc.sendMessage.assert_not_called()


@pytest.mark.parametrize("component", COMPONENTS)
def test_handle_stop_logs_and_terminates(component, make_component):
    bc, terminate_mock = make_component(component)
    from utils.connection.message.received import MessageReceived
    from utils.types import Component, MessageSubType, MessageType

    source = Component(addr=("9.9.9.9", 1), nameLogPrinting="logger-name")
    msg = MessageReceived(
        messageType=MessageType.TERMINATION,
        messageSubType=MessageSubType.STOP,
        messageSubSubType=None,
        data={"reason": "because"},
        source=source,
    )
    bc.handleStop(msg)
    terminate_mock.assert_called_once()
    bc.debugLogger.warning.assert_called_once()
    assert bc.debugLogger.warning.call_args.args[1] == "logger-name"
    assert bc.debugLogger.warning.call_args.args[2] == "because"
    bc.debugLogger.info.assert_called_once()


@pytest.mark.parametrize("component", COMPONENTS)
def test_upload_median_packet_size_empty_no_send(component, make_component):
    bc, _ = make_component(component)
    bc.uploadMedianReceivedPacketSize()
    bc.sendMessage.assert_not_called()


@pytest.mark.parametrize("component", COMPONENTS)
def test_upload_median_packet_size_sends(component, make_component):
    bc, _ = make_component(component)
    from utils.types import ComponentRole, MessageSubType, MessageType

    bc.receivedPacketSize["node-a"].update(100)
    bc.receivedPacketSize["node-b"].update(200)
    bc.uploadMedianReceivedPacketSize()
    bc.sendMessage.assert_called_once()
    kwargs = bc.sendMessage.call_args.kwargs
    assert kwargs["messageType"] is MessageType.LOG
    assert (
        kwargs["messageSubType"] is MessageSubType.MEDIAN_RECEIVED_PACKET_SIZE
    )
    assert kwargs["data"] == {"sizes": {"node-a": 100, "node-b": 200}}
    expected = (
        ComponentRole.REMOTE_LOGGER
        if component == "master"
        else ComponentRole.MASTER
    )
    assert kwargs["destination"].role is expected


@pytest.mark.parametrize("component", COMPONENTS)
def test_upload_delays_empty_no_send(component, make_component):
    bc, _ = make_component(component)
    bc.uploadDelays()
    bc.sendMessage.assert_not_called()


@pytest.mark.parametrize("component", COMPONENTS)
def test_upload_delays_sends(component, make_component):
    bc, _ = make_component(component)
    from utils.types import ComponentRole, MessageSubType, MessageType

    bc.delays["node-a"].update(30)
    bc.uploadDelays()
    bc.sendMessage.assert_called_once()
    kwargs = bc.sendMessage.call_args.kwargs
    assert kwargs["messageType"] is MessageType.LOG
    assert kwargs["messageSubType"] is MessageSubType.DELAYS
    assert kwargs["data"] == {"delays": {"node-a": 30}}
    expected = (
        ComponentRole.REMOTE_LOGGER
        if component == "master"
        else ComponentRole.MASTER
    )
    assert kwargs["destination"].role is expected


# ---------------------------------------------------------------------------
# utils/types/component/identity.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("component", COMPONENTS)
def test_identity_defaults_generated(component, ctx):
    ctx(component)
    from utils.types import ComponentRole
    from utils.types.component.identity import ComponentIdentity

    ident = ComponentIdentity(addr=("1.2.3.4", 5000), role=ComponentRole.ACTOR)
    assert ident.componentID == "?"
    assert ident.hostID == "1.2.3.4"
    assert ident.name == "Actor-?_1.2.3.4-5000"
    assert ident.nameLogPrinting == ident.name
    assert ident.nameConsistent == "Actor_1.2.3.4"


@pytest.mark.parametrize("component", COMPONENTS)
def test_identity_explicit_values(component, ctx):
    ctx(component)
    from utils.types import ComponentRole
    from utils.types.component.identity import ComponentIdentity

    kwargs = dict(
        addr=("1.2.3.4", 5000),
        role=ComponentRole.ACTOR,
        hostID="host-1",
        componentID="comp-1",
        name="named",
        nameLogPrinting="printing",
        nameConsistent="consistent",
    )
    if component == "master":
        kwargs["domainName"] = "example.com"
    ident = ComponentIdentity(**kwargs)
    assert ident.hostID == "host-1"
    assert ident.componentID == "comp-1"
    assert ident.name == "named"
    assert ident.nameLogPrinting == "printing"
    assert ident.nameConsistent == "consistent"
    assert ident.addr == ("1.2.3.4", 5000)
    if component == "master":
        assert ident.domainName == "example.com"


@pytest.mark.parametrize("component", COMPONENTS)
def test_identity_get_host_id_from_name_consistent(component, ctx):
    ctx(component)
    from utils.types.component.identity import ComponentIdentity

    assert ComponentIdentity.getHostIDFromNameConsistent("x" * 100) == "x" * 64


@pytest.mark.parametrize("component", COMPONENTS)
def test_identity_set_identities_regenerates_names(component, ctx):
    ctx(component)
    from utils.types import ComponentRole
    from utils.types.component.identity import ComponentIdentity

    ident = ComponentIdentity(
        addr=("1.2.3.4", 5000), role=ComponentRole.ACTOR, componentID="comp-1"
    )
    ident.setIdentities(addr=("5.6.7.8", 6000))
    assert ident.addr == ("5.6.7.8", 6000)
    assert ident.name == "Actor-comp-1_5.6.7.8-6000"
    assert ident.nameLogPrinting == ident.name


@pytest.mark.parametrize("component", COMPONENTS)
def test_identity_set_identities_explicit_fields(component, ctx):
    ctx(component)
    from utils.types import ComponentRole
    from utils.types.component.identity import ComponentIdentity

    ident = ComponentIdentity(
        addr=("1.2.3.4", 5000), role=ComponentRole.ACTOR, componentID="comp-1"
    )
    ident.setIdentities(
        name="n2",
        componentID="c2",
        nameLogPrinting="nl2",
        nameConsistent="nc2",
        hostID="h2",
    )
    assert ident.name == "n2"
    assert ident.componentID == "c2"
    assert ident.nameLogPrinting == "nl2"
    assert ident.nameConsistent == "nc2"
    assert ident.hostID == "h2"


@pytest.mark.parametrize("component", COMPONENTS)
def test_component_identity_roundtrip(component, ctx):
    ctx(component)
    from utils.types import Component, ComponentRole

    comp = Component(
        role=ComponentRole.ACTOR,
        componentID="c1",
        addr=("1.2.3.4", 5000),
        name="n",
        nameLogPrinting="nlp",
        nameConsistent="nc",
        hostID="h",
    )
    d = comp.toDict()
    assert d["role"] == "Actor"
    assert d["addr"] == ["1.2.3.4", 5000]
    assert Component.fromDict(d).toDict() == d


# ---------------------------------------------------------------------------
# utils/container/manager.py
# ---------------------------------------------------------------------------


def _make_manager(c, monkeypatch):
    from utils.container.manager import ContainerManager

    bc = MagicMock()
    mock_docker = MagicMock()
    monkeypatch.setattr(c.manager, "DockerClient", lambda *a, **k: mock_docker)
    kwargs = dict(basicComponent=bc, containerName="my-container")
    if c.component != "taskExecutor":
        kwargs["enableOverlay"] = True
    cm = ContainerManager(**kwargs)
    # taskExecutor's __init__ leaves dockerClient = None; inject the mock so
    # the delete path can be exercised for every copy.
    cm.dockerClient = mock_docker
    return cm, bc, mock_docker


@pytest.mark.parametrize("component", COMPONENTS)
def test_container_manager_construction(component, ctx, monkeypatch):
    c = ctx(component)
    cm, bc, _ = _make_manager(c, monkeypatch)
    assert cm.isContainerMode is True
    assert cm.containerName == "my-container"
    assert cm.basicComponent is bc
    if component == "taskExecutor":
        assert cm.networkName == ""
    else:
        assert cm.enableOverlay is True


@pytest.mark.parametrize("component", COMPONENTS)
def test_container_manager_not_container_mode(component, ctx, monkeypatch):
    c = ctx(component)
    from utils.container.manager import ContainerManager

    bc = MagicMock()
    monkeypatch.setattr(c.manager, "DockerClient", lambda *a, **k: MagicMock())
    cm = ContainerManager(basicComponent=bc)
    assert cm.isContainerMode is False
    assert cm.containerName == ""
    cm.tryRenamingContainerName("anything")  # unconditional early return


@pytest.mark.parametrize("component", COMPONENTS)
def test_try_deleting_container_success(component, ctx, monkeypatch):
    c = ctx(component)
    cm, bc, mock_docker = _make_manager(c, monkeypatch)
    container = MagicMock()
    mock_docker.containers.get.return_value = container

    cm.tryDeletingContainerByName("my-container")

    mock_docker.containers.get.assert_called_once_with("my-container")
    container.remove.assert_called_once()
    bc.debugLogger.warning.assert_called_once()
    assert "my-container" in bc.debugLogger.warning.call_args.args[1]


@pytest.mark.parametrize("component", COMPONENTS)
def test_try_deleting_container_api_error_swallowed(
    component, ctx, monkeypatch
):
    c = ctx(component)
    from docker.errors import APIError

    cm, bc, mock_docker = _make_manager(c, monkeypatch)
    mock_docker.containers.get.side_effect = APIError("boom")

    cm.tryDeletingContainerByName("my-container")  # must not raise


# ---------------------------------------------------------------------------
# utils/resourceDiscovery/resourceDiscovery.py (master copy)
# ---------------------------------------------------------------------------


def _master_discovery(utils_importer, monkeypatch):
    utils_importer("master")
    from utils.resourceDiscovery.discovered import (
        DiscoveredActors,
        DiscoveredMasters,
        DiscoveredRemoteLoggers,
    )
    from utils.resourceDiscovery.resourceDiscovery import ResourcesDiscovery
    from utils.types import Component, ComponentRole

    monkeypatch.setattr(
        ResourcesDiscovery,
        "get_ip_address",
        staticmethod(lambda domain: "10.0.0.5"),
    )
    bc = MagicMock()
    bc.me = Component(addr=("10.0.0.5", 5000), role=ComponentRole.MASTER)
    bc.master = Component(addr=("10.0.0.6", 5000), role=ComponentRole.MASTER)
    bc.remoteLogger = Component(
        addr=("10.0.0.7", 5000), role=ComponentRole.REMOTE_LOGGER
    )
    bc.addr = ("10.0.0.5", 5000)
    discovery = ResourcesDiscovery(basicComponent=bc)
    discovery.neighboursIP = ["10.0.0.1", "10.0.0.2"]
    discovery.discovered.masters = DiscoveredMasters(portRange=(1000, 1002))
    discovery.discovered.actors = DiscoveredActors(portRange=(1000, 1002))
    discovery.discovered.remoteLoggers = DiscoveredRemoteLoggers(
        portRange=(1000, 1002)
    )
    return discovery


def _master_message(
    utils_importer,
    mtype,
    msub,
    msubsub=None,
    data=None,
    source_addr=("10.0.0.2", 5001),
):
    from utils.connection.message.received import MessageReceived
    from utils.types import Component

    source = Component(addr=source_addr)
    return MessageReceived(
        messageType=mtype,
        messageSubType=msub,
        messageSubSubType=msubsub,
        data=data,
        source=source,
    )


def test_master_discovery_init_generates_neighbours_and_events(
    fake_env, utils_importer, monkeypatch
):
    discovery = _master_discovery(utils_importer, monkeypatch)
    assert discovery.netGateway == "10.0.0.0"
    assert discovery.subnetMask == "255.255.255.0"
    assert discovery.discovered is not None
    assert discovery.masterDiscovered is not None
    assert discovery.actorDiscovered is not None
    assert discovery.remoteLoggerDiscovered is not None
    assert discovery.neighboursIP is not None


def test_master_check_port_in_range_ok(fake_env, utils_importer, monkeypatch):
    discovery = _master_discovery(utils_importer, monkeypatch)
    from utils.resourceDiscovery import resourceDiscovery as rd
    from utils.types import Component

    terminate_mock = MagicMock()
    monkeypatch.setattr(rd, "terminate", terminate_mock)
    comp = Component(addr=("10.0.0.1", 1500))
    discovery.checkPortOfRole(component=comp, portRange=(1000, 2000))
    terminate_mock.assert_not_called()


def test_master_check_port_out_of_range_terminates(
    fake_env, utils_importer, monkeypatch
):
    discovery = _master_discovery(utils_importer, monkeypatch)
    from utils.resourceDiscovery import resourceDiscovery as rd
    from utils.types import Component

    terminate_mock = MagicMock()
    monkeypatch.setattr(rd, "terminate", terminate_mock)
    comp = Component(addr=("10.0.0.1", 5000))
    discovery.checkPortOfRole(component=comp, portRange=(1000, 2000))
    terminate_mock.assert_called_once()
    discovery.basicComponent.debugLogger.error.assert_called_once()


@pytest.mark.parametrize("me_role", ["ACTOR", "USER", "TASK_EXECUTOR"])
def test_master_check_ports_dispatches_me_roles(
    fake_env, utils_importer, monkeypatch, me_role
):
    discovery = _master_discovery(utils_importer, monkeypatch)
    from utils.config import (
        ConfigActor,
        ConfigMaster,
        ConfigRemoteLogger,
        ConfigTaskExecutor,
        ConfigUser,
    )
    from utils.types import ComponentRole

    discovery.basicComponent.me.role = ComponentRole[me_role]
    calls = []
    discovery.checkPortOfRole = lambda component, portRange: calls.append(
        (component, portRange)
    )
    discovery.checkPorts()

    expected_ranges = {
        "ACTOR": ConfigActor.portRange,
        "USER": ConfigUser.portRange,
        "TASK_EXECUTOR": ConfigTaskExecutor.portRange,
    }
    assert len(calls) == 3
    assert calls[0][0] is discovery.basicComponent.remoteLogger
    assert calls[0][1] == ConfigRemoteLogger.portRange
    assert calls[1][0] is discovery.basicComponent.master
    assert calls[1][1] == ConfigMaster.portRange
    assert calls[2][0] is discovery.basicComponent.me
    assert calls[2][1] == expected_ranges[me_role]


def test_master_check_ports_default_role_checks_two(
    fake_env, utils_importer, monkeypatch
):
    discovery = _master_discovery(utils_importer, monkeypatch)
    calls = []
    discovery.checkPortOfRole = lambda component, portRange: calls.append(
        (component, portRange)
    )
    discovery.checkPorts()
    assert len(calls) == 2
    assert calls[0][0] is discovery.basicComponent.remoteLogger
    assert calls[1][0] is discovery.basicComponent.master


def test_master_discover_component_probes_neighbours(
    fake_env, utils_importer, monkeypatch
):
    discovery = _master_discovery(utils_importer, monkeypatch)
    from utils.resourceDiscovery import resourceDiscovery as rd
    from utils.types import ComponentRole

    discovery.probe = MagicMock()
    monkeypatch.setattr(rd, "sleep", lambda *a: None)

    discovery.discoverComponent(role=ComponentRole.MASTER)

    assert discovery.probe.call_count == 6


def test_master_discover_component_remote_logger_role(
    fake_env, utils_importer, monkeypatch
):
    discovery = _master_discovery(utils_importer, monkeypatch)
    from utils.resourceDiscovery import resourceDiscovery as rd
    from utils.types import ComponentRole

    discovery.probe = MagicMock()
    monkeypatch.setattr(rd, "sleep", lambda *a: None)

    discovery.discoverComponent(role=ComponentRole.REMOTE_LOGGER)

    assert discovery.probe.call_count == 6


def test_master_discover_component_returns_when_event_set(
    fake_env, utils_importer, monkeypatch
):
    discovery = _master_discovery(utils_importer, monkeypatch)
    from utils.resourceDiscovery import resourceDiscovery as rd
    from utils.types import ComponentRole

    discovery.probe = MagicMock(
        side_effect=lambda addr, targetRole: discovery.masterDiscovered.set()
    )
    monkeypatch.setattr(rd, "sleep", lambda *a: None)

    discovery.discoverComponent(role=ComponentRole.MASTER, showLog=True)

    discovery.probe.assert_called_once()
    discovery.basicComponent.debugLogger.debug.assert_called_once()
    discovery.basicComponent.debugLogger.info.assert_called_once()


def test_master_discover_component_regenerates_neighbours_when_none(
    fake_env, utils_importer, monkeypatch
):
    discovery = _master_discovery(utils_importer, monkeypatch)
    from utils.resourceDiscovery import resourceDiscovery as rd
    from utils.types import ComponentRole

    discovery.neighboursIP = None
    discovery.probe = MagicMock()
    monkeypatch.setattr(rd, "sleep", lambda *a: None)

    discovery.discoverComponent(role=ComponentRole.MASTER)

    assert discovery.neighboursIP is not None
    assert discovery.probe.call_count > 0


def test_master_discover_component_blocking_with_discovered(
    fake_env, utils_importer, monkeypatch
):
    discovery = _master_discovery(utils_importer, monkeypatch)
    from utils.resourceDiscovery import resourceDiscovery as rd
    from utils.types import ComponentRole

    discovery.probe = MagicMock()
    monkeypatch.setattr(rd, "sleep", lambda *a: None)
    discovery.discovered.masters.add(("10.0.0.1", 1000))

    discovery.discoverComponent(role=ComponentRole.MASTER, block=True)

    assert discovery.probe.call_count == 5


def test_master_discover_component_blocking_waits_when_empty(
    fake_env, utils_importer, monkeypatch
):
    discovery = _master_discovery(utils_importer, monkeypatch)
    from utils.resourceDiscovery import resourceDiscovery as rd
    from utils.types import ComponentRole

    discovery.neighboursIP = []
    discovery.probe = MagicMock()
    calls = []

    def fake_sleep(secs):
        calls.append(secs)
        if len(calls) >= 2:
            raise RuntimeError("stop")

    monkeypatch.setattr(rd, "sleep", fake_sleep)

    with pytest.raises(RuntimeError):
        discovery.discoverComponent(role=ComponentRole.MASTER, block=True)
    assert calls == [1, 1]


def test_master_discover_component_actor_role(
    fake_env, utils_importer, monkeypatch
):
    discovery = _master_discovery(utils_importer, monkeypatch)
    from utils.resourceDiscovery import resourceDiscovery as rd
    from utils.types import ComponentRole

    discovery.probe = MagicMock()
    monkeypatch.setattr(rd, "sleep", lambda *a: None)

    discovery.discoverComponent(role=ComponentRole.ACTOR)

    assert discovery.probe.call_count == 6


def test_master_discover_component_skips_own_addr(
    fake_env, utils_importer, monkeypatch
):
    discovery = _master_discovery(utils_importer, monkeypatch)
    from utils.resourceDiscovery import resourceDiscovery as rd
    from utils.types import ComponentRole

    discovery.basicComponent.addr = ("10.0.0.1", 1000)
    discovery.neighboursIP = ["10.0.0.1", "10.0.0.2"]
    discovery.probe = MagicMock()
    monkeypatch.setattr(rd, "sleep", lambda *a: None)

    discovery.discoverComponent(role=ComponentRole.MASTER)

    # (10.0.0.1, 1000) equals the component addr and is skipped. port 1000:
    # local probe + probe of (10.0.0.2, 1000) = 2. port 1001: local probe +
    # both neighbour addrs = 3. total = 5.
    assert discovery.probe.call_count == 5


def test_master_discover_component_unknown_role_returns(
    fake_env, utils_importer, monkeypatch
):
    discovery = _master_discovery(utils_importer, monkeypatch)
    from utils.resourceDiscovery import resourceDiscovery as rd
    from utils.types import ComponentRole

    discovery.probe = MagicMock()
    monkeypatch.setattr(rd, "sleep", lambda *a: None)

    result = discovery.discoverComponent(role=ComponentRole.USER)

    assert result is None
    discovery.probe.assert_not_called()


def test_master_discover_delegates(fake_env, utils_importer, monkeypatch):
    discovery = _master_discovery(utils_importer, monkeypatch)
    from utils.types import ComponentRole

    discovery.discoverComponent = MagicMock()

    discovery.discoverRemoteLoggers()
    discovery.discoverComponent.assert_called_once_with(
        role=ComponentRole.REMOTE_LOGGER, sleepTime=1
    )

    discovery.discoverComponent.reset_mock()
    discovery.discoverMasters()
    discovery.discoverComponent.assert_called_once_with(
        role=ComponentRole.MASTER, sleepTime=1
    )

    discovery.discoverComponent.reset_mock()
    discovery.discoverActors()
    discovery.discoverComponent.assert_called_once_with(
        role=ComponentRole.ACTOR, sleepTime=1
    )


def test_master_discover_and_communicate_remote_logger(
    fake_env, utils_importer, monkeypatch
):
    discovery = _master_discovery(utils_importer, monkeypatch)
    from utils.types import ComponentRole

    discovery.discoverComponent = MagicMock()
    discovery.discovered.remoteLoggers.add(("10.0.0.7", 5000))

    discovery.discoverAndCommunicate(
        targetRole=ComponentRole.REMOTE_LOGGER, isNotSetInArgs=True
    )

    discovery.basicComponent.debugLogger.info.assert_called_once()
    assert discovery.basicComponent.handleMessage == discovery.handleMessage
    discovery.discoverComponent.assert_called_once_with(
        role=ComponentRole.REMOTE_LOGGER, block=True, showLog=True
    )
    assert discovery.basicComponent.remoteLogger.addr == ("10.0.0.7", 5000)


def test_master_discover_and_communicate_master(
    fake_env, utils_importer, monkeypatch
):
    discovery = _master_discovery(utils_importer, monkeypatch)
    from utils.types import ComponentRole

    discovery.discoverComponent = MagicMock()
    discovery.discovered.masters.add(("10.0.0.6", 5000))

    discovery.discoverAndCommunicate(targetRole=ComponentRole.MASTER)

    assert discovery.basicComponent.master.addr == ("10.0.0.6", 5000)


def test_master_discover_and_communicate_unsupported_role_terminates(
    fake_env, utils_importer, monkeypatch
):
    discovery = _master_discovery(utils_importer, monkeypatch)
    from utils.resourceDiscovery import resourceDiscovery as rd
    from utils.types import ComponentRole

    discovery.discoverComponent = MagicMock()
    terminate_mock = MagicMock()
    monkeypatch.setattr(rd, "terminate", terminate_mock)

    discovery.discoverAndCommunicate(targetRole=ComponentRole.ACTOR)

    terminate_mock.assert_called_once()
    discovery.basicComponent.debugLogger.error.assert_called_once()


def test_master_probe_sends_message(fake_env, utils_importer, monkeypatch):
    discovery = _master_discovery(utils_importer, monkeypatch)
    from utils.types import (
        ComponentRole,
        MessageSubSubType,
        MessageSubType,
        MessageType,
    )

    discovery.probe(addr=("10.0.0.1", 1000), targetRole=ComponentRole.MASTER)

    sent = discovery.basicComponent.sendMessage.call_args
    assert sent.kwargs["messageType"] is MessageType.RESOURCE_DISCOVERY
    assert sent.kwargs["messageSubType"] is MessageSubType.PROBE
    assert sent.kwargs["messageSubSubType"] is MessageSubSubType.TRY
    assert sent.kwargs["data"] == {"targetRole": "Master"}
    assert sent.kwargs["destination"].addr == ("10.0.0.1", 1000)
    assert sent.kwargs["ignoreSocketError"] is True
    assert sent.kwargs["showFailure"] is False


def test_master_handle_message_routes_probe_result(
    fake_env, utils_importer, monkeypatch
):
    discovery = _master_discovery(utils_importer, monkeypatch)
    from utils.types import MessageSubSubType, MessageSubType, MessageType

    discovery.handleProbeResult = MagicMock()
    msg = _master_message(
        utils_importer,
        MessageType.RESOURCE_DISCOVERY,
        MessageSubType.PROBE,
        MessageSubSubType.RESULT,
    )
    discovery.handleMessage(msg)
    discovery.handleProbeResult.assert_called_once_with(message=msg)


def test_master_handle_message_ignores_other_types(
    fake_env, utils_importer, monkeypatch
):
    discovery = _master_discovery(utils_importer, monkeypatch)
    from utils.types import MessageSubType, MessageType

    discovery.handleProbeResult = MagicMock()
    msg = _master_message(
        utils_importer, MessageType.DATA, MessageSubType.DEFAULT
    )
    discovery.handleMessage(msg)
    discovery.handleProbeResult.assert_not_called()


@pytest.mark.parametrize(
    "role_attr,event_attr,collection_attr",
    [
        ("REMOTE_LOGGER", "remoteLoggerDiscovered", "remoteLoggers"),
        ("MASTER", "masterDiscovered", "masters"),
        ("ACTOR", "actorDiscovered", "actors"),
    ],
)
def test_master_handle_probe_result_new(
    fake_env,
    utils_importer,
    monkeypatch,
    role_attr,
    event_attr,
    collection_attr,
):
    discovery = _master_discovery(utils_importer, monkeypatch)
    from utils.types import ComponentRole

    role = ComponentRole[role_attr]
    addr = ("10.0.0.9", 5000)
    msg = MagicMock()
    msg.data = {"role": role.value}
    msg.source.addr = addr
    discovery.handleProbeResult(msg)
    assert getattr(discovery, event_attr).is_set()
    assert addr in getattr(discovery.discovered, collection_attr)


@pytest.mark.parametrize(
    "role_attr,collection_attr",
    [
        ("REMOTE_LOGGER", "remoteLoggers"),
        ("MASTER", "masters"),
        ("ACTOR", "actors"),
    ],
)
def test_master_handle_probe_result_duplicate(
    fake_env, utils_importer, monkeypatch, role_attr, collection_attr
):
    discovery = _master_discovery(utils_importer, monkeypatch)
    from utils.types import ComponentRole

    role = ComponentRole[role_attr]
    addr = ("10.0.0.9", 5000)
    getattr(discovery.discovered, collection_attr).add(addr)
    msg = MagicMock()
    msg.data = {"role": role.value}
    msg.source.addr = addr
    discovery.handleProbeResult(msg)
    assert len(getattr(discovery.discovered, collection_attr)) == 1


def test_master_clear_discovered(fake_env, utils_importer, monkeypatch):
    discovery = _master_discovery(utils_importer, monkeypatch)
    discovery.discovered.masters.add(("10.0.0.1", 1000))
    discovery.discovered.actors.add(("10.0.0.2", 1000))
    discovery.discovered.remoteLoggers.add(("10.0.0.3", 1000))

    discovery.clearDiscovered()

    assert discovery.discovered.masters == set()
    assert discovery.discovered.actors == set()
    assert discovery.discovered.remoteLoggers == set()


def test_master_generate_neighbours_ip_default_gateway(
    fake_env, utils_importer, monkeypatch
):
    discovery = _master_discovery(utils_importer, monkeypatch)
    discovery.netGateway = ""
    network = discovery.generateNeighboursIP()
    assert str(network) == "10.0.0.0/24"
    assert discovery.netGateway == "10.0.0.0"


def test_master_generate_neighbours_ip_custom_gateway(
    fake_env, utils_importer, monkeypatch
):
    utils_importer("master")
    from utils.resourceDiscovery.resourceDiscovery import ResourcesDiscovery
    from utils.types import Component

    monkeypatch.setattr(
        ResourcesDiscovery,
        "get_ip_address",
        staticmethod(lambda domain: "10.0.0.5"),
    )
    bc = MagicMock()
    bc.me = Component(addr=("10.0.0.5", 5000))
    discovery = ResourcesDiscovery(basicComponent=bc, netGateway="192.168.1.0")
    network = discovery.generateNeighboursIP()
    assert str(network) == "192.168.1.0/24"


def test_master_get_ip_address_success_and_failure(
    fake_env, utils_importer, monkeypatch
):
    utils_importer("master")
    from utils.resourceDiscovery import resourceDiscovery as rd

    monkeypatch.setattr(rd.socket, "gethostbyname", lambda domain: "1.2.3.4")
    assert rd.ResourcesDiscovery.get_ip_address("example.com") == "1.2.3.4"

    def _raise_gaierror(domain):
        raise socket.gaierror("nope")

    monkeypatch.setattr(rd.socket, "gethostbyname", _raise_gaierror)
    assert rd.ResourcesDiscovery.get_ip_address("example.com") is None
