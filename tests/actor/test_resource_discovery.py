"""Actor ResourcesDiscovery: port checks, discovery loop, probing, and result
handling (component utils loaded fresh via utils_importer).

Import discipline: `_discovery` re-loads actor's utils fresh (purging any
prior `utils` package). Any `utils.*` import in a test body therefore MUST
happen AFTER the `_discovery(...)` call so the reference is not stale.
"""

from __future__ import annotations

import socket
from unittest.mock import MagicMock

import pytest


def _discovery(utils_importer, monkeypatch):
    utils_importer("actor")
    from utils.resourceDiscovery.discovered import (
        DiscoveredActors,
        DiscoveredMasters,
    )
    from utils.resourceDiscovery.resourceDiscovery import ResourcesDiscovery
    from utils.types import Component, ComponentRole

    monkeypatch.setattr(
        ResourcesDiscovery,
        "get_ip_address",
        staticmethod(lambda domain: "10.0.0.5"),
    )
    bc = MagicMock()
    bc.me = Component(addr=("10.0.0.5", 5000), role=ComponentRole.ACTOR)
    bc.master = Component(addr=("10.0.0.6", 5000), role=ComponentRole.MASTER)
    bc.addr = ("10.0.0.5", 5000)
    discovery = ResourcesDiscovery(basicComponent=bc)
    # shrink the neighbour space + port ranges so the discovery loop is fast
    discovery.neighboursIP = ["10.0.0.1", "10.0.0.2"]
    discovery.discovered.masters = DiscoveredMasters(portRange=(1000, 1002))
    discovery.discovered.actors = DiscoveredActors(portRange=(1000, 1002))
    return discovery


def _message(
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


def test_init_generates_neighbours_and_events(
    fake_env, utils_importer, monkeypatch
):
    discovery = _discovery(utils_importer, monkeypatch)
    assert discovery.netGateway == "10.0.0.0"
    assert discovery.subnetMask == "255.255.255.0"
    assert discovery.discovered is not None
    assert discovery.masterDiscovered is not None
    assert discovery.actorDiscovered is not None
    assert discovery.neighboursIP is not None


def test_check_port_in_range_ok(fake_env, utils_importer, monkeypatch):
    discovery = _discovery(utils_importer, monkeypatch)
    from utils.resourceDiscovery import resourceDiscovery as rd
    from utils.types import Component

    terminate_mock = MagicMock()
    monkeypatch.setattr(rd, "terminate", terminate_mock)
    comp = Component(addr=("10.0.0.1", 1500))
    discovery.checkPortOfRole(component=comp, portRange=(1000, 2000))
    terminate_mock.assert_not_called()


def test_check_port_out_of_range_terminates(
    fake_env, utils_importer, monkeypatch
):
    discovery = _discovery(utils_importer, monkeypatch)
    from utils.resourceDiscovery import resourceDiscovery as rd
    from utils.types import Component

    terminate_mock = MagicMock()
    monkeypatch.setattr(rd, "terminate", terminate_mock)
    comp = Component(addr=("10.0.0.1", 5000))
    discovery.checkPortOfRole(component=comp, portRange=(1000, 2000))
    terminate_mock.assert_called_once()
    discovery.basicComponent.debugLogger.error.assert_called_once()


@pytest.mark.parametrize(
    "role",
    ["ACTOR", "USER", "TASK_EXECUTOR"],
)
def test_check_ports_covers_me_roles(
    fake_env, utils_importer, monkeypatch, role
):
    discovery = _discovery(utils_importer, monkeypatch)
    from utils.types import ComponentRole

    discovery.basicComponent.me.role = ComponentRole[role]
    calls = []
    discovery.checkPortOfRole = lambda component, portRange: calls.append(
        (component, portRange)
    )
    discovery.checkPorts()
    assert len(calls) == 2
    assert calls[0][0] is discovery.basicComponent.master
    assert calls[1][0] is discovery.basicComponent.me


def test_discover_component_probes_neighbours(
    fake_env, utils_importer, monkeypatch
):
    discovery = _discovery(utils_importer, monkeypatch)
    from utils.resourceDiscovery import resourceDiscovery as rd
    from utils.types import ComponentRole

    discovery.probe = MagicMock()
    monkeypatch.setattr(rd, "sleep", lambda *a: None)

    discovery.discoverComponent(role=ComponentRole.MASTER)

    # 2 ports x (1 local probe + 2 neighbour probes) = 6
    assert discovery.probe.call_count == 6


def test_discover_component_returns_when_event_set(
    fake_env, utils_importer, monkeypatch
):
    discovery = _discovery(utils_importer, monkeypatch)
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


def test_discover_component_regenerates_neighbours_when_none(
    fake_env, utils_importer, monkeypatch
):
    discovery = _discovery(utils_importer, monkeypatch)
    from utils.resourceDiscovery import resourceDiscovery as rd
    from utils.types import ComponentRole

    discovery.neighboursIP = None
    discovery.probe = MagicMock()
    monkeypatch.setattr(rd, "sleep", lambda *a: None)

    discovery.discoverComponent(role=ComponentRole.MASTER)

    assert discovery.neighboursIP is not None
    assert discovery.probe.call_count > 0


def test_discover_component_blocking_with_discovered(
    fake_env, utils_importer, monkeypatch
):
    discovery = _discovery(utils_importer, monkeypatch)
    from utils.resourceDiscovery import resourceDiscovery as rd
    from utils.types import ComponentRole

    discovery.probe = MagicMock()
    monkeypatch.setattr(rd, "sleep", lambda *a: None)
    discovery.discovered.masters.add(("10.0.0.1", 1000))

    discovery.discoverComponent(role=ComponentRole.MASTER, block=True)

    # port 1000: local probe; (10.0.0.1,1000) already discovered -> skipped;
    # (10.0.0.2,1000) probed. port 1001: local probe; both addrs probed.
    # = 5 probes, then the block loop breaks immediately.
    assert discovery.probe.call_count == 5


def test_discover_component_blocking_waits_when_empty(
    fake_env, utils_importer, monkeypatch
):
    discovery = _discovery(utils_importer, monkeypatch)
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


def test_discover_component_actor_role(fake_env, utils_importer, monkeypatch):
    discovery = _discovery(utils_importer, monkeypatch)
    from utils.resourceDiscovery import resourceDiscovery as rd
    from utils.types import ComponentRole

    discovery.probe = MagicMock()
    monkeypatch.setattr(rd, "sleep", lambda *a: None)

    discovery.discoverComponent(role=ComponentRole.ACTOR)

    assert discovery.probe.call_count == 6


def test_discover_component_skips_own_addr(
    fake_env, utils_importer, monkeypatch
):
    discovery = _discovery(utils_importer, monkeypatch)
    from utils.resourceDiscovery import resourceDiscovery as rd
    from utils.types import ComponentRole

    discovery.basicComponent.addr = ("10.0.0.1", 1000)
    discovery.neighboursIP = ["10.0.0.1", "10.0.0.2"]
    discovery.probe = MagicMock()
    monkeypatch.setattr(rd, "sleep", lambda *a: None)

    discovery.discoverComponent(role=ComponentRole.MASTER)

    # self.addr (10.0.0.1, 1000) is skipped in the neighbour loop. port 1000:
    # local probe + probe of (10.0.0.2, 1000) = 2. port 1001: local probe +
    # both neighbour addrs = 3. total = 5.
    assert discovery.probe.call_count == 5


def test_discover_component_unknown_role_returns(
    fake_env, utils_importer, monkeypatch
):
    discovery = _discovery(utils_importer, monkeypatch)
    from utils.resourceDiscovery import resourceDiscovery as rd
    from utils.types import ComponentRole

    discovery.probe = MagicMock()
    monkeypatch.setattr(rd, "sleep", lambda *a: None)

    result = discovery.discoverComponent(role=ComponentRole.USER)

    assert result is None
    discovery.probe.assert_not_called()


def test_discover_masters_and_actors(fake_env, utils_importer, monkeypatch):
    discovery = _discovery(utils_importer, monkeypatch)
    from utils.types import ComponentRole

    discovery.discoverComponent = MagicMock()

    discovery.discoverMasters()
    discovery.discoverComponent.assert_called_once_with(
        role=ComponentRole.MASTER, sleepTime=1
    )

    discovery.discoverComponent.reset_mock()
    discovery.discoverActors()
    discovery.discoverComponent.assert_called_once_with(
        role=ComponentRole.ACTOR, sleepTime=1
    )


def test_discover_and_communicate_master(fake_env, utils_importer, monkeypatch):
    discovery = _discovery(utils_importer, monkeypatch)
    from utils.types import ComponentRole

    discovery.discoverComponent = MagicMock()
    discovery.discovered.masters.add(("10.0.0.6", 5000))

    discovery.discoverAndCommunicate(
        targetRole=ComponentRole.MASTER, isNotSetInArgs=True
    )

    discovery.basicComponent.debugLogger.info.assert_called_once()
    assert discovery.basicComponent.handleMessage == discovery.handleMessage
    discovery.discoverComponent.assert_called_once_with(
        role=ComponentRole.MASTER, block=True, showLog=True
    )
    assert discovery.basicComponent.master.addr == ("10.0.0.6", 5000)


def test_discover_and_communicate_unsupported_role(
    fake_env, utils_importer, monkeypatch
):
    discovery = _discovery(utils_importer, monkeypatch)
    from utils.resourceDiscovery import resourceDiscovery as rd
    from utils.types import ComponentRole

    discovery.discoverComponent = MagicMock()
    terminate_mock = MagicMock()
    monkeypatch.setattr(rd, "terminate", terminate_mock)

    discovery.discoverAndCommunicate(targetRole=ComponentRole.ACTOR)

    terminate_mock.assert_called_once()
    discovery.basicComponent.debugLogger.error.assert_called_once()


def test_probe_sends_message(fake_env, utils_importer, monkeypatch):
    discovery = _discovery(utils_importer, monkeypatch)
    from utils.types import ComponentRole
    from utils.types.message.subSubType import MessageSubSubType
    from utils.types.message.subType import MessageSubType
    from utils.types.message.type import MessageType

    discovery.probe(addr=("10.0.0.1", 1000), targetRole=ComponentRole.MASTER)

    sent = discovery.basicComponent.sendMessage.call_args
    assert sent.kwargs["messageType"] is MessageType.RESOURCE_DISCOVERY
    assert sent.kwargs["messageSubType"] is MessageSubType.PROBE
    assert sent.kwargs["messageSubSubType"] is MessageSubSubType.TRY
    assert sent.kwargs["data"] == {"targetRole": "Master"}
    assert sent.kwargs["destination"].addr == ("10.0.0.1", 1000)
    assert sent.kwargs["ignoreSocketError"] is True
    assert sent.kwargs["showFailure"] is False


def test_handle_message_probe_result(fake_env, utils_importer, monkeypatch):
    discovery = _discovery(utils_importer, monkeypatch)
    from utils.types.message.subSubType import MessageSubSubType
    from utils.types.message.subType import MessageSubType
    from utils.types.message.type import MessageType

    discovery.handleProbeResult = MagicMock()
    msg = _message(
        utils_importer,
        MessageType.RESOURCE_DISCOVERY,
        MessageSubType.PROBE,
        MessageSubSubType.RESULT,
    )
    discovery.handleMessage(msg)
    discovery.handleProbeResult.assert_called_once_with(message=msg)


def test_handle_message_ignores_other_types(
    fake_env, utils_importer, monkeypatch
):
    discovery = _discovery(utils_importer, monkeypatch)
    from utils.types.message.subType import MessageSubType
    from utils.types.message.type import MessageType

    discovery.handleProbeResult = MagicMock()
    msg = _message(utils_importer, MessageType.DATA, MessageSubType.DEFAULT)
    discovery.handleMessage(msg)
    discovery.handleProbeResult.assert_not_called()


def test_handle_probe_result_master_new(fake_env, utils_importer, monkeypatch):
    discovery = _discovery(utils_importer, monkeypatch)
    from utils.types import ComponentRole

    msg = MagicMock()
    msg.data = {"role": ComponentRole.MASTER.value}
    msg.source.addr = ("10.0.0.6", 5000)
    discovery.handleProbeResult(msg)
    assert discovery.masterDiscovered.is_set()
    assert ("10.0.0.6", 5000) in discovery.discovered.masters


def test_handle_probe_result_master_duplicate(
    fake_env, utils_importer, monkeypatch
):
    discovery = _discovery(utils_importer, monkeypatch)
    from utils.types import ComponentRole

    discovery.discovered.masters.add(("10.0.0.6", 5000))
    msg = MagicMock()
    msg.data = {"role": ComponentRole.MASTER.value}
    msg.source.addr = ("10.0.0.6", 5000)
    discovery.handleProbeResult(msg)
    assert len(discovery.discovered.masters) == 1


def test_handle_probe_result_actor_duplicate(
    fake_env, utils_importer, monkeypatch
):
    discovery = _discovery(utils_importer, monkeypatch)
    from utils.types import ComponentRole

    discovery.discovered.actors.add(("10.0.0.7", 5000))
    msg = MagicMock()
    msg.data = {"role": ComponentRole.ACTOR.value}
    msg.source.addr = ("10.0.0.7", 5000)
    discovery.handleProbeResult(msg)
    assert len(discovery.discovered.actors) == 1


def test_handle_probe_result_actor(fake_env, utils_importer, monkeypatch):
    discovery = _discovery(utils_importer, monkeypatch)
    from utils.types import ComponentRole

    msg = MagicMock()
    msg.data = {"role": ComponentRole.ACTOR.value}
    msg.source.addr = ("10.0.0.7", 5000)
    discovery.handleProbeResult(msg)
    assert discovery.actorDiscovered.is_set()
    assert ("10.0.0.7", 5000) in discovery.discovered.actors


def test_clear_discovered(fake_env, utils_importer, monkeypatch):
    discovery = _discovery(utils_importer, monkeypatch)
    discovery.discovered.masters.add(("10.0.0.1", 1000))
    discovery.discovered.actors.add(("10.0.0.2", 1000))
    discovery.clearDiscovered()
    assert discovery.discovered.masters == set()
    assert discovery.discovered.actors == set()


def test_generate_neighbours_ip_default_gateway(
    fake_env, utils_importer, monkeypatch
):
    discovery = _discovery(utils_importer, monkeypatch)
    discovery.netGateway = ""
    network = discovery.generateNeighboursIP()
    assert str(network) == "10.0.0.0/24"
    assert discovery.netGateway == "10.0.0.0"


def test_generate_neighbours_ip_custom_gateway(
    fake_env, utils_importer, monkeypatch
):
    utils_importer("actor")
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


def test_get_ip_address_success_and_failure(
    fake_env, utils_importer, monkeypatch
):
    utils_importer("actor")
    from utils.resourceDiscovery import resourceDiscovery as rd

    monkeypatch.setattr(rd.socket, "gethostbyname", lambda domain: "1.2.3.4")
    assert rd.ResourcesDiscovery.get_ip_address("example.com") == "1.2.3.4"

    def _raise_gaierror(domain):
        raise socket.gaierror("nope")

    monkeypatch.setattr(rd.socket, "gethostbyname", _raise_gaierror)
    assert rd.ResourcesDiscovery.get_ip_address("example.com") is None
