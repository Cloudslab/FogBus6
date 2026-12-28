"""taskExecutor resource discovery, resources profiler, traffic light task."""

from __future__ import annotations

import socket
from ipaddress import ip_network
from types import SimpleNamespace
from unittest.mock import Mock, patch


def _make_discovery(
    role="Actor",
    me_addr=("127.0.0.1", 5000),
    addr=("127.0.0.1", 5000),
    monkeypatch=None,
):
    from utils.types import Component, ComponentRole

    bc = SimpleNamespace()
    bc.addr = addr
    bc.me = Component(role=ComponentRole(role), addr=me_addr)
    bc.master = Component(role=ComponentRole.MASTER, addr=("10.0.0.1", 1000))
    bc.handleMessage = None
    bc.sent = []
    bc.debugLogger = SimpleNamespace(
        info=Mock(), error=Mock(), debug=Mock(), warning=Mock()
    )

    def send_message(**kwargs):
        bc.sent.append(kwargs)
        return Mock()

    bc.sendMessage = send_message

    if monkeypatch is not None:
        monkeypatch.setattr(socket, "gethostbyname", lambda d: "127.0.0.1")

    from utils.resourceDiscovery.resourceDiscovery import ResourcesDiscovery

    discovery = ResourcesDiscovery(basicComponent=bc)
    return discovery, bc


def _make_message(mtype, msubtype, msubsubtype, data, source_addr):
    from utils.connection.message.received import MessageReceived
    from utils.types import Component

    return MessageReceived(
        messageType=mtype,
        messageSubType=msubtype,
        messageSubSubType=msubsubtype,
        data=data,
        source=Component(addr=source_addr),
    )


# ---------------------------------------------------------------------------
# constructor / neighbours IP generation
# ---------------------------------------------------------------------------


def test_init_generates_neighbours_ip(fake_env, utils_importer, monkeypatch):
    utils_importer("taskExecutor")
    discovery, bc = _make_discovery(monkeypatch=monkeypatch)

    assert discovery.netGateway == "127.0.0.0"
    assert discovery.neighboursIP == ip_network("127.0.0.0/255.255.255.0")
    assert "127.0.0.1" in [str(ip) for ip in discovery.neighboursIP.hosts()]
    assert not discovery.masterDiscovered.is_set()
    assert not discovery.actorDiscovered.is_set()


def test_init_with_explicit_gateway(fake_env, utils_importer, monkeypatch):
    utils_importer("taskExecutor")
    from utils.resourceDiscovery.resourceDiscovery import ResourcesDiscovery

    bc = _make_discovery(monkeypatch=monkeypatch)[1]

    discovery = ResourcesDiscovery(
        basicComponent=bc, netGateway="192.168.1.0", subnetMask="255.255.255.0"
    )
    assert discovery.netGateway == "192.168.1.0"
    assert "192.168.1.7" in [str(ip) for ip in discovery.neighboursIP.hosts()]


def test_get_ip_address_resolves(fake_env, utils_importer, monkeypatch):
    utils_importer("taskExecutor")
    from utils.resourceDiscovery.resourceDiscovery import ResourcesDiscovery

    monkeypatch.setattr(socket, "gethostbyname", lambda d: "10.1.2.3")

    assert ResourcesDiscovery.get_ip_address("some.domain") == "10.1.2.3"


def test_get_ip_address_returns_none_on_gaierror(
    fake_env, utils_importer, monkeypatch
):
    utils_importer("taskExecutor")
    from utils.resourceDiscovery.resourceDiscovery import ResourcesDiscovery

    def raise_gaierror(domain):
        raise socket.gaierror("no such name")

    monkeypatch.setattr(socket, "gethostbyname", raise_gaierror)
    assert ResourcesDiscovery.get_ip_address("does.not.resolve") is None


# ---------------------------------------------------------------------------
# checkPorts / checkPortOfRole
# ---------------------------------------------------------------------------


def test_check_port_of_role_valid_port(fake_env, utils_importer):
    utils_importer("taskExecutor")
    from utils.config import ConfigMaster
    from utils.types import Component, ComponentRole

    discovery, bc = _make_discovery()
    comp = Component(role=ComponentRole.ACTOR, addr=("10.0.0.5", 1500))

    with patch("utils.resourceDiscovery.resourceDiscovery.terminate") as term:
        discovery.checkPortOfRole(comp, ConfigMaster.portRange)
        term.assert_not_called()


def test_check_port_of_role_out_of_range_terminates(fake_env, utils_importer):
    utils_importer("taskExecutor")
    from utils.config import ConfigMaster
    from utils.types import Component, ComponentRole

    discovery, bc = _make_discovery()
    comp = Component(role=ComponentRole.ACTOR, addr=("10.0.0.5", 5001))

    with patch("utils.resourceDiscovery.resourceDiscovery.terminate") as term:
        discovery.checkPortOfRole(comp, ConfigMaster.portRange)
        term.assert_called_once()
    bc.debugLogger.error.assert_called_once()


def test_check_ports_dispatches_by_role_actor(fake_env, utils_importer):
    utils_importer("taskExecutor")
    from utils.config import ConfigActor, ConfigMaster
    from utils.types import Component, ComponentRole

    discovery, bc = _make_discovery()
    bc.me = Component(role=ComponentRole.ACTOR, addr=("10.0.0.5", 5000))

    with patch.object(discovery, "checkPortOfRole") as cp:
        discovery.checkPorts()
        assert cp.call_count == 2
        assert cp.call_args_list[0].kwargs["component"] is bc.master
        assert (
            cp.call_args_list[0].kwargs["portRange"] == ConfigMaster.portRange
        )
        assert cp.call_args_list[1].kwargs["component"] is bc.me
        assert cp.call_args_list[1].kwargs["portRange"] == ConfigActor.portRange


def test_check_ports_dispatches_by_role_user(fake_env, utils_importer):
    utils_importer("taskExecutor")
    from utils.config import ConfigUser
    from utils.types import Component, ComponentRole

    discovery, bc = _make_discovery()
    bc.me = Component(role=ComponentRole.USER, addr=("10.0.0.5", 5000))

    with patch.object(discovery, "checkPortOfRole") as cp:
        discovery.checkPorts()
        assert cp.call_args_list[1].kwargs["portRange"] == ConfigUser.portRange


def test_check_ports_dispatches_by_role_task_executor(fake_env, utils_importer):
    utils_importer("taskExecutor")
    from utils.config import ConfigTaskExecutor
    from utils.types import Component, ComponentRole

    discovery, bc = _make_discovery()
    bc.me = Component(role=ComponentRole.TASK_EXECUTOR, addr=("10.0.0.5", 5000))

    with patch.object(discovery, "checkPortOfRole") as cp:
        discovery.checkPorts()
        assert (
            cp.call_args_list[1].kwargs["portRange"]
            == ConfigTaskExecutor.portRange
        )


# ---------------------------------------------------------------------------
# probe / handleMessage / handleProbeResult / clearDiscovered
# ---------------------------------------------------------------------------


def test_probe_sends_resource_discovery_try(fake_env, utils_importer):
    utils_importer("taskExecutor")
    from utils.types import (
        ComponentRole,
        MessageSubSubType,
        MessageSubType,
        MessageType,
    )

    discovery, bc = _make_discovery()

    discovery.probe(addr=("10.0.0.9", 1000), targetRole=ComponentRole.MASTER)

    sent = bc.sent[-1]
    assert sent["messageType"] == MessageType.RESOURCE_DISCOVERY
    assert sent["messageSubType"] == MessageSubType.PROBE
    assert sent["messageSubSubType"] == MessageSubSubType.TRY
    assert sent["data"] == {"targetRole": ComponentRole.MASTER.value}
    assert sent["destination"].addr == ("10.0.0.9", 1000)
    assert sent["ignoreSocketError"] is True
    assert sent["showFailure"] is False


def test_handle_message_routes_probe_result(fake_env, utils_importer):
    utils_importer("taskExecutor")
    from utils.types import MessageSubSubType, MessageSubType, MessageType

    discovery, bc = _make_discovery()
    discovery.handleProbeResult = Mock()

    msg = _make_message(
        MessageType.RESOURCE_DISCOVERY,
        MessageSubType.PROBE,
        MessageSubSubType.RESULT,
        {"role": "Master"},
        ("10.0.0.9", 1000),
    )
    discovery.handleMessage(msg)
    discovery.handleProbeResult.assert_called_once_with(message=msg)

    discovery.handleProbeResult.reset_mock()
    other = _make_message(
        MessageType.DATA,
        MessageSubType.INTERMEDIATE_DATA,
        None,
        {"intermediateData": 1},
        ("10.0.0.9", 1000),
    )
    discovery.handleMessage(other)
    discovery.handleProbeResult.assert_not_called()


def test_handle_probe_result_master(fake_env, utils_importer):
    utils_importer("taskExecutor")
    from utils.types import MessageSubSubType, MessageSubType, MessageType

    discovery, bc = _make_discovery()

    msg = _make_message(
        MessageType.RESOURCE_DISCOVERY,
        MessageSubType.PROBE,
        MessageSubSubType.RESULT,
        {"role": "Master"},
        ("10.0.0.9", 1000),
    )
    discovery.handleProbeResult(msg)
    assert discovery.masterDiscovered.is_set()
    assert ("10.0.0.9", 1000) in discovery.discovered.masters

    discovery.handleProbeResult(msg)
    assert len(discovery.discovered.masters) == 1


def test_handle_probe_result_actor(fake_env, utils_importer):
    utils_importer("taskExecutor")
    from utils.types import MessageSubSubType, MessageSubType, MessageType

    discovery, bc = _make_discovery()

    msg = _make_message(
        MessageType.RESOURCE_DISCOVERY,
        MessageSubType.PROBE,
        MessageSubSubType.RESULT,
        {"role": "Actor"},
        ("10.0.0.8", 5000),
    )
    discovery.handleProbeResult(msg)
    assert discovery.actorDiscovered.is_set()
    assert ("10.0.0.8", 5000) in discovery.discovered.actors

    discovery.handleProbeResult(msg)
    assert len(discovery.discovered.actors) == 1


def test_handle_probe_result_unknown_role(fake_env, utils_importer):
    utils_importer("taskExecutor")
    from utils.types import MessageSubSubType, MessageSubType, MessageType

    discovery, bc = _make_discovery()

    msg = _make_message(
        MessageType.RESOURCE_DISCOVERY,
        MessageSubType.PROBE,
        MessageSubSubType.RESULT,
        {"role": "User"},
        ("10.0.0.7", 2000),
    )
    discovery.handleProbeResult(msg)
    assert not discovery.masterDiscovered.is_set()
    assert not discovery.actorDiscovered.is_set()
    assert discovery.discovered.masters == set()
    assert discovery.discovered.actors == set()


def test_clear_discovered(fake_env, utils_importer):
    utils_importer("taskExecutor")
    discovery, bc = _make_discovery()
    discovery.discovered.masters.add(("10.0.0.1", 1000))
    discovery.discovered.actors.add(("10.0.0.8", 5000))

    discovery.clearDiscovered()
    assert discovery.discovered.masters == set()
    assert discovery.discovered.actors == set()


# ---------------------------------------------------------------------------
# discoverComponent
# ---------------------------------------------------------------------------


def test_discover_component_unsupported_role_returns(fake_env, utils_importer):
    utils_importer("taskExecutor")
    from utils.types import ComponentRole

    discovery, bc = _make_discovery()

    discovery.discoverComponent(role=ComponentRole.USER)
    assert bc.sent == []
    assert not discovery.masterDiscovered.is_set()
    assert not discovery.actorDiscovered.is_set()


def test_discover_component_discovers_actor(fake_env, utils_importer):
    utils_importer("taskExecutor")
    from utils.types import ComponentRole

    discovery, bc = _make_discovery()
    discovery.discovered.actors.portRange = (6000, 6001)

    def fake_probe(addr, targetRole):
        discovery.actorDiscovered.set()
        discovery.discovered.actors.add(("10.0.0.9", 6000))

    discovery.probe = fake_probe
    discovery.discoverComponent(role=ComponentRole.ACTOR, showLog=True)

    assert discovery.actorDiscovered.is_set()
    assert ("10.0.0.9", 6000) in discovery.discovered.actors
    bc.debugLogger.debug.assert_called_once()


def test_discover_component_regenerates_missing_neighbours(
    fake_env, utils_importer
):
    utils_importer("taskExecutor")
    from utils.types import ComponentRole

    discovery, bc = _make_discovery()
    discovery.neighboursIP = None
    discovery.discovered.masters.portRange = (7000, 7001)

    def fake_probe(addr, targetRole):
        discovery.masterDiscovered.set()
        discovery.discovered.masters.add(("10.0.0.9", 7000))

    discovery.probe = fake_probe
    discovery.discoverComponent(role=ComponentRole.MASTER, block=False)

    assert discovery.neighboursIP is not None
    assert discovery.masterDiscovered.is_set()


def test_discover_component_block_loop_terminates_on_discovered(
    fake_env, utils_importer
):
    utils_importer("taskExecutor")
    from utils.types import ComponentRole

    discovery, bc = _make_discovery()
    discovery.neighboursIP = ip_network("127.0.0.0/31")
    discovery.discovered.actors.portRange = (6000, 6001)
    bc.addr = ("127.0.0.1", 6000)

    def fake_probe(addr, targetRole):
        discovery.discovered.actors.add(addr)

    discovery.probe = fake_probe
    with patch("utils.resourceDiscovery.resourceDiscovery.sleep"):
        discovery.discoverComponent(
            role=ComponentRole.ACTOR, block=True, sleepTime=0
        )

    assert ("127.0.0.1", 6000) in discovery.discovered.actors


def test_discover_component_block_false_skips_already_discovered(
    fake_env, utils_importer
):
    utils_importer("taskExecutor")
    from utils.types import ComponentRole

    discovery, bc = _make_discovery()
    discovery.neighboursIP = ip_network("10.0.0.0/30")
    discovery.discovered.masters.portRange = (7000, 7001)
    bc.addr = ("10.0.0.9", 9999)

    def fake_probe(addr, targetRole):
        if addr == ("10.0.0.0", 7000):
            discovery.discovered.masters.add(("10.0.0.1", 7000))

    discovery.probe = fake_probe
    with patch("utils.resourceDiscovery.resourceDiscovery.sleep"):
        discovery.discoverComponent(
            role=ComponentRole.MASTER, block=False, sleepTime=0
        )

    # the master for 10.0.0.1 was discovered by a sibling probe -> no re-probe
    assert ("10.0.0.1", 7000) in discovery.discovered.masters


def test_discover_component_block_waits_until_discovered(
    fake_env, utils_importer
):
    utils_importer("taskExecutor")
    from utils.types import ComponentRole

    discovery, bc = _make_discovery()
    discovery.neighboursIP = ip_network("10.0.0.0/31")
    discovery.discovered.masters.portRange = (7000, 7001)
    bc.addr = ("10.0.0.9", 9999)

    # the for-loop probes nothing into the discovered set, so the blocking
    # `while` wait runs its sleep(1) at least once before the set is filled
    discovery.probe = lambda addr, targetRole: None
    sleep_calls = {"n": 0}

    def fake_sleep(secs):
        sleep_calls["n"] += 1
        if sleep_calls["n"] >= 3:
            discovery.discovered.masters.add(("10.0.0.5", 7000))

    with patch(
        "utils.resourceDiscovery.resourceDiscovery.sleep",
        side_effect=fake_sleep,
    ):
        discovery.discoverComponent(
            role=ComponentRole.MASTER, block=True, sleepTime=0
        )

    assert ("10.0.0.5", 7000) in discovery.discovered.masters
    assert sleep_calls["n"] >= 3


def test_discover_masters_and_actors_delegate(fake_env, utils_importer):
    utils_importer("taskExecutor")
    from utils.types import ComponentRole

    discovery, bc = _make_discovery()
    discovery.discoverComponent = Mock()

    discovery.discoverMasters()
    discovery.discoverComponent.assert_called_once_with(
        role=ComponentRole.MASTER, sleepTime=1
    )

    discovery.discoverComponent.reset_mock()
    discovery.discoverActors()
    discovery.discoverComponent.assert_called_once_with(
        role=ComponentRole.ACTOR, sleepTime=1
    )


# ---------------------------------------------------------------------------
# discoverAndCommunicate
# ---------------------------------------------------------------------------


def test_discover_and_communicate_master(fake_env, utils_importer):
    utils_importer("taskExecutor")
    from utils.types import ComponentRole

    discovery, bc = _make_discovery()
    discovery.discovered.masters.add(("10.0.0.9", 1000))
    discovery.discoverComponent = Mock()

    discovery.discoverAndCommunicate(
        targetRole=ComponentRole.MASTER, isNotSetInArgs=True
    )

    bc.debugLogger.info.assert_called_once()
    assert bc.handleMessage == discovery.handleMessage
    assert bc.master.role == ComponentRole.MASTER
    assert bc.master.addr == ("10.0.0.9", 1000)


def test_discover_and_communicate_unsupported_role_terminates(
    fake_env, utils_importer
):
    utils_importer("taskExecutor")
    from utils.types import ComponentRole

    discovery, bc = _make_discovery()
    discovery.discoverComponent = Mock()

    with patch("utils.resourceDiscovery.resourceDiscovery.terminate") as term:
        discovery.discoverAndCommunicate(targetRole=ComponentRole.USER)
        term.assert_called_once()
    bc.debugLogger.error.assert_called_once()


# ---------------------------------------------------------------------------
# ResourcesProfiler
# ---------------------------------------------------------------------------


def test_profile_resources_populates_fields(
    fake_env, utils_importer, monkeypatch
):
    utils_importer("taskExecutor")
    import utils.taskExecutor.profiler.resources as res_mod
    from utils.taskExecutor.profiler.resources import ResourcesProfiler

    monkeypatch.setattr(res_mod, "cpuCount", lambda logical=True: 8)
    monkeypatch.setattr(
        res_mod, "cpuFrequency", lambda: SimpleNamespace(current=3400.0)
    )
    monkeypatch.setattr(res_mod, "cpuPercent", lambda interval=0.5: 42.0)
    monkeypatch.setattr(
        res_mod,
        "virtualMemory",
        lambda: SimpleNamespace(used=8 * 1024**3, total=16 * 1024**3),
    )

    profiler = ResourcesProfiler(basicComponent=object())
    profiler.profileResources()

    assert profiler.resources.cpu.cores == 8
    assert profiler.resources.cpu.frequency == 3400.0
    assert profiler.resources.cpu.utilization == round(0.42, 3)
    assert profiler.resources.cpu.utilizationPeak == 1.0
    assert profiler.resources.memory.maximum == 16 * 1024**3
    assert profiler.resources.memory.utilization == round(0.5, 3)
    assert profiler.resources.memory.utilizationPeak == 1.0


def test_get_cpu_frequency_falls_back(fake_env, utils_importer, monkeypatch):
    utils_importer("taskExecutor")
    import utils.taskExecutor.profiler.resources as res_mod
    from utils.taskExecutor.profiler.resources import ResourcesProfiler

    monkeypatch.setattr(res_mod, "cpuFrequency", lambda: None)
    assert ResourcesProfiler.getCPUFrequency() == 2400.0


def test_profiler_getters(fake_env, utils_importer, monkeypatch):
    utils_importer("taskExecutor")
    import utils.taskExecutor.profiler.resources as res_mod
    from utils.taskExecutor.profiler.resources import ResourcesProfiler

    monkeypatch.setattr(res_mod, "cpuCount", lambda logical=True: 12)
    monkeypatch.setattr(res_mod, "cpuPercent", lambda interval=0.5: 37.0)
    monkeypatch.setattr(
        res_mod,
        "virtualMemory",
        lambda: SimpleNamespace(used=3 * 1024**3, total=12 * 1024**3),
    )

    assert ResourcesProfiler.getCPUCores() == 12
    assert ResourcesProfiler.getCPUUtilization() == round(0.37, 3)
    assert ResourcesProfiler.getMemoryUtilization() == round(0.25, 3)
    assert ResourcesProfiler.getMemoryMaximum() == 12 * 1024**3
    assert ResourcesProfiler.getCPUUtilizationPeak() == 1.0
    assert ResourcesProfiler.getMemoryUtilizationPeak() == 1.0


# ---------------------------------------------------------------------------
# TrafficLightStatus
# ---------------------------------------------------------------------------


def test_traffic_light_get_light_status(fake_env, utils_importer, monkeypatch):
    utils_importer("taskExecutor")
    import utils.taskExecutor.tasks.trafficLightStatus as tl_mod
    from utils.taskExecutor.tasks.trafficLightStatus import TrafficLightStatus

    fake_resp = SimpleNamespace(json=lambda: {"light": "green"})
    captured = {}

    def fake_get(url, **kwargs):
        captured["url"] = url
        return fake_resp

    monkeypatch.setattr(tl_mod.requests, "get", fake_get)

    assert TrafficLightStatus.get_light_status("10.0.0.9") == {"light": "green"}
    assert captured["url"] == "http://10.0.0.9:8000/light_status"


def test_traffic_light_exec(fake_env, utils_importer, monkeypatch):
    utils_importer("taskExecutor")
    import utils.taskExecutor.tasks.trafficLightStatus as tl_mod
    from utils.taskExecutor.tasks.trafficLightStatus import TrafficLightStatus

    fake_resp = SimpleNamespace(json=lambda: {"light": "red"})
    monkeypatch.setattr(tl_mod.requests, "get", lambda url, **k: fake_resp)
    times = iter([1.0, 2.0])
    monkeypatch.setattr(tl_mod, "time", lambda: next(times))

    out = TrafficLightStatus().exec(request_count=3)

    assert set(out["results"].keys()) == {
        "Junction 1",
        "Junction 2",
        "Junction 3",
        "Junction 4",
    }
    assert all(v == {"light": "red"} for v in out["results"].values())
    assert out["computation_time"] == 1000.0
