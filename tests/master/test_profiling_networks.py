"""Master profiling, network control, and their message handlers.

Targets (all under containers/master/sources/utils/master/):
- networkController/networks.py        Docker overlay-network lifecycle control.
- profiler/dataRate.py                 Throughput / latency profiling driver.
- messageHandler/profilingHandler.py   iperf3 / ping message routing.
- messageHandler/acknowledgementHandler.py  READY / WAITING acknowledgement
                                        handling.
- messageHandler/baseHandler.py        Dispatch wiring for the above.

iperf3 servers/clients, pythonping and docker are external boundaries; they
are mocked so the pure routing / bookkeeping logic runs headlessly.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _component(
    master_utils, role, addr, host_id, component_id=None, name_consistent=None
):
    from utils.types import Component, ComponentRole

    return Component(
        role=ComponentRole(role),
        addr=addr,
        hostID=host_id,
        componentID=component_id,
        nameConsistent=name_consistent,
    )


def _msg(master_utils, message_type, sub_type, sub_sub_type, data, source):
    from utils.connection.message import MessageReceived

    return MessageReceived(
        messageType=message_type,
        messageSubType=sub_type,
        messageSubSubType=sub_sub_type,
        data=data,
        source=source,
    )


def _make_basic_component(
    master_utils, host_id="host-master", addr=("10.0.0.5", 5000)
):
    from utils.types import Component, ComponentRole

    basic = SimpleNamespace(
        hostID=host_id,
        addr=addr,
        debugLogger=MagicMock(),
        sendMessage=MagicMock(),
        master=Component(role=ComponentRole.MASTER, addr=addr, hostID=host_id),
        me=None,
    )
    basic.me = basic.master
    return basic


# --------------------------------------------------------------------------
# networks.py
# --------------------------------------------------------------------------


class TestHashToBase24:
    def test_deterministic(self, master_utils):
        from utils.master.networkController.networks import hash_to_base24

        assert hash_to_base24("request-1") == hash_to_base24("request-1")
        assert hash_to_base24("request-1") != hash_to_base24("request-2")
        # result is a base-24 string over the expected alphabet
        assert set(hash_to_base24("abc")) <= set(
            "0123456789abcdefghijklmnopqrstuvwxyz"
        )


class TestNetwork:
    def test_constructor(self, master_utils):
        from utils.master.networkController.networks import (
            Network,
            NetworkStatus,
        )

        net = Network(
            id="n1", request="req", status=NetworkStatus.ACTIVE, name="nm"
        )
        assert net.id == "n1"
        assert net.request == "req"
        assert net.status is NetworkStatus.ACTIVE
        assert net.name == "nm"

    def test_network_status_enum(self, master_utils):
        from utils.master.networkController.networks import NetworkStatus

        assert NetworkStatus.ACTIVE.value == "ACTIVE"
        assert NetworkStatus.TO_REMOVE.value == "TO_REMOVE"


class TestNetworkController:
    def _make_controller(self, master_utils, docker_client=None):
        from utils.master.networkController.networks import NetworkController

        if docker_client is None:
            docker_client = MagicMock()
        return NetworkController(docker_client=docker_client)

    def test_init(self, master_utils):
        docker_client = MagicMock()
        controller = self._make_controller(master_utils, docker_client)
        assert controller.networks == {}
        assert controller.docker_client is docker_client

    def test_list_all_networks(self, master_utils):
        docker_client = MagicMock()
        docker_client.networks.list.return_value = ["net1", "net2"]
        controller = self._make_controller(master_utils, docker_client)
        assert controller.list_all_networks() == ["net1", "net2"]
        docker_client.networks.list.assert_called_once()

    def test_generate_network_name_corrects_illegal_chars(self, master_utils):
        from utils.master.networkController.networks import NetworkController

        # underscores and dots become dashes, leading/trailing dashes stripped
        name = NetworkController.generate_network_name("_my.net_")
        assert "_" not in name
        assert "." not in name
        assert not name.startswith("-")
        assert not name.endswith("-")

    def test_create_network_for_request_creates(self, master_utils):
        from utils.master.networkController.networks import NetworkStatus

        docker_client = MagicMock()
        docker_network = MagicMock()
        docker_network.id = "docker-id-1"
        docker_client.networks.create.return_value = docker_network
        controller = self._make_controller(master_utils, docker_client)

        net = controller.create_network_for_request("req-1")

        assert net.id == "docker-id-1"
        assert net.request == "req-1"
        assert net.status is NetworkStatus.ACTIVE
        assert net.name == controller.generate_network_name("req-1")
        assert controller.networks["req-1"] is net
        docker_client.networks.create.assert_called_once_with(
            driver="overlay", name=net.name, attachable=True
        )

    def test_create_network_for_request_falls_back_to_get(self, master_utils):
        docker_client = MagicMock()
        # create fails (e.g. already exists) -> fall back to get()
        docker_client.networks.create.side_effect = RuntimeError("exists")
        docker_network = MagicMock()
        docker_network.id = "docker-id-2"
        docker_client.networks.get.return_value = docker_network
        controller = self._make_controller(master_utils, docker_client)

        net = controller.create_network_for_request("req-2")

        assert net.id == "docker-id-2"
        # get() is called by delete_network (cleanup) and again by the
        # create-failure fallback
        docker_client.networks.get.assert_called_with(
            controller.generate_network_name("req-2")
        )
        assert docker_client.networks.get.call_count == 2

    def test_connect_container_to_network_success(self, master_utils):
        docker_client = MagicMock()
        network = MagicMock()
        container = MagicMock()
        docker_client.networks.get.return_value = network
        docker_client.containers.get.return_value = container
        controller = self._make_controller(master_utils, docker_client)

        controller.connect_container_to_network("c1", "net-a")

        docker_client.networks.get.assert_called_once_with("net-a")
        docker_client.containers.get.assert_called_once_with("c1")
        network.connect.assert_called_once_with(container)

    def test_connect_container_to_network_error_is_swallowed(
        self, master_utils
    ):
        docker_client = MagicMock()
        docker_client.networks.get.side_effect = RuntimeError("no such net")
        controller = self._make_controller(master_utils, docker_client)

        # must not raise even though docker lookup failed
        controller.connect_container_to_network("c1", "missing-net")

    def test_delete_network_removes_local_and_docker(self, master_utils):
        from utils.master.networkController.networks import (
            Network,
            NetworkStatus,
        )

        docker_client = MagicMock()
        docker_network = MagicMock()
        docker_client.networks.get.return_value = docker_network
        controller = self._make_controller(master_utils, docker_client)
        controller.networks["req-3"] = Network(
            id="x", request="req-3", status=NetworkStatus.ACTIVE, name="n3"
        )

        controller.delete_network("req-3")

        assert "req-3" not in controller.networks
        docker_client.networks.get.assert_called_once_with(
            controller.generate_network_name("req-3")
        )
        docker_network.remove.assert_called_once()

    def test_delete_network_missing_is_noop(self, master_utils):
        docker_client = MagicMock()
        docker_client.networks.get.side_effect = RuntimeError("missing")
        controller = self._make_controller(master_utils, docker_client)

        # request never tracked and docker lookup fails -> both guarded
        controller.delete_network("never-tracked")

    def test_init_swarm_manager_initializes(self, master_utils):
        docker_client = MagicMock()
        controller = self._make_controller(master_utils, docker_client)
        controller.docker_client.swarm.attrs = {"NodeID": "old"}
        controller.docker_client.swarm.init.return_value = None

        result = controller.init_swarm_manager(advertise_addr="10.0.0.1")

        controller.docker_client.swarm.init.assert_called_once_with(
            advertise_addr="10.0.0.1"
        )
        assert result == {"NodeID": "old"}

    def test_init_swarm_manager_skips_when_swarm_active(self, master_utils):
        docker_client = MagicMock()
        controller = self._make_controller(master_utils, docker_client)
        controller.docker_client.swarm.attrs = None

        result = controller.init_swarm_manager(advertise_addr="10.0.0.1")

        controller.docker_client.swarm.init.assert_not_called()
        assert result is None

    def test_get_worker_join_token(self, master_utils):
        docker_client = MagicMock()
        docker_client.swarm.attrs = {"JoinTokens": {"Worker": "SWMTKN-1"}}
        controller = self._make_controller(master_utils, docker_client)
        assert controller.get_worker_join_token() == "SWMTKN-1"


# --------------------------------------------------------------------------
# profiler/dataRate.py
# --------------------------------------------------------------------------


class _FakeRegisteredActors:
    """Minimal RegisteredActors stand-in exposing the interface dataRate
    uses."""

    def __init__(self, components):
        self._components = list(components)
        self._by_host = {c.hostID: c for c in self._components}

    def __len__(self):
        return len(self._components)

    def copyAll(self):
        return list(self._components)

    def __getitem__(self, host_id):
        return self._by_host[host_id]


def _make_data_rate_profiler(
    master_utils,
    host_id="host-master",
    min_actors=1,
    data_rate=None,
    latency=None,
):
    from utils.master.profiler.dataRate import DataRateProfiler

    basic = _make_basic_component(master_utils, host_id=host_id)
    system = SimpleNamespace(
        dataRate={} if data_rate is None else data_rate,
        latency={} if latency is None else latency,
    )
    logger = SimpleNamespace(systemPerformance=system)
    profiler = DataRateProfiler(
        basicComponent=basic, loggerManager=logger, minActors=min_actors
    )
    return basic, logger, profiler


class TestDataRateProfiler:
    def test_init(self, master_utils):
        _, _, profiler = _make_data_rate_profiler(master_utils)
        assert profiler.minHosts == 1
        assert profiler.registeredActors is None
        assert not profiler.dataRateTestEvent.is_set()
        assert not profiler.gotEnoughActors.is_set()

    def test_periodically_profile_without_actors(self, master_utils):
        _, _, profiler = _make_data_rate_profiler(master_utils)
        profiler.gotEnoughActors.set()
        profiler.registeredActors = None
        # returns after logging, no profiling attempted
        assert profiler.periodicallyProfileDataRate() is None
        profiler.basicComponent.debugLogger.debug.assert_called_with(
            "Profiling data rate ..."
        )

    def test_periodically_profile_is_skipped(self, master_utils):
        _, _, profiler = _make_data_rate_profiler(master_utils)
        profiler.gotEnoughActors.set()
        profiler.registeredActors = _FakeRegisteredActors([])
        assert profiler.periodicallyProfileDataRate() is None
        calls = [
            c[0][0]
            for c in profiler.basicComponent.debugLogger.debug.call_args_list
        ]
        assert "skipped" in calls[-1]

    def test_get_hosts_dedupes_actors(self, master_utils):
        _, _, profiler = _make_data_rate_profiler(master_utils)
        a1 = _component(master_utils, "Actor", ("10.0.0.1", 5000), "host-a1")
        a2 = _component(
            master_utils, "Actor", ("10.0.0.2", 5000), "host-master"
        )
        actors = _FakeRegisteredActors([a1, a2])
        hosts = profiler.getHosts(actors)
        # master host included once, actor hosts added, duplicates collapsed
        assert hosts == {"host-master", "host-a1"}

    def test_run_data_rate_test_same_host_is_noop(self, master_utils):
        _, _, profiler = _make_data_rate_profiler(master_utils)
        actors = _FakeRegisteredActors([])
        profiler.runDataRateTest(actors, "host-master", "host-master")
        profiler.basicComponent.sendMessage.assert_not_called()

    def test_run_data_rate_test_source_is_master(self, master_utils):
        _, _, profiler = _make_data_rate_profiler(master_utils)
        target = _component(
            master_utils, "Actor", ("10.0.0.1", 5000), "host-a1"
        )
        actors = _FakeRegisteredActors([target])

        profiler.runDataRateTest(actors, "host-master", "host-a1")

        profiler.basicComponent.sendMessage.assert_called_once()
        _, kwargs = profiler.basicComponent.sendMessage.call_args
        msg = kwargs["messageToSend"]
        assert msg.data["sourceHostID"] == "host-master"
        assert msg.data["sourceAddr"] == ("10.0.0.5", 5000)
        assert msg.destination is target

    def test_run_data_rate_test_target_is_master(self, master_utils):
        _, _, profiler = _make_data_rate_profiler(master_utils)
        source = _component(
            master_utils, "Actor", ("10.0.0.1", 5000), "host-a1"
        )
        actors = _FakeRegisteredActors([source])

        profiler.runDataRateTest(actors, "host-a1", "host-master")

        _, kwargs = profiler.basicComponent.sendMessage.call_args
        msg = kwargs["messageToSend"]
        assert msg.data["sourceHostID"] == "host-a1"
        assert msg.destination is profiler.basicComponent.me

    def test_run_data_rate_test_both_remote(self, master_utils):
        _, _, profiler = _make_data_rate_profiler(master_utils)
        source = _component(
            master_utils, "Actor", ("10.0.0.1", 5000), "host-a1"
        )
        target = _component(
            master_utils, "Actor", ("10.0.0.2", 5000), "host-a2"
        )
        actors = _FakeRegisteredActors([source, target])

        profiler.runDataRateTest(actors, "host-a1", "host-a2")

        _, kwargs = profiler.basicComponent.sendMessage.call_args
        msg = kwargs["messageToSend"]
        assert msg.data["sourceAddr"] == source.addr
        assert msg.destination is target

    def _arm_events(self, profiler, components):
        for s in components:
            for t in components:
                profiler.latencyTestEvents[s.hostID][t.hostID].set()
                profiler.dataRateTestEvents[s.hostID][t.hostID].set()

    def test_profile_data_rate_runs_all_pairs(self, master_utils, monkeypatch):
        import utils.master.profiler.dataRate as data_rate_mod

        monkeypatch.setattr(data_rate_mod, "sleep", lambda *a, **k: None)
        from utils.types import MessageSubSubType, MessageSubType, MessageType

        _, _, profiler = _make_data_rate_profiler(master_utils)
        a1 = _component(master_utils, "Actor", ("10.0.0.1", 5000), "host-a1")
        a2 = _component(master_utils, "Actor", ("10.0.0.2", 5000), "host-a2")
        actors = _FakeRegisteredActors([a1, a2])
        self._arm_events(profiler, [a1, a2, profiler.basicComponent.master])

        profiler.profileDataRate(actors)

        # all cross-pairs dispatched, same-host pairs skipped
        msgs = profiler.basicComponent.sendMessage.call_args_list
        sent = [kwargs["messageToSend"] for _, kwargs in msgs]
        assert len(sent) == 6
        for msg in sent:
            assert msg.type is MessageType.PROFILING
            assert msg.subType is MessageSubType.DATA_RATE_TEST
            assert msg.subSubType is MessageSubSubType.RECEIVE
        assert profiler.dataRateTestEvent.is_set()

    def test_profile_data_rate_skips_known_pairs(
        self, master_utils, monkeypatch
    ):
        import utils.master.profiler.dataRate as data_rate_mod

        monkeypatch.setattr(data_rate_mod, "sleep", lambda *a, **k: None)
        _, _, profiler = _make_data_rate_profiler(master_utils)
        a1 = _component(master_utils, "Actor", ("10.0.0.1", 5000), "host-a1")
        a2 = _component(master_utils, "Actor", ("10.0.0.2", 5000), "host-a2")
        actors = _FakeRegisteredActors([a1, a2])
        self._arm_events(profiler, [a1, a2, profiler.basicComponent.master])
        # pre-mark one pair as already profiled -> it must be skipped
        profiler.loggerManager.systemPerformance.dataRate = {
            "host-a1": {"host-a2": 123}
        }

        profiler.profileDataRate(actors)

        sent = profiler.basicComponent.sendMessage.call_args_list
        dispatched = {
            (
                kwargs["messageToSend"].data["sourceHostID"],
                kwargs["messageToSend"].destination.hostID,
            )
            for _, kwargs in sent
        }
        assert ("host-a1", "host-a2") not in dispatched


# --------------------------------------------------------------------------
# messageHandler/profilingHandler.py
# --------------------------------------------------------------------------


class _IperfServerStub:
    def __init__(self, *steps):
        self._steps = list(steps)
        self.bind_address = None
        self.port = None

    def run(self):
        step = self._steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


class _IperfClientStub:
    def __init__(self, *steps):
        self._steps = list(steps)
        self.bind_address = None
        self.server_hostname = None
        self.port = None
        self.duration = None

    def run(self):
        step = self._steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


def _patch_profiling_net(monkeypatch, server=None, client=None, latency=None):
    import utils.master.messageHandler.profilingHandler as prof_mod

    monkeypatch.setattr(prof_mod, "sleep", lambda *a, **k: None)
    if server is not None:
        monkeypatch.setattr(prof_mod, "NetProfServer", lambda: server)
    if client is not None:
        monkeypatch.setattr(prof_mod, "NetProfClient", lambda: client)
    if latency is not None:
        monkeypatch.setattr(prof_mod, "testLatency", lambda *a, **k: latency)
    return prof_mod


def _make_profiling_handler(master_utils):
    from utils.master.messageHandler.profilingHandler import ProfilingHandler

    basic = _make_basic_component(master_utils)
    logger = SimpleNamespace(
        systemPerformance=SimpleNamespace(dataRate={}, latency={})
    )
    from collections import defaultdict
    from threading import Event

    profiler = SimpleNamespace(
        loggerManager=logger,
        dataRateTestEvents=defaultdict(lambda: defaultdict(Event)),
        latencyTestEvents=defaultdict(lambda: defaultdict(Event)),
    )
    handler = ProfilingHandler(basicComponent=basic, profiler=profiler)
    return basic, profiler, handler


class TestProfilingHandler:
    def test_init(self, master_utils):
        _, _, handler = _make_profiling_handler(master_utils)
        assert handler.basicComponent.hostID == "host-master"

    def test_handle_data_rate_receive_dispatches_send(
        self, master_utils, monkeypatch
    ):
        from utils.types import MessageSubSubType, MessageSubType, MessageType

        server = _IperfServerStub(SimpleNamespace(json={}, received_bps=9876))
        _patch_profiling_net(monkeypatch, server=server)
        basic, _, handler = _make_profiling_handler(master_utils)
        source = _component(
            master_utils, "Actor", ("10.0.0.1", 5000), "host-a1"
        )
        msg = _msg(
            master_utils,
            MessageType.PROFILING,
            MessageSubType.DATA_RATE_TEST,
            MessageSubSubType.RECEIVE,
            {"sourceAddr": ("10.0.0.1", 5000), "sourceHostID": "host-a1"},
            source=source,
        )

        handler.handleDataRateReceive(msg)

        # the receive side echoes back a SEND request to the source host
        calls = basic.sendMessage.call_args_list
        send_kwargs = [kwargs for _, kwargs in calls]
        assert len(send_kwargs) == 2
        assert send_kwargs[0]["messageType"] is MessageType.PROFILING
        assert send_kwargs[0]["messageSubType"] is MessageSubType.DATA_RATE_TEST
        assert send_kwargs[0]["messageSubSubType"] is MessageSubSubType.SEND
        assert send_kwargs[0]["data"]["targetHostID"] == "host-master"
        assert send_kwargs[0]["destination"].hostID == "host-a1"
        # after the echo, the iperf server ran once and uploaded a RESULT
        result = send_kwargs[1]
        assert result["messageSubSubType"] is MessageSubSubType.RESULT
        assert result["data"]["dataRateResult"] == 9876
        assert result["data"]["sourceHostID"] == "host-a1"

    def test_handle_data_rate_send_sends_latency_result(
        self, master_utils, monkeypatch
    ):
        from utils.types import MessageSubSubType, MessageSubType, MessageType

        client = _IperfClientStub(SimpleNamespace(json={}))
        latency = SimpleNamespace(rtt_avg_ms=12.5)
        _patch_profiling_net(monkeypatch, client=client, latency=latency)
        basic, _, handler = _make_profiling_handler(master_utils)
        source = _component(
            master_utils, "Actor", ("10.0.0.1", 5000), "host-a1"
        )
        msg = _msg(
            master_utils,
            MessageType.PROFILING,
            MessageSubType.DATA_RATE_TEST,
            MessageSubSubType.SEND,
            {"targetHostID": "host-a1", "sourceHostID": "host-a1"},
            source=source,
        )

        handler.handleDataRateSend(msg)

        basic.sendMessage.assert_called_once()
        _, kwargs = basic.sendMessage.call_args
        assert kwargs["messageSubType"] is MessageSubType.LATENCY_TEST
        assert kwargs["messageSubSubType"] is MessageSubSubType.RESULT
        assert kwargs["data"]["latencyResult"] == 12.5
        assert kwargs["data"]["sourceHostID"] == "host-master"
        assert kwargs["data"]["targetHostID"] == "host-a1"

    def test_handle_data_rate_result_stores_and_sets_event(self, master_utils):
        from utils.types import MessageSubSubType, MessageSubType, MessageType

        basic, profiler, handler = _make_profiling_handler(master_utils)
        event = profiler.dataRateTestEvents["host-a1"]["host-a2"]
        source = _component(
            master_utils, "Actor", ("10.0.0.1", 5000), "host-a1"
        )
        msg = _msg(
            master_utils,
            MessageType.PROFILING,
            MessageSubType.DATA_RATE_TEST,
            MessageSubSubType.RESULT,
            {
                "sourceHostID": "host-a1",
                "targetHostID": "host-a2",
                "dataRateResult": 555,
            },
            source=source,
        )

        handler.handleDataRateResult(msg)

        assert (
            profiler.loggerManager.systemPerformance.dataRate["host-a1"][
                "host-a2"
            ]
            == 555
        )
        assert event.is_set()

    def test_handle_data_rate_result_new_source_creates_subdict(
        self, master_utils
    ):
        from utils.types import MessageSubSubType, MessageSubType, MessageType

        basic, profiler, handler = _make_profiling_handler(master_utils)
        source = _component(
            master_utils, "Actor", ("10.0.0.1", 5000), "host-a1"
        )
        msg = _msg(
            master_utils,
            MessageType.PROFILING,
            MessageSubType.DATA_RATE_TEST,
            MessageSubSubType.RESULT,
            {
                "sourceHostID": "host-a1",
                "targetHostID": "host-a2",
                "dataRateResult": 7,
            },
            source=source,
        )
        handler.handleDataRateResult(msg)
        # second result for a new source must not clobber the first
        source2 = _component(
            master_utils, "Actor", ("10.0.0.3", 5000), "host-a3"
        )
        msg2 = _msg(
            master_utils,
            MessageType.PROFILING,
            MessageSubType.DATA_RATE_TEST,
            MessageSubSubType.RESULT,
            {
                "sourceHostID": "host-a3",
                "targetHostID": "host-a2",
                "dataRateResult": 8,
            },
            source=source2,
        )
        handler.handleDataRateResult(msg2)
        d = profiler.loggerManager.systemPerformance.dataRate
        assert d["host-a1"]["host-a2"] == 7
        assert d["host-a3"]["host-a2"] == 8

    def test_handle_latency_result_stores_and_sets_event(self, master_utils):
        from utils.types import MessageSubSubType, MessageSubType, MessageType

        basic, profiler, handler = _make_profiling_handler(master_utils)
        event = profiler.latencyTestEvents["host-a1"]["host-a2"]
        source = _component(
            master_utils, "Actor", ("10.0.0.1", 5000), "host-a1"
        )
        msg = _msg(
            master_utils,
            MessageType.PROFILING,
            MessageSubType.LATENCY_TEST,
            MessageSubSubType.RESULT,
            {
                "sourceHostID": "host-a1",
                "targetHostID": "host-a2",
                "latencyResult": 3.3,
            },
            source=source,
        )

        handler.handleLatencyResult(msg)

        assert (
            profiler.loggerManager.systemPerformance.latency["host-a1"][
                "host-a2"
            ]
            == 3.3
        )
        assert event.is_set()

    def test_run_data_rate_receive_retries_on_error_then_succeeds(
        self, master_utils, monkeypatch
    ):
        ok = SimpleNamespace(json={}, received_bps=42)
        server = _IperfServerStub(SimpleNamespace(json={"error": "e"}), ok)
        _patch_profiling_net(monkeypatch, server=server)
        basic, _, handler = _make_profiling_handler(master_utils)
        handler.runDataRateReceive("host-a1")

        _, kwargs = basic.sendMessage.call_args
        assert kwargs["data"]["dataRateResult"] == 42

    def test_run_data_rate_receive_retries_on_exception(
        self, master_utils, monkeypatch
    ):
        ok = SimpleNamespace(json={}, received_bps=43)
        server = _IperfServerStub(AttributeError("no result"), ok)
        _patch_profiling_net(monkeypatch, server=server)
        basic, _, handler = _make_profiling_handler(master_utils)
        handler.runDataRateReceive("host-a1")

        _, kwargs = basic.sendMessage.call_args
        assert kwargs["data"]["dataRateResult"] == 43

    def test_run_data_rate_send_retries_on_error(
        self, master_utils, monkeypatch
    ):
        from utils.types import MessageSubSubType, MessageSubType, MessageType

        ok = SimpleNamespace(json={})
        client = _IperfClientStub(SimpleNamespace(json={"error": "busy"}), ok)
        latency = SimpleNamespace(rtt_avg_ms=1.0)
        _patch_profiling_net(monkeypatch, client=client, latency=latency)
        basic, _, handler = _make_profiling_handler(master_utils)
        source = _component(
            master_utils, "Actor", ("10.0.0.1", 5000), "host-a1"
        )
        msg = _msg(
            master_utils,
            MessageType.PROFILING,
            MessageSubType.DATA_RATE_TEST,
            MessageSubSubType.SEND,
            {"targetHostID": "host-a1"},
            source=source,
        )

        handler.runDataRateSend(msg)

        _, kwargs = basic.sendMessage.call_args
        assert kwargs["data"]["latencyResult"] == 1.0

    def test_run_data_rate_send_retries_on_oserror(
        self, master_utils, monkeypatch
    ):
        from utils.types import MessageSubSubType, MessageSubType, MessageType

        ok = SimpleNamespace(json={})
        client = _IperfClientStub(OSError("conn refused"), ok)
        latency = SimpleNamespace(rtt_avg_ms=2.0)
        _patch_profiling_net(monkeypatch, client=client, latency=latency)
        basic, _, handler = _make_profiling_handler(master_utils)
        source = _component(
            master_utils, "Actor", ("10.0.0.1", 5000), "host-a1"
        )
        msg = _msg(
            master_utils,
            MessageType.PROFILING,
            MessageSubType.DATA_RATE_TEST,
            MessageSubSubType.SEND,
            {"targetHostID": "host-a1"},
            source=source,
        )

        handler.runDataRateSend(msg)

        _, kwargs = basic.sendMessage.call_args
        assert kwargs["data"]["latencyResult"] == 2.0


# --------------------------------------------------------------------------
# messageHandler/acknowledgementHandler.py
# --------------------------------------------------------------------------


def _make_application(master_utils, task_names):
    from utils.master.application.base import Application

    tasks = {name: MagicMock() for name in task_names}
    return Application(name="App", tasksWithDependency=tasks, entryTasks=[])


def _make_user_and_executors(master_utils, task_names):
    from utils.master.registry.roles.taskExecutor import TaskExecutor
    from utils.master.registry.roles.user import User
    from utils.master.registry.types.taskLabeled import TaskLabeled

    app = _make_application(master_utils, task_names)
    user = User(
        application=app,
        componentID="u1",
        hostID="host-u",
        addr=("10.0.0.9", 6000),
    )
    executors = []
    for i, task_name in enumerate(app.taskNameList):
        te = TaskExecutor(
            actorID="a1",
            userID=user.componentID,
            task=TaskLabeled(name=task_name, token=f"tok{i}"),
            addr=(f"10.0.0.{i + 1}", 7000 + i),
            hostID="host-a",
            componentID=f"te{i}",
            nameConsistent=f"TaskExecutor_{i}",
        )
        executors.append(te)
    return user, executors


class TestAcknowledgementHandler:
    def _make_handler(self, master_utils, registered_manager=None):
        from utils.master.messageHandler.acknowledgementHandler import (
            AcknowledgementHandler,
        )

        basic = SimpleNamespace(
            debugLogger=MagicMock(), sendMessage=MagicMock()
        )
        if registered_manager is None:
            registered_manager = SimpleNamespace()
        handler = AcknowledgementHandler(
            registry=SimpleNamespace(
                registeredManager=registered_manager,
                # A poll from a parked executor is also the reuse delivery
                # channel; the stub records that the handler consulted it.
                deliverReuse=MagicMock(return_value=False),
            ),
            basicComponent=basic,
        )
        return basic, handler

    def test_handle_ready_non_task_executor_terminates(self, master_utils):
        from utils.master.registry.registered import RegisteredManager
        from utils.types import MessageType

        basic, handler = self._make_handler(master_utils, RegisteredManager())
        source = _component(
            master_utils, "User", ("10.0.0.9", 6000), "host-u", "u1"
        )
        msg = _msg(master_utils, None, None, None, {}, source=source)

        result = handler.handleReady(msg)

        assert result is not None
        assert result.type is MessageType.TERMINATION
        assert result.destination is source
        basic.sendMessage.assert_not_called()

    def test_handle_ready_unknown_name_consistent_returns_none(
        self, master_utils
    ):
        from utils.master.registry.registered import RegisteredManager

        basic, handler = self._make_handler(master_utils, RegisteredManager())
        source = _component(
            master_utils,
            "TaskExecutor",
            ("10.0.0.1", 7000),
            "host-a",
            "te-ghost",
            name_consistent="TaskExecutor_ghost",
        )
        msg = _msg(master_utils, None, None, None, {}, source=source)

        assert handler.handleReady(msg) is None
        basic.sendMessage.assert_not_called()

    def test_handle_ready_missing_user_coolsoff_and_waits(self, master_utils):
        from utils.master.registry.registered import RegisteredManager
        from utils.types import MessageSubType

        user, executors = _make_user_and_executors(master_utils, ["task1"])
        te = executors[0]
        rm = RegisteredManager()
        rm.taskExecutors[te.componentID] = te
        basic, handler = self._make_handler(master_utils, rm)
        msg = _msg(master_utils, None, None, None, {}, source=te)

        result = handler.handleReady(msg)

        assert te.ready.is_set()
        # executor was put in cool-off and a WAIT message was sent back
        assert te.waiting is True
        assert result is None
        basic.sendMessage.assert_called_once()
        _, kwargs = basic.sendMessage.call_args
        sent = kwargs["messageToSend"]
        assert sent.subType is MessageSubType.WAIT
        assert sent.destination is te

    def test_handle_ready_partial_tasks_releases_without_send(
        self, master_utils
    ):
        from utils.master.registry.registered import RegisteredManager

        user, executors = _make_user_and_executors(
            master_utils, ["task1", "task2"]
        )
        te1 = executors[0]
        rm = RegisteredManager()
        rm.users[user.componentID] = user
        rm.taskExecutors[te1.componentID] = te1
        basic, handler = self._make_handler(master_utils, rm)
        msg = _msg(master_utils, None, None, None, {}, source=te1)

        handler.handleReady(msg)

        assert te1.ready.is_set()
        assert len(user.taskNameToExecutor) == 1
        assert user.isReady is False
        basic.sendMessage.assert_not_called()

    def test_handle_ready_all_tasks_sends_service_ready(self, master_utils):
        from utils.master.registry.registered import RegisteredManager
        from utils.types import MessageSubType, MessageType

        user, executors = _make_user_and_executors(
            master_utils, ["task1", "task2"]
        )
        rm = RegisteredManager()
        rm.users[user.componentID] = user
        for te in executors:
            rm.taskExecutors[te.componentID] = te
        basic, handler = self._make_handler(master_utils, rm)

        for te in executors:
            msg = _msg(master_utils, None, None, None, {}, source=te)
            handler.handleReady(msg)

        assert user.isReady is True
        basic.sendMessage.assert_called_once()
        _, kwargs = basic.sendMessage.call_args
        assert kwargs["messageType"] is MessageType.ACKNOWLEDGEMENT
        assert kwargs["messageSubType"] is MessageSubType.SERVICE_READY
        assert kwargs["destination"] is user

    def test_handle_ready_peer_not_ready_releases_without_send(
        self, master_utils
    ):
        from utils.master.registry.registered import RegisteredManager

        user, executors = _make_user_and_executors(
            master_utils, ["task1", "task2"]
        )
        te0, te1 = executors
        # pre-fill the first executor mapping but leave te0 NOT ready
        user.taskNameToExecutor[te0.task.nameLabeled] = te0
        rm = RegisteredManager()
        rm.users[user.componentID] = user
        for te in executors:
            rm.taskExecutors[te.componentID] = te
        basic, handler = self._make_handler(master_utils, rm)

        msg = _msg(master_utils, None, None, None, {}, source=te1)
        handler.handleReady(msg)

        assert te1.ready.is_set()
        assert user.isReady is False
        basic.sendMessage.assert_not_called()

    def test_handle_ready_already_ready_user_does_not_resend(
        self, master_utils
    ):
        from utils.master.registry.registered import RegisteredManager

        user, executors = _make_user_and_executors(master_utils, ["task1"])
        te0 = executors[0]
        rm = RegisteredManager()
        rm.users[user.componentID] = user
        rm.taskExecutors[te0.componentID] = te0
        basic, handler = self._make_handler(master_utils, rm)

        msg = _msg(master_utils, None, None, None, {}, source=te0)
        handler.handleReady(msg)
        handler.handleReady(msg)

        assert user.isReady is True
        assert basic.sendMessage.call_count == 1

    def test_handle_task_executor_waiting_unknown_component(self, master_utils):
        from utils.master.registry.registered import RegisteredManager

        basic, handler = self._make_handler(master_utils, RegisteredManager())
        source = _component(
            master_utils,
            "TaskExecutor",
            ("10.0.0.1", 7000),
            "host-a",
            "te-ghost",
        )
        msg = _msg(master_utils, None, None, None, {}, source=source)

        assert handler.handleTaskExecutorWaiting(msg) is None
        basic.sendMessage.assert_not_called()

    def test_handle_task_executor_waiting_unknown_actor(self, master_utils):
        from utils.master.registry.registered import RegisteredManager

        user, executors = _make_user_and_executors(master_utils, ["task1"])
        te0 = executors[0]
        rm = RegisteredManager()
        rm.users[user.componentID] = user
        rm.taskExecutors[te0.componentID] = te0
        basic, handler = self._make_handler(master_utils, rm)
        msg = _msg(master_utils, None, None, None, {}, source=te0)

        assert handler.handleTaskExecutorWaiting(msg) is None
        # actor "a1" is not registered, so nothing is cooled off
        assert rm.coolTaskExecutors == {}

    def test_handle_task_executor_waiting_coolsoff_adds_executor(
        self, master_utils
    ):
        from utils.master.registry.registered import RegisteredManager
        from utils.master.registry.roles.actor import Actor

        user, executors = _make_user_and_executors(
            master_utils, ["task1", "task2"]
        )
        te0 = executors[0]
        rm = RegisteredManager()
        rm.users[user.componentID] = user
        actor = Actor(
            addr=("10.0.0.3", 6000), hostID="host-a", componentID="a1"
        )
        rm.actors[actor.componentID] = actor
        rm.taskExecutors[te0.componentID] = te0
        # The master parks an executor by sending WAIT, which sets this flag;
        # a poll without it is a late message from an already-reused executor.
        te0.waiting = True
        basic, handler = self._make_handler(master_utils, rm)
        msg = _msg(master_utils, None, None, None, {}, source=te0)

        handler.handleTaskExecutorWaiting(msg)

        cooled = rm.coolTaskExecutors["host-a"]["task1"]
        assert te0 in cooled


# --------------------------------------------------------------------------
# messageHandler/baseHandler.py dispatch wiring
# --------------------------------------------------------------------------


def _make_master_handler(master_utils):
    from utils.master.messageHandler.baseHandler import MasterMessageHandler

    basic_component = MagicMock()
    basic_component.hostID = "host-master"
    basic_component.addr = ("10.0.0.5", 5000)
    basic_component.debugLogger = MagicMock()
    registry = MagicMock()
    logger_manager = MagicMock()
    handler = MasterMessageHandler(
        basicComponent=basic_component,
        registry=registry,
        loggerManager=logger_manager,
        profiler=MagicMock(),
        resourcesDiscovery=MagicMock(),
    )
    return basic_component, registry, logger_manager, handler


class TestMasterMessageHandlerDispatch:
    def test_dispatch_profiling_receive(self, master_utils, monkeypatch):
        from utils.types import MessageSubSubType, MessageSubType, MessageType

        server = _IperfServerStub(SimpleNamespace(json={}, received_bps=111))
        _patch_profiling_net(monkeypatch, server=server)
        basic, registry, _, handler = _make_master_handler(master_utils)
        source = _component(
            master_utils, "Actor", ("10.0.0.1", 5000), "host-a1"
        )
        msg = _msg(
            master_utils,
            MessageType.PROFILING,
            MessageSubType.DATA_RATE_TEST,
            MessageSubSubType.RECEIVE,
            {"sourceAddr": ("10.0.0.1", 5000), "sourceHostID": "host-a1"},
            source=source,
        )

        handler.handleMessage(msg)

        # RECEIVE produced both the SEND echo and the RESULT upload
        assert basic.sendMessage.call_count >= 2

    def test_dispatch_profiling_send(self, master_utils, monkeypatch):
        from utils.types import MessageSubSubType, MessageSubType, MessageType

        client = _IperfClientStub(SimpleNamespace(json={}))
        latency = SimpleNamespace(rtt_avg_ms=4.0)
        _patch_profiling_net(monkeypatch, client=client, latency=latency)
        basic, registry, _, handler = _make_master_handler(master_utils)
        source = _component(
            master_utils, "Actor", ("10.0.0.1", 5000), "host-a1"
        )
        msg = _msg(
            master_utils,
            MessageType.PROFILING,
            MessageSubType.DATA_RATE_TEST,
            MessageSubSubType.SEND,
            {"targetHostID": "host-a1", "sourceHostID": "host-a1"},
            source=source,
        )

        handler.handleMessage(msg)

        basic.sendMessage.assert_called_once()

    def test_dispatch_profiling_result(self, master_utils):
        from utils.types import MessageSubSubType, MessageSubType, MessageType

        basic, registry, _, handler = _make_master_handler(master_utils)
        source = _component(
            master_utils, "Actor", ("10.0.0.1", 5000), "host-a1"
        )
        msg = _msg(
            master_utils,
            MessageType.PROFILING,
            MessageSubType.DATA_RATE_TEST,
            MessageSubSubType.RESULT,
            {
                "sourceHostID": "host-a1",
                "targetHostID": "host-a2",
                "dataRateResult": 9,
            },
            source=source,
        )

        # must not raise through the full dispatch path
        handler.handleMessage(msg)

    def test_dispatch_profiling_latency_result(self, master_utils):
        from utils.types import MessageSubSubType, MessageSubType, MessageType

        basic, registry, _, handler = _make_master_handler(master_utils)
        source = _component(
            master_utils, "Actor", ("10.0.0.1", 5000), "host-a1"
        )
        msg = _msg(
            master_utils,
            MessageType.PROFILING,
            MessageSubType.LATENCY_TEST,
            MessageSubSubType.RESULT,
            {
                "sourceHostID": "host-a1",
                "targetHostID": "host-a2",
                "latencyResult": 2.0,
            },
            source=source,
        )

        handler.handleMessage(msg)

    def test_dispatch_acknowledgement_ready_sends_termination(
        self, master_utils
    ):
        from utils.types import MessageSubType, MessageType

        basic, registry, _, handler = _make_master_handler(master_utils)
        source = _component(
            master_utils, "User", ("10.0.0.9", 6000), "host-u", "u1"
        )
        msg = _msg(
            master_utils,
            MessageType.ACKNOWLEDGEMENT,
            MessageSubType.READY,
            None,
            {},
            source=source,
        )

        handler.handleMessage(msg)

        basic.sendMessage.assert_called_once()
        _, kwargs = basic.sendMessage.call_args
        sent = kwargs["messageToSend"]
        assert sent.type is MessageType.TERMINATION
        assert sent.destination is source

    def test_dispatch_acknowledgement_waiting_unknown(self, master_utils):
        from utils.types import MessageSubType, MessageType

        basic, registry, _, handler = _make_master_handler(master_utils)
        source = _component(
            master_utils,
            "TaskExecutor",
            ("10.0.0.1", 7000),
            "host-a",
            "te-ghost",
        )
        msg = _msg(
            master_utils,
            MessageType.ACKNOWLEDGEMENT,
            MessageSubType.WAITING,
            None,
            {},
            source=source,
        )

        handler.handleMessage(msg)

        basic.sendMessage.assert_not_called()

    def test_dispatch_acknowledgement_unmatched_subtype_returns_none(
        self, master_utils
    ):
        from utils.types import MessageSubType, MessageType

        basic, registry, _, handler = _make_master_handler(master_utils)
        source = _component(
            master_utils, "User", ("10.0.0.9", 6000), "host-u", "u1"
        )
        msg = _msg(
            master_utils,
            MessageType.ACKNOWLEDGEMENT,
            MessageSubType.NONE,
            None,
            {},
            source=source,
        )

        handler.handleMessage(msg)

        basic.sendMessage.assert_not_called()

    def test_dispatch_profiling_unmatched_subtype_returns_none(
        self, master_utils
    ):
        from utils.types import MessageSubType, MessageType

        basic, registry, _, handler = _make_master_handler(master_utils)
        source = _component(
            master_utils, "Actor", ("10.0.0.1", 5000), "host-a1"
        )
        msg = _msg(
            master_utils,
            MessageType.PROFILING,
            MessageSubType.NONE,
            None,
            {},
            source=source,
        )

        handler.handleMessage(msg)

        basic.sendMessage.assert_not_called()

    def test_dispatch_termination_unmatched_subtype_returns_none(
        self, master_utils
    ):
        from utils.types import MessageSubType, MessageType

        basic, registry, _, handler = _make_master_handler(master_utils)
        source = _component(
            master_utils, "Actor", ("10.0.0.1", 5000), "host-a1"
        )
        msg = _msg(
            master_utils,
            MessageType.TERMINATION,
            MessageSubType.NONE,
            None,
            {},
            source=source,
        )

        handler.handleMessage(msg)

        basic.sendMessage.assert_not_called()

    def test_dispatch_log_all_resources_profiles(self, master_utils):
        from utils.types import MessageSubType, MessageType

        basic, registry, logger_manager, handler = _make_master_handler(
            master_utils
        )
        source = _component(
            master_utils, "Actor", ("10.0.0.1", 5000), "host-a1"
        )
        msg = _msg(
            master_utils,
            MessageType.LOG,
            MessageSubType.ALL_RESOURCES_PROFILES,
            None,
            {"profiles": {"cpu": 0.5}},
            source=source,
        )

        handler.handleMessage(msg)

        logger_manager.mergeImages.assert_called_once()

    def test_dispatch_log_unmatched_subtype_returns_none(self, master_utils):
        from utils.types import MessageSubType, MessageType

        basic, registry, logger_manager, handler = _make_master_handler(
            master_utils
        )
        source = _component(
            master_utils, "Actor", ("10.0.0.1", 5000), "host-a1"
        )
        msg = _msg(
            master_utils,
            MessageType.LOG,
            MessageSubType.NONE,
            None,
            {},
            source=source,
        )

        handler.handleMessage(msg)

        logger_manager.mergeImages.assert_not_called()
        basic.sendMessage.assert_not_called()

    def test_dispatch_data_sensory_unknown_user(self, master_utils):
        from utils.types import MessageSubType, MessageType

        basic, registry, _, handler = _make_master_handler(master_utils)
        source = _component(
            master_utils, "Actor", ("10.0.0.1", 5000), "host-a1"
        )
        msg = _msg(
            master_utils,
            MessageType.DATA,
            MessageSubType.SENSORY_DATA,
            None,
            {"userID": "u-ghost", "sensoryData": [1]},
            source=source,
        )

        handler.handleMessage(msg)

        # unknown user -> no routing, no outgoing message
        basic.sendMessage.assert_not_called()

    def test_dispatch_data_final_result_unknown_executor(self, master_utils):
        from utils.types import MessageSubType, MessageType

        basic, registry, _, handler = _make_master_handler(master_utils)
        source = _component(
            master_utils,
            "TaskExecutor",
            ("10.0.0.1", 7000),
            "host-a",
            "te-ghost",
        )
        msg = _msg(
            master_utils,
            MessageType.DATA,
            MessageSubType.FINAL_RESULT,
            None,
            {"result": 1},
            source=source,
        )

        handler.handleMessage(msg)

        basic.sendMessage.assert_not_called()

    def test_dispatch_data_unmatched_subtype_returns_none(self, master_utils):
        from utils.types import MessageSubType, MessageType

        basic, registry, _, handler = _make_master_handler(master_utils)
        source = _component(
            master_utils, "Actor", ("10.0.0.1", 5000), "host-a1"
        )
        msg = _msg(
            master_utils,
            MessageType.DATA,
            MessageSubType.NONE,
            None,
            {},
            source=source,
        )

        handler.handleMessage(msg)

        basic.sendMessage.assert_not_called()

    def test_dispatch_experimental_actors_count(self, master_utils):
        from utils.types import MessageSubType, MessageType

        basic, registry, _, handler = _make_master_handler(master_utils)
        source = _component(
            master_utils, "User", ("10.0.0.9", 6000), "host-u", "u1"
        )
        msg = _msg(
            master_utils,
            MessageType.EXPERIMENTAL,
            MessageSubType.ACTORS_COUNT,
            None,
            {},
            source=source,
        )

        handler.handleMessage(msg)

        # ActorsCount handler returns a response which the dispatcher sends
        basic.sendMessage.assert_called_once()
        _, kwargs = basic.sendMessage.call_args
        assert kwargs["messageToSend"].destination is source

    def test_dispatch_experimental_unmatched_subtype_returns_none(
        self, master_utils
    ):
        from utils.types import MessageSubType, MessageType

        basic, registry, _, handler = _make_master_handler(master_utils)
        source = _component(
            master_utils, "Actor", ("10.0.0.1", 5000), "host-a1"
        )
        msg = _msg(
            master_utils,
            MessageType.EXPERIMENTAL,
            MessageSubType.NONE,
            None,
            {},
            source=source,
        )

        handler.handleMessage(msg)

        basic.sendMessage.assert_not_called()

    def test_dispatch_placement_lookup_unknown_token(self, master_utils):
        from utils.types import MessageSubType, MessageType

        basic, registry, _, handler = _make_master_handler(master_utils)
        source = _component(
            master_utils, "User", ("10.0.0.9", 6000), "host-u", "u1"
        )
        msg = _msg(
            master_utils,
            MessageType.PLACEMENT,
            MessageSubType.LOOKUP,
            None,
            {"taskToken": "tok-ghost"},
            source=source,
        )

        handler.handleMessage(msg)

        basic.sendMessage.assert_not_called()

    def test_dispatch_placement_unmatched_subtype_returns_none(
        self, master_utils
    ):
        from utils.types import MessageSubType, MessageType

        basic, registry, _, handler = _make_master_handler(master_utils)
        source = _component(
            master_utils, "User", ("10.0.0.9", 6000), "host-u", "u1"
        )
        msg = _msg(
            master_utils,
            MessageType.PLACEMENT,
            MessageSubType.NONE,
            None,
            {},
            source=source,
        )

        handler.handleMessage(msg)

        basic.sendMessage.assert_not_called()

    def test_dispatch_registration_register(self, master_utils):
        from utils.types import MessageSubType, MessageType

        basic, registry, _, handler = _make_master_handler(master_utils)
        source = _component(
            master_utils, "User", ("10.0.0.9", 6000), "host-u", "u1"
        )
        msg = _msg(
            master_utils,
            MessageType.REGISTRATION,
            MessageSubType.REGISTER,
            None,
            {},
            source=source,
        )

        # registry.registerClient is mocked -> returns a sentinel message
        registry.registerClient.return_value = object()
        handler.handleMessage(msg)

        registry.registerClient.assert_called_once()
        basic.sendMessage.assert_called_once()

    def test_dispatch_registration_unmatched_subtype_returns_none(
        self, master_utils
    ):
        from utils.types import MessageSubType, MessageType

        basic, registry, _, handler = _make_master_handler(master_utils)
        source = _component(
            master_utils, "User", ("10.0.0.9", 6000), "host-u", "u1"
        )
        msg = _msg(
            master_utils,
            MessageType.REGISTRATION,
            MessageSubType.NONE,
            None,
            {},
            source=source,
        )

        handler.handleMessage(msg)

        basic.sendMessage.assert_not_called()

    def test_dispatch_resources_discovery_request_actors_info(
        self, master_utils
    ):
        from utils.types import MessageSubType, MessageType

        basic, registry, _, handler = _make_master_handler(master_utils)
        source = _component(
            master_utils, "Actor", ("10.0.0.1", 5000), "host-a1"
        )
        msg = _msg(
            master_utils,
            MessageType.RESOURCE_DISCOVERY,
            MessageSubType.REQUEST_ACTORS_INFO,
            None,
            {},
            source=source,
        )

        handler.handleMessage(msg)

        basic.sendMessage.assert_not_called()

    def test_dispatch_resources_discovery_actors_info(self, master_utils):
        from utils.types import MessageSubType, MessageType

        basic, registry, _, handler = _make_master_handler(master_utils)
        source = _component(
            master_utils, "Actor", ("10.0.0.1", 5000), "host-a1"
        )
        msg = _msg(
            master_utils,
            MessageType.RESOURCE_DISCOVERY,
            MessageSubType.ACTORS_INFO,
            None,
            {"actorsAddrResult": [("10.0.0.1", 5000)]},
            source=source,
        )

        handler.handleMessage(msg)

        handler.resourcesDiscovery.advertiseMeToActors.assert_called_once()

    def test_dispatch_resources_discovery_unmatched_subtype_falls_back(
        self, master_utils
    ):
        from utils.types import MessageSubType, MessageType

        basic, registry, _, handler = _make_master_handler(master_utils)
        source = _component(
            master_utils, "Actor", ("10.0.0.1", 5000), "host-a1"
        )
        msg = _msg(
            master_utils,
            MessageType.RESOURCE_DISCOVERY,
            MessageSubType.NONE,
            None,
            {},
            source=source,
        )

        handler.handleMessage(msg)

        handler.resourcesDiscovery.handleMessage.assert_called_once()

    def test_dispatch_scaling_get_profiles(self, master_utils):
        from utils.types import MessageSubType, MessageType

        basic, registry, _, handler = _make_master_handler(master_utils)
        source = _component(
            master_utils, "Actor", ("10.0.0.1", 5000), "host-a1"
        )
        msg = _msg(
            master_utils,
            MessageType.SCALING,
            MessageSubType.GET_PROFILES,
            None,
            {},
            source=source,
        )

        handler.handleMessage(msg)

        # get-profiles replies with PROFILES_INFO containing the profiler dump
        basic.sendMessage.assert_called_once()
        _, kwargs = basic.sendMessage.call_args
        assert kwargs["messageSubType"] is MessageSubType.PROFILES_INFO

    def test_dispatch_scaling_profiles_info(self, master_utils):
        from utils.types import MessageSubType, MessageType

        basic, registry, _, handler = _make_master_handler(master_utils)
        source = _component(
            master_utils, "Actor", ("10.0.0.1", 5000), "host-a1"
        )
        msg = _msg(
            master_utils,
            MessageType.SCALING,
            MessageSubType.PROFILES_INFO,
            None,
            {"allProfiles": {"cpu": 1}},
            source=source,
        )

        handler.handleMessage(msg)

        handler.profiler.loggerManager.fromDict.assert_called_once()

    def test_dispatch_scaling_unmatched_subtype_returns_none(
        self, master_utils
    ):
        from utils.types import MessageSubType, MessageType

        basic, registry, _, handler = _make_master_handler(master_utils)
        source = _component(
            master_utils, "Actor", ("10.0.0.1", 5000), "host-a1"
        )
        msg = _msg(
            master_utils,
            MessageType.SCALING,
            MessageSubType.NONE,
            None,
            {},
            source=source,
        )

        handler.handleMessage(msg)

        basic.sendMessage.assert_not_called()

    def test_dispatch_termination_exit(self, master_utils):
        from utils.types import MessageSubType, MessageType

        basic, registry, _, handler = _make_master_handler(master_utils)
        source = _component(
            master_utils, "Actor", ("10.0.0.1", 5000), "host-a1"
        )
        msg = _msg(
            master_utils,
            MessageType.TERMINATION,
            MessageSubType.EXIT,
            None,
            {"reason": "shutdown"},
            source=source,
        )

        handler.handleMessage(msg)

        # exit handler always terminates the source with a STOP response
        basic.sendMessage.assert_called_once()
        _, kwargs = basic.sendMessage.call_args
        assert kwargs["messageToSend"].type is MessageType.TERMINATION
