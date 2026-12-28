"""ActorMessageHandler: message dispatch, registration, task-executor/master
and actor initiation, and data-rate profiling handlers (constructed via
__new__ + mocks).

Import discipline: every test calls `utils_importer("actor")` as its first
statement so that all `utils.*` references below it come from one consistent
(actor) import; helpers never re-import.
"""

from __future__ import annotations

import os
import sys
from json.decoder import JSONDecodeError
from threading import Lock
from types import SimpleNamespace
from unittest.mock import MagicMock


def _handler(utils_importer):
    from utils.actor.messageHandler.handler import ActorMessageHandler

    handler = ActorMessageHandler.__new__(ActorMessageHandler)
    handler.basicComponent = MagicMock()
    handler.profiler = MagicMock()
    handler.containerManager = MagicMock()
    handler.initiator = MagicMock()
    handler.resourcesDiscovery = MagicMock()
    handler._runningIperfClient = Lock()
    handler._runningIperfServer = Lock()
    return handler


def _msg(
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


def test_init_wires_handle_message(fake_env, utils_importer):
    utils_importer("actor")
    from utils.actor.messageHandler.handler import ActorMessageHandler

    bc = MagicMock()
    handler = ActorMessageHandler(
        resourcesDiscovery=MagicMock(),
        containerManager=MagicMock(),
        basicComponent=bc,
        initiator=MagicMock(),
        profiler=MagicMock(),
    )
    assert handler.basicComponent is bc
    assert handler.resourcesDiscovery is not None
    assert handler.containerManager is not None
    assert handler.profiler is not None
    assert handler.initiator is not None
    assert hasattr(handler._runningIperfClient, "acquire")
    assert hasattr(handler._runningIperfClient, "release")
    assert hasattr(handler._runningIperfServer, "acquire")
    assert hasattr(handler._runningIperfServer, "release")
    assert bc.handleMessage == handler.handleMessage


def test_handle_message_dispatches_to_handlers(fake_env, utils_importer):
    utils_importer("actor")
    from utils.types.message.subSubType import MessageSubSubType
    from utils.types.message.subType import MessageSubType
    from utils.types.message.type import MessageType

    cases = [
        (
            MessageType.PLACEMENT,
            MessageSubType.RUN_TASK_EXECUTOR,
            None,
            "handleInitTaskExecutor",
        ),
        (
            MessageType.RESOURCE_DISCOVERY,
            MessageSubType.ADVERTISE_MASTER,
            None,
            "handleAdvertise",
        ),
        (
            MessageType.SCALING,
            MessageSubType.INIT_NEW_MASTER,
            None,
            "handleInitMaster",
        ),
        (
            MessageType.PROFILING,
            MessageSubType.DATA_RATE_TEST,
            MessageSubSubType.RECEIVE,
            "handleDataRateTestReceive",
        ),
        (
            MessageType.PROFILING,
            MessageSubType.DATA_RATE_TEST,
            MessageSubSubType.SEND,
            "handleDataRateTestSend",
        ),
        (
            MessageType.REGISTRATION,
            MessageSubType.REGISTERED,
            None,
            "handleRegistered",
        ),
    ]
    for mtype, msub, msubsub, method in cases:
        handler = _handler(utils_importer)
        target = MagicMock()
        setattr(handler, method, target)
        msg = _msg(utils_importer, mtype, msub, msubsub)
        handler.handleMessage(msg)
        target.assert_called_once_with(msg)


def test_handle_message_dispatches_probe_result(fake_env, utils_importer):
    # The PROBE/RESULT branch routes to the resourcesDiscovery handler. It
    # previously referenced the nonexistent MessageType.MessageType member
    # and crashed before routing; fixed to MessageType.RESOURCE_DISCOVERY.
    utils_importer("actor")
    from utils.types.message.subSubType import MessageSubSubType
    from utils.types.message.subType import MessageSubType
    from utils.types.message.type import MessageType

    handler = _handler(utils_importer)
    msg = _msg(
        utils_importer,
        MessageType.RESOURCE_DISCOVERY,
        MessageSubType.PROBE,
        MessageSubSubType.RESULT,
    )
    handler.handleMessage(msg)
    handler.resourcesDiscovery.handleMessage.assert_called_once_with(
        message=msg
    )


def test_handle_message_unknown_type_falls_through(fake_env, utils_importer):
    # A message matching none of the named branches falls through the
    # dispatch chain without routing anywhere (previously the trailing
    # PROBE/RESULT branch crashed on the nonexistent MessageType.MessageType
    # member; fixed to MessageType.RESOURCE_DISCOVERY).
    utils_importer("actor")
    from utils.types.message.subType import MessageSubType
    from utils.types.message.type import MessageType

    handler = _handler(utils_importer)
    for name in (
        "handleInitTaskExecutor",
        "handleAdvertise",
        "handleInitMaster",
        "handleDataRateTestReceive",
        "handleDataRateTestSend",
        "handleRegistered",
    ):
        setattr(handler, name, MagicMock())
    msg = _msg(utils_importer, MessageType.DATA, MessageSubType.DEFAULT)
    handler.handleMessage(msg)  # must not raise
    for name in (
        "handleInitTaskExecutor",
        "handleAdvertise",
        "handleInitMaster",
        "handleDataRateTestReceive",
        "handleDataRateTestSend",
        "handleRegistered",
    ):
        assert getattr(handler, name).called is False
    handler.resourcesDiscovery.handleMessage.assert_not_called()


def test_handle_registered_sets_identity_skips_swarm(fake_env, utils_importer):
    utils_importer("actor")
    handler = _handler(utils_importer)
    handler.containerManager.isContainerMode = False
    handler.containerManager.enableOverlay = False
    msg = _msg(
        utils_importer,
        None,
        None,
        data={
            "actorID": "a1",
            "name": "n",
            "nameLogPrinting": "np",
            "nameConsistent": "nc",
        },
    )
    handler.handleRegistered(msg)

    assert handler.basicComponent.master is msg.source
    handler.basicComponent.setName.assert_called_once_with(
        addr=handler.basicComponent.addr,
        name="n",
        nameLogPrinting="np",
        nameConsistent="nc",
        componentID="a1",
        setIsRegistered=True,
    )
    handler.containerManager.tryRenamingContainerName.assert_called_once_with(
        newName=handler.basicComponent.nameLogPrinting
    )
    handler.basicComponent.debugLogger.info.assert_called_once_with(
        "Registered, running..."
    )


def test_handle_registered_joins_swarm(fake_env, utils_importer):
    utils_importer("actor")
    handler = _handler(utils_importer)
    handler.containerManager.isContainerMode = True
    handler.containerManager.enableOverlay = True
    msg = _msg(
        utils_importer,
        None,
        None,
        data={
            "actorID": "a1",
            "name": "n",
            "nameLogPrinting": "np",
            "nameConsistent": "nc",
            "swarmJoinToken": "tok",
        },
    )
    handler.handleRegistered(msg)
    handler.containerManager.dockerClient.swarm.join.assert_called_once()
    kwargs = handler.containerManager.dockerClient.swarm.join.call_args.kwargs
    assert kwargs["join_token"] == "tok"
    assert kwargs["remote_addrs"] == ["10.0.0.2:2377"]


def test_handle_registered_swarm_join_error(fake_env, utils_importer):
    utils_importer("actor")
    handler = _handler(utils_importer)
    handler.containerManager.isContainerMode = True
    handler.containerManager.enableOverlay = True
    handler.containerManager.dockerClient.swarm.join.side_effect = Exception(
        "boom"
    )
    msg = _msg(
        utils_importer,
        None,
        None,
        data={
            "actorID": "a1",
            "name": "n",
            "nameLogPrinting": "np",
            "nameConsistent": "nc",
            "swarmJoinToken": "tok",
        },
    )
    handler.handleRegistered(msg)
    handler.basicComponent.debugLogger.error.assert_called_once()
    assert handler.basicComponent.debugLogger.info.called


def test_handle_init_task_executor_skips_high_cpu(fake_env, utils_importer):
    utils_importer("actor")
    handler = _handler(utils_importer)
    handler.profiler.resources.cpu.utilization = 0.9
    handler.profiler.resources.memory.utilization = 0.1
    msg = _msg(utils_importer, None, None, data={})
    handler.handleInitTaskExecutor(msg)
    handler.initiator.initTaskExecutor.assert_not_called()
    # Refusing is not silence: the master is told, so it re-places at once
    # instead of waiting out the placement's in-flight timeout.
    from utils.types import MessageSubType, MessageType

    handler.basicComponent.sendMessage.assert_called_once()
    kwargs = handler.basicComponent.sendMessage.call_args.kwargs
    assert kwargs["messageType"] is MessageType.ACKNOWLEDGEMENT
    assert kwargs["messageSubType"] is MessageSubType.PLACEMENT_REJECTED
    assert kwargs["destination"] is handler.basicComponent.master
    assert kwargs["data"]["reason"] == "busy"
    assert kwargs["data"]["cpuUtilization"] == 0.9


def test_handle_init_task_executor_reports_the_placement_it_refuses(
    fake_env, utils_importer
):
    """The refusal names the attempt, so the master can tell it from a newer one."""
    utils_importer("actor")
    handler = _handler(utils_importer)
    handler.profiler.resources.cpu.utilization = 0.95
    handler.profiler.resources.memory.utilization = 0.1
    message = _msg(utils_importer, None, None, data={
        "userID": "u1",
        "taskName": "SurveillanceDetect-N/A",
        "taskToken": "tok-1",
        "placementID": "placement-7",
    })
    handler.handleInitTaskExecutor(message)
    data = handler.basicComponent.sendMessage.call_args.kwargs["data"]
    assert data["userID"] == "u1"
    assert data["taskName"] == "SurveillanceDetect-N/A"
    assert data["taskToken"] == "tok-1"
    assert data["placementID"] == "placement-7"


def test_handle_init_task_executor_skips_high_memory(fake_env, utils_importer):
    utils_importer("actor")
    handler = _handler(utils_importer)
    handler.profiler.resources.cpu.utilization = 0.1
    handler.profiler.resources.memory.utilization = 0.9
    msg = _msg(utils_importer, None, None, data={})
    handler.handleInitTaskExecutor(msg)
    handler.initiator.initTaskExecutor.assert_not_called()
    kwargs = handler.basicComponent.sendMessage.call_args.kwargs
    assert kwargs["data"]["memoryUtilization"] == 0.9
    assert kwargs["data"]["reason"] == "busy"


def test_handle_init_task_executor_full(fake_env, utils_importer):
    utils_importer("actor")
    handler = _handler(utils_importer)
    handler.profiler.resources.cpu.utilization = 0.1
    handler.profiler.resources.memory.utilization = 0.1
    handler.containerManager.enableOverlay = True
    data = {
        "userID": "u",
        "userName": "un",
        "taskName": "tn",
        "taskToken": "tt",
        "childrenTaskTokens": ["c1"],
        "networkName": "net",
        "signedAttributes": ["s"],
        "signature": "sig",
    }
    msg = _msg(utils_importer, None, None, data=data)
    handler.handleInitTaskExecutor(msg)
    handler.initiator.initTaskExecutor.assert_called_once_with(
        userID="u",
        userName="un",
        taskName="tn",
        taskToken="tt",
        childTaskTokens=["c1"],
        isContainerMode=handler.containerManager.isContainerMode,
        networkName="net",
        signedAttributes=["s"],
        signature="sig",
    )


def test_handle_init_task_executor_no_overlay_no_network(
    fake_env, utils_importer
):
    utils_importer("actor")
    handler = _handler(utils_importer)
    handler.profiler.resources.cpu.utilization = 0.1
    handler.profiler.resources.memory.utilization = 0.1
    handler.containerManager.enableOverlay = False
    data = {
        "userID": "u",
        "userName": "un",
        "taskName": "tn",
        "taskToken": "tt",
        "childrenTaskTokens": [],
        "signedAttributes": [],
        "signature": "sig",
    }
    msg = _msg(utils_importer, None, None, data=data)
    handler.handleInitTaskExecutor(msg)
    kwargs = handler.initiator.initTaskExecutor.call_args.kwargs
    assert kwargs["networkName"] is None
    assert kwargs["childTaskTokens"] == []


def test_handle_init_master_rejects_when_cannot_init(fake_env, utils_importer):
    utils_importer("actor")
    handler = _handler(utils_importer)
    handler.canInitComponent = MagicMock(return_value=False)
    msg = _msg(utils_importer, None, None)
    handler.handleInitMaster(msg)
    handler.initiator.initMaster.assert_not_called()
    handler.basicComponent.debugLogger.info.assert_called_once()


def test_handle_init_master_calls_initiator(fake_env, utils_importer):
    utils_importer("actor")
    handler = _handler(utils_importer)
    handler.canInitComponent = MagicMock(return_value=True)
    msg = _msg(utils_importer, None, None)
    handler.handleInitMaster(msg)
    handler.initiator.initMaster.assert_called_once_with(
        me=handler.basicComponent.me,
        createdBy=msg.source,
        message=msg,
        isContainerMode=handler.containerManager.isContainerMode,
    )


def test_handle_advertise_ignored_when_cannot_init(fake_env, utils_importer):
    utils_importer("actor")
    handler = _handler(utils_importer)
    handler.canInitComponent = MagicMock(return_value=False)
    msg = _msg(utils_importer, None, None)
    handler.handleAdvertise(msg)
    handler.initiator.initActor.assert_not_called()
    handler.basicComponent.debugLogger.info.assert_called_once()


def test_handle_advertise_starts_actor(fake_env, utils_importer):
    utils_importer("actor")
    handler = _handler(utils_importer)
    handler.canInitComponent = MagicMock(return_value=True)
    msg = _msg(utils_importer, None, None)
    handler.handleAdvertise(msg)
    handler.initiator.initActor.assert_called_once_with(
        me=handler.basicComponent.me,
        master=msg.source,
        isContainerMode=handler.containerManager.isContainerMode,
    )


def test_handle_data_rate_test_receive(fake_env, utils_importer, monkeypatch):
    utils_importer("actor")
    from utils.types.message.subSubType import MessageSubSubType
    from utils.types.message.subType import MessageSubType
    from utils.types.message.type import MessageType

    handler = _handler(utils_importer)
    handler.basicComponent.hostID = "host1"
    monkeypatch.setattr(handler, "runDataRateTestServer", MagicMock())
    msg = _msg(
        utils_importer,
        MessageType.PROFILING,
        MessageSubType.DATA_RATE_TEST,
        MessageSubSubType.RECEIVE,
        data={"sourceAddr": ("10.0.0.2", 60000), "sourceHostID": "sh"},
    )
    handler.handleDataRateTestReceive(msg)

    sent = handler.basicComponent.sendMessage.call_args
    assert sent.kwargs["messageType"] is MessageType.PROFILING
    assert sent.kwargs["messageSubType"] is MessageSubType.DATA_RATE_TEST
    assert sent.kwargs["messageSubSubType"] is MessageSubSubType.SEND
    assert sent.kwargs["data"] == {"targetHostID": "host1"}
    assert sent.kwargs["destination"].addr == ("10.0.0.2", 60000)
    handler.runDataRateTestServer.assert_called_once_with("sh")


def test_run_data_rate_server_success(fake_env, utils_importer, monkeypatch):
    utils_importer("actor")
    from utils.actor.messageHandler import handler as handler_mod
    from utils.types.message.subSubType import MessageSubSubType
    from utils.types.message.subType import MessageSubType
    from utils.types.message.type import MessageType

    handler = _handler(utils_importer)
    handler.basicComponent.hostID = "host1"
    fake_server = MagicMock()
    fake_server.run.return_value = SimpleNamespace(json={}, received_bps=123.4)
    monkeypatch.setattr(handler_mod, "NetProfServer", lambda: fake_server)
    monkeypatch.setattr(handler_mod, "sleep", lambda *a: None)

    handler.runDataRateTestServer(sourceHostID="sh")

    sent = handler.basicComponent.sendMessage.call_args
    assert sent.kwargs["messageType"] is MessageType.PROFILING
    assert sent.kwargs["messageSubType"] is MessageSubType.DATA_RATE_TEST
    assert sent.kwargs["messageSubSubType"] is MessageSubSubType.RESULT
    assert sent.kwargs["data"] == {
        "sourceHostID": "sh",
        "targetHostID": "host1",
        "dataRateResult": 123.4,
    }
    assert sent.kwargs["destination"] == handler.basicComponent.master


def test_run_data_rate_server_retries_on_error(
    fake_env, utils_importer, monkeypatch
):
    utils_importer("actor")
    from utils.actor.messageHandler import handler as handler_mod

    handler = _handler(utils_importer)
    fake_server = MagicMock()
    fake_server.run.side_effect = [
        SimpleNamespace(json={"error": "x"}, received_bps=0.0),
        SimpleNamespace(json={}, received_bps=9.0),
    ]
    monkeypatch.setattr(handler_mod, "NetProfServer", lambda: fake_server)
    monkeypatch.setattr(handler_mod, "sleep", lambda *a: None)

    handler.runDataRateTestServer(sourceHostID="sh")

    assert fake_server.run.call_count == 2
    handler.basicComponent.debugLogger.warning.assert_called_once()
    assert handler.basicComponent.sendMessage.called


def test_run_data_rate_server_retries_on_json_error(
    fake_env, utils_importer, monkeypatch
):
    utils_importer("actor")
    from utils.actor.messageHandler import handler as handler_mod

    handler = _handler(utils_importer)
    fake_server = MagicMock()
    fake_server.run.side_effect = [
        JSONDecodeError("bad", "doc", 0),
        SimpleNamespace(json={}, received_bps=3.0),
    ]
    monkeypatch.setattr(handler_mod, "NetProfServer", lambda: fake_server)
    monkeypatch.setattr(handler_mod, "sleep", lambda *a: None)

    handler.runDataRateTestServer(sourceHostID="sh")

    assert fake_server.run.call_count == 2
    handler.basicComponent.debugLogger.warning.assert_called_once()


def test_handle_data_rate_send_success(fake_env, utils_importer, monkeypatch):
    utils_importer("actor")
    from utils.actor.messageHandler import handler as handler_mod
    from utils.types.message.subSubType import MessageSubSubType
    from utils.types.message.subType import MessageSubType
    from utils.types.message.type import MessageType

    handler = _handler(utils_importer)
    handler.basicComponent.hostID = "host1"
    fake_client = MagicMock()
    fake_client.run.return_value = SimpleNamespace(json={})
    monkeypatch.setattr(handler_mod, "NetProfClient", lambda: fake_client)
    monkeypatch.setattr(handler_mod, "sleep", lambda *a: None)
    monkeypatch.setattr(
        handler_mod,
        "testLatency",
        lambda *a, **k: SimpleNamespace(rtt_avg_ms=5.2),
    )

    msg = _msg(
        utils_importer,
        MessageType.PROFILING,
        MessageSubType.DATA_RATE_TEST,
        MessageSubSubType.SEND,
        data={"targetHostID": "th"},
        source_addr=("10.0.0.2", 60000),
    )
    handler.handleDataRateTestSend(msg)

    fake_client.run.assert_called_once()
    sent = handler.basicComponent.sendMessage.call_args
    assert sent.kwargs["messageType"] is MessageType.PROFILING
    assert sent.kwargs["messageSubType"] is MessageSubType.LATENCY_TEST
    assert sent.kwargs["messageSubSubType"] is MessageSubSubType.RESULT
    assert sent.kwargs["data"] == {
        "sourceHostID": "host1",
        "targetHostID": "th",
        "latencyResult": 5.2,
    }
    assert sent.kwargs["destination"] == handler.basicComponent.master


def test_handle_data_rate_send_retries_then_succeeds(
    fake_env, utils_importer, monkeypatch
):
    utils_importer("actor")
    from utils.actor.messageHandler import handler as handler_mod

    handler = _handler(utils_importer)
    handler.basicComponent.hostID = "host1"
    fake_client = MagicMock()
    fake_client.run.side_effect = [
        SimpleNamespace(json={"error": "x"}),
        SimpleNamespace(json={}),
    ]
    monkeypatch.setattr(handler_mod, "NetProfClient", lambda: fake_client)
    monkeypatch.setattr(handler_mod, "sleep", lambda *a: None)
    monkeypatch.setattr(
        handler_mod,
        "testLatency",
        lambda *a, **k: SimpleNamespace(rtt_avg_ms=1.1),
    )

    msg = _msg(
        utils_importer,
        None,
        None,
        data={"targetHostID": "th"},
        source_addr=("10.0.0.2", 60000),
    )
    handler.handleDataRateTestSend(msg)

    assert fake_client.run.call_count == 2
    handler.basicComponent.debugLogger.warning.assert_called_once()
    assert handler.basicComponent.sendMessage.called


def test_handle_data_rate_send_retries_on_oserror(
    fake_env, utils_importer, monkeypatch
):
    utils_importer("actor")
    from utils.actor.messageHandler import handler as handler_mod

    handler = _handler(utils_importer)
    fake_client = MagicMock()
    fake_client.run.side_effect = [
        OSError("conn refused"),
        SimpleNamespace(json={}),
    ]
    monkeypatch.setattr(handler_mod, "NetProfClient", lambda: fake_client)
    monkeypatch.setattr(handler_mod, "sleep", lambda *a: None)
    monkeypatch.setattr(
        handler_mod,
        "testLatency",
        lambda *a, **k: SimpleNamespace(rtt_avg_ms=1.1),
    )

    msg = _msg(
        utils_importer,
        None,
        None,
        data={"targetHostID": "th"},
        source_addr=("10.0.0.2", 60000),
    )
    handler.handleDataRateTestSend(msg)

    assert fake_client.run.call_count == 2
    handler.basicComponent.debugLogger.warning.assert_called_once()


# ---------------------------------------------------------------------------
# Initiator support used by the handler: TaskExecutorInitiator + ActorInitiator
# ---------------------------------------------------------------------------


def _te_initiator(utils_importer):
    from utils.actor.initiator.taskExecutor import TaskExecutorInitiator
    from utils.config import ConfigTaskExecutor
    from utils.types import CPU

    initiator = TaskExecutorInitiator.__new__(TaskExecutorInitiator)
    initiator.basicComponent = MagicMock()
    initiator.basicComponent.me.addr = ("10.0.0.1", 5000)
    initiator.basicComponent.me.componentID = "a1"
    initiator.basicComponent.me.nameLogPrinting = "actor1"
    initiator.basicComponent.master.addr = ("10.0.0.2", 5001)
    initiator.basicComponent.domainName = "dom"
    initiator.basicComponent.debugLogger.level = 10
    initiator.basicComponent.tls_enabled = False
    initiator.cpu = CPU(cores=4, frequency=2400.0)
    initiator.dockerClient = MagicMock()
    initiator.port = ConfigTaskExecutor.portRange[0]
    return initiator


def test_task_executor_initiator_constructor(fake_env, utils_importer):
    utils_importer("actor")
    from utils.actor.initiator.taskExecutor import TaskExecutorInitiator
    from utils.config import ConfigTaskExecutor
    from utils.types import CPU

    bc = MagicMock()
    bc.me = MagicMock()
    initiator = TaskExecutorInitiator(
        basicComponent=bc,
        isContainerMode=False,
        dockerClient=None,
        cpu=CPU(cores=2, frequency=2400.0),
    )
    assert initiator.cpu.cores == 2
    assert initiator.port == ConfigTaskExecutor.portRange[0]


def test_init_task_executor_host_args(fake_env, utils_importer, monkeypatch):
    utils_importer("actor")
    initiator = _te_initiator(utils_importer)
    captured = {}
    monkeypatch.setattr(
        initiator,
        "initTaskExecutorOnHost",
        lambda args: captured.update(args=args),
    )

    initiator.initTaskExecutor(
        userID="u",
        userName="un",
        taskName="TaskA-1",
        taskToken="tt",
        childTaskTokens=[],
        isContainerMode=False,
        networkName=None,
        signedAttributes=[],
        signature="",
    )
    args = captured["args"]
    assert "--bindIP 10.0.0.1" in args
    assert "--masterIP 10.0.0.2" in args
    assert "--masterPort 5001" in args
    assert "--userID u" in args
    assert "--taskName TaskA" in args
    assert "--taskToken tt" in args
    assert "--childrenTaskTokens None" in args
    assert "--actorID a1" in args
    assert "--totalCPUCores 4" in args
    assert "--cpuFrequency 2400.000000" in args
    assert "--verbose 10" in args


def test_init_task_executor_port_rollover(
    fake_env, utils_importer, monkeypatch
):
    utils_importer("actor")
    from utils.config import ConfigTaskExecutor

    initiator = _te_initiator(utils_importer)
    initiator.port = ConfigTaskExecutor.portRange[1]
    captured = {}
    monkeypatch.setattr(
        initiator,
        "initTaskExecutorOnHost",
        lambda args: captured.update(args=args),
    )
    initiator.initTaskExecutor(
        userID="u",
        userName="un",
        taskName="TaskA-1",
        taskToken="tt",
        childTaskTokens=[],
        isContainerMode=False,
        networkName=None,
        signedAttributes=[],
        signature="",
    )
    assert f"--bindPort {ConfigTaskExecutor.portRange[0]}" in captured["args"]
    assert initiator.basicComponent.debugLogger.warning.called


def test_init_task_executor_tls_flags(fake_env, utils_importer, monkeypatch):
    utils_importer("actor")
    initiator = _te_initiator(utils_importer)
    initiator.basicComponent.tls_enabled = True
    captured = {}
    monkeypatch.setattr(
        initiator,
        "initTaskExecutorOnHost",
        lambda args: captured.update(args=args),
    )
    initiator.initTaskExecutor(
        userID="u",
        userName="un",
        taskName="TaskA-1",
        taskToken="tt",
        childTaskTokens=[],
        isContainerMode=False,
        networkName=None,
        signedAttributes=[],
        signature="",
    )
    assert "--enableTLS True" in captured["args"]
    assert "--certFile server.crt" in captured["args"]
    assert "--keyFile  server.key" in captured["args"]


def test_init_task_executor_container(fake_env, utils_importer, monkeypatch):
    utils_importer("actor")
    initiator = _te_initiator(utils_importer)
    captured = {}
    monkeypatch.setattr(
        initiator,
        "initTaskExecutorInContainer",
        lambda **kw: captured.update(kw),
    )

    initiator.initTaskExecutor(
        userID="u",
        userName="un",
        taskName="ObjectDetectionYolov7-x",
        taskToken="tt",
        childTaskTokens=["c1"],
        isContainerMode=True,
        networkName="net",
        signedAttributes=["sa"],
        signature="sig",
    )

    assert (
        captured["imageName"] == "cloudslab/fogbus2-object_detection_yolov7:1.0"
    )
    assert captured["containerName"]
    assert "--networkName net" in captured["args"]
    assert "--childrenTaskTokens c1" in captured["args"]
    container_arg = "--containerName {}".format(captured["containerName"])
    assert container_arg in captured["args"]
    assert captured["signedAttributes"] == ["sa"]
    assert captured["signature"] == "sig"


def test_init_task_executor_on_host(fake_env, utils_importer, monkeypatch):
    utils_importer("actor")
    from utils.actor.initiator import taskExecutor as te_mod

    initiator = _te_initiator(utils_importer)
    calls = []

    def fake_popen(cmd, cwd=None, env=None):
        calls.append((cmd, cwd, env))
        return MagicMock()

    monkeypatch.setattr(te_mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(sys, "path", list(sys.path))

    initiator.initTaskExecutorOnHost("--bindPort 1000")

    assert len(calls) == 1
    cmd, cwd, env = calls[0]
    assert cmd == [
        sys.executable or "python3",
        "taskExecutor.py",
        "--bindPort",
        "1000",
    ]
    assert cwd.endswith(os.path.join("containers", "taskExecutor", "sources"))
    assert env is not None and "PYTHONPATH" in env
    assert os.path.join("utils", "taskExecutor", "tasks") in env["PYTHONPATH"]
    initiator.basicComponent.debugLogger.info.assert_called_once()
    initiator.basicComponent.debugLogger.debug.assert_called_once()


def test_init_task_executor_on_host_tracks_and_reaps_exited_procs(
    fake_env, utils_importer, monkeypatch
):
    utils_importer("actor")
    from utils.actor.initiator import taskExecutor as te_mod

    initiator = _te_initiator(utils_importer)
    p1 = MagicMock()
    p1.poll.return_value = 0  # already exited
    p2 = MagicMock()
    p2.poll.return_value = None  # still running
    p3 = MagicMock()
    p3.poll.return_value = None  # still running
    spawned = iter([p1, p2, p3])

    monkeypatch.setattr(
        te_mod.subprocess, "Popen", lambda *a, **kw: next(spawned)
    )
    monkeypatch.setattr(sys, "path", list(sys.path))

    initiator.initTaskExecutorOnHost("--bindPort 1001")
    assert initiator._spawnedProcs == [p1]

    # Spawning p2 calls reapExitedExecutors() first, reaping exited p1.
    initiator.initTaskExecutorOnHost("--bindPort 1002")
    assert initiator._spawnedProcs == [p2]
    p1.poll.assert_called_once_with()

    initiator.initTaskExecutorOnHost("--bindPort 1003")
    assert initiator._spawnedProcs == [p2, p3]

    # Mark p2 exited; explicit reap reclaims only p2 and keeps running p3.
    p2.poll.return_value = 0
    assert initiator.reapExitedExecutors() == 1
    assert initiator._spawnedProcs == [p3]

    # Mark p3 terminated by signal; reap empties tracked list.
    p3.poll.return_value = -15
    assert initiator.reapExitedExecutors() == 1
    assert initiator._spawnedProcs == []
    assert initiator.reapExitedExecutors() == 0


def test_init_task_executor_in_container(fake_env, utils_importer):
    utils_importer("actor")
    initiator = _te_initiator(utils_importer)
    initiator.initTaskExecutorInContainer(
        args="--bindPort 1000",
        imageName="img",
        containerName="cn",
        networkName="net",
        signedAttributes=["sa"],
        signature="sig",
    )
    run = initiator.dockerClient.containers.run
    run.assert_called_once()
    kwargs = run.call_args.kwargs
    assert kwargs["name"] == "cn"
    assert kwargs["image"] == "img"
    assert kwargs["network"] == "net"
    assert kwargs["command"] == "--bindPort 1000"
    assert kwargs["labels"] == {
        "signedAttributes": '["sa"]',
        "signature": "sig",
    }
    assert kwargs["detach"] is True
    assert kwargs["auto_remove"] is True
    initiator.basicComponent.debugLogger.debug.assert_called_once()


def _a_initiator(utils_importer):
    from utils.actor.initiator.actor import ActorInitiator

    initiator = ActorInitiator.__new__(ActorInitiator)
    initiator.basicComponent = MagicMock()
    initiator.basicComponent.debugLogger.level = 10
    initiator.dockerClient = MagicMock()
    return initiator


def test_actor_initiator_constructor(fake_env, utils_importer):
    utils_importer("actor")
    from utils.actor.initiator.actor import ActorInitiator

    bc = MagicMock()
    initiator = ActorInitiator(
        basicComponent=bc, isContainerMode=False, dockerClient=None
    )
    assert initiator.basicComponent is bc


def test_init_actor_host_args(fake_env, utils_importer, monkeypatch):
    utils_importer("actor")
    from utils.types import Component, ComponentRole

    initiator = _a_initiator(utils_importer)
    captured = {}
    monkeypatch.setattr(
        initiator, "initActorOnHost", lambda args: captured.update(args=args)
    )
    me = Component(addr=("10.0.0.1", 5000), role=ComponentRole.ACTOR)
    master = Component(addr=("10.0.0.2", 5001), role=ComponentRole.MASTER)
    initiator.initActor(me=me, master=master, isContainerMode=False)
    assert "--bindIP 10.0.0.1" in captured["args"]
    assert "--masterIP 10.0.0.2" in captured["args"]
    assert "--masterPort 5001" in captured["args"]
    assert "--verbose 10" in captured["args"]


def test_init_actor_container(fake_env, utils_importer, monkeypatch):
    utils_importer("actor")
    from utils.types import Component, ComponentRole

    initiator = _a_initiator(utils_importer)
    captured = {}
    monkeypatch.setattr(
        initiator, "initActorInContainer", lambda **kw: captured.update(kw)
    )
    me = Component(addr=("10.0.0.1", 5000), role=ComponentRole.ACTOR)
    master = Component(addr=("10.0.0.2", 5001), role=ComponentRole.MASTER)
    initiator.initActor(me=me, master=master, isContainerMode=True)
    assert captured["imageName"] == "fogbus2-actor"
    assert captured["containerName"].startswith("Actor_")
    assert "--containerName" in captured["args"]


def test_init_actor_on_host(fake_env, utils_importer, monkeypatch):
    utils_importer("actor")
    from utils.actor.initiator import actor as a_mod

    initiator = _a_initiator(utils_importer)
    calls = []
    monkeypatch.setattr(a_mod, "system", lambda cmd: calls.append(cmd))
    initiator.initActorOnHost("--bindIP 10.0.0.1")
    assert calls and "python actor.py --bindIP 10.0.0.1" in calls[0]
    initiator.basicComponent.debugLogger.debug.assert_called_once()


def test_init_actor_in_container_success(fake_env, utils_importer):
    utils_importer("actor")
    initiator = _a_initiator(utils_importer)
    initiator.initActorInContainer(
        args="--x", imageName="img", containerName="cn"
    )
    run = initiator.dockerClient.containers.run
    run.assert_called_once()
    assert run.call_args.kwargs["image"] == "img"
    assert run.call_args.kwargs["name"] == "cn"
    assert run.call_args.kwargs["network_mode"] == "host"
    initiator.basicComponent.debugLogger.debug.assert_called_once()


def test_init_actor_in_container_api_error(fake_env, utils_importer):
    utils_importer("actor")
    from docker.errors import APIError

    initiator = _a_initiator(utils_importer)
    initiator.dockerClient.containers.run.side_effect = APIError("boom", None)
    initiator.initActorInContainer(
        args="--x", imageName="img", containerName="cn"
    )
    initiator.basicComponent.debugLogger.warning.assert_called_once()


# ---------------------------------------------------------------------------
# Profiler support used by the handler: ImagesProfiler + ResourcesProfiler
# ---------------------------------------------------------------------------


def test_images_profiler_init(fake_env, utils_importer):
    utils_importer("actor")
    from utils.actor.profiler.images import ImagesProfiler
    from utils.types.hostProfiles import CPU, ActorResources, Memory

    resources = ActorResources(cpu=CPU(), memory=Memory())
    dc = MagicMock()
    profiler = ImagesProfiler(
        basicComponent=MagicMock(), resources=resources, dockerClient=dc
    )
    assert profiler.resources is resources
    assert profiler.dockerClient is dc


def test_images_profiler_profile_images(fake_env, utils_importer):
    utils_importer("actor")
    from utils.actor.profiler.images import ImagesProfiler
    from utils.types.hostProfiles import CPU, ActorResources, Memory

    resources = ActorResources(cpu=CPU(), memory=Memory())
    dc = MagicMock()
    img_no_tags = MagicMock()
    img_no_tags.tags = []
    img_tagged = MagicMock()
    img_tagged.tags = ["fogbus2-master:1.0", "cloudslab/x:1.0"]
    dc.images.list.return_value = [img_no_tags, img_tagged]
    profiler = ImagesProfiler(
        basicComponent=MagicMock(), resources=resources, dockerClient=dc
    )
    profiler.profileImages()
    assert resources.images == {"fogbus2-master:1.0", "cloudslab/x:1.0"}


def test_images_profiler_profile_running_containers(fake_env, utils_importer):
    utils_importer("actor")
    from utils.actor.profiler.images import ImagesProfiler
    from utils.types.hostProfiles import CPU, ActorResources, Memory

    resources = ActorResources(cpu=CPU(), memory=Memory())
    dc = MagicMock()
    c_no_name = MagicMock()
    c_no_name.name = ""
    c_named = MagicMock()
    c_named.name = "Master_123"
    dc.containers.list.return_value = [c_no_name, c_named]
    profiler = ImagesProfiler(
        basicComponent=MagicMock(), resources=resources, dockerClient=dc
    )
    profiler.profileRunningContainers()
    assert resources.runningContainers == {"Master_123"}


def test_resources_profiler_get_cpu_cores(
    fake_env, utils_importer, monkeypatch
):
    utils_importer("actor")
    import utils.actor.profiler.resources as res

    monkeypatch.setattr(res, "cpuCount", lambda logical=True: 8)
    assert res.ResourcesProfiler.getCPUCores() == 8


def test_resources_profiler_get_memory_maximum(
    fake_env, utils_importer, monkeypatch
):
    utils_importer("actor")
    import utils.actor.profiler.resources as res

    monkeypatch.setattr(
        res, "virtualMemory", lambda: SimpleNamespace(total=2048)
    )
    assert res.ResourcesProfiler.getMemoryMaximum() == 2048


def test_resources_profiler_peaks(fake_env, utils_importer):
    utils_importer("actor")
    import utils.actor.profiler.resources as res

    assert res.ResourcesProfiler.getCPUUtilizationPeak() == 1.0
    assert res.ResourcesProfiler.getMemoryUtilizationPeak() == 1.0


def test_resources_profiler_profile_resources(
    fake_env, utils_importer, monkeypatch
):
    utils_importer("actor")
    import utils.actor.profiler.resources as res

    monkeypatch.setattr(res, "cpuCount", lambda logical=True: 4)
    monkeypatch.setattr(
        res, "cpuFrequency", lambda: SimpleNamespace(current=2500.0)
    )
    monkeypatch.setattr(res, "cpuPercent", lambda interval: 30.0)
    monkeypatch.setattr(
        res, "virtualMemory", lambda: SimpleNamespace(used=250, total=1000)
    )
    profiler = res.ResourcesProfiler(basicComponent=MagicMock())
    profiler.profileResources()
    assert profiler.resources.cpu.cores == 4
    assert profiler.resources.cpu.frequency == 2500.0
    assert profiler.resources.cpu.utilization == 0.3
    assert profiler.resources.cpu.utilizationPeak == 1.0
    assert profiler.resources.memory.maximum == 1000
    assert profiler.resources.memory.utilization == 0.25
    assert profiler.resources.memory.utilizationPeak == 1.0


# ---------------------------------------------------------------------------
# Active-executor cap, burst-spawn rate limit & projected-RAM admission guard
# ---------------------------------------------------------------------------


def test_task_executor_initiator_active_and_recent_spawn_counts(
    fake_env, utils_importer, monkeypatch
):
    utils_importer("actor")
    from utils.actor.initiator import taskExecutor as te_mod

    initiator = _te_initiator(utils_importer)
    clock = [100.0]
    monkeypatch.setattr(te_mod, "monotonic", lambda: clock[0])
    monkeypatch.setattr(sys, "path", list(sys.path))

    p1 = MagicMock()
    p1.poll.return_value = None
    p2 = MagicMock()
    p2.poll.return_value = None
    p3 = MagicMock()
    p3.poll.return_value = None
    spawned = iter([p1, p2, p3])
    monkeypatch.setattr(
        te_mod.subprocess, "Popen", lambda *a, **kw: next(spawned)
    )

    initiator.initTaskExecutorOnHost("--bindPort 1001")
    clock[0] = 103.0
    initiator.initTaskExecutorOnHost("--bindPort 1002")
    clock[0] = 107.0
    initiator.initTaskExecutorOnHost("--bindPort 1003")

    assert initiator.activeExecutorCount() == 3
    # p1 at t=100 is 7s old (> 6s); p2 at t=103 and p3 at t=107 are within 6s.
    assert initiator.recentSpawnCount(6.0) == 2
    assert initiator.recentSpawnCount(4.0) == 2
    assert initiator.recentSpawnCount(3.0) == 1
    assert initiator.recentSpawnCount(0.0) == 0
    assert initiator.recentSpawnCount(-2.0) == 0

    # Exited child is reaped and dropped from both _spawnedProcs and _spawnTimes.
    p2.poll.return_value = 0
    assert initiator.activeExecutorCount() == 2
    assert id(p2) not in initiator._spawnTimes
    assert initiator.recentSpawnCount(6.0) == 1

    # Once the burst window ages out, recentSpawnCount drops to 0 while procs stay active.
    clock[0] = 120.0
    assert initiator.recentSpawnCount(6.0) == 0
    assert initiator.activeExecutorCount() == 2


def test_task_executor_initiator_max_active_executors(
    fake_env, utils_importer, monkeypatch
):
    utils_importer("actor")
    from utils.actor.initiator import taskExecutor as te_mod

    monkeypatch.delenv("FB6_MAX_ACTIVE_EXECUTORS", raising=False)
    initiator = _te_initiator(utils_importer)
    initiator.portStart = 10000
    initiator.portEnd = 10300  # port_band_cap = 298

    ram_cases = [
        (int(1.8 * 1024**3), 8),
        (int(2.5 * 1024**3), 8),
        (4 * 1024**3, 14),
        (5 * 1024**3, 14),
        (8 * 1024**3, 32),
        (10 * 1024**3, 32),
        (16 * 1024**3, 128),
        (1800, 8),
        (4096, 14),
        (8192, 32),
        (16384, 128),
        (2.0, 8),
        (4.0, 14),
        (8.0, 32),
        (16.0, 128),
    ]
    for total_mem, expected in ram_cases:
        assert initiator.maxActiveExecutors(total_mem) == expected

    # None / invalid falls back to psutil.virtual_memory().total.
    monkeypatch.setattr(
        te_mod.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(total=2 * 1024**3),
    )
    assert initiator.maxActiveExecutors(None) == 8
    assert initiator.maxActiveExecutors(0) == 8
    assert initiator.maxActiveExecutors(float("nan")) == 8

    # If psutil fails, unknown RAM falls back to 128 (bounded by port_band_cap).
    monkeypatch.setattr(
        te_mod.psutil,
        "virtual_memory",
        MagicMock(side_effect=RuntimeError("no mem")),
    )
    assert initiator.maxActiveExecutors(None) == 128

    # Restricted 36-port band naturally caps at 34 before port exhaustion.
    initiator.portStart = 10000
    initiator.portEnd = 10036
    assert initiator.maxActiveExecutors(16 * 1024**3) == 34
    assert initiator.maxActiveExecutors(4 * 1024**3) == 14

    # Narrow 2-port band floors at 1; empty band uses 128.
    initiator.portStart = 10000
    initiator.portEnd = 10002
    assert initiator.maxActiveExecutors(16 * 1024**3) == 1
    initiator.portStart = 10000
    initiator.portEnd = 10000
    assert initiator.maxActiveExecutors(16 * 1024**3) == 128

    # Env override is bounded by port_band_cap; non-positive/invalid ignored.
    initiator.portStart = 10000
    initiator.portEnd = 10036  # cap = 34
    monkeypatch.setenv("FB6_MAX_ACTIVE_EXECUTORS", "10")
    assert initiator.maxActiveExecutors(16 * 1024**3) == 10
    monkeypatch.setenv("FB6_MAX_ACTIVE_EXECUTORS", "50")
    assert initiator.maxActiveExecutors(16 * 1024**3) == 34
    monkeypatch.setenv("FB6_MAX_ACTIVE_EXECUTORS", "0")
    assert initiator.maxActiveExecutors(4 * 1024**3) == 14
    monkeypatch.setenv("FB6_MAX_ACTIVE_EXECUTORS", "not-an-int")
    assert initiator.maxActiveExecutors(4 * 1024**3) == 14


def test_task_executor_initiator_max_burst_spawns(
    fake_env, utils_importer, monkeypatch
):
    utils_importer("actor")
    monkeypatch.delenv("FB6_MAX_BURST_SPAWNS", raising=False)
    monkeypatch.delenv("ACTOR_TIER", raising=False)
    initiator = _te_initiator(utils_importer)

    assert initiator.maxBurstSpawns(int(1.8 * 1024**3)) == 6
    assert initiator.maxBurstSpawns(4 * 1024**3) == 6
    assert initiator.maxBurstSpawns(5 * 1024**3) == 6
    assert initiator.maxBurstSpawns(4096) == 6
    assert initiator.maxBurstSpawns(4.0) == 6
    assert initiator.maxBurstSpawns(8 * 1024**3) == 32
    assert initiator.maxBurstSpawns(16 * 1024**3) == 32

    # ACTOR_TIER=edge enforces burst cap of 6 even on high-RAM hosts.
    monkeypatch.setenv("ACTOR_TIER", "edge")
    assert initiator.maxBurstSpawns(16 * 1024**3) == 6

    # FB6_MAX_BURST_SPAWNS positive integer overrides tier and RAM heuristics.
    monkeypatch.setenv("FB6_MAX_BURST_SPAWNS", "12")
    assert initiator.maxBurstSpawns(int(1.8 * 1024**3)) == 12
    monkeypatch.setenv("FB6_MAX_BURST_SPAWNS", "0")
    assert initiator.maxBurstSpawns(16 * 1024**3) == 6
    monkeypatch.setenv("FB6_MAX_BURST_SPAWNS", "invalid")
    assert initiator.maxBurstSpawns(16 * 1024**3) == 6


def test_actor_message_handler_executor_admission_guards(
    fake_env, utils_importer, monkeypatch
):
    utils_importer("actor")
    from utils.actor.initiator import taskExecutor as te_mod
    from utils.actor.messageHandler import handler as handler_mod
    from utils.types.hostProfiles import Memory

    monkeypatch.delenv("FB6_MAX_ACTIVE_EXECUTORS", raising=False)
    monkeypatch.delenv("FB6_MAX_BURST_SPAWNS", raising=False)
    monkeypatch.delenv("FB6_ACTOR_MIN_FREE_MB", raising=False)
    monkeypatch.delenv("ACTOR_TIER", raising=False)

    # 1. MagicMock initiator passes admission untouched.
    mock_handler = _handler(utils_importer)
    mock_handler.profiler.resources.cpu.utilization = 0.1
    mock_handler.profiler.resources.memory.utilization = 0.1
    assert mock_handler._check_executor_admission() is None

    # 2. Real TaskExecutorInitiator on a 2 GiB host (active cap=8, burst cap=6).
    clock = [500.0]
    monkeypatch.setattr(te_mod, "monotonic", lambda: clock[0])
    initiator = _te_initiator(utils_importer)
    initiator.portStart = 10000
    initiator.portEnd = 10200
    initiator._procLock = Lock()
    initiator._spawnedProcs = []
    initiator._spawnTimes = {}

    handler = _handler(utils_importer)
    handler.initiator = initiator
    handler.profiler.resources.cpu.utilization = 0.1
    handler.profiler.resources.memory = Memory(
        maximum=2 * 1024**3, utilization=0.1
    )

    def _add_live_proc(spawn_ts: float):
        proc = MagicMock()
        proc.poll.return_value = None
        initiator._spawnedProcs.append(proc)
        initiator._spawnTimes[id(proc)] = spawn_ts
        return proc

    # With active_count == 0 and FB6_ACTOR_MIN_FREE_MB unset, low host RAM is
    # not evaluated so synthetic unit tests on constrained CI hosts pass.
    monkeypatch.setattr(
        handler_mod.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(
            total=2 * 1024**3, available=100 * 1024 * 1024
        ),
    )
    assert handler._check_executor_admission() is None

    # Explicit FB6_ACTOR_MIN_FREE_MB evaluates even when active_count == 0.
    monkeypatch.setenv("FB6_ACTOR_MIN_FREE_MB", "300")
    assert handler._check_executor_admission() == "actor_low_memory"
    monkeypatch.delenv("FB6_ACTOR_MIN_FREE_MB", raising=False)

    # Projected free RAM guard: 350 MiB available - 2 * 38 MiB = 274 MiB < 300 MiB.
    _add_live_proc(498.0)
    _add_live_proc(499.0)
    monkeypatch.setattr(
        handler_mod.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(
            total=2 * 1024**3, available=350 * 1024 * 1024
        ),
    )
    assert handler._check_executor_admission() == "actor_low_memory"

    msg_data = {
        "userID": "u1",
        "userName": "un",
        "taskName": "TaskA-1",
        "taskToken": "tok-lowmem",
        "placementID": "pl-lowmem",
        "childrenTaskTokens": [],
        "signedAttributes": [],
        "signature": "sig",
    }
    handler.handleInitTaskExecutor(_msg(utils_importer, None, None, data=msg_data))
    assert (
        handler.basicComponent.sendMessage.call_args.kwargs["data"]["reason"]
        == "actor_low_memory"
    )

    # Disabling via FB6_ACTOR_MIN_FREE_MB=0 permits admission.
    monkeypatch.setenv("FB6_ACTOR_MIN_FREE_MB", "0")
    assert handler._check_executor_admission() is None
    monkeypatch.delenv("FB6_ACTOR_MIN_FREE_MB", raising=False)

    # Sufficient available RAM (400 - 76 = 324 MiB >= 300 MiB) passes.
    monkeypatch.setattr(
        handler_mod.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(
            total=2 * 1024**3, available=400 * 1024 * 1024
        ),
    )
    assert handler._check_executor_admission() is None

    # Cold-import burst limit: 6 recent spawns within 6s hits cap of 6.
    for ts in (496.0, 497.0, 498.5, 499.5):
        _add_live_proc(ts)
    assert handler._check_executor_admission() == "actor_spawn_burst_limit"
    handler.basicComponent.sendMessage.reset_mock()
    handler.handleInitTaskExecutor(_msg(utils_importer, None, None, data=msg_data))
    assert (
        handler.basicComponent.sendMessage.call_args.kwargs["data"]["reason"]
        == "actor_spawn_burst_limit"
    )

    # Active executor cap: 8 older active procs hits active cap of 8 (even with 0 burst).
    clock[0] = 520.0
    _add_live_proc(490.0)
    _add_live_proc(491.0)
    assert initiator.recentSpawnCount(6.0) == 0
    assert handler._check_executor_admission() == "actor_executor_capacity_full"
    handler.basicComponent.sendMessage.reset_mock()
    handler.handleInitTaskExecutor(_msg(utils_importer, None, None, data=msg_data))
    assert (
        handler.basicComponent.sendMessage.call_args.kwargs["data"]["reason"]
        == "actor_executor_capacity_full"
    )

    # Existing canInitComponent utilization check still takes precedence with 'busy'.
    handler.profiler.resources.cpu.utilization = 0.9
    assert handler._check_executor_admission() == "busy"
