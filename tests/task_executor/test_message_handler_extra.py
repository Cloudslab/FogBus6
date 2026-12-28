"""taskExecutor message handler dispatch, registration manager, naive
formula3."""

from __future__ import annotations

from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch


def _make_basic_component():
    from utils.types import Component, ComponentRole

    bc = SimpleNamespace()
    bc.addr = ("10.0.0.5", 5000)
    bc.name = "TaskExecutor-?"
    bc.nameLogPrinting = "TaskExecutor-?"
    bc.domainName = "mydomain"
    bc.master = Component(role=ComponentRole.MASTER, addr=("10.0.0.1", 1000))
    bc.me = Component(role=ComponentRole.TASK_EXECUTOR, addr=bc.addr)
    bc.isRegistered = Event()
    bc.sent = []
    bc.debugLogger = SimpleNamespace(
        info=Mock(), error=Mock(), debug=Mock(), warning=Mock()
    )

    def send_message(**kwargs):
        bc.sent.append(kwargs)
        return Mock()

    bc.sendMessage = send_message

    def set_name(
        addr,
        name=None,
        nameConsistent=None,
        nameLogPrinting=None,
        componentID=None,
        hostID=None,
        setIsRegistered=False,
    ):
        if name is not None:
            bc.name = name
        if nameLogPrinting is not None:
            bc.nameLogPrinting = nameLogPrinting

    bc.setName = set_name
    return bc


def _make_handler(
    bc, registration_manager=None, container_manager=None, task=None
):
    from utils.taskExecutor.messageHandler.handler import (
        TaskExecutorMessageHandler,
    )

    if registration_manager is None:
        registration_manager = Mock()
        registration_manager.childrenTaskTokens = []
        registration_manager.childrenAddresses = {}
    if container_manager is None:
        container_manager = SimpleNamespace(tryRenamingContainerName=Mock())
    if task is None:
        task = Mock()
        task.exec = Mock(return_value={"out": 1})
        task.updateProcessingTime = Mock()
        task.medianProcessingTime = SimpleNamespace(taskExecutorName="x")
    return TaskExecutorMessageHandler(
        containerManager=container_manager,
        basicComponent=bc,
        task=task,
        registrationManager=registration_manager,
    )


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


def _make_registration_manager(bc, children=None):
    from utils.taskExecutor.registration.manager import RegistrationManager

    return RegistrationManager(
        userID="u1",
        actorID="a1",
        taskName="ntask",
        taskToken="tok",
        childrenTaskTokens=children if children is not None else [],
        basicComponent=bc,
        totalCPUCores=4,
        cpuFreq=2400.0,
    )


# ---------------------------------------------------------------------------
# handleMessage dispatch
# ---------------------------------------------------------------------------


def test_handle_message_dispatches_to_sub_handlers(fake_env, utils_importer):
    utils_importer("taskExecutor")
    from utils.types import MessageSubSubType, MessageSubType, MessageType

    bc = _make_basic_component()
    handler = _make_handler(bc)

    messages = [
        (
            MessageType.REGISTRATION,
            MessageSubType.REGISTERED,
            MessageSubSubType.NONE,
            {"taskExecutorID": "te1"},
            "handleRegistered",
        ),
        (
            MessageType.PLACEMENT,
            MessageSubType.LOOKUP,
            MessageSubSubType.NONE,
            {"taskExecutorAddr": ("1.1.1.1", 1), "taskToken": "tok"},
            "handleTaskExecutorInfo",
        ),
        (
            MessageType.DATA,
            MessageSubType.INTERMEDIATE_DATA,
            MessageSubSubType.NONE,
            {"intermediateData": 1},
            "handleData",
        ),
        (
            MessageType.ACKNOWLEDGEMENT,
            MessageSubType.WAIT,
            MessageSubSubType.NONE,
            {"waitTimeout": 1},
            "handleWait",
        ),
        (
            MessageType.PLACEMENT,
            MessageSubType.REUSE,
            MessageSubSubType.NONE,
            {
                "userID": "u1",
                "taskName": "n",
                "taskToken": "tok",
                "childrenTaskTokens": [],
            },
            "reRegister",
        ),
    ]
    patched = {
        name: Mock()
        for name in (
            "handleRegistered",
            "handleTaskExecutorInfo",
            "handleData",
            "handleWait",
            "reRegister",
        )
    }
    for name, mock in patched.items():
        setattr(handler, name, mock)

    for mtype, msub, msubsub, data, expected in messages:
        msg = _make_message(mtype, msub, msubsub, data, ("10.0.0.1", 1000))
        handler.handleMessage(msg)
        for name, mock in patched.items():
            if name == expected:
                mock.assert_called_once_with(msg)
            else:
                mock.assert_not_called()
        for mock in patched.values():
            mock.reset_mock()


def test_handle_message_ignores_unknown_type(fake_env, utils_importer):
    utils_importer("taskExecutor")
    from utils.types import MessageSubType, MessageType

    bc = _make_basic_component()
    handler = _make_handler(bc)
    handler.handleRegistered = Mock()
    handler.handleData = Mock()

    msg = _make_message(
        MessageType.LOG,
        MessageSubType.STOP,
        None,
        {"reason": "x"},
        ("10.0.0.1", 1000),
    )
    handler.handleMessage(msg)
    handler.handleRegistered.assert_not_called()
    handler.handleData.assert_not_called()


# ---------------------------------------------------------------------------
# handleRegistered
# ---------------------------------------------------------------------------


def test_handle_registered_updates_identity(fake_env, utils_importer):
    utils_importer("taskExecutor")
    from utils.taskExecutor.messageHandler.handler import (
        TaskExecutorMessageHandler,
    )
    from utils.types import (
        Component,
        ComponentRole,
        MessageSubSubType,
        MessageSubType,
        MessageType,
    )

    bc = _make_basic_component()
    reg = _make_registration_manager(bc)
    cm = SimpleNamespace(tryRenamingContainerName=Mock())
    task = Mock()
    task.medianProcessingTime = SimpleNamespace(taskExecutorName="old")
    handler = TaskExecutorMessageHandler(cm, bc, task, reg)

    source = Component(role=ComponentRole.MASTER, addr=("10.0.0.1", 1000))
    msg = _make_message(
        MessageType.REGISTRATION,
        MessageSubType.REGISTERED,
        MessageSubSubType.NONE,
        {
            "taskExecutorID": "te1",
            "actorHostID": "host1",
            "name": "te-1",
            "nameConsistent": "cons",
            "nameLogPrinting": "printname",
        },
        ("10.0.0.1", 1000),
    )
    msg.source = source
    handler.handleRegistered(msg)

    assert bc.master is source
    assert bc.name == "te-1"
    assert bc.nameLogPrinting == "printname"
    assert task.medianProcessingTime.taskExecutorName == "te-1"
    cm.tryRenamingContainerName.assert_called_once_with(newName="printname")
    assert bc.isRegistered.is_set()
    # lookupChildren (no children) emits a READY acknowledgement
    assert bc.sent[-1]["messageType"] == MessageType.ACKNOWLEDGEMENT
    assert bc.sent[-1]["messageSubType"] == MessageSubType.READY


# ---------------------------------------------------------------------------
# handleTaskExecutorInfo
# ---------------------------------------------------------------------------


def test_handle_task_executor_info_records_address(fake_env, utils_importer):
    utils_importer("taskExecutor")
    from utils.types import MessageSubSubType, MessageSubType, MessageType

    bc = _make_basic_component()
    reg = _make_registration_manager(bc, children=["a"])
    handler = _make_handler(bc, registration_manager=reg)

    msg = _make_message(
        MessageType.PLACEMENT,
        MessageSubType.LOOKUP,
        MessageSubSubType.NONE,
        {"taskExecutorAddr": ("10.0.0.9", 5000), "taskToken": "a"},
        ("10.0.0.1", 1000),
    )
    handler.handleTaskExecutorInfo(msg)
    assert reg.childrenAddresses["a"] == ("10.0.0.9", 5000)


def test_handle_task_executor_info_ignores_unknown_token(
    fake_env, utils_importer
):
    utils_importer("taskExecutor")
    from utils.types import MessageSubSubType, MessageSubType, MessageType

    bc = _make_basic_component()
    reg = _make_registration_manager(bc, children=["a"])
    handler = _make_handler(bc, registration_manager=reg)

    msg = _make_message(
        MessageType.PLACEMENT,
        MessageSubType.LOOKUP,
        MessageSubSubType.NONE,
        {"taskExecutorAddr": ("10.0.0.9", 5000), "taskToken": "unknown"},
        ("10.0.0.1", 1000),
    )
    handler.handleTaskExecutorInfo(msg)
    assert reg.childrenAddresses == {}


def test_handle_task_executor_info_waits_for_all_children(
    fake_env, utils_importer
):
    utils_importer("taskExecutor")
    from utils.types import MessageSubSubType, MessageSubType, MessageType

    bc = _make_basic_component()
    reg = _make_registration_manager(bc, children=["a", "b", "c"])
    reg.childrenAddresses = {"a": ("10.0.0.1", 5000)}
    handler = _make_handler(bc, registration_manager=reg)

    msg = _make_message(
        MessageType.PLACEMENT,
        MessageSubType.LOOKUP,
        MessageSubSubType.NONE,
        {"taskExecutorAddr": ("10.0.0.9", 5000), "taskToken": "b"},
        ("10.0.0.1", 1000),
    )
    handler.handleTaskExecutorInfo(msg)
    # b recorded but c is still missing -> no completion action
    assert set(reg.childrenAddresses.keys()) == {"a", "b"}


# ---------------------------------------------------------------------------
# handleData
# ---------------------------------------------------------------------------


def test_handle_data_forwards_to_children(fake_env, utils_importer):
    utils_importer("taskExecutor")
    from utils.types import MessageSubSubType, MessageSubType, MessageType

    bc = _make_basic_component()
    reg = _make_registration_manager(bc, children=["a", "b"])
    reg.childrenAddresses = {"a": ("10.0.0.9", 5000), "b": ("10.0.0.10", 5000)}
    task = Mock()
    task.exec = Mock(return_value={"partial": 7})
    handler = _make_handler(bc, registration_manager=reg, task=task)

    msg = _make_message(
        MessageType.DATA,
        MessageSubType.INTERMEDIATE_DATA,
        MessageSubSubType.NONE,
        {"intermediateData": {"raw": 1}, "k": "v"},
        ("10.0.0.1", 1000),
    )
    msg.receivedAtLocalTimestamp = 0.0
    with patch(
        "utils.taskExecutor.messageHandler.handler.time", Mock(return_value=1.0)
    ):
        handler.handleData(msg)

    task.exec.assert_called_once_with({"raw": 1})
    task.updateProcessingTime.assert_called_once_with(1000.0)
    sent = bc.sent
    assert len(sent) == 2
    assert all(m["messageType"] == MessageType.DATA for m in sent)
    assert all(
        m["messageSubType"] == MessageSubType.INTERMEDIATE_DATA for m in sent
    )
    assert {m["destination"].addr for m in sent} == {
        ("10.0.0.9", 5000),
        ("10.0.0.10", 5000),
    }
    assert sent[0]["data"]["intermediateData"] == {"partial": 7}


def test_handle_data_sends_final_result_to_master(fake_env, utils_importer):
    utils_importer("taskExecutor")
    from utils.types import MessageSubSubType, MessageSubType, MessageType

    bc = _make_basic_component()
    reg = _make_registration_manager(bc)
    task = Mock()
    task.exec = Mock(return_value={"final": 42})
    handler = _make_handler(bc, registration_manager=reg, task=task)

    msg = _make_message(
        MessageType.DATA,
        MessageSubType.INTERMEDIATE_DATA,
        MessageSubSubType.NONE,
        {"intermediateData": {"raw": 1}},
        ("10.0.0.1", 1000),
    )
    msg.receivedAtLocalTimestamp = 0.0
    with patch(
        "utils.taskExecutor.messageHandler.handler.time", Mock(return_value=2.0)
    ):
        handler.handleData(msg)

    assert len(bc.sent) == 1
    sent = bc.sent[0]
    assert sent["messageType"] == MessageType.DATA
    assert sent["messageSubType"] == MessageSubType.FINAL_RESULT
    assert sent["destination"] is bc.master
    assert "intermediateData" not in sent["data"]
    assert sent["data"]["finalResult"] == {"final": 42}


def test_handle_data_skips_when_task_returns_none(fake_env, utils_importer):
    utils_importer("taskExecutor")
    from utils.types import MessageSubSubType, MessageSubType, MessageType

    bc = _make_basic_component()
    reg = _make_registration_manager(bc)
    reg.childrenAddresses = {"a": ("10.0.0.9", 5000)}
    task = Mock()
    task.exec = Mock(return_value=None)
    handler = _make_handler(bc, registration_manager=reg, task=task)

    msg = _make_message(
        MessageType.DATA,
        MessageSubType.INTERMEDIATE_DATA,
        MessageSubSubType.NONE,
        {"intermediateData": {"raw": 1}},
        ("10.0.0.1", 1000),
    )
    with patch(
        "utils.taskExecutor.messageHandler.handler.time", Mock(return_value=1.0)
    ):
        handler.handleData(msg)
    task.updateProcessingTime.assert_called_once()
    assert bc.sent == []


# ---------------------------------------------------------------------------
# handleWait
# ---------------------------------------------------------------------------


def test_handle_wait_returns_when_registered_during_wait(
    fake_env, utils_importer
):
    utils_importer("taskExecutor")
    from utils.types import MessageSubSubType, MessageSubType, MessageType

    bc = _make_basic_component()
    handler = _make_handler(bc)

    msg = _make_message(
        MessageType.ACKNOWLEDGEMENT,
        MessageSubType.WAIT,
        MessageSubSubType.NONE,
        {"waitTimeout": 5},
        ("10.0.0.1", 1000),
    )

    with patch(
        "utils.taskExecutor.messageHandler.handler.sleep",
        side_effect=lambda *a, **k: bc.isRegistered.set(),
    ):
        handler.handleWait(msg)

    assert bc.isRegistered.is_set()
    assert any(
        m["messageType"] == MessageType.ACKNOWLEDGEMENT
        and m["messageSubType"] == MessageSubType.WAITING
        for m in bc.sent
    )
    assert not any(m["messageType"] == MessageType.TERMINATION for m in bc.sent)


def test_handle_wait_terminates_on_timeout(fake_env, utils_importer):
    """The park is non-blocking, and an unreused one ends at its deadline.

    The wait used to run inline in the message handler, which is also the thread
    that reads a REUSE message: a parked executor was deaf to the very message
    the pool sends it. The handler now returns at once and a watcher ends the
    park, so this test waits for the watcher instead of for the handler.
    """
    import time

    utils_importer("taskExecutor")
    from utils.types import MessageSubSubType, MessageSubType, MessageType

    bc = _make_basic_component()
    handler = _make_handler(bc)

    msg = _make_message(
        MessageType.ACKNOWLEDGEMENT,
        MessageSubType.WAIT,
        MessageSubSubType.NONE,
        {"waitTimeout": 1},
        ("10.0.0.1", 1000),
    )
    handler.handleWait(msg)

    # The handler returned without waiting: the acknowledgement is out already.
    assert not bc.isRegistered.is_set()
    assert any(
        m["messageType"] == MessageType.ACKNOWLEDGEMENT
        and m["messageSubType"] == MessageSubType.WAITING
        for m in bc.sent
    )

    deadline = time.time() + 5.0
    exit_msg = []
    while time.time() < deadline and not exit_msg:
        exit_msg = [
            m
            for m in bc.sent
            if m["messageType"] == MessageType.TERMINATION
            and m["messageSubType"] == MessageSubType.EXIT
        ]
        time.sleep(0.05)
    assert len(exit_msg) == 1
    assert exit_msg[0]["data"] == {"reason": "Be idle more than 1 seconds"}


def test_handle_wait_skips_park_when_available_memory_low(
    fake_env, utils_importer, monkeypatch
):
    utils_importer("taskExecutor")
    from utils.types import MessageSubSubType, MessageSubType, MessageType

    monkeypatch.delenv("FB6_MIN_PARK_AVAIL_MB", raising=False)
    bc = _make_basic_component()
    handler = _make_handler(bc)

    msg = _make_message(
        MessageType.ACKNOWLEDGEMENT,
        MessageSubType.WAIT,
        MessageSubSubType.NONE,
        {"waitTimeout": 30},
        ("10.0.0.1", 1000),
    )

    with patch(
        "utils.taskExecutor.messageHandler.handler.virtual_memory",
        return_value=SimpleNamespace(available=128 * 1024 * 1024),
    ):
        handler.handleWait(msg)

    assert not bc.isRegistered.is_set()
    assert not any(
        m["messageType"] == MessageType.ACKNOWLEDGEMENT
        and m["messageSubType"] == MessageSubType.WAITING
        for m in bc.sent
    )
    assert len(bc.sent) == 1
    assert bc.sent[0]["messageType"] == MessageType.TERMINATION
    assert bc.sent[0]["messageSubType"] == MessageSubType.EXIT
    assert bc.sent[0]["data"] == {
        "reason": "Low host memory available; skipping idle park"
    }
    assert bc.sent[0]["destination"] is bc.master


def test_handle_wait_low_memory_guard_disabled_when_zero(
    fake_env, utils_importer, monkeypatch
):
    utils_importer("taskExecutor")
    from utils.types import MessageSubSubType, MessageSubType, MessageType

    monkeypatch.setenv("FB6_MIN_PARK_AVAIL_MB", "0")
    bc = _make_basic_component()
    handler = _make_handler(bc)

    msg = _make_message(
        MessageType.ACKNOWLEDGEMENT,
        MessageSubType.WAIT,
        MessageSubSubType.NONE,
        {"waitTimeout": 5},
        ("10.0.0.1", 1000),
    )

    with (
        patch(
            "utils.taskExecutor.messageHandler.handler.virtual_memory",
            return_value=SimpleNamespace(available=32 * 1024 * 1024),
        ),
        patch(
            "utils.taskExecutor.messageHandler.handler.sleep",
            side_effect=lambda *a, **k: bc.isRegistered.set(),
        ),
    ):
        handler.handleWait(msg)

    assert any(
        m["messageType"] == MessageType.ACKNOWLEDGEMENT
        and m["messageSubType"] == MessageSubType.WAITING
        for m in bc.sent
    )
    assert not any(m["messageType"] == MessageType.TERMINATION for m in bc.sent)


def test_poll_and_exit_when_idle_backs_off_after_fast_window(
    fake_env, utils_importer, monkeypatch
):
    utils_importer("taskExecutor")
    import utils.taskExecutor.messageHandler.handler as handler_mod
    from utils.types import MessageSubType, MessageType

    bc = _make_basic_component()
    handler = _make_handler(bc)
    clock = [0.0]
    sleeps: list[float] = []

    def fake_time():
        return clock[0]

    def fake_sleep(dt: float):
        sleeps.append(round(dt, 4))
        clock[0] += dt

    monkeypatch.setattr(handler_mod, "time", fake_time)
    monkeypatch.setattr(handler_mod, "sleep", fake_sleep)

    deadline = 5.4
    handler._idleDeadline = deadline
    handler._pollAndExitWhenIdle(deadline=deadline, waitTimeout=5)

    # First 3.0s poll at 0.2s (15 sleeps of 0.2s), then back off to 1.0s,
    # clamping the final sleep so it never sleeps past deadline.
    assert sleeps[:15] == [0.2] * 15
    assert sleeps[15:17] == [1.0, 1.0]
    assert sleeps[-1] == 0.4
    assert round(clock[0], 4) == deadline
    exits = [
        m
        for m in bc.sent
        if m["messageType"] == MessageType.TERMINATION
        and m["messageSubType"] == MessageSubType.EXIT
    ]
    assert len(exits) == 1
    assert exits[0]["data"] == {"reason": "Be idle more than 5 seconds"}


# ---------------------------------------------------------------------------
# reRegister
# ---------------------------------------------------------------------------


def test_re_register_resends_registration(fake_env, utils_importer):
    utils_importer("taskExecutor")
    from utils.types import (
        MessageSubSubType,
        MessageSubType,
        MessageType,
    )

    bc = _make_basic_component()
    reg = Mock()
    handler = _make_handler(bc, registration_manager=reg)

    msg = _make_message(
        MessageType.PLACEMENT,
        MessageSubType.REUSE,
        MessageSubSubType.NONE,
        {
            "userID": "u2",
            "taskName": "n2",
            "taskToken": "t2",
            "childrenTaskTokens": ["c1"],
        },
        ("10.0.0.1", 1000),
    )
    handler.reRegister(msg)

    reg.setCredentials.assert_called_once_with(
        userID="u2",
        taskName="n2",
        taskToken="t2",
        childrenTaskTokens=["c1"],
        actorID=None,
    )
    reg.registerAt.assert_called_once_with(
        userID="u2",
        taskName="n2",
        taskToken="t2",
        masterAddr=bc.master.addr,
        isReRegister=True,
    )
    bc.debugLogger.info.assert_called_once()


def test_task_executor_reuse_message_carries_the_new_actor(
    fake_env, utils_importer
):
    """Cross-actor reuse on one host: the executor must adopt the new actor.

    The master's pool is keyed by host, so a parked executor can be handed to a
    different actor that shares the host. Its registration would then claim the
    actor it was first spawned for, and the READY it sends would resolve to the
    wrong one.
    """
    utils_importer("taskExecutor")
    from utils.types import (
        MessageSubSubType,
        MessageSubType,
        MessageType,
    )

    bc = _make_basic_component()
    reg = Mock()
    handler = _make_handler(bc, registration_manager=reg)

    msg = _make_message(
        MessageType.PLACEMENT,
        MessageSubType.REUSE,
        MessageSubSubType.NONE,
        {
            "userID": "u2",
            "taskName": "n2",
            "taskToken": "t2",
            "actorID": "a9",
            "childrenTaskTokens": [],
        },
        ("10.0.0.1", 1000),
    )
    handler.reRegister(msg)

    assert reg.setCredentials.call_args.kwargs["actorID"] == "a9"


# ---------------------------------------------------------------------------
# RegistrationManager
# ---------------------------------------------------------------------------


def test_registration_manager_constructor_and_credentials(
    fake_env, utils_importer
):
    utils_importer("taskExecutor")
    bc = _make_basic_component()
    reg = _make_registration_manager(bc, children=["c1", "c2"])

    assert reg.userID == "u1"
    assert reg.actorID == "a1"
    assert reg.taskName == "ntask"
    assert reg.taskToken == "tok"
    assert reg.childrenTaskTokens == ["c1", "c2"]
    assert reg.totalCPUCores == 4
    assert reg.cpuFreq == 2400.0

    reg.setCredentials(
        userID="u2", taskName="n2", taskToken="t2", childrenTaskTokens=["c3"]
    )
    assert (reg.userID, reg.taskName, reg.taskToken) == ("u2", "n2", "t2")
    assert reg.childrenTaskTokens == ["c3"]
    # no actorID given: the actor this process was spawned for is kept
    assert reg.actorID == "a1"
    # a reuse from another actor on the same host replaces it, so the next
    # registration claims the actor that actually owns this placement
    reg.setCredentials(
        userID="u3",
        taskName="n2",
        taskToken="t3",
        childrenTaskTokens=[],
        actorID="a9",
    )
    assert reg.actorID == "a9"


def test_registration_manager_register_at(fake_env, utils_importer):
    utils_importer("taskExecutor")
    from utils.types import MessageSubType, MessageType

    bc = _make_basic_component()
    reg = _make_registration_manager(bc)

    reg.registerAt(
        userID="u1",
        taskName="ntask",
        taskToken="tok",
        masterAddr=bc.master.addr,
    )

    sent = bc.sent[-1]
    assert sent["messageType"] == MessageType.REGISTRATION
    assert sent["messageSubType"] == MessageSubType.REGISTER
    assert sent["destination"] is bc.master
    assert sent["data"] == {
        "userID": "u1",
        "actorID": "a1",
        "taskName": "ntask",
        "taskToken": "tok",
        "domainName": "mydomain",
        # where the executor listens, so the master can address it later: the
        # socket a registration arrives on is an ephemeral port
        "bindAddr": list(bc.addr),
    }


def test_registration_manager_register_at_re_register(fake_env, utils_importer):
    utils_importer("taskExecutor")
    from utils.types import ComponentRole, MessageType

    bc = _make_basic_component()
    bc.isRegistered.set()
    reg = _make_registration_manager(bc)

    reg.registerAt(
        userID="u1",
        taskName="ntask",
        taskToken="tok",
        masterAddr=("10.0.0.99", 1000),
        isReRegister=True,
    )

    assert not bc.isRegistered.is_set()
    assert bc.master.role == ComponentRole.MASTER
    assert bc.master.addr == ("10.0.0.99", 1000)
    assert bc.sent[-1]["messageType"] == MessageType.REGISTRATION
    assert bc.sent[-1]["destination"] is bc.master


def test_registration_manager_lookup_children_ready(fake_env, utils_importer):
    utils_importer("taskExecutor")
    from utils.types import MessageSubType, MessageType

    bc = _make_basic_component()
    reg = _make_registration_manager(bc)  # no children

    reg.lookupChildren()

    sent = bc.sent[-1]
    assert sent["messageType"] == MessageType.ACKNOWLEDGEMENT
    assert sent["messageSubType"] == MessageSubType.READY
    assert sent["data"] == {"taskToken": "tok"}
    bc.debugLogger.debug.assert_called_once()


def test_registration_manager_lookup_children_fills_missing(
    fake_env, utils_importer
):
    utils_importer("taskExecutor")
    from utils.types import MessageSubType, MessageType

    bc = _make_basic_component()
    reg = _make_registration_manager(bc, children=["a", "b"])
    reg.childrenAddresses = {"a": ("10.0.0.9", 5000)}
    bc.sent = []

    def send_lookup(**kwargs):
        bc.sent.append(kwargs)
        if kwargs.get("messageSubType") == MessageSubType.LOOKUP:
            reg.childrenAddresses["b"] = ("10.0.0.10", 5000)

    bc.sendMessage = send_lookup
    with patch("utils.taskExecutor.registration.manager.sleep"):
        reg.lookupChildren()

    lookups = [
        m
        for m in bc.sent
        if m["messageType"] == MessageType.PLACEMENT
        and m["messageSubType"] == MessageSubType.LOOKUP
    ]
    assert len(lookups) == 1
    assert lookups[0]["data"] == {"taskToken": "b"}
    ready = [
        m
        for m in bc.sent
        if m["messageType"] == MessageType.ACKNOWLEDGEMENT
        and m["messageSubType"] == MessageSubType.READY
    ]
    assert len(ready) == 1


# ---------------------------------------------------------------------------
# NaiveFormula3
# ---------------------------------------------------------------------------


def test_naive_formula3_accumulates_then_computes(fake_env, utils_importer):
    utils_importer("taskExecutor")
    from utils.taskExecutor.tasks.naiveFormula3 import NaiveFormula3

    task = NaiveFormula3()

    assert task.exec({"resultPart0": 1}) is None
    assert task.resultPart0 == 1
    assert task.resultPart1 is None

    assert task.exec({"resultPart1": 2}) is None
    assert task.resultPart1 == 2
    assert task.resultPart2 is None

    out = task.exec({"resultPart2": 3})
    assert out == {
        "resultPart0": 1,
        "resultPart1": 2,
        "resultPart2": 3,
        "finalResult": 6,
    }


def test_naive_formula3_returns_none_without_parts(fake_env, utils_importer):
    utils_importer("taskExecutor")
    from utils.taskExecutor.tasks.naiveFormula3 import NaiveFormula3

    # no partial result ever provided -> early return, no mutation
    out = NaiveFormula3().exec({"a": 1})
    assert out is None


def test_naive_formula3_single_call_with_all_parts(fake_env, utils_importer):
    utils_importer("taskExecutor")
    from utils.taskExecutor.tasks.naiveFormula3 import NaiveFormula3

    out = NaiveFormula3().exec(
        {"resultPart0": 2, "resultPart1": 3, "resultPart2": 4}
    )
    assert out["finalResult"] == 9


# ---------------------------------------------------------------------------
# reuse: the previous request's children are not this request's children
# ---------------------------------------------------------------------------


def test_set_credentials_forgets_the_previous_requests_children(
    fake_env, utils_importer
):
    """A reused executor must re-resolve its children for the new request.

    The addresses were kept, and for an application whose stage has the same
    number of children the counts already matched, so ``lookupChildren``
    reported ready with the addresses of processes that were serving the
    previous request. The executor then forwarded the new request's data to
    them and the request never produced a result. It did not show under a pinned
    placement only because there the children keep the same addresses.
    """
    utils_importer("taskExecutor")

    bc = _make_basic_component()
    reg = _make_registration_manager(bc, children=["old-child"])
    reg.childrenAddresses = {"old-child": ("10.0.0.1", 5000)}

    reg.setCredentials(
        userID="u2",
        taskName="NaiveFormula1",
        taskToken="new-child",
        childrenTaskTokens=["new-child"],
    )

    assert reg.childrenAddresses == {}
    assert reg.childrenTaskTokens == ["new-child"]


def test_reused_executor_looks_up_its_new_children(
    fake_env, utils_importer
):
    """After a reuse the executor asks the master where the new children are."""
    from unittest.mock import patch

    utils_importer("taskExecutor")
    # Import after the module swap: each container ships its own copy of the
    # enums, and comparing against another copy's members is never equal.
    from utils.types import MessageSubType, MessageType
    bc = _make_basic_component()
    reg = _make_registration_manager(bc, children=["old-child"])
    reg.childrenAddresses = {"old-child": ("10.0.0.1", 5000)}
    reg.setCredentials(
        userID="u2",
        taskName="NaiveFormula1",
        taskToken="new-child",
        childrenTaskTokens=["new-child"],
    )
    bc.sent.clear()

    # one iteration is enough: the test answers the lookup as the master would
    def answer(_seconds):
        reg.childrenAddresses["new-child"] = ("10.0.0.2", 5001)

    with patch(
        "utils.taskExecutor.registration.manager.sleep", side_effect=answer
    ):
        reg.lookupChildren()

    lookups = [m for m in bc.sent
               if m["messageType"] == MessageType.PLACEMENT
               and m["messageSubType"] == MessageSubType.LOOKUP]
    assert lookups and lookups[0]["data"]["taskToken"] == "new-child"
    # and the ready goes out only once the new child is known
    assert bc.sent[-1]["messageSubType"] == MessageSubType.READY


def test_reset_per_request_clears_the_processing_time_window(
    fake_env, utils_importer
):
    """The median uploaded for a stage must describe the current request.

    The executor uploads its processing-time median every thirty seconds; a
    reused process carried the previous request's samples into it, so the
    telemetry described neither request.
    """
    utils_importer("taskExecutor")
    from utils.taskExecutor.tasks.naiveFormula3 import NaiveFormula3

    task = NaiveFormula3()
    task.updateProcessingTime(12.5)
    assert task.medianProcessingTime.processingTime == 12.5
    task.resultPart0 = 1.0
    task.resultPart1 = 2.0
    task.resultPart2 = 3.0

    task.resetPerRequest()

    assert task.medianProcessingTime.processingTime == 0.0
    assert task.processingTime.index == 0
    assert (task.resultPart0, task.resultPart1, task.resultPart2) == (None, None, None)
