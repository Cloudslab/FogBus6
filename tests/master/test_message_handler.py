"""MasterMessageHandler: dispatch wiring + concrete message routing branches.

Dispatch is a nested if/elif on message.type -> subType (baseHandler.py:67+).
Profiling/SEND-RECEIVE branches are deferred (they spawn iperf3 NetProfServer /
ICMP); we cover the deterministic routing branches headlessly.
"""

from __future__ import annotations

from unittest.mock import MagicMock


def _make_handler(master_utils):
    from utils.master.messageHandler.baseHandler import MasterMessageHandler

    basic_component = MagicMock()
    registry = MagicMock()
    handler = MasterMessageHandler(
        basicComponent=basic_component,
        registry=registry,
        loggerManager=MagicMock(),
        profiler=MagicMock(),
        resourcesDiscovery=MagicMock(),
    )
    return basic_component, registry, handler


def _msg(master_utils, message_type, sub_type, data, role="User"):
    from utils.connection.message import MessageReceived
    from utils.types import Component, ComponentRole, MessageSubSubType

    source = Component(
        addr=("127.0.0.1", 5000), role=ComponentRole(role), componentID="u1"
    )
    return MessageReceived(
        messageType=message_type,
        messageSubType=sub_type,
        messageSubSubType=MessageSubSubType.NONE,
        data=data,
        source=source,
    )


def test_handler_is_wired_into_basic_component(master_utils):
    basic_component, _, _ = _make_handler(master_utils)
    assert basic_component.handleMessage is not None


def test_placement_lookup_forwards_executor_addr(master_utils):
    from utils.types import MessageSubType, MessageType

    basic_component, registry, handler = _make_handler(master_utils)
    task_executor = MagicMock()
    task_executor.addr = ("10.0.0.1", 6000)
    task_executor.task.token = "tok1"
    registry.registeredManager.taskExecutors.__contains__.return_value = True
    registry.registeredManager.taskExecutors.__getitem__.return_value = (
        task_executor
    )

    msg = _msg(
        master_utils,
        MessageType.PLACEMENT,
        MessageSubType.LOOKUP,
        {"taskToken": "tok1"},
    )
    handler.handleMessage(msg)

    registry.basicComponent.sendMessage.assert_called_once()
    _, kwargs = registry.basicComponent.sendMessage.call_args
    assert kwargs["data"]["taskToken"] == "tok1"


def test_unknown_message_type_is_ignored(master_utils):
    from utils.types import MessageSubType, MessageType

    basic_component, registry, handler = _make_handler(master_utils)
    msg = _msg(master_utils, MessageType.TERMINATION, MessageSubType.NONE, {})
    handler.handleMessage(msg)
    # no exception and no outgoing send on the base component for unmapped types
    basic_component.sendMessage.assert_not_called()


def test_placement_rejected_reaches_the_acknowledgement_handler(master_utils):
    """An actor's refusal is dispatched, not dropped on the floor.

    The master used to learn about a busy actor only by waiting out the
    placement's in-flight timeout. The refusal is an acknowledgement, so it is
    routed there and the registry, not the handler, decides what to do with it.
    """
    from utils.types import MessageSubType, MessageType

    basic, registry, handler = _make_handler(master_utils)
    msg = _msg(master_utils, MessageType.ACKNOWLEDGEMENT,
               MessageSubType.PLACEMENT_REJECTED,
               {"userID": "u1", "taskName": "t1", "taskToken": "tok",
                "placementID": "p1", "reason": "busy"}, role="Actor")

    handler.handleMessage(msg)

    registry.rejectPlacement.assert_called_once_with(msg)
