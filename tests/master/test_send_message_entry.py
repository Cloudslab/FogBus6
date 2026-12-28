"""MessageSender: sendMessage queues a MessageToSend and deep-copies
destination.

MessageSender is instantiable headlessly (Component + DebugLogPrinter carry no
ABCMeta, so the abstract _receiving_helper does not block construction).
"""

from __future__ import annotations

import logging
from queue import Queue

_COMPONENT_DICT = {
    "role": "Actor",
    "componentID": "a1",
    "addr": ["127.0.0.1", 6000],
    "name": "A1",
    "nameLogPrinting": "a1",
    "nameConsistent": "A1",
    "hostID": "h1",
}


def _make_sender(master_utils):
    from utils.connection.messageSender import Connections, MessageSender
    from utils.types import ComponentRole

    return MessageSender(
        role=ComponentRole.MASTER,
        addr=("127.0.0.1", 1),
        logLevel=logging.DEBUG,
        messagesReceivedQueue=Queue(),
        conns=Connections(),
    )


def test_send_message_queues_and_copies_destination(master_utils):
    from utils.connection.message import MessageToSend
    from utils.types import Component, MessageType

    sender = _make_sender(master_utils)
    dest = Component.fromDict(_COMPONENT_DICT)
    sender.sendMessage(
        data={"k": "v"}, destination=dest, messageType=MessageType.DATA
    )

    assert sender.messagesToSendQueue.qsize() == 1
    msg, ignoreSocketError, showFailure = sender.messagesToSendQueue.get()
    assert isinstance(msg, MessageToSend)
    assert msg.sentAtSourceTimestamp > 0
    # destination was deep-copied through Component.fromDict
    assert msg.destination.toDict() == _COMPONENT_DICT


def test_send_message_entry_ignores_errors_by_default(master_utils):
    from utils.types import Component, MessageType

    sender = _make_sender(master_utils)
    dest = Component.fromDict(_COMPONENT_DICT)
    sender.sendMessage(data={}, destination=dest, messageType=MessageType.DATA)

    _, ignoreSocketError, showFailure = sender.messagesToSendQueue.get()
    assert ignoreSocketError is None  # falls back to the instance default
    assert showFailure is True
