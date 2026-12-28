
from ....connection import MessageToSend
from ....types import Component, MessageSubType, MessageType


def terminateMessage(
        component: Component, reason: str = 'No Reason', data: dict = None) -> \
        MessageToSend:
    if data is None:
        data = {}
    data['reason'] = reason
    if 'packetSize' not in data:
        data['packetSize'] = 0
    messageToSend = MessageToSend(
        messageType=MessageType.TERMINATION,
        messageSubType=MessageSubType.STOP,
        data=data,
        destination=component)
    return messageToSend
