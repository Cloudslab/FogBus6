from enum import Enum, unique


@unique
class MessageSubSubType(Enum):
    NONE = ""
    DEFAULT = "default"
    EXPERIMENTAL = "experimental"
    RECEIVE = "receive"
    SEND = "send"
    RESULT = "result"
    TRY = "try"
