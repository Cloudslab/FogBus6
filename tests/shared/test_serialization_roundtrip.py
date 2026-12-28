"""Dict-based serialization round-trips (the real wire seam — no bytes codec).

Covers Component, Resources (CPU/Memory), MessageToSend, MessageReceived from
shared/sources/utils. The SerializableDictionary 'ABC' is decorative (Message
is instantiable), so we test the concrete classes only.
"""

from __future__ import annotations

_COMPONENT_DICT = {
    "role": "Master",
    "componentID": "c1",
    "addr": ["127.0.0.1", 5000],
    "name": "M1",
    "nameLogPrinting": "m1",
    "nameConsistent": "M1",
    "hostID": "h1",
}


def test_component_roundtrip(fake_env, utils_importer):
    utils_importer("master")
    from utils.types import Component

    c = Component.fromDict(_COMPONENT_DICT)
    assert c.toDict() == _COMPONENT_DICT
    assert c.toDict()["addr"] == ["127.0.0.1", 5000]
    # double round-trip is stable
    assert Component.fromDict(c.toDict()).toDict() == c.toDict()


def test_resources_roundtrip(fake_env, utils_importer):
    utils_importer("master")
    from utils.types import CPU, Memory, Resources

    r = Resources(
        cpu=CPU(
            cores=4, frequency=2400.0, utilization=0.5, utilizationPeak=0.8
        ),
        memory=Memory(maximum=8000, utilization=0.25, utilizationPeak=0.5),
    )
    d = r.toDict()
    assert Resources.fromDict(d).toDict() == d
    assert d["cpu"]["cores"] == 4
    assert d["memory"]["maximum"] == 8000


def test_message_to_send_roundtrip(fake_env, utils_importer):
    utils_importer("master")
    from utils.connection.message import MessageToSend

    d = {
        "type": "data",
        "subType": "default",
        "subSubType": "default",
        "data": {"k": "v"},
        "receivedAtLocalTimestamp": 0.0,
        "sentAtSourceTimestamp": 0.0,
        "destination": _COMPONENT_DICT,
    }
    m = MessageToSend.fromDict(d)
    assert m.toDict() == d


def test_message_to_send_does_not_restore_timestamps(fake_env, utils_importer):
    # characterization: Message.fromDict re-initializes the timestamps to 0.0
    utils_importer("master")
    from utils.connection.message import MessageToSend

    d = {
        "type": "data",
        "subType": "default",
        "subSubType": "default",
        "data": {},
        "receivedAtLocalTimestamp": 123.0,
        "sentAtSourceTimestamp": 456.0,
        "destination": _COMPONENT_DICT,
    }
    m = MessageToSend.fromDict(d)
    assert m.toDict()["receivedAtLocalTimestamp"] == 0.0
    assert m.toDict()["sentAtSourceTimestamp"] == 0.0


def test_message_received_roundtrip(fake_env, utils_importer):
    utils_importer("master")
    from utils.connection.message import MessageReceived

    d = {
        "type": "data",
        "subType": "default",
        "subSubType": "default",
        "data": {"k": "v"},
        "receivedAtLocalTimestamp": 0.0,
        "sentAtSourceTimestamp": 0.0,
        "source": _COMPONENT_DICT,
    }
    m = MessageReceived.fromDict(d)
    assert m.toDict() == d
    assert m.toDict()["source"]["componentID"] == "c1"
