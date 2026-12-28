"""Wire framing: 4-byte big-endian length + b',' + pickle.dumps(dict).

The send/receive helpers take the socket as an argument, so a duck-typed
FakeSocket avoids patching the socket module entirely.
"""

from __future__ import annotations

import pickle

import pytest


class FakeSocket:
    def __init__(self, recv_chunks=()):
        self.sent = []
        self._recv = list(recv_chunks)

    def sendall(self, data):
        self.sent.append(data)

    def recv(self, n):
        if not self._recv:
            return b""
        return self._recv.pop(0)


def _frame(payload_dict):
    body = pickle.dumps(payload_dict)
    return len(body).to_bytes(4, "big") + b"," + body


def test_send_message_frames_len_and_pickle(fake_env, utils_importer):
    utils_importer("master")
    from utils.connection.messageSender import send_message

    sock = FakeSocket()
    send_message(sock, {"a": 1})
    assert len(sock.sent) == 1
    payload = sock.sent[0]
    msg_len = int.from_bytes(payload[:4], "big")
    assert payload[4:5] == b","
    assert payload[5 : 5 + msg_len] == pickle.dumps({"a": 1})


def test_receive_message_roundtrip(fake_env, utils_importer):
    utils_importer("master")
    from utils.connection.messageSender import receive_message

    frame = _frame({"hello": "world"})
    d, msg_len, leftover = receive_message(b"", FakeSocket(recv_chunks=[frame]))
    assert d == {"hello": "world"}
    assert msg_len == len(pickle.dumps({"hello": "world"}))
    assert leftover == b""


def test_receive_message_split_recv(fake_env, utils_importer):
    utils_importer("master")
    from utils.connection.messageSender import receive_message

    frame = _frame({"x": list(range(50))})
    client = FakeSocket(recv_chunks=[frame[:7], frame[7:]])
    d, _, leftover = receive_message(b"", client)
    assert d["x"] == list(range(50))
    assert leftover == b""


def test_receive_message_with_preexisting_buffer(fake_env, utils_importer):
    utils_importer("master")
    from utils.connection.messageSender import receive_message

    frame = _frame({"n": 1})
    # buffer already holds the whole frame -> no recv needed
    client = FakeSocket(recv_chunks=[])
    d, msg_len, leftover = receive_message(frame, client)
    assert d == {"n": 1}
    assert leftover == b""


def test_receive_message_disconnect(fake_env, utils_importer):
    utils_importer("master")
    from utils.connection.messageSender import receive_message

    with pytest.raises(Exception, match="Connection disconnected"):
        receive_message(b"", FakeSocket(recv_chunks=[]))
