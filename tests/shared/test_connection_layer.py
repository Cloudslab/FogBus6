"""Behavior tests for the shared connection/component layer.

Covers messageSender, messageReceiver, basicMessageHandler (socket framing,
connection lifecycle, receive/send loops, handler dispatch), plus the pure
helpers they depend on: sequenceMedian, pairsMedian, request, and
periodicTaskRunner.

Strategy:
- ``master_utils`` fixture reloads the shared ``utils`` package so every test
  imports the canonical copy from containers/master/sources.
- ``terminate()`` calls ``os._exit(0)`` so it is always mocked in modules under
  test before a code path can reach it.
- Real sockets are used for the actual network boundaries (serve/messageSender
  loops, create_socket); in-memory FakeSocket drives the framing helpers and
  Connection tasks. Loops that never return run in daemon threads so the test
  process can still exit.
"""

from __future__ import annotations

import logging
import pickle
import queue
import socket
import ssl
import threading
import time
from unittest import mock

import pytest


# --------------------------------------------------------------------------- #
# framing helpers
# --------------------------------------------------------------------------- #
class FakeSocket:
    """Duck-typed socket: recv pops queued chunks, sendall records bytes."""

    def __init__(self, recv_chunks=()):
        self.sent = []
        self.closed = False
        self._recv = list(recv_chunks)

    def sendall(self, data):
        self.sent.append(data)

    def recv(self, n):
        if not self._recv:
            return b""
        return self._recv.pop(0)

    def close(self):
        self.closed = True


def _frame(payload_dict):
    body = pickle.dumps(payload_dict)
    return len(body).to_bytes(4, "big") + b"," + body


def _wait_for(cond, timeout=4.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(0.01)
    return False


def _component_dict(role="Actor", addr=("127.0.0.1", 6000), suffix="a"):
    return {
        "role": role,
        "componentID": suffix,
        "addr": list(addr),
        "name": f"{role}_{suffix}",
        "nameLogPrinting": suffix,
        "nameConsistent": f"{role}_{suffix}",
        "hostID": f"h{suffix}",
    }


# --------------------------------------------------------------------------- #
# sequenceMedian
# --------------------------------------------------------------------------- #
def test_sequence_median_default_init(master_utils):
    from utils.types.basic.sequenceMedian import SequenceMedian

    sm = SequenceMedian()
    assert sm.index == 0
    assert sm.maxRecordNumber == 100
    assert sm.sequence == [0] * 100
    assert sm._updated is False


def test_sequence_median_with_preseeded_sequence(master_utils):
    from utils.types.basic.sequenceMedian import SequenceMedian

    sm = SequenceMedian(sequence=[4, 1, 9], maxRecordNumber=10)
    assert sm.index == 3
    assert sm.sequence == [4, 1, 9]


def test_sequence_median_update_tracks_index(master_utils):
    from utils.types.basic.sequenceMedian import SequenceMedian

    sm = SequenceMedian(maxRecordNumber=5)
    sm.update(7)
    assert sm.index == 1
    assert sm.sequence[0] == 7
    assert sm._updated is True
    sm.update(2)
    assert sm.index == 2
    assert sm.sequence[1] == 2


def test_sequence_median_update_wraps_around(master_utils):
    from utils.types.basic.sequenceMedian import SequenceMedian

    sm = SequenceMedian(maxRecordNumber=3)
    for v in (1, 2, 3, 4):
        sm.update(v)
    # index wraps 0 -> 1 -> 2 -> 0 -> 1
    assert sm.index == 1
    assert sm.sequence == [4, 2, 3]


def test_sequence_median_odd_length(master_utils):
    from utils.types.basic.sequenceMedian import SequenceMedian

    sm = SequenceMedian(maxRecordNumber=10)
    for v in (30, 10, 20):
        sm.update(v)
    assert sm.median() == 20  # middle of sorted [10, 20, 30]


def test_sequence_median_even_length_returns_upper_middle(master_utils):
    from utils.types.basic.sequenceMedian import SequenceMedian

    sm = SequenceMedian(maxRecordNumber=10)
    for v in (4, 2, 3, 1):
        sm.update(v)
    # sorted [1, 2, 3, 4], len >> 1 == 2 -> index 2 == 3
    assert sm.median() == 3


def test_sequence_median_unused_returns_first_slot(master_utils):
    from utils.types.basic.sequenceMedian import SequenceMedian

    sm = SequenceMedian(sequence=[5], maxRecordNumber=3)
    # no update ever happened: index == 0 and _updated False -> first slot
    assert sm.median() == 5


def test_sequence_median_never_updated_returns_initial_zero(master_utils):
    from utils.types.basic.sequenceMedian import SequenceMedian

    sm = SequenceMedian()
    assert sm.median() == 0  # index 0, never updated -> returns sequence[0]


def test_sequence_median_full_cycle_drops_last_slot(master_utils):
    from utils.types.basic.sequenceMedian import SequenceMedian

    sm = SequenceMedian(maxRecordNumber=3)
    for v in (1, 2, 3):
        sm.update(v)  # index wraps back to 0
    # updated and index == 0 -> median over sequence[:-1] == [1, 2] -> upper 2
    assert sm.median() == 2


def test_sequence_median_str(master_utils):
    from utils.types.basic.sequenceMedian import SequenceMedian

    sm = SequenceMedian(maxRecordNumber=4)
    for v in (10, 40, 20):
        sm.update(v)
    assert str(sm) == "20"


# --------------------------------------------------------------------------- #
# pairsMedian
# --------------------------------------------------------------------------- #
def test_pairs_median_missing_key_creates_sequence(master_utils):
    from utils.types.basic.pairsMedian import PairsMedian
    from utils.types.basic.sequenceMedian import SequenceMedian

    pm = PairsMedian()
    assert "a" not in pm
    sm = pm["a"]
    assert isinstance(sm, SequenceMedian)
    assert "a" in pm
    # accessing twice returns the same stored object
    assert pm["a"] is sm


def test_pairs_median_calculate_all(master_utils):
    from utils.types.basic.pairsMedian import PairsMedian

    pm = PairsMedian()
    pm["a"].update(10)
    pm["a"].update(30)
    pm["b"].update(5)
    out = pm.calculateAll()
    # even-length sequences take the upper middle: [10, 30] -> 30
    assert out == {"a": 30, "b": 5}
    # empty pairs -> empty dict, no exception
    assert PairsMedian().calculateAll() == {}


# --------------------------------------------------------------------------- #
# request
# --------------------------------------------------------------------------- #
def test_connection_request_stores_socket_and_addr(master_utils):
    from utils.connection.request import ConnectionRequest

    req = ConnectionRequest(
        clientSocket="sock-obj", clientAddr=("127.0.0.1", 7000)
    )
    assert req.clientSocket == "sock-obj"
    assert req.clientAddr == ("127.0.0.1", 7000)


# --------------------------------------------------------------------------- #
# messageSender framing edge cases
# --------------------------------------------------------------------------- #
def test_receive_message_partial_header_then_body(master_utils):
    from utils.connection.messageSender import receive_message

    frame = _frame({"a": 1})
    client = FakeSocket(recv_chunks=[frame[:5], frame[5:]])
    d, msg_len, leftover = receive_message(b"", client)
    assert d == {"a": 1}
    assert msg_len == len(pickle.dumps({"a": 1}))
    assert leftover == b""


def test_receive_message_overread_leaves_second_frame_in_buffer(master_utils):
    from utils.connection.messageSender import receive_message

    body = pickle.dumps({"a": 1})
    frame = len(body).to_bytes(4, "big") + b"," + body
    extra = _frame({"b": 2})
    # single recv carries the whole first frame plus a second, unrelated frame
    client = FakeSocket(recv_chunks=[frame + extra])
    d, msg_len, leftover = receive_message(b"", client)
    assert d == {"a": 1}
    assert leftover == extra


def test_receive_message_tail_plus_next_frame_in_one_recv(master_utils):
    from utils.connection.messageSender import receive_message

    body = pickle.dumps({"a": 1})
    frame = len(body).to_bytes(4, "big") + b"," + body
    extra = _frame({"b": 2})
    # first recv gives only the 5-byte header, second gives body + extra frame
    client = FakeSocket(recv_chunks=[frame[:5], body + extra])
    d, msg_len, leftover = receive_message(b"", client)
    assert d == {"a": 1}
    assert leftover == extra


def test_receive_message_disconnect_mid_body(master_utils):
    from utils.connection.messageSender import receive_message

    body = pickle.dumps({"a": 1})
    header = len(body).to_bytes(4, "big") + b","
    # header arrives, then the peer disconnects before the body
    client = FakeSocket(recv_chunks=[header])
    with pytest.raises(Exception, match="Connection disconnected"):
        receive_message(b"", client)


# --------------------------------------------------------------------------- #
# Connection lifecycle
# --------------------------------------------------------------------------- #
def _bare_connection():
    from utils.connection.messageSender import Connection

    c = object.__new__(Connection)
    c.tls_enabled = False
    c.buffer = b""
    c.socket = FakeSocket()
    c.addr = None
    c.is_proactive = False
    c.recv_queue = queue.Queue()
    c.send_queue = queue.Queue()
    c.max_retries = 10
    c.retry_delay = 1
    c.threads = []
    return c


def test_connection_passive_starts_threads(master_utils):
    from utils.connection.messageSender import Connection

    c = Connection(
        tls_enabled=False,
        recv_queue=queue.Queue(),
        send_queue=queue.Queue(),
        buffer=b"",
        socket_obj=FakeSocket(),
        addr=("127.0.0.1", 5),
    )
    assert c.is_proactive is False
    assert c.addr == ("127.0.0.1", 5)
    assert len(c.threads) == 2
    assert all(t.daemon for t in c.threads)


def test_connection_passive_rejects_falsy_socket(master_utils):
    from utils.connection.messageSender import Connection

    # non-None but falsy socket in passive mode is rejected
    with pytest.raises(ValueError, match="socket object must be provided"):
        Connection(
            tls_enabled=False,
            recv_queue=queue.Queue(),
            send_queue=queue.Queue(),
            buffer=b"",
            socket_obj=0,
        )


def test_connection_proactive_connects_to_server(master_utils):
    from utils.connection.messageSender import Connection

    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]
    accepted = threading.Event()

    def accept_loop():
        conn, _ = server.accept()
        accepted.set()
        conn.close()

    threading.Thread(target=accept_loop, daemon=True).start()
    try:
        c = Connection(
            tls_enabled=False,
            recv_queue=queue.Queue(),
            send_queue=queue.Queue(),
            buffer=b"",
            addr=("127.0.0.1", port),
        )
        assert c.is_proactive is True
        assert accepted.wait(3), "proactive connection never reached the server"
        assert c.socket is not None
        assert len(c.threads) == 2
    finally:
        server.close()


def test_connect_with_retries_retries_then_succeeds(master_utils):

    c = _bare_connection()
    c.addr = ("127.0.0.1", 1)
    c.max_retries = 3
    c.retry_delay = 0.1
    with (
        mock.patch(
            "utils.connection.messageSender.create_socket",
            side_effect=[OSError("boom"), OSError("boom"), "socket-ok"],
        ) as cs,
        mock.patch("utils.connection.messageSender.sleep") as sl,
    ):
        c._connect_with_retries()
    assert c.socket == "socket-ok"
    assert cs.call_count == 3
    assert sl.call_count == 2


def test_connect_with_retries_exhausted_raises(master_utils):

    c = _bare_connection()
    c.addr = ("127.0.0.1", 1)
    c.max_retries = 2
    with (
        mock.patch(
            "utils.connection.messageSender.create_socket",
            side_effect=OSError("down"),
        ),
        mock.patch("utils.connection.messageSender.sleep"),
    ):
        with pytest.raises(Exception, match="Failed to connect to"):
            c._connect_with_retries()


def test_recv_task_queues_incoming_message(master_utils):

    d = {
        "type": "data",
        "subType": "default",
        "subSubType": "",
        "data": {"k": "v"},
        "sentAtSourceTimestamp": 0.0,
        "receivedAtLocalTimestamp": 0.0,
        "source": _component_dict(),
    }
    frame = _frame(d)
    c = _bare_connection()
    c.socket = FakeSocket(recv_chunks=[frame])
    c.recv_queue = queue.Queue()
    c._recv_task()  # queues the frame, then exits cleanly on disconnect
    assert c.recv_queue.qsize() == 1
    message, packet_size = c.recv_queue.get()
    assert message.data == {"k": "v"}
    assert packet_size == len(pickle.dumps(d))
    assert c.socket.closed is True  # disconnect cleanup ran, no raise


def test_recv_task_empty_payload_triggers_socket_error(master_utils):

    empty_frame = _frame({})
    c = _bare_connection()
    c.socket = FakeSocket(recv_chunks=[empty_frame])
    c.send_queue = queue.Queue()
    c._recv_task()  # empty payload -> connection-closed path, exits cleanly
    # the failure was requeued onto the send queue before the socket closed
    assert c.send_queue.qsize() == 1
    assert c.socket.closed is True


def test_send_task_sends_queued_message(master_utils):

    c = _bare_connection()
    c.socket = FakeSocket()
    c.send_queue = queue.Queue()
    thread = threading.Thread(target=c._send_task, daemon=True)
    thread.start()
    c.send_queue.put({"a": 1})
    assert _wait_for(lambda: len(c.socket.sent) == 1)
    payload = c.socket.sent[0]
    assert payload[4:5] == b","
    assert pickle.loads(payload[5:]) == {"a": 1}


def test_handle_socket_error_passive_requeues_and_raises(master_utils):

    c = _bare_connection()
    c.send_queue = queue.Queue()
    with pytest.raises(Exception, match="gone away"):
        c._handle_socket_error("gone away")
    assert c.socket.closed is True
    assert c.send_queue.qsize() == 1
    assert c.send_queue.get() == "socket connection closed without message"


def test_handle_socket_error_passive_skips_requeue_when_send_data_falsy(
    master_utils,
):

    c = _bare_connection()
    c.send_queue = queue.Queue()
    with pytest.raises(Exception, match="gone away"):
        c._handle_socket_error("gone away", send_data="")
    assert c.send_queue.qsize() == 0


def test_handle_socket_error_proactive_reconnects(master_utils):

    c = _bare_connection()
    c.is_proactive = True
    c.addr = ("127.0.0.1", 1)
    c.max_retries = 1
    old_socket = c.socket
    with (
        mock.patch(
            "utils.connection.messageSender.create_socket",
            return_value=FakeSocket(),
        ),
        mock.patch("utils.connection.messageSender.sleep"),
        mock.patch.object(c, "_start_threads") as start_threads,
    ):
        c._handle_socket_error("link reset")
    assert old_socket.closed is True  # stale socket was closed
    assert c.socket is not old_socket  # reconnected with a fresh socket
    assert start_threads.called


def test_connection_send_message_and_close(master_utils):

    c = _bare_connection()
    c.send_queue = queue.Queue()
    c.send_message({"x": 1})
    assert c.send_queue.qsize() == 1
    c.close()
    assert c.socket.closed is True
    assert c.threads == []


def test_terminate_threads_joins_and_clears(master_utils):

    c = _bare_connection()
    finished = threading.Thread(target=lambda: None)
    finished.start()
    finished.join()
    slow = threading.Thread(target=lambda: time.sleep(0.05))
    slow.start()
    c.threads = [finished, slow]
    c._terminate_threads()  # joins the live thread, skips the finished one
    assert c.threads == []


def test_terminate_threads_swallows_join_errors(master_utils):

    c = _bare_connection()

    class BadThread:
        def is_alive(self):
            return True

        def join(self):
            raise OSError("join failed")

    c.threads = [BadThread()]
    c._terminate_threads()  # join failure is swallowed, list still cleared
    assert c.threads == []


def test_receiving_helper_raises_not_implemented(master_utils):
    sender = _make_sender(master_utils)
    with pytest.raises(NotImplementedError):
        sender._receiving_helper(("127.0.0.1", 1), "sender")


# --------------------------------------------------------------------------- #
# create_socket
# --------------------------------------------------------------------------- #
def test_create_socket_plain_connects(master_utils):
    from utils.connection.messageSender import create_socket

    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]

    def accept_loop():
        conn, _ = server.accept()
        conn.close()

    threading.Thread(target=accept_loop, daemon=True).start()
    try:
        s = create_socket(tls_enabled=False, dest_addr=("127.0.0.1", port))
        assert s.getpeername()[1] == port
        s.close()
    finally:
        server.close()


def test_create_socket_tls_wraps_before_connect(master_utils):
    from utils.connection.messageSender import create_socket

    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]

    def accept_loop():
        conn, _ = server.accept()
        conn.close()

    threading.Thread(target=accept_loop, daemon=True).start()
    fake_ctx = mock.MagicMock()
    fake_ctx.wrap_socket.side_effect = lambda sock, server_hostname=None: sock
    try:
        with mock.patch("ssl.create_default_context", return_value=fake_ctx):
            s = create_socket(tls_enabled=True, dest_addr=("127.0.0.1", port))
        assert s.getpeername()[1] == port
        assert fake_ctx.check_hostname is False
        assert fake_ctx.verify_mode == 0  # ssl.CERT_NONE
        s.close()
    finally:
        server.close()


# --------------------------------------------------------------------------- #
# Connections lock
# --------------------------------------------------------------------------- #
def test_connections_acquire_release(master_utils):
    from utils.connection.messageSender import Connections

    conns = Connections()
    conns.acquire()
    conns["a"] = "conn"
    assert conns["a"] == "conn"
    conns.release()


# --------------------------------------------------------------------------- #
# MessageSender
# --------------------------------------------------------------------------- #
def _make_sender(master_utils, role_value="Actor"):
    from utils.connection.messageSender import Connections, MessageSender
    from utils.types import ComponentRole

    return MessageSender(
        role=ComponentRole(role_value),
        addr=("127.0.0.1", 0),
        logLevel=logging.DEBUG,
        messagesReceivedQueue=queue.Queue(),
        conns=Connections(),
    )


def test_send_message_accepts_prebuilt_message(master_utils):
    from utils.connection.message import MessageToSend
    from utils.types import Component, MessageType

    sender = _make_sender(master_utils)
    dest = Component.fromDict(_component_dict())
    prebuilt = MessageToSend(
        messageType=MessageType.DATA,
        messageSubType=None,
        data={"x": 1},
        destination=dest,
    )
    sender.sendMessage(messageToSend=prebuilt)
    msg, _, _ = sender.messagesToSendQueue.get()
    assert msg is prebuilt
    assert msg.sentAtSourceTimestamp > 0
    assert msg.destination.toDict() == _component_dict()


def test_message_sender_loop_sends_to_existing_conn(master_utils):
    from utils.types import Component, MessageType

    sender = _make_sender(master_utils)

    class RecordingConn:
        def __init__(self):
            self.received = []

        def send_message(self, message_in_dict):
            self.received.append(message_in_dict)

    rec = RecordingConn()
    dest = Component.fromDict(
        _component_dict(role="Master", addr=("10.0.0.5", 9999))
    )
    sender.conns[dest.addr] = rec

    sender.sendMessage(
        data={"n": 7}, destination=dest, messageType=MessageType.DATA
    )
    thread = threading.Thread(target=sender.messageSender, daemon=True)
    thread.start()

    assert _wait_for(lambda: len(rec.received) == 1)
    sent = rec.received[0]
    assert sent["data"] == {"n": 7}
    assert sent["source"]["role"] == "Actor"  # source identity stamped in


def test_message_sender_loop_opens_connection_to_new_dest(master_utils):
    from utils.types import Component, MessageType

    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]
    accepted = threading.Event()
    received = []

    def accept_loop():
        conn, _ = server.accept()
        accepted.set()
        while True:
            chunk = conn.recv(4096)
            if not chunk:
                break
            received.append(chunk)
        conn.close()

    threading.Thread(target=accept_loop, daemon=True).start()
    sender = _make_sender(master_utils)
    dest = Component.fromDict(
        _component_dict(role="Master", addr=("127.0.0.1", port))
    )
    sender.sendMessage(
        data={"n": 1}, destination=dest, messageType=MessageType.DATA
    )

    try:
        thread = threading.Thread(target=sender.messageSender, daemon=True)
        thread.start()
        assert accepted.wait(3), (
            "messageSender never dialed the new destination"
        )
        assert _wait_for(lambda: dest.addr in sender.conns)
        assert _wait_for(lambda: bool(received))
        body = received[0]
        assert pickle.loads(body[5:])["data"] == {"n": 1}
    finally:
        server.close()
        if dest.addr in sender.conns:
            sender.conns[dest.addr].socket.close()


def test_message_sender_loop_terminates_on_error(master_utils):
    from utils.connection.message import MessageToSend
    from utils.types import MessageType

    sender = _make_sender(master_utils)  # role Actor -> terminate() on failure
    # destination with no .addr -> AttributeError inside the loop
    bad = MessageToSend(
        messageType=MessageType.DATA, data={}, destination=object()
    )
    sender.messagesToSendQueue.put((bad, None, True))

    with mock.patch("utils.connection.messageSender.terminate") as term:
        thread = threading.Thread(target=sender.messageSender, daemon=True)
        thread.start()
        assert _wait_for(lambda: term.called)
    term.assert_called_once()


# --------------------------------------------------------------------------- #
# MessageReceiver
# --------------------------------------------------------------------------- #
def _receiver_cls(master_utils):
    from utils.connection.messageReceiver import MessageReceiver

    class Receiver(MessageReceiver):
        def prepareThreadsPool(self):
            pass

        def handle(self):
            pass

        def handleMessage(self, message):
            pass

    return Receiver


def _make_receiver(
    master_utils,
    role_value="Actor",
    tls_enabled=False,
    cert_file=None,
    key_file=None,
):
    from utils.types import ComponentRole

    Receiver = _receiver_cls(master_utils)
    return Receiver(
        role=ComponentRole(role_value),
        addr=("127.0.0.1", 0),
        logLevel=logging.DEBUG,
        portRange=(0, 1),
        messagesReceivedQueue=queue.Queue(),
        tls_enabled=tls_enabled,
        cert_file=cert_file,
        key_file=key_file,
    )


def test_receiver_init_binds_ephemeral_port(master_utils):
    receiver = _make_receiver(master_utils)
    try:
        assert receiver.serverSocket.getsockname()[1] > 0
        assert receiver.portRange == (0, 1)
        assert receiver.threadsNumber == 8
        assert receiver.serveEvent is not None
    finally:
        receiver.serverSocket.close()


def test_receiver_init_tls_without_cert_logs_error(master_utils):
    receiver = _make_receiver(master_utils, tls_enabled=True)
    assert receiver.tls_enabled is True
    assert receiver.cert_file is None
    receiver.serverSocket.close()


def test_receiver_init_tls_missing_cert_file_terminates(master_utils):
    from utils.types import ComponentRole

    with mock.patch("utils.connection.messageReceiver.terminate") as term:
        Receiver = _receiver_cls(master_utils)
        Receiver(
            role=ComponentRole.ACTOR,
            addr=("127.0.0.1", 0),
            logLevel=logging.DEBUG,
            portRange=(0, 1),
            messagesReceivedQueue=queue.Queue(),
            tls_enabled=True,
            cert_file="/does/not/exist/cert.pem",
            key_file="/does/not/exist/key.pem",
        ).serverSocket.close()
    assert term.called


def test_receiver_init_tls_with_existing_files(master_utils):
    from utils.types import ComponentRole

    with mock.patch("os.path.exists", return_value=True):
        Receiver = _receiver_cls(master_utils)
        r = Receiver(
            role=ComponentRole.ACTOR,
            addr=("127.0.0.1", 0),
            logLevel=logging.DEBUG,
            portRange=(0, 1),
            messagesReceivedQueue=queue.Queue(),
            tls_enabled=True,
            cert_file="cert.pem",
            key_file="key.pem",
        )
    assert r.tls_socket is None
    r.serverSocket.close()


def test_prepare_threads_pool_spawns_expected_threads(master_utils):
    from utils.connection.messageReceiver import MessageReceiver

    Receiver = _receiver_cls(master_utils)
    receiver = object.__new__(Receiver)
    receiver.threadsNumber = 2
    receiver.serveEvent = threading.Event()
    recorded = []

    class FakeThread:
        def __init__(self, target=None, name=None):
            self.target = target
            self.name = name

        def start(self):
            recorded.append(self)

    with mock.patch("utils.connection.messageReceiver.Thread", FakeThread):
        MessageReceiver.prepareThreadsPool(receiver)
    assert len(recorded) == 2 * 5 + 1  # 2 senders + 8 handlers + 1 server
    names = [t.name for t in recorded]
    assert "MessageSender0" in names
    assert "BasicMessageHandler1-0" in names
    assert "ConnectionServer" in names


def test_auto_listen_failure_terminates(master_utils):
    Receiver = _receiver_cls(master_utils)
    receiver = object.__new__(Receiver)
    receiver.serverSocket = FakeSocket()
    receiver.addr = ("127.0.0.1", 0)
    receiver.portRange = (1000, 1001)
    receiver.debugLogger = mock.MagicMock()
    receiver.tryListeningOn = mock.Mock(return_value=False)
    with mock.patch("utils.connection.messageReceiver.terminate") as term:
        receiver.autoListen()
    term.assert_called_once()


def _fresh_receiver(master_utils):
    Receiver = _receiver_cls(master_utils)
    receiver = object.__new__(Receiver)
    receiver.serverSocket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    receiver.addr = ("127.0.0.1", 0)
    receiver.debugLogger = mock.MagicMock()
    return receiver


def test_try_listening_on_out_of_range_raises(master_utils):
    receiver = _fresh_receiver(master_utils)
    with pytest.raises(Exception, match="out of config"):
        receiver.tryListeningOn(
            addr=("127.0.0.1", 9000), portRange=(1000, 2000)
        )


def test_try_listening_on_specified_free_port(master_utils):
    receiver = _fresh_receiver(master_utils)
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    free_port = probe.getsockname()[1]
    probe.close()
    ok = receiver.tryListeningOn(
        addr=("127.0.0.1", free_port), portRange=(free_port - 1, free_port + 2)
    )
    assert ok is True
    assert receiver.addr == ("127.0.0.1", free_port)
    receiver.serverSocket.close()


def test_try_listening_on_specified_busy_port_falls_back(master_utils):
    """A requested port that is taken must not kill the component.

    This is the collision that cost requests on the loopback deployment: actors
    allocate task-executor ports from their own counters, all starting at the
    same base, and the executor binds ``0.0.0.0`` whatever ``--bindIP`` says ---
    so on one host two actors ask for the same port. Before the fallback the
    second executor died with a traceback and its task never ran; the request
    then timed out with nothing in the log to connect it to the collision.
    """
    receiver = _fresh_receiver(master_utils)
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    busy_port = probe.getsockname()[1]
    probe.close()
    blocker = socket.socket()
    blocker.bind(("127.0.0.1", busy_port))
    blocker.listen(1)
    try:
        ok = receiver.tryListeningOn(
            addr=("127.0.0.1", busy_port), portRange=(busy_port, busy_port + 20)
        )
        assert ok is True
        assert receiver.addr[1] != busy_port
        assert receiver.serverSocket.getsockname()[1] == receiver.addr[1]
    finally:
        receiver.serverSocket.close()
        blocker.close()


def test_try_listening_on_specified_busy_port_false(master_utils):
    receiver = _fresh_receiver(master_utils)
    blocker = socket.socket()
    blocker.bind(("127.0.0.1", 0))
    blocker.listen(1)
    busy_port = blocker.getsockname()[1]
    try:
        ok = receiver.tryListeningOn(
            addr=("127.0.0.1", busy_port), portRange=(busy_port, busy_port + 1)
        )
        assert ok is False
    finally:
        blocker.close()


def test_try_listening_on_occupied_range_false_and_retries(master_utils):
    receiver = _fresh_receiver(master_utils)
    blocker = socket.socket()
    blocker.bind(("127.0.0.1", 0))
    blocker.listen(1)
    busy_port = blocker.getsockname()[1]
    try:
        # addr port 0 -> sweep the whole range, which is a single busy port
        ok = receiver.tryListeningOn(
            addr=("127.0.0.1", 0), portRange=(busy_port, busy_port + 1)
        )
        assert ok is False
        assert receiver.debugLogger.debug.called
    finally:
        blocker.close()


def test_listen_on_binds_and_updates_addr(master_utils):
    receiver = _fresh_receiver(master_utils)
    assert receiver.listenOn(addr=("127.0.0.1", 0)) is True
    bound_port = receiver.serverSocket.getsockname()[1]
    assert bound_port > 0
    assert receiver.addr == ("127.0.0.1", 0)
    receiver.serverSocket.close()


def test_wrap_socket_tls_loads_chain(master_utils):
    Receiver = _receiver_cls(master_utils)
    receiver = object.__new__(Receiver)
    receiver.cert_file = "cert.pem"
    receiver.key_file = "key.pem"
    fake_ctx = mock.MagicMock()
    fake_ctx.wrap_socket.return_value = "tls-wrapped"
    with mock.patch("ssl.SSLContext", return_value=fake_ctx):
        out = receiver.wrap_socket_tls("raw-socket")
    assert out == "tls-wrapped"
    fake_ctx.load_cert_chain.assert_called_once_with("cert.pem", "key.pem")


def _serve_payload(master_utils, msg_type_value="data", data=None):
    from utils.connection.message import MessageToSend
    from utils.types import Component, MessageSubType, MessageType

    dest = Component.fromDict(_component_dict(role="Master", suffix="m"))
    source = Component.fromDict(_component_dict(role="Actor", suffix="a"))
    mt = MessageToSend(
        messageType=MessageType(msg_type_value),
        messageSubType=MessageSubType.DEFAULT,
        data=data or {"k": "v"},
        destination=dest,
    )
    d = mt.toDict()
    d["source"] = source.toDict()
    d["destination"] = dest.toDict()
    return d


def _start_serve(master_utils, role_value="Actor"):
    receiver = _make_receiver(master_utils, role_value=role_value)
    thread = threading.Thread(target=receiver.serve, daemon=True)
    thread.start()
    assert _wait_for(lambda: receiver.serveEvent.is_set())
    return receiver, thread


def test_serve_receives_and_queues_message(master_utils):
    from utils.connection.messageSender import send_message

    receiver, _ = _start_serve(master_utils)
    payload = _serve_payload(master_utils)
    client = socket.create_connection(
        ("127.0.0.1", receiver.serverSocket.getsockname()[1])
    )
    try:
        send_message(client, payload)
        got = None
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline and got is None:
            try:
                got = receiver.messagesReceivedQueue.get(timeout=0.2)
            except queue.Empty:
                continue
        assert got is not None, "serve never queued the received message"
        message, packet_size = got
        assert message.data == {"k": "v"}
        assert packet_size == len(pickle.dumps(payload))
    finally:
        client.close()


def test_serve_forwards_log_message_as_master(master_utils):
    from utils.connection.messageSender import send_message

    receiver, _ = _start_serve(master_utils, role_value="Master")
    payload = _serve_payload(
        master_utils, msg_type_value="log", data={"line": "x"}
    )
    client = socket.create_connection(
        ("127.0.0.1", receiver.serverSocket.getsockname()[1])
    )
    try:
        send_message(client, payload)
        assert _wait_for(lambda: not receiver.messagesToSendQueue.empty())
        # LOG is forwarded, never re-queued for local handling
        assert receiver.messagesReceivedQueue.empty()
        msg, _, _ = receiver.messagesToSendQueue.get()
        assert msg.toDict()["data"] == {"line": "x"}
    finally:
        client.close()


def test_serve_disconnect_triggers_terminate_for_non_master(master_utils):
    receiver, _ = _start_serve(master_utils)  # role Actor
    with mock.patch("utils.connection.messageReceiver.terminate") as term:
        client = socket.create_connection(
            ("127.0.0.1", receiver.serverSocket.getsockname()[1])
        )
        client.close()  # connect then vanish before sending anything
        assert _wait_for(lambda: term.called)
    term.assert_called_once()


def test_serve_wraps_socket_in_tls_when_enabled(master_utils):
    from utils.connection.messageSender import send_message

    receiver = _make_receiver(master_utils, tls_enabled=True)
    # real TLS handshake needs live certs; stub the wrap step to pass the
    # plain socket straight through and verify serve still receives the frame
    receiver.wrap_socket_tls = lambda socket_object, server_side=True: (
        socket_object
    )
    thread = threading.Thread(target=receiver.serve, daemon=True)
    thread.start()
    assert _wait_for(lambda: receiver.serveEvent.is_set())
    payload = _serve_payload(master_utils)
    client = socket.create_connection(
        ("127.0.0.1", receiver.serverSocket.getsockname()[1])
    )
    try:
        send_message(client, payload)
        assert _wait_for(lambda: not receiver.messagesReceivedQueue.empty())
        message, packet_size = receiver.messagesReceivedQueue.get()
        assert message.data == {"k": "v"}
        assert packet_size == len(pickle.dumps(payload))
    finally:
        client.close()


def test_serve_logs_and_closes_on_ssl_error(master_utils):
    receiver = _make_receiver(master_utils)
    receiver.debugLogger = mock.MagicMock()
    with mock.patch(
        "utils.connection.messageReceiver.receive_message",
        side_effect=ssl.SSLError("handshake failed"),
    ):
        thread = threading.Thread(target=receiver.serve, daemon=True)
        thread.start()
        assert _wait_for(lambda: receiver.serveEvent.is_set())
        client = socket.create_connection(
            ("127.0.0.1", receiver.serverSocket.getsockname()[1])
        )
        client.close()
        assert _wait_for(lambda: receiver.debugLogger.error.called)


# --------------------------------------------------------------------------- #
# BasicMessageHandler
# --------------------------------------------------------------------------- #
def _handler_cls(master_utils):
    from utils.connection.basicMessageHandler import BasicMessageHandler

    class Handler(BasicMessageHandler):
        def prepareThreadsPool(self):
            pass

        def autoListen(self):
            pass

        def _receiving_helper(self, *args, **kwargs):
            pass

        def handleMessage(self, message):
            self.handled.append(message)

    return Handler


def _make_handler(master_utils, role_value="Actor"):
    from utils.types import ComponentRole

    Handler = _handler_cls(master_utils)
    handler = Handler(
        role=ComponentRole(role_value),
        addr=("127.0.0.1", 0),
        logLevel=logging.DEBUG,
        portRange=(0, 1),
    )
    handler.handled = []
    # MessageReceiver.__init__ falls back to a module-shared default queue;
    # give this instance its own queue so tests stay isolated.
    handler.messagesReceivedQueue = queue.Queue()
    return handler


def _received(
    master_utils,
    type_value,
    sub_value,
    data,
    role="Actor",
    subsub_value=None,
):
    from utils.connection.message import MessageReceived
    from utils.types import Component, MessageSubSubType

    source = Component.fromDict(_component_dict(role=role, suffix="a"))
    return MessageReceived(
        messageType=type_value,
        messageSubType=sub_value,
        messageSubSubType=subsub_value or MessageSubSubType.NONE,
        data=data,
        source=source,
    )


def test_handler_handle_dispatches_by_message_type(master_utils):
    from utils.types import (
        MessageSubSubType,
        MessageSubType,
        MessageType,
    )

    handler = _make_handler(master_utils, role_value="Actor")
    with mock.patch("utils.connection.basicMessageHandler.terminate") as term:
        thread = threading.Thread(target=handler.handle, daemon=True)
        thread.start()

        # default DATA message -> testTimeDiff + handlePacketSize +
        # handleMessage
        default_msg = _received(
            master_utils, MessageType.DATA, MessageSubType.DEFAULT, {"d": 1}
        )
        handler.messagesReceivedQueue.put((default_msg, 100))
        assert _wait_for(lambda: len(handler.handled) == 1)
        assert handler.receivedPacketSize["Actor_a"].median() == 100
        assert handler.messagesToSendQueue.qsize() == 1  # one PROFILING probe

        # PROFILING/TIME_DIFFERENCE -> handleTimeDiff, not handleMessage
        prof_msg = _received(
            master_utils,
            MessageType.PROFILING,
            MessageSubType.TIME_DIFFERENCE,
            {"A": 1000.0, "X": 2000.0},
        )
        handler.messagesReceivedQueue.put((prof_msg, 0))
        assert _wait_for(lambda: "Actor_a" in handler.delays)
        assert len(handler.handled) == 1

        # RESOURCE_DISCOVERY/PROBE/TRY -> handleProbeTry (matching role)
        probe_msg = _received(
            master_utils,
            MessageType.RESOURCE_DISCOVERY,
            MessageSubType.PROBE,
            {"targetRole": "Actor"},
            subsub_value=MessageSubSubType.TRY,
        )
        handler.messagesReceivedQueue.put((probe_msg, 0))
        assert _wait_for(lambda: handler.messagesToSendQueue.qsize() == 2)
        assert len(handler.handled) == 1  # probe never reaches handleMessage

        # TERMINATION/STOP for an Actor -> handleTermination -> terminate()
        term_msg = _received(
            master_utils,
            MessageType.TERMINATION,
            MessageSubType.STOP,
            {"reason": "bye"},
        )
        handler.messagesReceivedQueue.put((term_msg, 0))
        assert _wait_for(lambda: term.called)
        assert len(handler.handled) == 1


def test_handler_handle_swallows_exceptions_and_logs(master_utils):
    from utils.types import MessageSubType, MessageType

    handler = _make_handler(master_utils, role_value="Actor")
    handler.debugLogger = mock.MagicMock()
    thread = threading.Thread(target=handler.handle, daemon=True)
    thread.start()
    # PROFILING/TIME_DIFFERENCE message missing required data keys -> KeyError
    # inside handle(); the loop must log and keep going.
    bad = _received(
        master_utils, MessageType.PROFILING, MessageSubType.TIME_DIFFERENCE, {}
    )
    handler.messagesReceivedQueue.put((bad, 0))
    assert _wait_for(lambda: handler.debugLogger.warning.called)
    assert handler.messagesToSendQueue.empty()


def test_handler_handle_master_termination_falls_through(master_utils):
    from utils.types import MessageSubType, MessageType

    handler = _make_handler(master_utils, role_value="Master")
    thread = threading.Thread(target=handler.handle, daemon=True)
    thread.start()
    term_msg = _received(
        master_utils,
        MessageType.TERMINATION,
        MessageSubType.STOP,
        {"reason": "x"},
    )
    handler.messagesReceivedQueue.put((term_msg, 50))
    # MASTER skips handleTermination and treats it as a normal message
    assert _wait_for(lambda: len(handler.handled) == 1)
    assert handler.receivedPacketSize["Actor_a"].median() == 50


def test_handle_probe_try_nonmatching_role_returns(master_utils):
    from utils.types import MessageSubType, MessageType

    handler = _make_handler(master_utils, role_value="Actor")
    probe = _received(
        master_utils,
        MessageType.RESOURCE_DISCOVERY,
        MessageSubType.PROBE,
        {"targetRole": "Master"},
    )
    handler.handleProbeTry(probe)
    assert handler.messagesToSendQueue.empty()


def test_handle_probe_try_matching_role_replies(master_utils):
    from utils.types import MessageSubSubType, MessageSubType, MessageType

    handler = _make_handler(master_utils, role_value="Actor")
    probe = _received(
        master_utils,
        MessageType.RESOURCE_DISCOVERY,
        MessageSubType.PROBE,
        {"targetRole": "Actor"},
    )
    handler.handleProbeTry(probe)
    msg, _, _ = handler.messagesToSendQueue.get()
    assert msg.type is MessageType.RESOURCE_DISCOVERY
    assert msg.subType is MessageSubType.PROBE
    assert msg.subSubType is MessageSubSubType.RESULT
    assert msg.data == {"role": "Actor"}
    assert msg.destination.addr == probe.source.addr


def test_handle_termination_master_returns_early(master_utils):
    from utils.types import MessageSubType, MessageType

    handler = _make_handler(master_utils, role_value="Master")
    with mock.patch("utils.connection.basicMessageHandler.terminate") as term:
        handler.handleTermination(
            _received(
                master_utils,
                MessageType.TERMINATION,
                MessageSubType.STOP,
                {"reason": "x"},
            )
        )
    term.assert_not_called()


def test_handle_termination_non_stop_subtype_returns(master_utils):
    from utils.types import MessageSubType, MessageType

    handler = _make_handler(master_utils, role_value="Actor")
    with mock.patch("utils.connection.basicMessageHandler.terminate") as term:
        handler.handleTermination(
            _received(
                master_utils,
                MessageType.TERMINATION,
                MessageSubType.EXIT,
                {"reason": "x"},
            )
        )
    term.assert_not_called()


def test_handle_termination_user_delegates_to_handle_message(master_utils):
    from utils.types import MessageSubType, MessageType

    handler = _make_handler(master_utils, role_value="User")
    with mock.patch("utils.connection.basicMessageHandler.terminate") as term:
        handler.handleTermination(
            _received(
                master_utils,
                MessageType.TERMINATION,
                MessageSubType.STOP,
                {"reason": "x"},
            )
        )
    term.assert_not_called()
    assert len(handler.handled) == 1


def test_handle_termination_actor_terminates(master_utils):
    from utils.types import MessageSubType, MessageType

    handler = _make_handler(master_utils, role_value="Actor")
    with mock.patch("utils.connection.basicMessageHandler.terminate") as term:
        handler.handleTermination(
            _received(
                master_utils,
                MessageType.TERMINATION,
                MessageSubType.STOP,
                {"reason": "shutdown"},
            )
        )
    term.assert_called_once()


def test_handle_packet_size_updates_median(master_utils):
    from utils.types import MessageSubType, MessageType

    handler = _make_handler(master_utils)
    msg = _received(master_utils, MessageType.DATA, MessageSubType.DEFAULT, {})
    handler.handlePacketSize(msg, 150)
    handler.handlePacketSize(msg, 250)
    # even-length sequence -> upper middle
    assert handler.receivedPacketSize["Actor_a"].median() == 250


def test_handle_time_diff_updates_delays(master_utils):
    from utils.types import MessageSubType, MessageType

    handler = _make_handler(master_utils)
    msg = _received(
        master_utils,
        MessageType.PROFILING,
        MessageSubType.TIME_DIFFERENCE,
        {"A": 100.0, "X": 200.0},
    )
    msg.sentAtSourceTimestamp = 300.0
    msg.receivedAtLocalTimestamp = 400.0
    handler.handleTimeDiff(msg)
    # delay = (B - A - Y + X) = 400 - 100 - 300 + 200 = 200
    assert handler.delays["Actor_a"].median() == 200


def test_test_time_diff_first_call_sends_probe(master_utils):
    from utils.types import MessageSubType, MessageType

    handler = _make_handler(master_utils)
    msg = _received(master_utils, MessageType.DATA, MessageSubType.DEFAULT, {})
    msg.sentAtSourceTimestamp = 1.0
    msg.receivedAtLocalTimestamp = 2.0
    handler.testTimeDiff(msg)
    assert handler.messagesToSendQueue.qsize() == 1
    sent, _, _ = handler.messagesToSendQueue.get()
    assert sent.type is MessageType.PROFILING
    assert sent.subType is MessageSubType.TIME_DIFFERENCE
    assert sent.data == {"A": 1.0, "X": 2.0}
    assert handler.lastTimeTestDiff > 0


def test_test_time_diff_throttled_within_interval(master_utils):
    from utils.types import MessageSubType, MessageType

    handler = _make_handler(master_utils)
    handler.lastTimeTestDiff = time.time()  # a probe was just sent
    msg = _received(master_utils, MessageType.DATA, MessageSubType.DEFAULT, {})
    handler.testTimeDiff(msg)
    assert handler.messagesToSendQueue.empty()


def test_handle_message_from_self_is_ignored(master_utils):
    from utils.connection.basicMessageHandler import BasicMessageHandler
    from utils.types import MessageSubType, MessageType

    handler = _make_handler(master_utils)
    handler.debugLogger = mock.MagicMock()
    msg = _received(master_utils, MessageType.DATA, MessageSubType.DEFAULT, {})
    # source addr equals the handler's own addr -> no warning
    msg.source.addr = handler.addr
    BasicMessageHandler.handleMessage(handler, msg)
    handler.debugLogger.warning.assert_not_called()


def test_handle_message_logs_warning_when_unhandled(master_utils):
    from utils.connection.basicMessageHandler import BasicMessageHandler
    from utils.types import MessageSubType, MessageType

    handler = _make_handler(master_utils)
    handler.debugLogger = mock.MagicMock()
    msg = _received(master_utils, MessageType.DATA, MessageSubType.DEFAULT, {})
    BasicMessageHandler.handleMessage(handler, msg)
    handler.debugLogger.warning.assert_called_once()


# --------------------------------------------------------------------------- #
# PeriodicTaskRunner
# --------------------------------------------------------------------------- #
class _StubComponent:
    def __init__(self):
        self.debugLogger = mock.MagicMock()
        self.isRegistered = threading.Event()

    def uploadMedianReceivedPacketSize(self):
        pass

    def uploadDelays(self):
        pass


def test_periodic_task_runner_init_merges_basic_tasks(master_utils):
    from utils.component.periodicTaskRunner import PeriodicTaskRunner

    stub = _StubComponent()
    stub.isRegistered.set()
    recorded = []

    class FakeThread:
        def __init__(self, target=None, name=None):
            self.target = target
            self.name = name

        def start(self):
            recorded.append(self)

    with mock.patch("utils.component.periodicTaskRunner.Thread", FakeThread):
        runner = PeriodicTaskRunner(
            basicComponent=stub, periodicTasks=[(len, 5.0)]
        )

    # the two baseline upload tasks are prepended
    assert len(runner.periodicTasks) == 3
    assert runner.periodicTasks[0][0] == stub.uploadMedianReceivedPacketSize
    assert runner.periodicTasks[1][0] == stub.uploadDelays
    assert runner.periodicTasks[2] == (len, 5.0)
    assert len(recorded) == 1
    assert recorded[0].target == runner._startPeriodicTasks


def test_periodic_task_runner_init_accepts_none_tasks(master_utils):
    from utils.component.periodicTaskRunner import PeriodicTaskRunner

    stub = _StubComponent()
    stub.isRegistered.set()
    recorded = []

    class FakeThread:
        def __init__(self, target=None, name=None, args=()):
            self.target = target
            self.name = name
            self.args = args

        def start(self):
            recorded.append(self)

    with mock.patch("utils.component.periodicTaskRunner.Thread", FakeThread):
        runner = PeriodicTaskRunner(basicComponent=stub, periodicTasks=None)
    # None falls back to the two baseline upload tasks only
    assert len(runner.periodicTasks) == 2
    assert len(recorded) == 1


def test_start_periodic_tasks_launches_positive_period_thread(master_utils):
    from utils.component.periodicTaskRunner import PeriodicTaskRunner

    stub = _StubComponent()
    stub.isRegistered.set()
    runner = object.__new__(PeriodicTaskRunner)
    runner.basicComponent = stub
    runner.periodicTasks = [(len, 5.0)]
    recorded = []

    class FakeThread:
        def __init__(self, target=None, name=None, args=()):
            self.target = target
            self.name = name
            self.args = args

        def start(self):
            recorded.append(self)

    with mock.patch("utils.component.periodicTaskRunner.Thread", FakeThread):
        runner._startPeriodicTasks()
    assert len(recorded) == 1
    assert recorded[0].target == runner.periodicTask
    assert recorded[0].args == (len, 5.0)


def test_merge_with_basic_periodic_tasks_none(master_utils):
    from utils.component.periodicTaskRunner import PeriodicTaskRunner

    stub = _StubComponent()
    runner = object.__new__(PeriodicTaskRunner)
    runner.basicComponent = stub
    merged = runner.mergeWithBasicPeriodicTasks(None)
    assert len(merged) == 2
    assert merged[0][1] == 20


def test_merge_with_basic_periodic_tasks_extends(master_utils):
    from utils.component.periodicTaskRunner import PeriodicTaskRunner

    stub = _StubComponent()
    runner = object.__new__(PeriodicTaskRunner)
    runner.basicComponent = stub
    custom = [("fn", 1.5)]
    merged = runner.mergeWithBasicPeriodicTasks(custom)
    assert len(merged) == 3
    assert merged[2] == ("fn", 1.5)


def test_start_periodic_tasks_skips_nonpositive_periods(master_utils):
    from utils.component.periodicTaskRunner import PeriodicTaskRunner

    stub = _StubComponent()
    stub.isRegistered.set()
    calls = []

    def never():
        calls.append(1)

    runner = object.__new__(PeriodicTaskRunner)
    runner.basicComponent = stub
    runner.periodicTasks = [(never, 0), (never, -3)]
    runner._startPeriodicTasks()  # runs inline; skips both, starts no threads
    assert calls == []
    assert stub.debugLogger.debug.call_count == 2


def test_periodic_task_runs_then_sleeps_each_period(master_utils):
    import utils.component.periodicTaskRunner as ptr_module
    from utils.component.periodicTaskRunner import PeriodicTaskRunner

    stub = _StubComponent()
    stub.isRegistered.set()
    runner = object.__new__(PeriodicTaskRunner)
    runner.basicComponent = stub
    ticks = []

    def runner_fn():
        ticks.append(1)

    fake_times = [10.0, 10.0, 12.0, 12.0, 14.0, 14.0, 16.0, 16.0, 18.0]
    with (
        mock.patch.object(ptr_module, "time") as tm,
        mock.patch.object(ptr_module, "sleep") as sl,
    ):
        tm.side_effect = fake_times
        with pytest.raises(StopIteration):
            runner.periodicTask(runner_fn, 2.0)

    assert ticks == [1, 1, 1, 1, 1]  # initial run + 4 timed ticks
    assert sl.call_count == 4
    assert sl.call_args_list[0][0] == (2.0,)


def test_periodic_task_no_sleep_when_already_late(master_utils):
    import utils.component.periodicTaskRunner as ptr_module
    from utils.component.periodicTaskRunner import PeriodicTaskRunner

    stub = _StubComponent()
    stub.isRegistered.set()
    runner = object.__new__(PeriodicTaskRunner)
    runner.basicComponent = stub
    ticks = []

    def runner_fn():
        ticks.append(1)

    fake_times = [5.0, 10.0, 10.0, 10.0, 10.0, 10.0]
    with (
        mock.patch.object(ptr_module, "time") as tm,
        mock.patch.object(ptr_module, "sleep") as sl,
    ):
        tm.side_effect = fake_times
        with pytest.raises(StopIteration):
            runner.periodicTask(runner_fn, 2.0)

    assert len(ticks) == 3
    assert sl.call_count == 2


# --------------------------------------------------------------------------- #
# Connection-table lock discipline and reconnect handling
# --------------------------------------------------------------------------- #
class _RecordingConn:
    def __init__(self):
        self.received = []

    def send_message(self, message_in_dict):
        self.received.append(message_in_dict)


def test_failed_connect_releases_the_connection_table_lock(master_utils):
    """A failed connect must not leave ``Connections._lock`` held.

    Dialing happens outside the global table lock (and with ``try/finally``
    discipline) so a connection failure never blocks subsequent outbound
    messages to other destinations.
    """
    from unittest import mock

    import utils.connection.messageSender as messageSender

    sender = _make_sender(master_utils, role_value="Master")
    with mock.patch.object(
        messageSender, "Connection", side_effect=OSError("dial failed")
    ):
        with pytest.raises(OSError):
            sender._connectionFor(("127.0.0.1", 1))
    assert sender.conns._lock.locked() is False

    # The table is still usable: another destination is dialled and delivered.
    rec = _RecordingConn()
    with mock.patch.object(
        messageSender, "Connection", return_value=rec
    ):
        assert sender._connectionFor(("10.0.0.9", 9999)) is rec
    assert sender.conns[("10.0.0.9", 9999)] is rec
    assert sender.conns._lock.locked() is False


def test_one_slow_dial_does_not_block_other_destinations(master_utils):
    """Connection creation is serialised per destination, not globally."""
    from unittest import mock

    import utils.connection.messageSender as messageSender

    sender = _make_sender(master_utils, role_value="Master")
    dialling = threading.Event()
    release = threading.Event()

    def slow_connection(**kwargs):
        dialling.set()
        release.wait(5)
        raise OSError("still down")

    def dial_the_slow_destination():
        try:
            sender._connectionFor(("10.0.0.1", 1))
        except OSError:
            pass

    with mock.patch.object(
        messageSender, "Connection", side_effect=slow_connection
    ):
        thread = threading.Thread(
            target=dial_the_slow_destination, daemon=True)
        thread.start()
        assert dialling.wait(3), "the slow dial never started"
        # While the first destination is stuck dialling, a second is served.
        rec = _RecordingConn()
        with mock.patch.object(
            messageSender, "Connection", return_value=rec
        ):
            assert sender._connectionFor(("10.0.0.2", 1)) is rec
        release.set()
        thread.join(5)


def test_reconnect_clears_the_dead_streams_partial_frame(master_utils):
    """A reconnect must not reuse the dead stream's buffer."""
    from unittest import mock

    import utils.connection.messageSender as messageSender

    c = _bare_connection()
    c.is_proactive = True
    c.addr = ("127.0.0.1", 1)
    c.max_retries = 1
    c.buffer = b"\x00\x00\x00"  # a partial length prefix from the dead stream
    c._generation = 0
    c._lifecycle_lock = threading.Lock()
    fresh = FakeSocket()
    with (
        mock.patch.object(messageSender, "create_socket", return_value=fresh),
        mock.patch.object(messageSender, "sleep"),
        mock.patch.object(c, "_start_threads") as start_threads,
    ):
        c._handle_socket_error("link reset")
    assert c.buffer == b""
    assert c.socket is fresh
    assert start_threads.called


def test_stale_sender_retires_and_requeues_instead_of_sharing_the_socket(
    master_utils,
):
    """After a reconnect the old sender must not also drain the queue."""
    c = _bare_connection()
    c.socket = FakeSocket()
    c.send_queue = queue.Queue()
    c._generation = 1
    stale = threading.Thread(target=c._send_task, args=(0,), daemon=True)
    stale.start()
    c.send_queue.put({"late": 1})
    stale.join(3)
    assert not stale.is_alive(), "the superseded sender never retired"
    assert c.socket.sent == [], "the stale sender wrote on the live socket"
    assert c.send_queue.qsize() == 1  # handed back for the live sender


def test_send_error_requeues_the_message_and_routes_through_the_error_path(
    master_utils,
):
    """A failed send must not silently drop the in-flight message."""
    from unittest import mock

    c = _bare_connection()
    c.socket = FakeSocket()
    c.send_queue = queue.Queue()
    c._generation = 0
    c.send_queue.put({"important": True})
    with (
        mock.patch(
            "utils.connection.messageSender.send_message",
            side_effect=OSError("broken pipe"),
        ),
        mock.patch.object(c, "_handle_socket_error") as handler,
    ):
        c._send_task(generation=0)
    assert handler.called
    assert c.send_queue.qsize() == 1
    assert c.send_queue.get() == {"important": True}


def test_proactive_reconnect_replaces_the_thread_pair(master_utils):
    """A reconnect starts exactly one new sender for the new socket."""
    from utils.connection.messageSender import Connection

    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(2)
    port = server.getsockname()[1]
    accepted = []

    def accept_loop():
        while len(accepted) < 2:
            try:
                conn, _ = server.accept()
            except OSError:
                return
            accepted.append(conn)

    threading.Thread(target=accept_loop, daemon=True).start()
    receiver = queue.Queue()
    try:
        c = Connection(
            tls_enabled=False,
            recv_queue=receiver,
            send_queue=queue.Queue(),
            buffer=b"",
            addr=("127.0.0.1", port),
            max_retries=5,
            retry_delay=0.05,
        )
        assert _wait_for(lambda: len(accepted) == 1)
        first_sender = c.send_thread
        first_generation = c._generation
        # Kill the stream from the peer side: the recv loop hits EOF and runs
        # the proactive reconnect path.
        accepted[0].close()
        assert _wait_for(lambda: c._generation > first_generation)
        assert c.send_thread is not first_sender
        assert c.buffer == b""
        assert len([t for t in c.threads if t is c.send_thread]) == 1
        assert c.send_thread.is_alive()
    finally:
        # Close the peer side first so the client's receive loop sees EOF and
        # exits; Connection.close joins its threads, and a thread blocked in
        # recv on an open peer would never return.
        for peer in accepted:
            try:
                peer.close()
            except OSError:
                pass
        server.close()
        try:
            _wait_for(
                lambda: getattr(c, "recv_thread", None) is None
                or not c.recv_thread.is_alive(), timeout=3.0)
        except Exception:
            pass
        try:
            c.close()
        except Exception:
            pass
