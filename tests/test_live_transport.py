"""Tests for the live OpenAI-compatible transport.

The campaign's reproducibility rests on two of these behaviours: a reply that is
not a JSON object must raise rather than reach the advisor half-parsed, and a
transient failure must be retried while a client error is not. No network is used.
"""

from __future__ import annotations

import io
import json
import socket
import struct
import threading
import urllib.error
from pathlib import Path
from unittest import mock

import pytest

from fogbus6_core.intelligence.live_transport import (
    DeepSeekTransport,
    LiveTransportError,
)


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _reply(content: str, usage=None):
    document = {"choices": [{"message": {"content": content}}]}
    if usage is not None:
        document["usage"] = usage
    return FakeResponse(json.dumps(document).encode())


def test_reply_is_parsed_and_counted(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data)
        captured["auth"] = request.headers.get("Authorization")
        return _reply('{"weights_physical": {"cpu": 1.0}}', {"total_tokens": 12})

    monkeypatch.setattr(
        "fogbus6_core.intelligence.live_transport.urllib.request.urlopen",
        fake_urlopen)
    transport = DeepSeekTransport(api_key="k", model="deepseek-flash")
    out = transport.complete("propose a spec", {"type": "object"})

    assert out == {"weights_physical": {"cpu": 1.0}}
    assert transport.calls == 1
    assert transport.usage == [{"total_tokens": 12}]
    assert captured["url"].endswith("/chat/completions")
    assert captured["body"]["model"] == "deepseek-flash"
    assert captured["body"]["response_format"] == {"type": "json_object"}
    assert captured["auth"].startswith("Bearer ")
    assert "schema" in captured["body"]["messages"][0]["content"]


def test_non_object_reply_raises(monkeypatch):
    monkeypatch.setattr(
        "fogbus6_core.intelligence.live_transport.urllib.request.urlopen",
        lambda request, timeout: _reply("[1, 2, 3]"))
    transport = DeepSeekTransport(api_key="k")
    with pytest.raises(LiveTransportError):
        transport.complete("p", {})


def test_prose_reply_raises(monkeypatch):
    monkeypatch.setattr(
        "fogbus6_core.intelligence.live_transport.urllib.request.urlopen",
        lambda request, timeout: _reply("I think the best plan is..."))
    transport = DeepSeekTransport(api_key="k")
    with pytest.raises(LiveTransportError):
        transport.complete("p", {})


def test_client_error_is_not_retried(monkeypatch):
    calls = {"n": 0}

    def fake_urlopen(request, timeout):
        calls["n"] += 1
        raise urllib.error.HTTPError(request.full_url, 400, "bad", {}, None)

    monkeypatch.setattr(
        "fogbus6_core.intelligence.live_transport.urllib.request.urlopen",
        fake_urlopen)
    transport = DeepSeekTransport(api_key="k", max_retries=3)
    with pytest.raises(LiveTransportError):
        transport.complete("p", {})
    assert calls["n"] == 1


def test_transient_error_is_retried(monkeypatch):
    calls = {"n": 0}

    def fake_urlopen(request, timeout):
        calls["n"] += 1
        raise urllib.error.URLError("connection reset")

    monkeypatch.setattr(
        "fogbus6_core.intelligence.live_transport.urllib.request.urlopen",
        fake_urlopen)
    monkeypatch.setattr(
        "fogbus6_core.intelligence.live_transport.time.sleep", lambda s: None)
    transport = DeepSeekTransport(api_key="k", max_retries=2)
    with pytest.raises(LiveTransportError):
        transport.complete("p", {})
    assert calls["n"] == 3


def test_empty_key_is_refused():
    with pytest.raises(LiveTransportError):
        DeepSeekTransport(api_key="")


# ---------------------------------------------------------------------------
# Transient replies and call accounting
# ---------------------------------------------------------------------------


def _document(content, finish_reason="stop", usage=None):
    document = {
        "choices": [
            {
                "message": {"content": content},
                "finish_reason": finish_reason,
            }
        ]
    }
    if usage is not None:
        document["usage"] = usage
    return FakeResponse(json.dumps(document).encode())


def _sequence(responses):
    """urlopen stub returning the queued responses in order, then the last."""
    queue = list(responses)

    def fake_urlopen(request, timeout):
        return queue.pop(0) if len(queue) > 1 else queue[0]

    return fake_urlopen


def test_empty_reply_is_retried_when_the_transport_declares_it_transient(
    monkeypatch,
):
    """The campaign's real transient: a reasoning model that used the budget."""
    monkeypatch.setattr(
        "fogbus6_core.intelligence.live_transport.urllib.request.urlopen",
        _sequence(
            [
                _document("", finish_reason="length"),
                _document('{"weights_physical": {"response": 1.0}}'),
            ]
        ),
    )
    monkeypatch.setattr(
        "fogbus6_core.intelligence.live_transport.time.sleep", lambda s: None)
    transport = DeepSeekTransport(api_key="k", max_retries=2)
    reply = transport.complete("p", {})

    assert reply == {"weights_physical": {"response": 1.0}}
    # The call is counted once, when it produced a usable reply.
    assert transport.calls == 1
    assert transport.failed_calls == 1
    assert transport.failure_kinds == {"truncated": 1}


def test_choice_less_reply_is_retried(monkeypatch):
    empty_choices = FakeResponse(json.dumps({"choices": []}).encode())
    monkeypatch.setattr(
        "fogbus6_core.intelligence.live_transport.urllib.request.urlopen",
        _sequence([empty_choices, _document('{"weights_physical": {"x": 1.0}}')]),
    )
    monkeypatch.setattr(
        "fogbus6_core.intelligence.live_transport.time.sleep", lambda s: None)
    transport = DeepSeekTransport(api_key="k", max_retries=1)
    assert transport.complete("p", {}) == {"weights_physical": {"x": 1.0}}
    assert transport.calls == 1
    assert transport.failure_kinds == {"choice_less": 1}


def test_truncated_json_is_retried(monkeypatch):
    monkeypatch.setattr(
        "fogbus6_core.intelligence.live_transport.urllib.request.urlopen",
        _sequence(
            [
                _document('{"weights_physical": {"resp', finish_reason="length"),
                _document('{"weights_physical": {"resp": 1.0}}'),
            ]
        ),
    )
    monkeypatch.setattr(
        "fogbus6_core.intelligence.live_transport.time.sleep", lambda s: None)
    transport = DeepSeekTransport(api_key="k", max_retries=1)
    assert transport.complete("p", {}) == {
        "weights_physical": {"resp": 1.0}
    }
    assert transport.calls == 1
    assert transport.failure_kinds == {"truncated": 1}


def test_a_rejected_reply_is_not_counted_as_a_call(monkeypatch):
    """A prose reply used to be counted as a call before being rejected."""
    monkeypatch.setattr(
        "fogbus6_core.intelligence.live_transport.urllib.request.urlopen",
        lambda request, timeout: _document("I think the best plan is..."))
    transport = DeepSeekTransport(api_key="k")
    with pytest.raises(LiveTransportError) as caught:
        transport.complete("p", {})

    assert caught.value.retryable is False
    assert transport.calls == 0
    assert transport.failed_calls == 1
    assert transport.failure_kinds == {"prose": 1}


def test_exhausting_a_transient_reply_raises_a_retryable_error(monkeypatch):
    monkeypatch.setattr(
        "fogbus6_core.intelligence.live_transport.urllib.request.urlopen",
        lambda request, timeout: _document("", finish_reason="length"))
    monkeypatch.setattr(
        "fogbus6_core.intelligence.live_transport.time.sleep", lambda s: None)
    transport = DeepSeekTransport(api_key="k", max_retries=2)
    with pytest.raises(LiveTransportError) as caught:
        transport.complete("p", {})

    assert caught.value.retryable is True
    assert caught.value.finish_reason == "length"
    assert transport.calls == 0
    assert transport.failed_calls == 3  # every attempt is retained


def test_usage_is_recorded_only_for_validated_replies(monkeypatch):
    monkeypatch.setattr(
        "fogbus6_core.intelligence.live_transport.urllib.request.urlopen",
        _sequence(
            [
                _document("", finish_reason="length", usage={"total_tokens": 5}),
                _document('{"weights_physical": {"x": 1.0}}',
                          usage={"total_tokens": 9}),
            ]
        ),
    )
    monkeypatch.setattr(
        "fogbus6_core.intelligence.live_transport.time.sleep", lambda s: None)
    transport = DeepSeekTransport(api_key="k", max_retries=1)
    transport.complete("p", {})
    assert transport.usage == [{"total_tokens": 9}]


# ---------------------------------------------------------------------------
# Multi-tier HPC + Cloud SSH Relay transport & executor band-width support
# ---------------------------------------------------------------------------


_REPO_ROOT = Path(__file__).resolve().parent.parent
_COMPONENTS = ("actor", "master", "remoteLogger", "taskExecutor", "user")


def _recv_exact(sock: socket.socket, count: int) -> bytes:
    buf = bytearray()
    while len(buf) < count:
        chunk = sock.recv(count - len(buf))
        if not chunk:
            raise EOFError("unexpected EOF")
        buf.extend(chunk)
    return bytes(buf)


def _start_echo_server():
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(8)
    srv.settimeout(0.05)
    stop = threading.Event()
    port = srv.getsockname()[1]

    def handle(conn: socket.socket):
        try:
            while not stop.is_set():
                data = conn.recv(4096)
                if not data:
                    break
                conn.sendall(data)
        except OSError:
            pass
        finally:
            conn.close()

    def serve():
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            threading.Thread(target=handle, args=(conn,), daemon=True).start()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    return srv, port, stop, thread


def _start_socks5_server(reject_rep: int = 0):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(8)
    srv.settimeout(0.05)
    stop = threading.Event()
    port = srv.getsockname()[1]
    requests_seen: list[tuple[int, str, int]] = []
    lock = threading.Lock()

    def pipe(src: socket.socket, dst: socket.socket):
        try:
            while True:
                chunk = src.recv(4096)
                if not chunk:
                    break
                dst.sendall(chunk)
        except OSError:
            pass
        finally:
            try:
                dst.shutdown(socket.SHUT_WR)
            except OSError:
                pass

    def handle(client: socket.socket):
        upstream = None
        try:
            ver, nmethods = _recv_exact(client, 2)
            assert ver == 5
            methods = _recv_exact(client, nmethods)
            assert 0 in methods
            client.sendall(b"\x05\x00")

            ver, cmd, _rsv, atyp = _recv_exact(client, 4)
            assert ver == 5 and cmd == 1
            if atyp == 1:
                raw_ip = _recv_exact(client, 4)
                host = socket.inet_ntoa(raw_ip)
            elif atyp == 3:
                dlen = _recv_exact(client, 1)[0]
                host = _recv_exact(client, dlen).decode("utf-8")
            else:
                raise AssertionError(f"unexpected ATYP {atyp}")
            dest_port = struct.unpack("!H", _recv_exact(client, 2))[0]

            with lock:
                requests_seen.append((atyp, host, dest_port))

            if reject_rep != 0:
                client.sendall(
                    bytes([5, reject_rep, 0, 1])
                    + socket.inet_aton("0.0.0.0")
                    + struct.pack("!H", 0)
                )
                return

            upstream = socket.create_connection(("127.0.0.1", dest_port), timeout=5.0)
            upstream.settimeout(None)
            client.sendall(
                b"\x05\x00\x00\x01"
                + socket.inet_aton("127.0.0.1")
                + struct.pack("!H", dest_port)
            )
            t1 = threading.Thread(target=pipe, args=(client, upstream), daemon=True)
            t2 = threading.Thread(target=pipe, args=(upstream, client), daemon=True)
            t1.start()
            t2.start()
            t1.join(timeout=5.0)
            t2.join(timeout=5.0)
        except (EOFError, OSError):
            pass
        finally:
            client.close()
            if upstream is not None:
                upstream.close()

    def serve():
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            threading.Thread(target=handle, args=(conn,), daemon=True).start()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    return srv, port, requests_seen, stop, thread


def test_fb6_bind_ip_separates_local_bind_from_advertised_addr(
    fake_env, utils_importer, monkeypatch
):
    """FB6_BIND_IP binds locally while preserving the advertised relay IP."""
    utils_importer("actor")
    from utils.connection.messageReceiver import MessageReceiver

    class _TestReceiver(MessageReceiver):
        def handle(self):
            pass

        def handleMessage(self):
            pass

    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.bind(("127.0.0.1", 0))
    free_port = probe.getsockname()[1]
    probe.close()

    monkeypatch.setenv("FB6_BIND_IP", "127.0.0.1")

    receiver = object.__new__(_TestReceiver)
    receiver.serverSocket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    receiver.addr = ("198.51.100.42", 0)
    receiver.debugLogger = mock.MagicMock()

    ephemeral_receiver = object.__new__(_TestReceiver)
    ephemeral_receiver.serverSocket = socket.socket(
        socket.AF_INET, socket.SOCK_STREAM
    )
    ephemeral_receiver.addr = ("198.51.100.42", 0)
    ephemeral_receiver.debugLogger = mock.MagicMock()
    try:
        ok = receiver.tryListeningOn(
            addr=("198.51.100.42", free_port),
            portRange=(free_port, free_port + 5),
        )
        assert ok is True
        assert receiver.serverSocket.getsockname() == ("127.0.0.1", free_port)
        assert receiver.addr == ("198.51.100.42", free_port)

        assert ephemeral_receiver.listenOn(addr=("198.51.100.42", 0)) is True
        bound_ip, bound_port = ephemeral_receiver.serverSocket.getsockname()
        assert bound_ip == "127.0.0.1"
        assert bound_port > 0
        assert ephemeral_receiver.addr == ("198.51.100.42", bound_port)
    finally:
        receiver.serverSocket.close()
        ephemeral_receiver.serverSocket.close()

    # Keep all 5 component copies of both transport modules byte-identical.
    for filename in ("messageReceiver.py", "messageSender.py"):
        canonical = (
            _REPO_ROOT
            / "containers"
            / "actor"
            / "sources"
            / "utils"
            / "connection"
            / filename
        ).read_bytes()
        for component in _COMPONENTS:
            copy_bytes = (
                _REPO_ROOT
                / "containers"
                / component
                / "sources"
                / "utils"
                / "connection"
                / filename
            ).read_bytes()
            assert copy_bytes == canonical, (component, filename)


def test_socks5_proxy_connect_and_loopback_bypass(
    fake_env, utils_importer, monkeypatch
):
    """Outbound non-loopback connects tunnel via RFC 1928 SOCKS5; loopback bypasses."""
    utils_importer("actor")
    from utils.connection.messageSender import (
        _should_bypass_socks5,
        create_socket,
    )

    echo_srv, target_port, echo_stop, echo_thread = _start_echo_server()
    proxy_srv, proxy_port, proxy_requests, proxy_stop, proxy_thread = (
        _start_socks5_server()
    )
    try:
        monkeypatch.setenv("FB6_SOCKS5_PROXY", f"127.0.0.1:{proxy_port}")
        monkeypatch.delenv("FB6_SOCKS5_BYPASS", raising=False)

        # IPv4 destination routes via SOCKS5 (ATYP=1) and restores blocking mode.
        proxied = create_socket(
            tls_enabled=False, dest_addr=("198.51.100.99", target_port)
        )
        try:
            assert proxied.gettimeout() is None
            assert (
                proxied.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY) == 1
            )
            proxied.sendall(b"ping-socks5")
            assert _recv_exact(proxied, len(b"ping-socks5")) == b"ping-socks5"
        finally:
            proxied.close()

        assert proxy_requests == [(1, "198.51.100.99", target_port)]

        # Domain destination routes via SOCKS5 (ATYP=3).
        domain_sock = create_socket(
            tls_enabled=False, dest_addr=("relay-peer.example", target_port)
        )
        try:
            domain_sock.sendall(b"ping-domain")
            assert (
                _recv_exact(domain_sock, len(b"ping-domain")) == b"ping-domain"
            )
        finally:
            domain_sock.close()

        assert proxy_requests[-1] == (3, "relay-peer.example", target_port)

        # Loopback destination bypasses the SOCKS5 proxy completely.
        direct = create_socket(
            tls_enabled=False, dest_addr=("127.0.0.1", target_port)
        )
        try:
            direct.sendall(b"ping-direct")
            assert _recv_exact(direct, len(b"ping-direct")) == b"ping-direct"
        finally:
            direct.close()

        assert len(proxy_requests) == 2

        # Optional FB6_SOCKS5_BYPASS supports CIDR prefixes and exact hosts.
        monkeypatch.setenv("FB6_SOCKS5_BYPASS", "198.51.100.0/24,direct.local")
        assert _should_bypass_socks5("198.51.100.99") is True
        assert _should_bypass_socks5("direct.local") is True
        assert _should_bypass_socks5("203.0.113.10") is False
    finally:
        proxy_stop.set()
        echo_stop.set()
        proxy_srv.close()
        echo_srv.close()
        proxy_thread.join(timeout=2.0)
        echo_thread.join(timeout=2.0)


def test_socks5_proxy_error_reply_raises_oserror(
    fake_env, utils_importer, monkeypatch
):
    """Non-zero SOCKS5 REP codes raise a descriptive OSError."""
    utils_importer("actor")
    from utils.connection.messageSender import create_socket

    proxy_srv, proxy_port, _seen, proxy_stop, proxy_thread = (
        _start_socks5_server(reject_rep=5)
    )
    try:
        monkeypatch.setenv("FB6_SOCKS5_PROXY", f"127.0.0.1:{proxy_port}")
        monkeypatch.delenv("FB6_SOCKS5_BYPASS", raising=False)
        with pytest.raises(OSError, match="REP=5"):
            create_socket(tls_enabled=False, dest_addr=("198.51.100.99", 5001))
    finally:
        proxy_stop.set()
        proxy_srv.close()
        proxy_thread.join(timeout=2.0)


def test_executor_band_width_override_and_stock_default(
    fake_env, utils_importer, monkeypatch
):
    """FB6_EXECUTOR_BAND_WIDTH=48 produces compact 48-port bands; unset keeps 8-band split."""
    utils_importer("actor")
    from utils.actor.initiator.taskExecutor import executor_band

    actor_range = (50000, 50100)
    exec_range = (50201, 60000)

    monkeypatch.setenv("FB6_EXECUTOR_BAND_WIDTH", "48")
    for idx in range(8):
        expected = (50201 + idx * 48, 50201 + (idx + 1) * 48)
        assert (
            executor_band(exec_range, 50000 + idx, actor_range) == expected
        )
    assert executor_band(exec_range, 50000, actor_range) == (50201, 50249)
    assert executor_band(exec_range, 50001, actor_range) == (50249, 50297)
    # Clamps cleanly when band tail exceeds the configured upper bound.
    assert executor_band((50201, 50260), 50001, actor_range) == (50249, 50260)

    monkeypatch.delenv("FB6_EXECUTOR_BAND_WIDTH", raising=False)
    stock_range = (50201, 60001)
    stock_width = (stock_range[1] - stock_range[0]) // 8
    for idx in range(8):
        expected = (
            stock_range[0] + idx * stock_width,
            stock_range[0] + (idx + 1) * stock_width,
        )
        assert (
            executor_band(stock_range, 50000 + idx, actor_range) == expected
        )
