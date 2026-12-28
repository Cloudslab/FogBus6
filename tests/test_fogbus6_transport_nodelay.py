"""TCP_NODELAY on every connected socket — the E1 transport fix.

Why this test exists
--------------------
E1 measured the fused fast path at ~45 ms against a 15 ms four-task chain and
traced it to the transport: a task executor sends its per-task metric and then
its result back-to-back on one TCP connection, Nagle holds the second small
write until the peer's delayed ACK arrives (~40 ms on Linux), and on a
single-task (fused) DAG that second write *is* the terminal result. The fix is
one socket option, set on every connected socket in every component.

The deployed framework carries **five byte-identical copies** of
``utils/connection/messageSender.py`` and ``messageReceiver.py`` (one per
component). A fix applied to one copy only would leave four components silently
keeping the stall, so the duplication is asserted here explicitly.

These tests use loopback sockets only; no deployment is started.
"""

from __future__ import annotations

import socket
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
COMPONENTS = ("actor", "master", "remoteLogger", "taskExecutor", "user")


def _listener() -> tuple[socket.socket, tuple[str, int]]:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    return listener, listener.getsockname()


def test_create_socket_enables_tcp_nodelay(fake_env, utils_importer):
    """Every outbound connection is NODELAY: this is what removes the stall."""
    utils_importer("master")
    from utils.connection.messageSender import create_socket

    listener, addr = _listener()
    try:
        client = create_socket(tls_enabled=False, dest_addr=addr)
        try:
            assert (
                client.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY) == 1
            )
        finally:
            client.close()
    finally:
        listener.close()


def test_accepted_socket_can_be_configured(fake_env, utils_importer):
    """The accepted half is configured too, so replies cannot reintroduce it."""
    utils_importer("master")
    from utils.connection.messageSender import enable_tcp_nodelay

    listener, addr = _listener()
    client = socket.create_connection(addr)
    try:
        accepted, _ = listener.accept()
        try:
            enable_tcp_nodelay(accepted)
            assert (
                accepted.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY) == 1
            )
        finally:
            accepted.close()
    finally:
        client.close()
        listener.close()


def test_helper_tolerates_non_tcp_sockets(fake_env, utils_importer):
    """A non-IP socket has no Nagle algorithm; the helper must not raise."""
    utils_importer("master")
    from utils.connection.messageSender import enable_tcp_nodelay

    left, right = socket.socketpair()
    try:
        enable_tcp_nodelay(left)  # AF_UNIX: no IPPROTO_TCP option
    finally:
        left.close()
        right.close()


@pytest.mark.parametrize("component", COMPONENTS)
def test_every_component_copy_carries_the_fix(component):
    """All five duplicated copies must carry the option and its call sites.

    The receiver's ``serve()`` accepted-socket branch is checked as source text
    because driving it would start a listening component; the outbound path is
    exercised functionally by the test above.
    """
    sender = (
        ROOT / "containers" / component / "sources" / "utils" / "connection"
        / "messageSender.py"
    )
    receiver = (
        ROOT / "containers" / component / "sources" / "utils" / "connection"
        / "messageReceiver.py"
    )
    sender_source = sender.read_text()
    receiver_source = receiver.read_text()

    assert "def enable_tcp_nodelay" in sender_source, sender
    assert "from socket import AF_INET, IPPROTO_TCP, SOCK_STREAM, TCP_NODELAY, socket" in sender_source, sender
    assert "enable_tcp_nodelay(client_socket)" in sender_source, sender
    assert "enable_tcp_nodelay" in receiver_source, receiver
    assert "enable_tcp_nodelay(client_socket)" in receiver_source, receiver
    # And the five copies stay byte-identical, so a later edit cannot diverge.
    canonical = (
        ROOT / "containers" / "master" / "sources" / "utils" / "connection"
        / "messageSender.py"
    ).read_text()
    assert sender_source == canonical, (
        f"{sender} has diverged from master's copy; the transport fix must be "
        "applied identically to every component"
    )
