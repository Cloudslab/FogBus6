import ipaddress
import os
import socket as _stdlib_socket
import ssl
import struct
import threading
from abc import abstractmethod
from pickle import dumps, loads
from queue import Empty, Queue
from socket import AF_INET, IPPROTO_TCP, SOCK_STREAM, TCP_NODELAY, socket
from threading import Lock
from time import sleep, time
from traceback import print_exc

from ..debugLogPrinter import DebugLogPrinter
from ..tools.terminate import terminate
from ..types import (
    Address,
    Component,
    ComponentRole,
    MessageSubSubType,
    MessageSubType,
    MessageType,
)
from .message import MessageReceived, MessageToSend

SEP = b","


def send_message(s: socket, messageInDict: dict):
    messageInBytes = dumps(messageInDict)
    msg_len = len(messageInBytes)
    messageInBytes = (
        msg_len.to_bytes(4, byteorder="big") + b"," + messageInBytes
    )
    s.sendall(messageInBytes)


def receive_message(buffer, clientSocket: socket):
    while len(buffer) < 5:
        ret = clientSocket.recv(4096)
        if not ret:
            raise Exception("Connection disconnected")
        buffer += ret
    msg_len = int.from_bytes(buffer[:4], byteorder="big")
    m = buffer[5:]

    if len(m) >= msg_len:
        messageInDict = loads(m[:msg_len])
        return messageInDict, msg_len, m[msg_len:]

    remaining = msg_len - len(m)
    chunks = [m]
    buffer = b""
    while remaining > 0:
        ret = clientSocket.recv(4096)
        if not ret:
            raise Exception("Connection disconnected")
        if len(ret) > remaining:
            chunks.append(ret[:remaining])
            buffer = ret[remaining:]
            break
        chunks.append(ret)
        remaining -= len(ret)
    messageInDict = loads(b"".join(chunks))
    return messageInDict, msg_len, buffer


class Connection:
    def __init__(
        self,
        tls_enabled,
        recv_queue,
        send_queue,
        buffer,
        addr=None,
        socket_obj=None,
        max_retries=10,
        retry_delay=1,
    ):
        self.tls_enabled = tls_enabled
        self.is_proactive = socket_obj is None
        self.buffer = buffer
        self.addr = addr
        self.socket = socket_obj
        self.recv_queue = recv_queue
        self.send_queue = send_queue
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.threads = []
        # One connection generation per live (socket, recv/send thread pair).
        # A reconnect bumps it so the threads of the dead stream notice they
        # have been superseded instead of sharing the queue and the new socket.
        self._generation = 0
        self._lifecycle_lock = Lock()

        if self.is_proactive:
            self._connect_with_retries()
            self._start_threads()
        else:
            if not self.socket:
                raise ValueError(
                    "A socket object must be provided for passive mode"
                )
            self._start_threads()

    def _connect_with_retries(self):
        attempts = 0
        while attempts < self.max_retries:
            try:
                self.socket = create_socket(
                    tls_enabled=self.tls_enabled, dest_addr=self.addr
                )
                return
            except Exception:
                attempts += 1
                sleep(self.retry_delay)
        raise Exception(
            f"Failed to connect to {self.addr} after "
            f"{self.max_retries} attempts"
        )

    def _start_threads(self):
        # A new generation: the pair below owns the socket from now on, and
        # the previous pair's threads see the change and stop.
        self._generation += 1
        generation = self._generation
        self.recv_thread = threading.Thread(
            target=self._recv_task, args=(generation,)
        )
        self.send_thread = threading.Thread(
            target=self._send_task, args=(generation,)
        )
        self.recv_thread.daemon = True
        self.send_thread.daemon = True
        self.recv_thread.start()
        self.send_thread.start()
        self.threads = [self.recv_thread, self.send_thread]

    def _current_generation(self, generation):
        """The generation this thread belongs to, defaulting to the current."""
        if generation is None:
            generation = getattr(self, "_generation", 0)
            self._generation = generation
        return generation

    def _recv_task(self, generation=None):
        generation = self._current_generation(generation)
        while generation == self._generation:
            try:
                content, packetSize, buffer = receive_message(
                    self.buffer, self.socket
                )
                if generation != self._generation:
                    # A newer connection already owns the stream; the bytes we
                    # just read came from the dead socket and must be dropped.
                    return
                self.buffer = buffer
                if content:
                    message = MessageReceived.fromDict(content)
                    self.recv_queue.put((message, packetSize))
                    continue
                # An empty payload means the peer closed the connection.
                raise Exception("Connection closed by the server")
            except Exception as e:
                # Connection died: run the standard socket-error path (close
                # socket; passive: requeue sentinel + terminate threads;
                # proactive: reconnect + restart threads) then exit this
                # thread cleanly. The raise inside _handle_socket_error is
                # contained so the daemon thread does not die noisily (pytest
                # flags unhandled thread exceptions).
                try:
                    self._handle_socket_error(
                        f"Receive error: {e}", generation=generation
                    )
                except Exception:
                    pass
                return

    def _send_task(self, generation=None):
        generation = self._current_generation(generation)
        while generation == self._generation:
            try:
                # Poll, so a reconnect (which bumps the generation) stops this
                # sender instead of leaving two senders on one queue.
                messageInDict = self.send_queue.get(timeout=0.1)
            except Empty:
                continue
            if generation != self._generation:
                # Superseded: the live sender owns the queue from here.
                self.send_queue.put(messageInDict)
                return
            try:
                send_message(self.socket, messageInDict)
            except Exception as exc:
                # Not sent: keep the message for the replacement sender rather
                # than dropping it silently, then run the socket-error path.
                self.send_queue.put(messageInDict)
                try:
                    self._handle_socket_error(
                        f"Send error: {exc}", send_data=None,
                        generation=generation,
                    )
                except Exception:
                    pass
                return

    def _handle_socket_error(
        self,
        message,
        send_data="socket connection closed without message",
        generation=None,
    ):
        lifecycle = getattr(self, "_lifecycle_lock", None)
        if lifecycle is None:
            # A duck-typed stand-in built without __init__ (tests).
            lifecycle = Lock()
            self._lifecycle_lock = lifecycle
        # Non-blocking: if another thread is already running this handler it
        # owns the cleanup (and, for a passive connection, is joining this very
        # thread), so waiting here would deadlock the pair.
        if not lifecycle.acquire(blocking=False):
            return
        try:
            if generation is not None and generation != self._generation:
                # Another thread already replaced this connection.
                return
            try:
                self.socket.close()
            except (OSError, AttributeError):
                pass
            if self.is_proactive:
                # The dead stream's partial frame must not prefix the new one.
                self.buffer = b""
                self._connect_with_retries()
                self._start_threads()
            else:
                if send_data:
                    self.send_queue.put(send_data)
                self._terminate_threads()
                raise Exception(message)
        finally:
            lifecycle.release()

    def _terminate_threads(self):
        for thread in self.threads:
            if thread.is_alive():
                try:
                    thread.join()
                except Exception:
                    pass
        self.threads.clear()

    def send_message(self, message):
        self.send_queue.put(message)

    def close(self):
        # Retire the current generation first, so the recv/send loops exit on
        # their own instead of being joined from inside a closed socket.
        self._generation = getattr(self, "_generation", 0) + 1
        try:
            self.socket.close()
        finally:
            self._terminate_threads()


def enable_tcp_nodelay(sock: socket) -> None:
    """Turn Nagle's algorithm off on a connected TCP socket (best effort).

    Why this exists. This runtime sends small control messages back-to-back on
    one connection: a task executor first reports its per-task metric, then
    sends the intermediate/final result. With Nagle's algorithm on, the second
    small write is held until the peer's delayed ACK arrives -- up to ~40 ms on
    Linux. On the four-task chain that second write is a forward to the next
    task, and the delay sits between two hops; on a single-task (fused) DAG it
    is the terminal result the request is waiting for, so the whole request pays
    it. E1 measured exactly that: the task executor's ``sendall`` of the final
    result returned 40.7 ms before the master read it.

    Every connected socket is configured, client and accepted alike, so no
    component can reintroduce the stall in one direction only. Non-TCP sockets
    (test doubles, AF_UNIX) simply ignore the option.
    """
    try:
        sock.setsockopt(IPPROTO_TCP, TCP_NODELAY, 1)
    except (OSError, AttributeError):
        # Not an IP/TCP socket; there is no Nagle algorithm to disable.
        pass


_DEFAULT_CREATE_CONTEXT = ssl.create_default_context
_CLIENT_TLS_CONTEXT: ssl.SSLContext | None = None


def _get_client_tls_context():
    """Return a client TLS context, verifying against ``FB6_TLS_CA_FILE`` when set."""
    global _CLIENT_TLS_CONTEXT
    ca_file = os.environ.get("FB6_TLS_CA_FILE", "").strip()
    if ca_file:
        context = ssl.create_default_context(cafile=ca_file)
        context.verify_mode = ssl.CERT_REQUIRED
        check_host_raw = (
            os.environ.get("FB6_TLS_CHECK_HOSTNAME", "1").strip().lower()
        )
        context.check_hostname = check_host_raw not in (
            "0",
            "false",
            "no",
            "off",
        )
        return context
    if ssl.create_default_context is not _DEFAULT_CREATE_CONTEXT:
        context = ssl.create_default_context()
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
        return context
    if _CLIENT_TLS_CONTEXT is None:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
        _CLIENT_TLS_CONTEXT = context
    return _CLIENT_TLS_CONTEXT


_SOCKS5_HANDSHAKE_TIMEOUT_S = 15.0


def _is_loopback_host(host: str) -> bool:
    normalized = (host or "").strip().lower()
    if normalized in ("127.0.0.1", "localhost", "::1") or normalized.startswith(
        "127."
    ):
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


_DEFAULT_SOCKS5_BYPASS = "127.0.0.1,localhost"
_SOCKS5_RR_LOCK = Lock()
_SOCKS5_RR_COUNTER = 0


def _reset_socks5_shard_counter() -> None:
    """Reset the SOCKS5 shard round-robin counter (for deterministic tests)."""
    global _SOCKS5_RR_COUNTER
    with _SOCKS5_RR_LOCK:
        _SOCKS5_RR_COUNTER = 0


def _next_socks5_shard_index(shard_count: int) -> int:
    global _SOCKS5_RR_COUNTER
    with _SOCKS5_RR_LOCK:
        idx = _SOCKS5_RR_COUNTER
        _SOCKS5_RR_COUNTER += 1
    return idx % max(1, shard_count)


def _should_bypass_socks5(host: str) -> bool:
    if _is_loopback_host(host):
        return True
    bypass_raw = os.environ.get("FB6_SOCKS5_BYPASS", _DEFAULT_SOCKS5_BYPASS).strip()
    if not bypass_raw:
        return False
    normalized = (host or "").strip().lower()
    if not normalized:
        return False
    try:
        dest_ip = ipaddress.ip_address(normalized)
    except ValueError:
        dest_ip = None
    for raw_entry in bypass_raw.split(","):
        entry = raw_entry.strip().lower()
        if not entry:
            continue
        if entry == normalized:
            return True
        if "/" in entry:
            try:
                net = ipaddress.ip_network(entry, strict=False)
            except ValueError:
                net = None
            if net is not None:
                if dest_ip is not None and dest_ip in net:
                    return True
                continue
        try:
            entry_ip = ipaddress.ip_address(entry)
        except ValueError:
            entry_ip = None
        if entry_ip is not None:
            if dest_ip is not None and dest_ip == entry_ip:
                return True
            continue
        # Hostname / host-substring match (e.g. ".hpc.internal", "hpc-node", "direct.local").
        if entry in normalized:
            return True
    return False


def _parse_socks5_proxy(proxy: str) -> tuple[str, int]:
    cleaned = proxy.strip()
    for prefix in ("socks5h://", "socks5://"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
            break
    host, sep, port_str = cleaned.rpartition(":")
    if not sep or not host or not port_str:
        raise ValueError(f"Invalid FB6_SOCKS5_PROXY value: {proxy!r}")
    return host.strip("[]"), int(port_str)


def _parse_socks5_proxies(raw_proxies: str) -> list[tuple[str, str, int]]:
    shards: list[tuple[str, str, int]] = []
    for token in (raw_proxies or "").split(","):
        stripped = token.strip()
        if not stripped:
            continue
        host, port = _parse_socks5_proxy(stripped)
        shards.append((stripped, host, port))
    return shards


def _recv_exact(sock: socket, count: int) -> bytes:
    buf = bytearray()
    while len(buf) < count:
        chunk = sock.recv(count - len(buf))
        if not chunk:
            raise OSError("SOCKS5 proxy closed connection during handshake")
        buf.extend(chunk)
    return bytes(buf)


def _socks5_connect(
    client_socket: socket, dest_addr: Address, socks_proxy: str
) -> None:
    client_socket.sendall(b"\x05\x01\x00")
    greeting = _recv_exact(client_socket, 2)
    if greeting != b"\x05\x00":
        raise OSError(
            f"SOCKS5 proxy {socks_proxy} rejected no-auth greeting: {greeting!r}"
        )

    dest_host = str(dest_addr[0])
    dest_port = struct.pack("!H", int(dest_addr[1]))
    try:
        ipv4 = ipaddress.IPv4Address(dest_host)
    except ValueError:
        ipv4 = None
    if ipv4 is not None:
        req = b"\x05\x01\x00\x01" + ipv4.packed + dest_port
    else:
        try:
            ipv6 = ipaddress.IPv6Address(dest_host)
        except ValueError:
            ipv6 = None
        if ipv6 is not None:
            req = b"\x05\x01\x00\x04" + ipv6.packed + dest_port
        else:
            host_b = dest_host.encode("utf-8")
            if len(host_b) > 255:
                raise ValueError(
                    f"SOCKS5 destination host exceeds 255 bytes: {dest_host!r}"
                )
            req = b"\x05\x01\x00\x03" + bytes([len(host_b)]) + host_b + dest_port

    client_socket.sendall(req)
    ver, rep, _rsv, atyp = _recv_exact(client_socket, 4)
    if ver != 5 or rep != 0:
        raise OSError(
            f"SOCKS5 connect to {dest_addr} via {socks_proxy} failed with REP={rep}"
        )
    if atyp == 1:
        _recv_exact(client_socket, 4 + 2)
    elif atyp == 3:
        domain_len = _recv_exact(client_socket, 1)[0]
        _recv_exact(client_socket, domain_len + 2)
    elif atyp == 4:
        _recv_exact(client_socket, 16 + 2)
    else:
        raise OSError(
            f"SOCKS5 connect to {dest_addr} via {socks_proxy} returned unsupported ATYP={atyp}"
        )


def create_socket(
    tls_enabled: bool | str,
    dest_addr: Address | int,
    timeout: float | None = None,
):
    if isinstance(tls_enabled, str) and isinstance(dest_addr, int):
        dest_addr = (tls_enabled, int(dest_addr))
        tls_enabled = False
    target = (str(dest_addr[0]), int(dest_addr[1]))
    socks_proxy_raw = os.environ.get("FB6_SOCKS5_PROXY", "").strip()
    shards = (
        _parse_socks5_proxies(socks_proxy_raw)
        if socks_proxy_raw and not _should_bypass_socks5(target[0])
        else []
    )

    client_socket = None
    if shards:
        start_idx = _next_socks5_shard_index(len(shards))
        handshake_timeout = (
            float(timeout)
            if timeout is not None
            else _SOCKS5_HANDSHAKE_TIMEOUT_S
        )
        last_exc: Exception | None = None
        for offset in range(len(shards)):
            proxy_label, proxy_host, proxy_port = shards[
                (start_idx + offset) % len(shards)
            ]
            candidate = socket(AF_INET, SOCK_STREAM)
            try:
                candidate.settimeout(handshake_timeout)
                candidate.connect((proxy_host, proxy_port))
                enable_tcp_nodelay(candidate)
                _socks5_connect(candidate, target, proxy_label)
                candidate.settimeout(timeout)
                client_socket = candidate
                break
            except OSError as exc:
                last_exc = exc
                candidate.close()
            except Exception:
                candidate.close()
                raise
        if client_socket is None:
            assert last_exc is not None
            raise last_exc
    else:
        if timeout is not None:
            client_socket = _stdlib_socket.create_connection(
                target, timeout=float(timeout)
            )
        else:
            client_socket = _stdlib_socket.create_connection(target)
        enable_tcp_nodelay(client_socket)
        client_socket.settimeout(timeout)

    try:
        if tls_enabled:
            context = _get_client_tls_context()
            client_socket = context.wrap_socket(
                client_socket, server_hostname=target[0]
            )
    except Exception:
        client_socket.close()
        raise
    return client_socket


class Connections(dict):
    """The per-destination connection table, with two locks.

    ``_lock`` protects the table itself and is held only for dictionary
    operations. Connection *creation* is serialised per destination by
    :meth:`lockFor`, so one unreachable destination can no longer block the
    other destinations' senders while its dial retries.
    """

    def __init__(self):
        super().__init__()
        self._lock = Lock()
        self._creationLocksLock = Lock()
        self._creationLocks = {}

    def acquire(self):
        self._lock.acquire()

    def release(self):
        self._lock.release()

    def lockFor(self, dest_addr) -> Lock:
        """The per-destination creation lock."""
        with self._creationLocksLock:
            lock = self._creationLocks.get(dest_addr)
            if lock is None:
                lock = Lock()
                self._creationLocks[dest_addr] = lock
            return lock

    def forget(self, dest_addr) -> None:
        """Drop a dead connection so the next send dials afresh."""
        self.acquire()
        try:
            self.pop(dest_addr, None)
        finally:
            self.release()


class MessageSender(Component, DebugLogPrinter):
    def __init__(
        self,
        role: ComponentRole,
        addr: Address,
        logLevel: int,
        messagesReceivedQueue: Queue[tuple[MessageReceived, int]],
        conns: Connections[str, Connection],
        ignoreSocketError: bool = False,
        tls_enabled: bool = False,
    ):
        DebugLogPrinter.__init__(self, logLevel)
        Component.__init__(self, role=role, addr=addr)
        self.tls_enabled = tls_enabled

        self.messagesToSendQueue: Queue[tuple[MessageToSend, bool, bool]] = (
            Queue()
        )
        self.messagesReceivedQueue = messagesReceivedQueue
        self.ignoreSocketError = ignoreSocketError
        self.conns = conns

    def sendMessage(
        self,
        messageToSend: MessageToSend = None,
        data: dict = None,
        destination: Component = None,
        messageType: MessageType = MessageType.NONE,
        messageSubType: MessageSubType = MessageSubType.NONE,
        messageSubSubType: MessageSubSubType = MessageSubSubType.NONE,
        ignoreSocketError: bool = None,
        showFailure: bool = True,
    ):

        if messageToSend is None:
            messageToSend = MessageToSend(
                messageType=messageType,
                data=data,
                destination=destination,
                messageSubType=messageSubType,
                messageSubSubType=messageSubSubType,
            )
        messageToSend.sentAtSourceTimestamp = time() * 1000

        destination = messageToSend.destination
        component = Component.fromDict(destination.toDict())
        messageToSend.destination = component

        self.messagesToSendQueue.put(
            (messageToSend, ignoreSocketError, showFailure)
        )

    @abstractmethod
    def _receiving_helper(self, source_addr: Address, thread_name: str):
        raise NotImplementedError

    def _connectionFor(self, dest_addr):
        """The connection for ``dest_addr``, dialling one if needed.

        The table lock is held only for dictionary accesses. The blocking
        ``Connection`` constructor runs outside it, under a per-destination
        lock: a failed connect raises with no lock held, and a slow dial to
        one dead host no longer blocks deliveries to the others.
        """
        self.conns.acquire()
        try:
            conn = self.conns.get(dest_addr)
        finally:
            self.conns.release()
        if conn is not None:
            return conn

        lock_for = getattr(self.conns, "lockFor", None)
        if callable(lock_for):
            creation_lock = lock_for(dest_addr)
        else:
            creation_lock = self.__dict__.setdefault(
                "_creationLock", Lock())
        with creation_lock:
            self.conns.acquire()
            try:
                conn = self.conns.get(dest_addr)
            finally:
                self.conns.release()
            if conn is not None:
                return conn
            conn = Connection(
                buffer=b"",
                tls_enabled=self.tls_enabled,
                recv_queue=self.messagesReceivedQueue,
                send_queue=Queue(),
                addr=dest_addr,
            )
            self.conns.acquire()
            try:
                self.conns[dest_addr] = conn
            finally:
                self.conns.release()
            return conn

    def messageSender(self):
        while True:
            try:
                messageToSend, ignoreSocketError, showFailure = (
                    self.messagesToSendQueue.get()
                )
                messageInDict = messageToSend.toDict()
                messageInDict["source"] = self.toDict()
                dest_addr = messageToSend.destination.addr
                conn = self._connectionFor(dest_addr)
                conn.send_message(messageInDict)

            except Exception:
                print_exc()
                if self.role not in (
                    ComponentRole.REMOTE_LOGGER,
                    ComponentRole.MASTER,
                ):
                    self.debugLogger.error("Failed to send message. Exiting")
                    terminate()
