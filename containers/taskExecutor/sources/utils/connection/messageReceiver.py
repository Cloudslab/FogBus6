import os
import ssl
from abc import abstractmethod
from queue import Queue
from socket import AF_INET, SO_REUSEADDR, SOCK_STREAM, SOL_SOCKET, socket
from threading import Event, Thread
from traceback import print_exc

from ..tools.terminate import terminate
from ..types import Address, ComponentRole, MessageSubType, MessageType
from .message import MessageReceived
from .messageSender import (
    Connection,
    Connections,
    MessageSender,
    MessageToSend,
    enable_tcp_nodelay,
    receive_message,
)


class MessageReceiver(MessageSender):
    def __init__(
        self,
        role: ComponentRole,
        addr: Address,
        portRange: tuple[int, int],
        logLevel: int,
        ignoreSocketError: bool = False,
        messagesReceivedQueue: Queue[tuple[MessageReceived, int]] | None = None,
        threadNumber: int = 8,
        cert_file: str = None,
        key_file: str = None,
        tls_enabled: bool = False,
    ):

        self.conns: Connections[str, Connection] = Connections()
        self.messagesReceivedQueue: Queue[tuple[MessageReceived, int]] = (
            Queue() if messagesReceivedQueue is None else messagesReceivedQueue
        )
        MessageSender.__init__(
            self,
            role=role,
            addr=addr,
            logLevel=logLevel,
            messagesReceivedQueue=self.messagesReceivedQueue,
            ignoreSocketError=ignoreSocketError,
            conns=self.conns,
        )
        self.portRange = portRange
        self.serverSocket = socket(AF_INET, SOCK_STREAM)
        self.cert_file = cert_file
        self.key_file = key_file
        self.tls_enabled = tls_enabled
        if self.tls_enabled:
            if not self.cert_file or not self.key_file:
                self.debugLogger.error(
                    "TLS enabled but no cert or key file provided"
                )
            elif not os.path.exists(self.cert_file) or not os.path.exists(
                self.key_file
            ):
                self.debugLogger.error(
                    "TLS enabled but no cert or key file not exist in path: "
                    "%s or %s",
                    self.cert_file,
                    self.key_file,
                )
                terminate()
            else:
                self.debugLogger.info(
                    "TLS enabled with cert file: %s and key file: %s",
                    self.cert_file,
                    self.key_file,
                )

        self.tls_socket = None

        self.threadsNumber: int = threadNumber
        self.serveEvent: Event = Event()
        self.autoListen()
        self.prepareThreadsPool()

    def prepareThreadsPool(self):
        j = 0
        for _ in range(self.threadsNumber):
            Thread(target=self.messageSender, name=f"MessageSender{j}").start()
            j += 1
            k = 0
            for _ in range(4):
                Thread(
                    target=self.handle, name=f"BasicMessageHandler{j}-{k}"
                ).start()
                k += 1
        Thread(target=self.serve, name="ConnectionServer").start()

    def autoListen(self):

        listenSuccess = self.tryListeningOn(
            addr=self.addr, portRange=self.portRange
        )
        if not listenSuccess:
            print_exc()
            self.debugLogger.error(
                "Failed to listen on addr: %s [%d, %d)",
                str(self.addr),
                self.portRange[0],
                self.portRange[1],
            )
            terminate()

    def serve(self):
        self.serveEvent.set()
        i = 0
        while True:
            client_socket = None
            clientAddress = None
            owned_by_conn = False
            try:
                client_socket, clientAddress = self.serverSocket.accept()
                if self.tls_enabled:
                    client_socket = self.wrap_socket_tls(
                        client_socket, server_side=True
                    )
                # The accepted half of a connection sends its own replies
                # (registration ACKs, dispatched payloads); configure it too.
                enable_tcp_nodelay(client_socket)
                self.debugLogger.info(f"KEEP RECEIVING: {clientAddress}")
                messageInDict, packetSize, buffer = receive_message(
                    b"", client_socket
                )
                message = MessageReceived.fromDict(messageInDict)
                source_addr = message.source.addr
                self.conns.acquire()
                try:
                    if (
                        source_addr not in self.conns
                        or client_socket != self.conns[source_addr].socket
                    ):
                        self.conns[source_addr] = Connection(
                            buffer=buffer,
                            tls_enabled=self.tls_enabled,
                            recv_queue=self.messagesReceivedQueue,
                            send_queue=Queue(),
                            socket_obj=client_socket,
                            addr=source_addr,
                        )
                    owned_by_conn = True
                finally:
                    self.conns.release()
                # forward log messages when role is MASTER
                #  Due to security requirementsUser, actor and task executor
                #  do not see RemoteLogger
                # they send logs to Master and Master forwards them to
                # RemoteLogger.
                # This will reduce the attack surface.
                if (
                    self.role == ComponentRole.MASTER
                    and message.type == MessageType.LOG
                    and message.subType != MessageSubType.ALL_RESOURCES_PROFILES
                ):
                    self.sendMessage(
                        messageToSend=MessageToSend.fromDict(messageInDict)
                    )
                    continue
                self.messagesReceivedQueue.put((message, packetSize))
                i += 1
            except ssl.SSLError:
                self.debugLogger.error(
                    f"Received invalid TLS connection from {clientAddress}"
                )
                if client_socket is not None and not owned_by_conn:
                    try:
                        client_socket.close()
                    except OSError:
                        pass
                continue
            except Exception:
                if client_socket is not None and not owned_by_conn:
                    try:
                        client_socket.close()
                    except OSError:
                        pass
                print_exc()
                if self.role not in (
                    ComponentRole.REMOTE_LOGGER,
                    ComponentRole.MASTER,
                ):
                    self.debugLogger.error("Failed to send message. Exiting")
                    terminate()
                continue

    def tryListeningOn(self, addr: Address, portRange: tuple[int, int]) -> bool:
        # Bind the address the caller asked for. Hard-coding 0.0.0.0 put every
        # component on one host into a single port namespace: on the loopback
        # deployment three actors each asked for executor port 50201, one lost the
        # race, and its task never ran. Binding the configured address removes the
        # shared namespace --- the actors sit on distinct loopback IPs --- and the
        # address peers connect to is the advertised one either way, so a caller
        # that wants every interface still passes 0.0.0.0 explicitly.
        bind_override = os.environ.get("FB6_BIND_IP", "").strip()
        ip, targetPort = (bind_override or addr[0] or "0.0.0.0"), addr[1]
        portLower, portUpper = portRange
        if targetPort != 0 and (
            targetPort < portLower or targetPort >= portUpper
        ):
            raise Exception(
                f"Port {targetPort} is out of config [{portLower}, {portUpper})"
            )
        # Specified port
        if targetPort != 0:
            try:
                success = self.listenOn(addr=(ip, targetPort))
                if success:
                    return True
            except OSError as error:
                # The caller asked for this port and another component on the
                # same host already holds it. That is not fatal: ``listenOn``
                # records the address actually bound, and peers connect to the
                # advertised one, so falling through to the scan below yields a
                # listening component that everyone can reach. Before this, a
                # single collision killed the process --- a task executor that
                # never ran, or a user whose whole request was lost --- leaving
                # only a traceback in the log.
                self.debugLogger.warning(
                    "Requested port %d is in use (%s); scanning the range",
                    targetPort,
                    error,
                )
            except Exception:
                from traceback import print_exc

                print_exc()
                return False

        # Did not specify port
        for targetPort in range(portRange[0], portRange[1]):
            try:
                success = self.listenOn(addr=(ip, targetPort))
                if success:
                    return True
            except OSError:
                self.debugLogger.debug(
                    "Port %d is in use; trying next port",
                    targetPort,
                )
                continue
        return False

    def wrap_socket_tls(self, socket_object, server_side=True):
        cache_key = (ssl.SSLContext, self.cert_file, self.key_file)
        cached = getattr(self, "_server_tls_cache", None)
        if cached is not None and cached[0] == cache_key:
            context = cached[1]
        else:
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.load_cert_chain(self.cert_file, self.key_file)
            self._server_tls_cache = (cache_key, context)
        tls_socket = context.wrap_socket(socket_object, server_side=server_side)
        return tls_socket

    def listenOn(self, addr: Address) -> bool:
        bind_override = os.environ.get("FB6_BIND_IP", "").strip()
        bind_addr = (bind_override, addr[1]) if bind_override else addr
        self.serverSocket.setsockopt(SOL_SOCKET, SO_REUSEADDR, 1)
        self.serverSocket.bind(bind_addr)
        self.serverSocket.listen()
        bound_port = (
            self.serverSocket.getsockname()[1] if bind_override else addr[1]
        )
        self.addr = (self.addr[0], bound_port)
        self.debugLogger.info(
            f"Listening at {str(self.serverSocket.getsockname())}"
        )
        self.debugLogger.info(f"Advertise addr is at {str(self.addr)}")
        return True

    @abstractmethod
    def handle(self):
        pass

    @abstractmethod
    def handleMessage(self):
        pass
