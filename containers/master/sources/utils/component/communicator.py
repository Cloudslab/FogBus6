from abc import ABC
from collections import defaultdict
from threading import Event, Lock

from ..connection import BasicMessageHandler
from ..types import Address, Component, ComponentRole


class Communicator(BasicMessageHandler, ABC):
    sender_locks: defaultdict[str, Lock] = defaultdict(lambda: Lock())
    networkTimeDiff: dict[tuple[str, int], float] = {}
    isRegistered: Event = Event()

    def __init__(
            self,
            role: ComponentRole,
            addr: Address,
            portRange: tuple[int, int],
            logLevel: int,
            masterAddr: Address,
            remoteLoggerAddr: Address,
            ignoreSocketError: bool = False,
            enableTLS: bool = False,
            certFile: str = '',
            keyFile: str = '',
            domainName: str = '',
            threadNumber: int = 8):
        bmh_kwargs = dict(
            role=role,
            addr=addr,
            logLevel=logLevel,
            ignoreSocketError=ignoreSocketError,
            portRange=portRange,
            enableTLS=enableTLS,
            certFile=certFile,
            keyFile=keyFile)
        if threadNumber != 8:
            bmh_kwargs['threadNumber'] = threadNumber
        BasicMessageHandler.__init__(self, **bmh_kwargs)
        self.serveEvent.wait()
        self.me = Component(
            hostID=self.hostID,
            role=self.role,
            addr=self.addr)
        self.master = Component(
            role=ComponentRole.MASTER,
            addr=masterAddr)
        self.remoteLogger = Component(
            role=ComponentRole.REMOTE_LOGGER,
            addr=remoteLoggerAddr)
        self.domainName = domainName

    def setName(
            self,
            addr,
            name: str = None,
            nameLogPrinting: str = None,
            nameConsistent: str = None,
            componentID: str = None,
            hostID: str = None,
            setIsRegistered: bool = False):

        self.setIdentities(
            addr=addr,
            name=name,
            componentID=componentID,
            nameLogPrinting=nameLogPrinting,
            nameConsistent=nameConsistent,
            hostID=hostID)
        self.me.setIdentities(
            addr=addr,
            name=name,
            componentID=componentID,
            nameLogPrinting=nameLogPrinting,
            nameConsistent=nameConsistent,
            hostID=hostID)
        self.renewDebugLogger(
            debugLoggerName=self.nameLogPrinting,
            logLevel=self.logLevel)
        if self.role in {ComponentRole.MASTER, ComponentRole.REMOTE_LOGGER}:
            self.isRegistered.set()
            return
        if setIsRegistered:
            self.isRegistered.set()
            return
