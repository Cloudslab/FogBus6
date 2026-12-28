import os
import threading
from time import sleep, time

from ...component import BasicComponent
from ...types import (
    Address,
    Component,
    ComponentRole,
    MessageSubType,
    MessageType,
)

#: Reference to the real ``time.sleep`` so tests patching module-level ``sleep``
#: keep exercising their side effects while real runs wake immediately on the
#: ``_children_ready_event`` condition.
_REAL_SLEEP = sleep


class _NotifyingAddressDict(dict):
    """Address book that wakes ``lookupChildren`` as soon as all children arrive."""

    def __init__(self, owner: 'RegistrationManager', initial=None):
        super().__init__(initial or {})
        self._owner = owner

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self._maybe_notify()

    def update(self, *args, **kwargs):
        super().update(*args, **kwargs)
        self._maybe_notify()

    def _maybe_notify(self) -> None:
        owner = self._owner
        event = getattr(owner, '_children_ready_event', None)
        if event is None:
            return
        expected = getattr(owner, 'childrenTaskTokens', None) or ()
        if len(self) >= len(expected):
            event.set()


class RegistrationManager:

    def __init__(
            self,
            userID: str,
            actorID: str,
            taskName: str,
            taskToken: str,
            childrenTaskTokens: list[str],
            basicComponent: BasicComponent,
            totalCPUCores: int,
            cpuFreq: float):
        self.childrenTaskTokens = childrenTaskTokens
        self.taskToken = taskToken
        self.taskName = taskName
        self.actorID = actorID
        self.userID = userID
        self.basicComponent = basicComponent
        self._children_ready_event = threading.Event()
        self._children_addresses: dict[str, tuple] = _NotifyingAddressDict(self)
        self.totalCPUCores = totalCPUCores
        self.cpuFreq = cpuFreq

    @property
    def childrenAddresses(self) -> dict[str, tuple]:
        addrs = self.__dict__.get('_children_addresses')
        if addrs is None:
            if '_children_ready_event' not in self.__dict__:
                self._children_ready_event = threading.Event()
            addrs = _NotifyingAddressDict(self)
            self._children_addresses = addrs
        return addrs

    @childrenAddresses.setter
    def childrenAddresses(self, value: dict[str, tuple]) -> None:
        if '_children_ready_event' not in self.__dict__:
            self._children_ready_event = threading.Event()
        wrapped = _NotifyingAddressDict(self, value or {})
        self._children_addresses = wrapped
        expected = getattr(self, 'childrenTaskTokens', None) or ()
        if expected and len(wrapped) >= len(expected):
            self._children_ready_event.set()
        else:
            self._children_ready_event.clear()

    def setCredentials(
            self,
            userID: str,
            taskName: str,
            taskToken: str,
            childrenTaskTokens: list[str],
            actorID: str = None):
        self.userID = userID
        self.taskName = taskName
        self.taskToken = taskToken
        self.childrenTaskTokens = childrenTaskTokens
        # A reused executor may be handed to a different actor on the same host,
        # because the pool the master reuses from is keyed by host. Keeping the
        # actor this process was first spawned for would make its registration
        # claim that actor, and the READY it sends would resolve to the wrong
        # one. Absent actorID leaves the original, which is what a plain
        # re-registration wants.
        if actorID is not None:
            self.actorID = actorID
        # The children of the previous request are not the children of this one.
        # Keeping their addresses let a reused executor's ``lookupChildren``
        # see the counts already equal and report ready with the *old*
        # addresses, so it forwarded intermediate data to processes serving a
        # finished request and the new request never produced a result. It did
        # not show on a pinned placement only because there the children keep
        # the same addresses.
        self.childrenAddresses = {}

    def registerAt(
            self,
            userID: str,
            taskName: str,
            taskToken: str,
            masterAddr: Address,
            isReRegister: bool = False):
        if isReRegister:
            self.basicComponent.isRegistered.clear()
            self.basicComponent.master = Component(
                role=ComponentRole.MASTER,
                addr=masterAddr)
        data = {
            'userID': userID,
            'actorID': self.actorID,
            'taskName': taskName,
            'taskToken': taskToken,
            'domainName': self.basicComponent.domainName,
            # The socket this registration arrives on is an outbound
            # connection, so its peer address is an ephemeral port that dies
            # with the connection. A master that addresses an executor there
            # can only reach it while that connection happens to live, which is
            # why a parked executor never received its REUSE message. The
            # listener's address is stable for the process's lifetime.
            'bindAddr': list(self.basicComponent.addr)}
        self.basicComponent.sendMessage(
            messageType=MessageType.REGISTRATION,
            messageSubType=MessageSubType.REGISTER,
            data=data,
            destination=self.basicComponent.master)

    #: How long the executor waits for its children's addresses before it gives
    #: up. A local round trip is milliseconds; the old wait was a flat two
    #: seconds before every check, which a reused executor now pays on every
    #: request that has children.
    CHILD_LOOKUP_POLL_S = 0.05
    CHILD_LOOKUP_TIMEOUT_S = float(
        os.environ.get('FB6_CHILD_LOOKUP_TIMEOUT_S', '45.0')
    )

    def lookupChildren(self) -> bool:
        """Resolve the children's addresses, then report ready.

        Returns False when the addresses did not arrive in time: the executor is
        then not usable for this request and says so rather than claiming
        readiness with a partial address book.
        """
        started = time()
        legacy = os.environ.get('FB6_LEGACY_ONESHOT_POLL', '0').strip() == '1'
        event = getattr(self, '_children_ready_event', None)
        if event is None:
            event = threading.Event()
            self._children_ready_event = event
        while True:
            if len(self.childrenTaskTokens) == len(self.childrenAddresses):
                break
            if time() - started > self.CHILD_LOOKUP_TIMEOUT_S:
                self.basicComponent.debugLogger.error(
                    'Gave up waiting for %d of %d children after %.0f s',
                    len(self.childrenTaskTokens) - len(self.childrenAddresses),
                    len(self.childrenTaskTokens), self.CHILD_LOOKUP_TIMEOUT_S)
                return False
            event.clear()
            for childTaskToken in self.childrenTaskTokens:
                if childTaskToken in self.childrenAddresses:
                    continue
                data = {'taskToken': childTaskToken}
                self.basicComponent.sendMessage(
                    messageType=MessageType.PLACEMENT,
                    messageSubType=MessageSubType.LOOKUP,
                    data=data,
                    destination=self.basicComponent.master)
            if len(self.childrenTaskTokens) == len(self.childrenAddresses):
                break
            if sleep is not _REAL_SLEEP:
                sleep(self.CHILD_LOOKUP_POLL_S)
            elif legacy:
                sleep(2.0)
            else:
                event.wait(timeout=self.CHILD_LOOKUP_POLL_S)
        data = {'taskToken': self.taskToken}
        self.basicComponent.sendMessage(
            messageType=MessageType.ACKNOWLEDGEMENT,
            messageSubType=MessageSubType.READY,
            data=data,
            destination=self.basicComponent.master)
        self.basicComponent.debugLogger.debug(
            'Got %d children\'s addr' % len(self.childrenTaskTokens))
        return True
