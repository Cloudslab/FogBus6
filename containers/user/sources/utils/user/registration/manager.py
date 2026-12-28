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


class RegistrationManager:

    def __init__(
            self,
            basicComponent: BasicComponent,
            appName: str,
            label: str = 'N/A',
            legacy_oneshot: bool = False,
            persistent_session: bool = False):

        self.label = label
        self.appName = appName
        self.basicComponent = basicComponent
        self.actorsCount = 0
        self.requestSentTime = 0
        self._actors_ready_event = threading.Event()
        self.legacy_oneshot = bool(legacy_oneshot)
        self.persistent_session = bool(persistent_session)
        self.liveQueuesMs: dict[str, float] = {}

    def registerAt(self, masterAddr: Address, task_count=None):
        self.basicComponent.master = Component(
            hostID='HostID',
            role=ComponentRole.MASTER,
            addr=masterAddr)
        self.waitForActors(masterAddr)
        data = {
            'label': self.label,
            'applicationName': self.appName,
            'hostID': self.basicComponent.hostID,
            'domainName': self.basicComponent.domainName}
        if task_count:
            data['task_count'] = task_count
        if getattr(self, 'persistent_session', False):
            data['keepSessionOpen'] = True

        self.basicComponent.sendMessage(
            messageType=MessageType.REGISTRATION,
            messageSubType=MessageSubType.REGISTER,
            data=data,
            destination=self.basicComponent.master)
        self.requestSentTime = time() * 1000
        self.basicComponent.debugLogger.info(
            'Sent registration to  {} ...'.format(str(self.basicComponent.master.addr)))
        self.basicComponent.isRegistered.wait()

    def waitForActors(self, masterAddr: Address):
        self.actorsCount = 0
        targetCount = 1
        count = 3000
        legacy = (
            bool(getattr(self, 'legacy_oneshot', False))
            or os.environ.get('FB6_LEGACY_ONESHOT_POLL', '0').strip() == '1'
        )
        event = getattr(self, '_actors_ready_event', None)
        if event is None:
            event = threading.Event()
            self._actors_ready_event = event

        self.basicComponent.debugLogger.info(
            'Waiting for enough %s at %s [%d/%d]',
            ComponentRole.ACTOR.value,
            str(masterAddr),
            self.actorsCount, targetCount)
        while count > 0:
            event.clear()
            self.basicComponent.sendMessage(
                messageType=MessageType.EXPERIMENTAL,
                messageSubType=MessageSubType.ACTORS_COUNT,
                data={},
                destination=self.basicComponent.master)
            if legacy:
                # Retain historical FogBus2 unconditional 2 s poll interval for
                # legacy Figure 3(a) comparisons (--legacy-oneshot /
                # FB6_LEGACY_ONESHOT_POLL=1).
                sleep(2)
            else:
                if self.actorsCount >= targetCount:
                    break
                event.wait(timeout=0.05)
            count -= 1
            if self.actorsCount >= targetCount:
                break

        self.basicComponent.debugLogger.info(
            'There are enough %s at %s [%d/%d]',
            ComponentRole.ACTOR.value,
            str(masterAddr),
            self.actorsCount, targetCount)
        return

    def testConnectivity(self, addr: Address):
        try:
            destination = Component(
                addr=addr)
            self.basicComponent.sendMessage(
                messageType=MessageType.NONE,
                messageSubType=MessageSubType.RESPONSE_TIME,
                data={},
                destination=destination)
            return True
        except OSError:
            return False
