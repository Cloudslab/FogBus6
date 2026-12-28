from threading import Lock

from ....types.basic.address import Address
from ....types.component import Component, ComponentRole
from ...application.base import Application
from .actor import Actor
from .taskExecutor import TaskExecutor
from .tools import generateTokenList


class User(Component):
    def __init__(
            self,
            application: Application,
            taskNameToExecutor: dict[str, TaskExecutor] = None,
            addr: Address = ('0.0.0.0', 0),
            hostID: str = None,
            componentID: str = None,
            name: str = None,
            nameLogPrinting: str = None,
            nameConsistent: str = None,
            tokenList: list[str] = None,
            domainName: str = ''):
        Component.__init__(
            self,
            role=ComponentRole.USER,
            addr=addr,
            hostID=hostID,
            componentID=componentID,
            name=name,
            nameLogPrinting=nameLogPrinting,
            nameConsistent=nameConsistent,
            domainName=domainName)
        self.application = application
        self.taskNameList = application.taskNameList
        self.entryTaskNameList = application.entryTaskNameList
        self.tokenList = tokenList
        if self.tokenList is None:
            self.tokenList = generateTokenList(len(self.taskNameList))
        self.taskNameToToken: dict[str, str] = self.generateTaskNameToToken()
        self.taskNameToExecutor = taskNameToExecutor
        if self.taskNameToExecutor is None:
            self.taskNameToExecutor: dict[str, TaskExecutor] = {}

        self.unclaimedTasks: dict[tuple[str, str, str], list[str]] = {}
        #: Placement in flight: task key -> monotonic deadline after which the
        #: task may be placed again. A key stays in ``unclaimedTasks`` until its
        #: executor registers, so without this the placement loop cannot tell
        #: "not yet placed" from "placed and still registering", and re-sends
        #: every task whose registration outlasts one tick. Each re-send starts
        #: another executor: a nine-task graph ran twenty-one processes under
        #: injected latency, and a duplicate that registers first silently
        #: replaces the original, which is then never terminated.
        self.inFlightPlacements: dict[tuple[str, str, str], float] = {}
        #: How many times each task has been put back after the executor that
        #: claimed it exited. A task whose executor keeps dying must not spawn
        #: processes for ever: past the limit the request is ended with a reason
        #: instead.
        self.retryCounts: dict[tuple[str, str, str], int] = {}
        #: The number of times one task may be retried before its request ends.
        self.maxTaskRetries = 3
        self.lock: Lock = Lock()
        self.isReady = False

    def generateTaskNameToToken(self) -> dict[str, str]:
        inDict = {}
        for i, taskName in enumerate(self.taskNameList):
            inDict[taskName] = self.tokenList[i]
        return inDict

    def assignTask(
            self,
            actor: Actor,
            taskNameLabeled: str,
            taskToken: str,
            childrenTaskTokens: list[str]):
        compactedKey = (actor.hostID, taskNameLabeled, taskToken)
        self.lock.acquire()
        # A fresh decision re-authorises placement for this key, so an entry
        # left by an earlier decision must not suppress it.
        self.inFlightPlacements.pop(compactedKey, None)
        self.unclaimedTasks[compactedKey] = childrenTaskTokens
        self.lock.release()

    def claimTask(self, hostID: str, taskNameLabeled: str, taskToken: str) \
            -> bool:
        compactedKey = (hostID, taskNameLabeled, taskToken)
        self.lock.acquire()
        if compactedKey not in self.unclaimedTasks:
            self.lock.release()
            return False
        del self.unclaimedTasks[compactedKey]
        # The executor registered, so nothing is in flight for this key any
        # more. Cleared atomically with the claim, under the same lock.
        self.inFlightPlacements.pop(compactedKey, None)
        self.lock.release()
        return True

    def releaseTask(self, hostID: str, taskNameLabeled: str, taskToken: str,
                    childrenTaskTokens: list[str]) -> bool:
        """Put a claimed task back on the placement list after its executor died.

        A task leaves ``unclaimedTasks`` when its executor registers, so a
        process that exits mid-request leaves that task claimed by nothing. The
        task goes back with its in-flight entry cleared, which is what lets the
        placement path send it again; False means the task has been retried too
        often and its request cannot finish.
        """
        compactedKey = (hostID, taskNameLabeled, taskToken)
        self.lock.acquire()
        attempts = self.retryCounts.get(compactedKey, 0) + 1
        self.retryCounts[compactedKey] = attempts
        if attempts <= self.maxTaskRetries:
            self.unclaimedTasks[compactedKey] = childrenTaskTokens
            self.inFlightPlacements.pop(compactedKey, None)
        self.lock.release()
        return attempts <= self.maxTaskRetries

    def countUnclaimedTask(self) -> int:
        self.lock.acquire()
        count = len(self.unclaimedTasks)
        self.lock.release()
        return count

    def pendingTasks(self) -> dict:
        """A snapshot of the unclaimed placements, safe to format off-lock.

        The placement loop used to ``pformat`` the live mapping, which raises
        "dictionary changed size during iteration" when a registration lands
        mid-format and kills that user's placement thread.
        """
        self.lock.acquire()
        snapshot = dict(self.unclaimedTasks)
        self.lock.release()
        return snapshot

    @staticmethod
    def fromDict(inDict: dict):
        user = User(
            componentID=inDict['componentID'],
            addr=inDict['addr'],
            name=inDict['name'],
            nameLogPrinting=inDict['nameLogPrinting'],
            nameConsistent=inDict['nameConsistent'],
            hostID=inDict['hostID'],
            application=Application.fromDict(inDict['application']),
            tokenList=inDict['tokenList'])
        return user

    def toDict(self) -> dict:
        inDict = {
            'role': self.role,
            'componentID': self.componentID,
            'addr': self.addr,
            'name': self.name,
            'nameLogPrinting': self.nameLogPrinting,
            'nameConsistent': self.nameConsistent,
            'hostID': self.hostID,
            'application': self.application.toDict(),
            'tokenList': self.tokenList, }
        return inDict
