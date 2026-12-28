from ...component import BasicComponent
from ...connection import HandlerReturn, MessageReceived
from ...types import ComponentRole, MessageSubType, MessageType
from ..registry.base import EXECUTOR_POOL_CAP, Registry, bareTaskName
from ..registry.roles.taskExecutor import TaskExecutor
from ..registry.roles.user import User
from .tools import terminateMessage
from .tools.waitMessage import waitMessage


class AcknowledgementHandler:

    def __init__(
            self,
            registry: Registry,
            basicComponent: BasicComponent, ):

        self.registry = registry
        self.basicComponent = basicComponent

    def handleReady(self, message: MessageReceived) -> HandlerReturn:
        source = message.source
        if source.role is not ComponentRole.TASK_EXECUTOR:
            return terminateMessage(source)

        taskExecutors = self.registry.registeredManager.taskExecutors
        lookupKey = None
        if source.componentID and source.componentID in taskExecutors:
            lookupKey = source.componentID
        elif message.data.get('taskToken') and \
                message.data.get('taskToken') in taskExecutors:
            lookupKey = message.data.get('taskToken')
        elif source.nameConsistent in taskExecutors:
            lookupKey = source.nameConsistent
        if lookupKey is None:
            return
        taskExecutor: TaskExecutor = taskExecutors[lookupKey]
        expected = getattr(taskExecutor.task, 'token', None)
        announced = message.data.get('taskToken')
        if expected and announced and announced != expected:
            # A READY from the executor's previous request: it names a token
            # this record no longer holds, so it cannot satisfy this barrier.
            self.basicComponent.debugLogger.debug(
                'Ignoring stale ready from %s (token %s, expected %s)',
                taskExecutor.nameLogPrinting or source.nameConsistent,
                announced, expected)
            return
        taskExecutor.ready.set()

        userID = taskExecutor.userID
        if userID not in self.registry.registeredManager.users:
            self.registry.registeredManager.taskExecutors.coolOff(taskExecutor)
            responseMessage = waitMessage(taskExecutor=taskExecutor)
            self.basicComponent.sendMessage(messageToSend=responseMessage)
            return
        user: User = self.registry.registeredManager.users[userID]

        user.lock.acquire()
        user.taskNameToExecutor[taskExecutor.task.nameLabeled] = taskExecutor
        if not len(user.taskNameToExecutor) == len(user.taskNameList):
            user.lock.release()
            return
        for otherExecutor in user.taskNameToExecutor.values():
            # TODO: Not efficient
            if not otherExecutor.ready.is_set():
                user.lock.release()
                return
        if user.isReady:
            user.lock.release()
            return
        user.isReady = True
        self.basicComponent.sendMessage(
            messageType=MessageType.ACKNOWLEDGEMENT,
            messageSubType=MessageSubType.SERVICE_READY,
            data={},
            destination=user)
        self.basicComponent.debugLogger.debug(
            '{} is ready to run. '.format(user.nameLogPrinting))
        user.lock.release()
        return

    def handlePlacementRejected(self, message: MessageReceived) -> HandlerReturn:
        """An actor declined a placement; the registry releases and re-places it."""
        if message.source.role is not ComponentRole.ACTOR:
            return None
        self.registry.rejectPlacement(message)
        return None

    def handleTaskExecutorWaiting(
            self, message: MessageReceived) -> HandlerReturn:
        source = message.source
        registeredManager = self.registry.registeredManager
        if source.componentID not in registeredManager.taskExecutors:
            return None
        taskExecutor = registeredManager.taskExecutors[source.componentID]
        actorID = taskExecutor.actorID
        if actorID not in registeredManager.actors:
            return
        actor = registeredManager.actors[actorID]
        actorHostId = actor.hostID
        coolTaskExecutors = registeredManager.coolTaskExecutors

        if not taskExecutor.waiting:
            # The master parks an executor by sending it WAIT, which sets this
            # flag. A poll that arrives without it is a late message from an
            # executor that has since been reused, and putting it back in the
            # pool would hand it a second task while the first is running.
            return
        if actorHostId not in coolTaskExecutors:
            coolTaskExecutors[actorHostId] = {}

        bare_task = bareTaskName(
            taskExecutor.task.nameLabeled,
            getattr(taskExecutor.task, 'label', None),
        )
        # A parked executor polls; if the scheduler has already reserved it for
        # a task, the poll is the delivery channel and the executor is no longer
        # idle. Parking it first and delivering afterwards put a process that
        # had just been given work back into the pool, where the next placement
        # for this stage could reserve it and then wait out the reuse deadline
        # on a process that will never poll again.
        if self.registry.deliverReuse(taskExecutor):
            return
        host_pools = coolTaskExecutors[actorHostId]
        pool = host_pools.get(bare_task)
        already_parked = pool is not None and taskExecutor in pool
        if not already_parked:
            cap_fn = getattr(self.registry, 'hostPoolCapForHost', None)
            raw_cap = (
                cap_fn(actorHostId)
                if callable(cap_fn)
                else Registry.hostPoolCapForHost(self.registry, actorHostId)
            )
            host_cap = (
                raw_cap
                if isinstance(raw_cap, int) and not isinstance(raw_cap, bool)
                else Registry.hostPoolCapForHost(self.registry, actorHostId)
            )
            host_total = sum(len(s) for s in host_pools.values())
            if (
                (pool is not None and len(pool) >= EXECUTOR_POOL_CAP)
                or host_total >= host_cap
            ):
                # The pool for this stage or host is full: parking another
                # process buys no reuse and costs memory on a quota'd actor,
                # so end it here.
                self.basicComponent.sendMessage(
                    messageToSend=terminateMessage(
                        taskExecutor, reason='Pool full'))
                return
            if pool is None:
                pool = set()
                host_pools[bare_task] = pool
            pool.add(taskExecutor)
            # A parked executor polls to be handed work, so this runs many times
            # per park; only the transition is worth a line.
            self.basicComponent.debugLogger.debug(
                'Cool off %s', taskExecutor.nameLogPrinting)
