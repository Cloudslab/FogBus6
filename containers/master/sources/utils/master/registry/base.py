import math
import os
import uuid
from abc import ABC
from collections import defaultdict
from dataclasses import dataclass
from pprint import pformat
from queue import Queue
from threading import Lock, Thread
from time import monotonic, sleep
from traceback import print_exc

from ...component import BasicComponent
from ...connection.message.received import MessageReceived
from ...connection.message.toSend import MessageToSend
from ...types import Component, ComponentRole, SynchronizedAttribute
from ...types.hostProfiles import ActorResources
from ...types.message.subType import MessageSubType
from ...types.message.type import MessageType
from ..application.base import Application
from ..application.manager import ApplicationManager
from ..logger.allSystemPerformance import AllSystemPerformance
from ..messageHandler.tools.terminateMessage import terminateMessage
from ..messageHandler.tools.waitMessage import waitMessage
from ..networkController.networks import NetworkController
from ..profiler.base import MasterProfiler
from ..profiler.decisions import Decisions
from ..scheduler.base import BaseScheduler
from ..scheduler.tierMask import placementIndices
from ..scheduler.policies.nsga.base import BaseNSGA
from ..scheduler.types import Decision
from ..telemetry import TELEMETRY
from .idManager import IDManager
from .registered import RegisteredManager
from .roles import Actor, TaskExecutor, User
from .roles.nameFactory import NameFactory
from .signature.base import Singer
from .tools.prettyDecision import prettyDecision
from .types import TaskLabeled

#: The commit-time gate's modes, mirrored from
#: ``utils.master.security.live_precommit.MODES``. They are duplicated here
#: because this module must resolve the mode *without* importing the gate: the
#: gate imports ``fogbus6_core``, and a master image without that package must
#: still be able to say which mode it was asked for and fail closed.
PRECOMMIT_MODE_ENV = 'PRECOMMIT_MODE'
PRECOMMIT_MODE_OFF = 'off'
PRECOMMIT_MODE_AUDIT = 'audit'
PRECOMMIT_MODE_ENFORCE = 'enforce'
PRECOMMIT_MODES = (
    PRECOMMIT_MODE_OFF, PRECOMMIT_MODE_AUDIT, PRECOMMIT_MODE_ENFORCE)

#: The verdict of a commit-time check that could not run at all.
PRECOMMIT_NOT_CHECKED = 'not_checked'

#: The placement retry loop's period. A task whose executor has not registered
#: when the loop wakes is placed again, so this is also the granularity at which
#: a lost placement is noticed.
RESOURCE_PLACEMENT_TICK = 15

#: How long a placement may stay in flight before it is sent again. Four ticks,
#: because expiry is only observed on a tick boundary, and a bound shorter than
#: the slowest real registration would re-place a task that is still starting:
#: that re-send is the duplicate-executor defect, so the bound has to sit above
#: the registration it guards rather than just above the tick.
TASK_EXECUTOR_IN_FLIGHT_TIMEOUT = 4 * RESOURCE_PLACEMENT_TICK

#: How long a reserved reuse may wait for its executor to poll before the task
#: is placed again. A parked executor can die or time out between the reserve
#: and its next poll; without a short bound that costs a request its whole
#: in-flight timeout, and one request took 180 s on the fleet for exactly this.
REUSE_IN_FLIGHT_TIMEOUT = 2

#: How soon a task refused by every eligible actor is tried again. The refusal
#: itself carries no retry, so this is the bound on how long a rejection can
#: delay a task when no other actor can take it.
REJECTION_RETRY_TIMEOUT = 2

#: How long an actor that refused a placement is passed over for another one.
#: The doubling is capped: a flapping actor must not be able to make itself
#: permanently ineligible, and the task must not wait on its cooldown.
ACTOR_BUSY_BASE_COOLDOWN = 15
ACTOR_BUSY_MAX_COOLDOWN = 60
ACTOR_BURST_COOLDOWN = 4
ACTOR_CAPACITY_COOLDOWN = 10

#: How many idle executors one (host, task) pair may keep for reuse. Two covers
#: a request whose prior invocation is still cooling when the next one needs the same
#: stage; a bigger pool is resident memory the scheduler cannot spend, and the
#: executors that exceed it are terminated instead of parked.
EXECUTOR_POOL_CAP = 2

#: RAM-tiered per-host total parked executor caps, preventing low-memory edge
#: devices from accumulating dozens of idle Python interpreters across stages.
HOST_EXECUTOR_POOL_CAP_ENV = 'FB6_HOST_EXECUTOR_POOL_CAP'
HOST_EXECUTOR_POOL_CAP_SMALL = 8
HOST_EXECUTOR_POOL_CAP_MEDIUM = 16
HOST_EXECUTOR_POOL_CAP_DEFAULT = 48
_GIB_BYTES = float(1024 ** 3)
_RAW_BYTES_THRESHOLD = 64 * 1024 * 1024
_RAW_MIB_THRESHOLD = 512


def bareTaskName(taskNameLabeled: str, label: str | None = None) -> str:
    """A task name without the request label the master appends to it.

    ``Application.copy(withLabel=...)`` renames every task ``<name>-<label>``,
    so the master's own task names carry a suffix its application tables do not.
    Slicing at the first dash worked only while every task name was dash-free
    and every request labelled: an unlabelled request made ``find('-')`` return
    -1 and the slice dropped the last character, and a task name that contains a
    dash was cut in the wrong place.
    """
    if label:
        suffix = "-{}".format(label)
        if taskNameLabeled.endswith(suffix):
            return taskNameLabeled[: -len(suffix)]
    head, dash, _tail = taskNameLabeled.partition("-")
    return head if dash else taskNameLabeled



@dataclass(frozen=True)
class PlacementInFlight:
    """One placement attempt: when it may be retried, and which attempt it is.

    The identifier is what lets a refusal from an actor be matched to the
    attempt it refuses: by the time it arrives the task may have been placed
    again, and clearing that newer attempt's record would let a second executor
    start for a task that already has one.
    """

    deadline: float
    placement_id: str = ''


class PrecommitModeError(ValueError):
    """``PRECOMMIT_MODE`` names no mode this master can run."""


def precommitModeFromEnv(environ=None) -> str:
    """Read ``PRECOMMIT_MODE`` strictly.

    An unset or empty value is the documented default, ``off``. Any other
    token must name a mode exactly: a typo must not silently downgrade an
    enforcing deployment to audit (or off) --- the failure mode is announced,
    and :meth:`Registry.precommitRefusal` refuses rather than dispatching
    unchecked while the operator believes the gate is on.
    """
    environ = os.environ if environ is None else environ
    raw = environ.get(PRECOMMIT_MODE_ENV)
    mode = PRECOMMIT_MODE_OFF if raw is None else str(raw).strip().lower()
    if not mode:
        return PRECOMMIT_MODE_OFF
    if mode not in PRECOMMIT_MODES:
        raise PrecommitModeError(
            '{} must be one of {}, got {!r}'.format(
                PRECOMMIT_MODE_ENV, PRECOMMIT_MODES, mode))
    return mode


@dataclass(frozen=True)
class PrecommitNotChecked:
    """An explicit "the commit-time check did not run" result.

    ``auditPrecommit`` used to return ``None`` both for "the mode is off" and
    for every failure to build the live state, and ``precommitRefusal`` read
    ``None`` as "dispatch anyway". That made enforce mode fail open exactly
    when the gate mattered. This value is the failure case: it is never an
    allow, it cannot be mistaken for one (``checked`` is false), and in enforce
    mode :meth:`Registry.precommitRefusal` refuses it.
    """

    mode: str
    reason: str
    verdict: str = PRECOMMIT_NOT_CHECKED
    checked: bool = False
    allowed: bool = False
    state_available: bool = False
    elapsed_ms: float = 0.0

    @property
    def reasons(self) -> tuple[str, ...]:
        return (self.reason,)

    def to_dict(self) -> dict:
        return {
            'allowed': self.allowed,
            'verdict': self.verdict,
            'reasons': list(self.reasons),
            'elapsed_ms': self.elapsed_ms,
            'state_available': self.state_available,
            'checked': self.checked,
        }


class Registry(ABC):
    def __init__(
            self,
            basicComponent: BasicComponent,
            applicationManager: ApplicationManager,
            scheduler: BaseScheduler,
            systemPerformance: AllSystemPerformance,
            profiler: MasterProfiler,
            container_name: str,
            waitTimeout: int = 0,
            networkController: NetworkController = None,
            enableOverlay: bool = False):
        self.profiler = profiler
        self.systemPerformance = systemPerformance
        self.applicationManager = applicationManager
        self.basicComponent = basicComponent
        self.debugLogger = self.basicComponent.debugLogger
        self.idManager = IDManager()
        self.nameFactory = NameFactory(
            nameLogPrinting=self.basicComponent.nameLogPrinting)
        self.registeredManager = RegisteredManager()

        self.scheduler = scheduler
        self.decisionsQueue: Queue[Decision] = Queue()
        self.decisionHandlerThreadPool()

        self.decisions = Decisions()
        self.__schedulingNum = 0
        self.locks: defaultdict[str, Lock] = defaultdict(lambda: Lock())
        self.decisionResultFromActor: dict[Decision] = {}
        self.knowMasters = []
        self.requestQueue = Queue()
        self.scheduleLock = Lock()
        self.waitTimeout = waitTimeout
        #: Placements waiting for a parked executor to poll for work. The master
        #: used to push REUSE at a parked executor, and the message never
        #: arrived: every message that does arrive is a response to something
        #: the executor sent. A parked executor therefore polls, and the poll
        #: carries the assignment back over the connection it already has.
        self.pendingReuse: dict[str, dict] = {}

        self.networkController = networkController
        self.singer = Singer(self.basicComponent.key_file)
        self.is_container_mode = True if len(container_name) else False
        self.container_name = container_name
        self.enableOverlay = enableOverlay

        # Resolve the commit-time gate's mode once, and say so. An unset
        # PRECOMMIT_MODE used to be invisible: the dispatcher skipped the check
        # with no line anywhere naming the mode, so a deployment that believed
        # it was enforcing could not tell. The mode is resolved without
        # importing the gate (which needs fogbus6_core), so a missing package
        # is itself reported against a known mode.
        self._precommitMode = None
        self._precommitModeError = None
        try:
            self._precommitMode = precommitModeFromEnv()
        except PrecommitModeError as exc:
            self._precommitModeError = str(exc)
            self.basicComponent.debugLogger.error(
                'precommit: %s; the commit-time gate will refuse every '
                'placement (fail closed) until it is corrected', exc)
        else:
            self.basicComponent.debugLogger.info(
                'precommit: mode=%s (%s); commit-time check %s',
                self._precommitMode,
                'PRECOMMIT_MODE unset' if os.environ.get(
                    PRECOMMIT_MODE_ENV) is None else PRECOMMIT_MODE_ENV,
                'disabled' if self._precommitMode == PRECOMMIT_MODE_OFF
                else 'enabled')

    def registerClient(self,
                       message: MessageReceived):
        source = message.source
        data = message.data
        if 'domainName' not in data:
            return terminateMessage(source, 'DomainName not provided')
        domainName = data['domainName']
        if not domainName.startswith(self.basicComponent.domainName):
            return terminateMessage(source, 'Invalid domain name')
        if source.role is ComponentRole.USER:
            return self.registerUser(message)
        if source.role is ComponentRole.ACTOR:
            return self.registerActor(message)
        if source.role is ComponentRole.TASK_EXECUTOR:
            return self.registerTaskExecutor(message)
        return None

    def registerActor(self,
                      message: MessageReceived):
        return self._registerActor(
            self, message, attributeName='registeredActor')

    def registerUser(self,
                     message: MessageReceived):
        return self._registerUser(self, message, attributeName='registeredUser')

    def registerTaskExecutor(self,
                             message: MessageReceived):
        return self._registerTaskExecutor(
            self, message, attributeName='registeredTaskExecutor')

    def deregisterActor(self,
                        actor: Actor):
        return self._deregisterActor(
            self, actor, attributeName='registeredActor')

    def deregisterUser(self,
                       user: User):
        return self._deregisterUser(
            self, user, attributeName='registeredUser')

    def deregisterTaskExecutor(self,
                               taskExecutor: TaskExecutor):
        return self._deregisterTaskExecutor(
            self, taskExecutor, attributeName='registeredTaskExecutor')

    @SynchronizedAttribute
    def _registerActor(
            self,
            message: MessageReceived,
            attributeName='registeredActor'):
        source = message.source
        if source.hostID in self.registeredManager.actors:
            self.basicComponent.debugLogger.debug(
                'Duplicated Actor Registration Request: %s', str(source.addr))
            return terminateMessage(
                source,
                'Your host has another {} registered'
                ' at {}'.format(
                    source.role.value,
                    str(self.basicComponent.me.addr)))
        data = message.data
        actorID = self.idManager.actor.next()
        actorResources = ActorResources.fromDict(data['actorResources'])
        domainName = data['domainName']

        name, nameLogPrinting, nameConsistent = self.nameFactory.nameActor(
            source, actorID)

        actor = Actor(
            name=name,
            nameLogPrinting=nameLogPrinting,
            nameConsistent=nameConsistent,
            addr=source.addr,
            componentID=actorID,
            hostID=source.hostID,
            actorResources=actorResources,
            domainName=domainName,
            tier=data.get('tier'))
        self.registeredManager.actors[actor] = actor
        self.profiler.updateActorResources(actor)
        TELEMETRY.register_actor(actor)
        data = {
            'actorID': actorID,
            'name': name,
            'nameLogPrinting': nameLogPrinting,
            'nameConsistent': nameConsistent}
        if self.is_container_mode and self.enableOverlay:
            data['swarmJoinToken'] = self.networkController.get_worker_join_token()
        messageToRespond = MessageToSend(
            messageType=MessageType.REGISTRATION,
            messageSubType=MessageSubType.REGISTERED,
            data=data,
            destination=source)
        self.basicComponent.debugLogger.debug(
            'Registered: %s', nameLogPrinting)
        return messageToRespond

    @SynchronizedAttribute
    def _registerUser(
            self,
            message: MessageReceived,
            attributeName='registeredUser'):
        source = message.source
        data = message.data
        userID = self.idManager.user.next()
        applicationName = data['applicationName']
        label = data['label']
        if applicationName == 'ObjectDetection':
            task_count = data['task_count']
            from ..application.task.dependency.base import TaskWithDependency
            tasks_dict = {}
            entry_tasks = []
            for i in range(task_count):
                task_name = f'ObjectDetectionYolov7#{i}'
                task = TaskWithDependency(task_name)
                tasks_dict[task_name] = task
                entry_tasks.append(task)
            application = Application(
                name=f'ObjectDetection{task_count}Tasks',
                tasksWithDependency=tasks_dict,
                entryTasks=entry_tasks
            )
            # The client submits frames until it is killed and prints one
            # result per frame. Ending the request on the first result deleted
            # its user and dropped every later frame, so a streaming run
            # recorded a client timeout. The flag survives the label copy
            # below; the data handler reads it.
            application.streaming = True
        elif applicationName == 'TrafficLightStatus':
            from ..application.task.dependency.base import TaskWithDependency
            tasks_dict = {}
            entry_tasks = []
            task_name = 'TrafficLightStatus'
            task = TaskWithDependency(task_name)
            tasks_dict[task_name] = task
            entry_tasks.append(task)
            application = Application(
                name='TrafficLightStatus',
                tasksWithDependency=tasks_dict,
                entryTasks=entry_tasks
            )
        elif applicationName not in self.applicationManager.applications:
            self.debugLogger.info(self.applicationManager.applications)
            self.debugLogger.warning(f'Application name not valid:{applicationName}')
            return None
        else:
            application = self.applicationManager.applications[applicationName]
        applicationCopy: Application = application.copy(withLabel=label)
        keep_session_open = bool(data.get('keepSessionOpen', False))
        applicationCopy.streaming = bool(
            getattr(application, 'streaming', False) or keep_session_open
        )
        name, nameLogPrinting, nameConsistent = self.nameFactory.nameUser(
            source, userID, applicationCopy)
        domainName = data['domainName']
        user = User(
            name=name,
            nameLogPrinting=nameLogPrinting,
            nameConsistent=nameConsistent,
            addr=source.addr,
            componentID=userID,
            hostID=source.hostID,
            application=applicationCopy,
            domainName=domainName)
        user.keepSessionOpen = keep_session_open
        self.registeredManager.users[user] = user
        try:
            schedulingSuccess = self.scheduler.schedule(
                user=user,
                registeredManager=self.registeredManager,
                resources=self.profiler.me.resources,
                systemPerformance=self.systemPerformance,
                basicComponent=self.basicComponent,
                decisionsQueue=self.decisionsQueue)
            if not schedulingSuccess:
                # The scheduler declined and no decision will arrive; leaving
                # the user registered would keep a request nothing can finish.
                self.abandonUser(user, 'scheduler declined the request')
                return None
            if self.is_container_mode and self.enableOverlay:
                network = self.networkController.create_network_for_request(user.nameConsistent)
                self.networkController.connect_container_to_network(self.container_name, network.name)
                self.debugLogger.info(f'{self.container_name} joined network {network.name}')
            self.checkTaskExecutorForUser(user=user)
        except Exception as e:
            print_exc()
            if isinstance(self.scheduler, BaseNSGA):
                self.scheduler.lock.release()
                self.scheduler.leaveWaiting()
            # The user was registered before scheduling; a request that never
            # got a decision must not stay in the registry.
            self.abandonUser(user, str(e), notify=False)
            return terminateMessage(component=user, reason=str(e))

    @SynchronizedAttribute
    def _registerTaskExecutor(self,
                              message: MessageReceived,
                              attributeName='registeredTaskExecutor'):
        data = message.data
        source = message.source

        userID = data['userID']
        actorID = data['actorID']

        if userID not in self.registeredManager.users:
            return terminateMessage(source, 'Invalid userID')
        user: User = self.registeredManager.users[userID]

        if actorID not in self.registeredManager.actors:
            return terminateMessage(source, 'Invalid actorID')
        actor = self.registeredManager.actors[actorID]
        taskName = data['taskName']
        taskToken = data['taskToken']
        taskLabeled = TaskLabeled.fromDict(
            {
                'name': taskName,
                'token': taskToken,
                'label': user.application.label})
        claimSuccess = user.claimTask(
            hostID=actor.hostID,
            taskNameLabeled=taskLabeled.nameLabeled,
            taskToken=taskToken)
        if not claimSuccess:
            return terminateMessage(source, 'This Task does not belong to you')

        # A cooled executor that is reused registers again from the same process
        # at the same address, and it kept the componentID this master gave it.
        # Update that record instead of minting a second one: the old object is
        # still in the registry container under keys no deregistration would
        # reach, so every reuse would otherwise leave a ghost behind.
        existing = None
        if source.componentID in self.registeredManager.taskExecutors:
            candidate = self.registeredManager.taskExecutors[source.componentID]
            if candidate.waiting:
                existing = candidate
        if existing is not None:
            # Drop the old keys before the token and task change, then publish
            # the same object under its new assignment.
            del self.registeredManager.taskExecutors[existing.componentID]
            existing.reactivate(
                actorID=actorID,
                userID=userID,
                task=taskLabeled,
                waitTimeout=self.waitTimeout)
            # The printed name carries the request it serves, and the request
            # changed: keeping the first request's name made a reused executor
            # log every later request under the name of the one that paid for
            # its interpreter. The consistent name is what the registry keys on,
            # so only the printed one is rebuilt.
            existing.nameLogPrinting = \
                self.nameFactory.taskExecutorNameLogPrinting(
                    user=user,
                    name=existing.name,
                    taskExecutorID=existing.componentID,
                    source=source)
            # The process is no longer parked: it is running a request now. A
            # record left in the pool would be reserved by the next placement
            # for this stage and then never poll, burning the reuse deadline.
            self.discardCooling(existing)
            self.registeredManager.taskExecutors[existing] = existing
            taskExecutor = existing
            taskExecutorID = existing.componentID
        else:
            taskExecutorID = self.idManager.taskExecutor.next()
            name, nameLogPrinting, nameConsistent = \
                self.nameFactory.nameTaskExecutor(
                    source, taskExecutorID, taskLabeled, user, actor)
            taskExecutor = TaskExecutor(
                actorID=actorID,
                userID=userID,
                task=taskLabeled,
                addr=tuple(data.get('bindAddr') or source.addr),
                componentID=taskExecutorID,
                name=name,
                nameLogPrinting=nameLogPrinting,
                nameConsistent=nameConsistent,
                hostID=actor.hostID,
                waitTimeout=self.waitTimeout)
            self.registeredManager.taskExecutors[taskExecutor] = taskExecutor
        bareTask = bareTaskName(
            taskLabeled.nameLabeled,
            getattr(user.application, 'label', None),
        )
        twdMap = getattr(user.application, 'tasksWithDependency', None) or {}
        twdObj = twdMap.get(bareTask) if isinstance(twdMap, dict) else None
        expectedParents = (
            max(1, len(getattr(twdObj, 'parents', ()) or ()))
            if twdObj is not None
            else 1
        )
        edgePayloads = getattr(user.application, 'edgePayloads', None) or {}
        srcEdges = (
            edgePayloads.get(bareTask)
            if isinstance(edgePayloads, dict)
            else None
        ) or {}
        childEdgeBytes = {}
        appLabel = getattr(user.application, 'label', '') or ''
        tokenMap = getattr(user, 'taskNameToToken', None) or {}
        for dstBare, edgeBytes in srcEdges.items():
            dstLabeled = (
                dstBare if not appLabel else f'{dstBare}-{appLabel}'
            )
            dstToken = tokenMap.get(dstLabeled)
            if dstToken:
                childEdgeBytes[str(dstToken)] = int(edgeBytes)
        data = {
            'taskExecutorID': taskExecutorID,
            'name': taskExecutor.name,
            'nameLogPrinting': taskExecutor.nameLogPrinting,
            'nameConsistent': taskExecutor.nameConsistent,
            'actorHostID': actor.hostID,
            'expectedParents': expectedParents,
            'childEdgeBytes': childEdgeBytes,
        }
        self.basicComponent.sendMessage(
            messageType=MessageType.REGISTRATION,
            messageSubType=MessageSubType.REGISTERED,
            data=data,
            destination=source)
        self.basicComponent.debugLogger.debug(
            'Registered: %s at %s',
            taskExecutor.nameLogPrinting, taskExecutor.addr)
        # If a child executor was re-placed onto a new port after a parent had
        # already resolved its old address, push the updated address to every
        # active parent executor of this user so intermediate data never goes
        # to a dead port.
        childToken = taskExecutor.task.token
        if childToken:
            updatePayload = {
                'taskExecutorAddr': list(taskExecutor.addr),
                'taskToken': childToken}
            for peer in self.registeredManager.taskExecutors.copyAll():
                if peer is taskExecutor or peer.userID != userID or peer.waiting:
                    continue
                try:
                    peerChildren = self.findChildrenTaskTokens(
                        taskNameLabeled=peer.task.nameLabeled, user=user)
                except Exception:
                    continue
                if childToken in peerChildren:
                    self.basicComponent.sendMessage(
                        messageType=MessageType.PLACEMENT,
                        messageSubType=MessageSubType.LOOKUP,
                        data=updatePayload,
                        destination=peer)

    def discardCooling(self, taskExecutor) -> None:
        """Forget a parked executor from the pool placement reads.

        A cooled executor sits in ``registeredManager.coolTaskExecutors`` and in
        any reservation held for it. Neither was cleaned when one exited or
        timed out, so a dead process stayed in the pool and the next request
        could hand it a placement that nothing would ever register.
        """
        pool = self.registeredManager.coolTaskExecutors
        for hostID in list(pool):
            for taskNameLabeled in list(pool[hostID]):
                pool[hostID][taskNameLabeled].discard(taskExecutor)
                if not pool[hostID][taskNameLabeled]:
                    del pool[hostID][taskNameLabeled]
            if not pool[hostID]:
                del pool[hostID]
        self.pendingReuse.pop(taskExecutor.componentID, None)

    def hostPoolCapForHost(self, hostID: str) -> int:
        """Maximum total parked idle executors allowed on ``hostID``.

        Honors a positive integer override in ``FB6_HOST_EXECUTOR_POOL_CAP``.
        Otherwise scales by the actor's reported total memory (supporting bytes,
        MiB, and GiB representations): <= 2.5 GiB -> 8, <= 5.0 GiB -> 16,
        > 5.0 GiB or unknown -> 48.
        """
        raw_override = os.environ.get(HOST_EXECUTOR_POOL_CAP_ENV, '').strip()
        if raw_override:
            try:
                parsed = int(raw_override)
                if parsed > 0:
                    return parsed
            except ValueError:
                pass

        rm = getattr(self, 'registeredManager', None)
        actors = getattr(rm, 'actors', None)
        actor = None
        if actors is not None:
            if isinstance(actors, dict):
                actor = actors.get(hostID)
            else:
                try:
                    if hostID in actors:
                        actor = actors[hostID]
                except Exception:
                    actor = None
        if actor is None:
            return HOST_EXECUTOR_POOL_CAP_DEFAULT

        actor_resources = getattr(actor, 'actorResources', None)
        memory = getattr(actor_resources, 'memory', None)
        if memory is None:
            return HOST_EXECUTOR_POOL_CAP_DEFAULT
        if isinstance(memory, dict):
            raw_mem = memory.get('maximum', memory.get('total'))
        else:
            raw_mem = getattr(memory, 'maximum', None)
            if raw_mem is None:
                raw_mem = getattr(memory, 'total', None)
        if (
            not isinstance(raw_mem, (int, float))
            or isinstance(raw_mem, bool)
            or not math.isfinite(raw_mem)
            or raw_mem <= 0
        ):
            return HOST_EXECUTOR_POOL_CAP_DEFAULT

        if raw_mem >= _RAW_BYTES_THRESHOLD:
            total_gib = float(raw_mem) / _GIB_BYTES
        elif raw_mem >= _RAW_MIB_THRESHOLD:
            total_gib = float(raw_mem) / 1024.0
        else:
            total_gib = float(raw_mem)

        if total_gib <= 2.5:
            return HOST_EXECUTOR_POOL_CAP_SMALL
        if total_gib <= 5.0:
            return HOST_EXECUTOR_POOL_CAP_MEDIUM
        return HOST_EXECUTOR_POOL_CAP_DEFAULT

    def poolHasRoom(self, taskExecutor) -> bool:
        """Whether one more idle executor may be parked for this host and task."""
        pool = self.registeredManager.coolTaskExecutors
        host_pools = pool.get(taskExecutor.hostID, {})
        bare_task = bareTaskName(
            taskExecutor.task.nameLabeled,
            getattr(taskExecutor.task, 'label', None),
        )
        stage_pool = host_pools.get(bare_task, set())
        if len(stage_pool) >= EXECUTOR_POOL_CAP:
            return False
        host_total = sum(len(s) for s in host_pools.values())
        return host_total < self.hostPoolCapForHost(taskExecutor.hostID)

    def finishRequest(self, user: User, reason: str = 'request finished') -> int:
        """End a request: park its executors and forget the user.

        The client process is killed after it prints its result, so the
        deregistration the master waits for never arrives and every request left
        a user behind: 141 archived cells put 141 users in the registry, each
        holding a task-to-executor map. The request is over when its final
        result is delivered, so that is when the user goes too.
        """
        self.cancelReuseFor(user)
        parked = self.parkExecutors(user)
        TELEMETRY.release_user(user)
        callback = getattr(self.scheduler, "on_user_terminated", None)
        if callback is not None:
            try:
                callback(user, reason=reason, success=True)
            except Exception:
                self.debugLogger.exception(
                    "Scheduler termination feedback failed for %s",
                    user.nameLogPrinting)
        del self.registeredManager.users[user.componentID]
        return parked

    def parkExecutors(self, user: User) -> int:
        """Park this request's executors for reuse, or end the ones over the cap.

        Cooling used to happen only when the *user* deregistered, which never
        happens for a client that is killed after printing its result: the pool
        stayed empty, every request paid a fresh interpreter and registration
        per task, and the master accumulated users instead. A request is over at
        its final result, which is the moment every executor of it is done, so
        that is when they are parked.

        Returns how many were parked.
        """
        parked = 0
        planned_by_host: dict[str, int] = {}
        planned_by_stage: dict[tuple[str, str], int] = {}
        for taskExecutor in list(user.taskNameToExecutor.values()):
            host_id = taskExecutor.hostID
            bare_task = bareTaskName(
                taskExecutor.task.nameLabeled,
                getattr(taskExecutor.task, 'label', None),
            )
            host_pools = self.registeredManager.coolTaskExecutors.get(
                host_id, {}
            )
            stage_count = len(host_pools.get(bare_task, set())) + (
                planned_by_stage.get((host_id, bare_task), 0)
            )
            host_count = sum(len(s) for s in host_pools.values()) + (
                planned_by_host.get(host_id, 0)
            )
            has_room = (
                self.poolHasRoom(taskExecutor)
                and stage_count < EXECUTOR_POOL_CAP
                and host_count < self.hostPoolCapForHost(host_id)
            )
            if taskExecutor.waitTimeout > 0 and has_room:
                self.registeredManager.taskExecutors.coolOff(taskExecutor)
                message = waitMessage(taskExecutor=taskExecutor)
                parked += 1
                planned_by_host[host_id] = planned_by_host.get(host_id, 0) + 1
                planned_by_stage[(host_id, bare_task)] = (
                    planned_by_stage.get((host_id, bare_task), 0) + 1
                )
            else:
                self.discardCooling(taskExecutor)
                del self.registeredManager.taskExecutors[taskExecutor.componentID]
                message = terminateMessage(taskExecutor, reason='Request finished')
            self.basicComponent.sendMessage(messageToSend=message)
        user.taskNameToExecutor = {}
        user.isReady = False
        return parked

    @SynchronizedAttribute
    def _deregisterActor(
            self,
            source: Component,
            attributeName='registeredActor'):
        if source.componentID not in self.registeredManager.actors:
            return terminateMessage(source, reason='Not registered')
        actor = self.registeredManager.actors[source.componentID]
        TELEMETRY.deregister_actor(actor)
        del self.registeredManager.actors[source.componentID]
        del self.registeredManager.actors[source.hostID]
        del self.registeredManager.actors[source.addr[0]]

    @SynchronizedAttribute
    def _deregisterUser(
            self,
            source: Component,
            attributeName='registeredUser'):
        if source.componentID not in self.registeredManager.users:
            return terminateMessage(source, reason='Not registered')
        user = self.registeredManager.users[source.componentID]
        TELEMETRY.release_user(user)
        callback = getattr(self.scheduler, "on_user_terminated", None)
        if callback is not None:
            try:
                callback(user, reason="deregistered")
            except Exception:
                self.debugLogger.exception(
                    "Scheduler termination feedback failed for %s",
                    user.nameLogPrinting)
        self.parkExecutors(user)
        del self.registeredManager.users[source.componentID]

    @SynchronizedAttribute
    def _deregisterTaskExecutor(
            self,
            source: Component,
            attributeName='registeredTaskExecutor'):
        """An executor has exited. End its request only if the task cannot go on.

        One executor's EXIT used to tear down the whole request, so a slow
        sibling, a child lookup that timed out or a park that expired became a
        failed cell rather than a slower one. The exited process is dropped from
        the registry and its task is put back for placement instead; the request
        ends only when the task has been retried past its limit, or when the
        user itself goes (which is the normal completion path).
        """
        if source.componentID not in self.registeredManager.taskExecutors:
            return terminateMessage(source, reason='Not registered')
        taskExecutor = self.registeredManager.taskExecutors[source.componentID]
        self.discardCooling(taskExecutor)
        del self.registeredManager.taskExecutors[source.componentID]
        userID = taskExecutor.userID
        if userID not in self.registeredManager.users:
            return terminateMessage(source, reason='Deregister')
        user = self.registeredManager.users[userID]
        taskNameLabeled = taskExecutor.task.nameLabeled
        user.taskNameToExecutor.pop(taskNameLabeled, None)
        childrenTaskTokens = self.findChildrenTaskTokens(
            taskNameLabeled=taskNameLabeled, user=user)
        placedAgain = user.releaseTask(
            hostID=taskExecutor.hostID,
            taskNameLabeled=taskNameLabeled,
            taskToken=taskExecutor.task.token,
            childrenTaskTokens=childrenTaskTokens)
        if not placedAgain:
            self.debugLogger.warning(
                '%s has lost its executor more than %d times; ending the request',
                taskNameLabeled, user.maxTaskRetries)
            self.abandonUser(user, 'task executors failed repeatedly')
            return terminateMessage(source, reason='Deregister')
        self.debugLogger.info(
            '%s lost its executor; placing it again', taskNameLabeled)
        # resourcePlace takes the user's lock and can send; run it off the
        # message-handling thread that is holding the registry's.
        Thread(target=self.resourcePlace,
               args=(user,),
               name='RetryPlacement-{}'.format(user.nameLogPrinting)).start()
        return terminateMessage(source, reason='Deregister')

    def checkTaskExecutorForUser(self,
                                 user: User):
        Thread(
            target=self._checkTaskExecutorForUser,
            args=(user,),
            name='ResourcesPlacement-{}'.format(user.nameLogPrinting)).start()

    def _checkTaskExecutorForUser(self,
                                  user: User):
        totalTaskCount = len(user.taskNameList)
        while True:
            sleep(RESOURCE_PLACEMENT_TICK)
            if user.componentID not in self.registeredManager.users:
                break
            unclaimedTaskCount = user.countUnclaimedTask()
            if unclaimedTaskCount == 0:
                break

            self.debugLogger.debug(
                '%s resources: %d/%d unclaimed -> %s',
                user.nameLogPrinting,
                unclaimedTaskCount,
                totalTaskCount,
                pformat(user.pendingTasks()))

            # A raise here used to kill this thread without a trace, leaving the
            # user's remaining tasks placed never and the request hanging until
            # the client timed out.
            try:
                self.resourcePlace(user=user)
            except Exception:
                self.debugLogger.error(
                    '%s placement raised; stopping the retry loop',
                    user.nameLogPrinting)
                print_exc()
                break

    def decisionHandlerThreadPool(self):
        Thread(target=self.handleDecision, name='DecisionHandler').start()

    def handleDecision(self):
        while True:
            decision = self.decisionsQueue.get()
            try:
                self.dispatchDecision(decision)
            except Exception:
                # This is the master's only dispatch path. An exception used to
                # end the loop, so the request hung until its client timed out
                # and every later decision queued behind it: an actor that
                # deregistered between the decision and the dispatch was enough.
                user = getattr(decision, 'user', None)
                self.debugLogger.error(
                    'a decision could not be dispatched; its request is ended')
                print_exc()
                self.abandonUser(user, 'decision could not be dispatched')

    def abandonUser(self, user, reason: str, notify: bool = True) -> None:
        """End a request the master cannot serve, and forget it.

        The user is registered before its decision is made, so ending the
        request without removing it would leave a user behind that nothing will
        ever finish, holding its task-to-executor map for the life of the master.
        ``notify`` is false where the caller returns the termination message
        instead, which is how the registration path has always answered.
        """
        if user is None:
            return
        if notify:
            try:
                self.basicComponent.sendMessage(
                    messageToSend=terminateMessage(user, reason=reason))
            except Exception:
                print_exc()
        try:
            self.cancelReuseFor(user)
        except Exception:
            print_exc()
        TELEMETRY.release_user(user)
        componentID = getattr(user, 'componentID', None)
        if componentID is not None:
            try:
                del self.registeredManager.users[componentID]
            except KeyError:
                pass

    def dispatchDecision(self, decision) -> None:
        """Hand one decision to the actors it names."""
        self.printDecision(decision)
        user = decision.user
        indexToHostID = decision.indexToHostID
        indexSequence = decision.indexSequence
        if isinstance(indexToHostID, dict):
            # Random/RoundRobin produce {actorIndex: hostID}; the chosen
            # actor index for task i is indexSequence[i].
            assignments = [
                (i, indexToHostID[actorIndex])
                for i, actorIndex in enumerate(indexSequence)]
        else:
            # NSGA produces a per-task list of hostIDs.
            assignments = [
                (i, hostID) for i, hostID in enumerate(indexToHostID)]
        precommit = self.auditPrecommit(user, assignments)
        if self.precommitRefusal(user, precommit):
            return
        for i, hostID in assignments:
            actor = self.registeredManager.actors[hostID]
            taskNameLabeled = user.application.taskNameList[i]
            taskToken = user.taskNameToToken[taskNameLabeled]
            childrenTaskTokens = self.findChildrenTaskTokens(
                taskNameLabeled=taskNameLabeled, user=user)
            user.assignTask(
                actor=actor,
                taskNameLabeled=taskNameLabeled,
                taskToken=taskToken,
                childrenTaskTokens=childrenTaskTokens)
            TELEMETRY.reserve_task(
                actor=actor,
                user=user,
                task_name=taskNameLabeled,
                task_token=taskToken)
        self.resourcePlace(user=user)

    def precommitRefusal(self, user, precommit) -> bool:
        """Tell the user a refused request is over, and say so to the caller.

        Only ``enforce`` refuses. In ``audit`` mode the same verdict is logged
        by :meth:`auditPrecommit` and dispatch continues, which is how the
        check is exercised before the feed is trusted.

        ``precommit`` is ``None`` only when the gate is off by configuration.
        A check that could not run arrives as an explicit
        :class:`PrecommitNotChecked` (or a ``PrecommitDecision`` with
        ``checked=False``); in enforce mode that is a refusal, because "the
        gate did not run" is exactly the state enforcement exists to forbid.
        A mode that could not be parsed refuses in either case: the operator's
        intent is unknown, so the only safe reading is "do not dispatch".
        """
        if precommit is None or getattr(precommit, 'allowed', False):
            return False
        if getattr(self, '_precommitModeError', None) is not None:
            enforcing = True
        else:
            mode = getattr(self, '_precommitMode', None)
            if mode is None:
                # A duck-typed caller (tests, older embedders) that did not go
                # through __init__: fall back to the gate's own mode.
                mode = getattr(
                    getattr(self, '_precommitGate', None), 'mode', '')
            enforcing = mode == PRECOMMIT_MODE_ENFORCE
        if not enforcing:
            return False
        self.basicComponent.sendMessage(
            messageType=MessageType.ACKNOWLEDGEMENT,
            messageSubType=MessageSubType.SECURITY_DENIED,
            data={
                'verdict': precommit.verdict,
                'reasons': list(precommit.reasons),
                'elapsedMs': precommit.elapsed_ms,
                'checked': bool(getattr(precommit, 'checked', True)),
            },
            destination=user)
        self.basicComponent.debugLogger.error(
            'commit-time check refused user %s: %s (checked=%s)',
            user.nameLogPrinting, precommit.verdict,
            bool(getattr(precommit, 'checked', True)))
        return True

    def auditPrecommit(self, user, assignments):
        """Run the commit-time check in the mode ``PRECOMMIT_MODE`` selects.

        ``off`` (the default) costs nothing and returns ``None``. ``audit``
        runs the check against the live registry, logs the verdict and its
        measured cost, and lets dispatch continue. ``enforce`` runs the same
        check and lets :meth:`precommitRefusal` refuse a denial.

        Every way the check can fail to run --- an unparsable mode, a missing
        ``fogbus6_core``, a state that cannot be built, a bad feed, an
        unexpected exception --- returns :class:`PrecommitNotChecked` and is
        logged as such. It is never ``None`` (which means "off") and never an
        allow: in enforce mode it is refused.
        """
        modeError = getattr(self, '_precommitModeError', None)
        if modeError is not None:
            return self._precommitNotChecked(
                'unknown', modeError, logLevel='error')

        mode = getattr(self, '_precommitMode', None)
        if mode is None:
            # Not constructed through __init__ (tests, embedders): resolve the
            # mode strictly here instead of guessing.
            try:
                mode = precommitModeFromEnv()
            except PrecommitModeError as exc:
                return self._precommitNotChecked(
                    'unknown', str(exc), logLevel='error')
            self._precommitMode = mode
        if mode == PRECOMMIT_MODE_OFF:
            return None

        try:
            from ..security import live_precommit as lp
        except ImportError as exc:
            return self._precommitNotChecked(
                mode,
                'fogbus6_core is not importable from this master ({})'.format(
                    exc),
                logLevel='error', once='_precommitImportWarned')

        try:
            # Re-read the environment: a long-lived master may have the gate
            # reconfigured, and the strict parser is the single source of
            # truth for what a valid mode is. The resolved mode is what the
            # refusal gate follows, so a live change cannot leave one half of
            # the path on the old mode.
            mode = lp.mode_from_env()
            self._precommitMode = mode
            if mode == lp.MODE_OFF:
                return None
            gate = self.__dict__.get('_precommitGate')
            if gate is None or gate.mode != mode:
                gate = lp.LivePrecommitGate(mode=mode)
                self._precommitGate = gate
            mapping = {
                user.application.taskNameList[index]: hostID
                for index, hostID in assignments
            }
            verdict = gate.check(mapping, self.registeredManager.actors)
        except Exception as exc:  # noqa: BLE001 - report, never read as allow
            return self._precommitNotChecked(
                mode,
                '{}: {}'.format(type(exc).__name__, exc),
                logLevel='error')
        self.basicComponent.debugLogger.info(
            'precommit[%s] verdict=%s allowed=%s checked=%s '
            'elapsed=%.3f ms build=%.3f ms feed=%.3f ms check=%.3f ms '
            'reasons=%s',
            mode, verdict.verdict, verdict.allowed,
            getattr(verdict, 'checked', True), verdict.elapsed_ms,
            getattr(verdict, 'build_ms', 0.0),
            getattr(verdict, 'feed_ms', 0.0),
            getattr(verdict, 'check_ms', 0.0),
            list(verdict.reasons))
        return verdict

    def _precommitNotChecked(
            self, mode, reason: str, logLevel: str = 'warning',
            once: str | None = None) -> PrecommitNotChecked:
        """Record and return the explicit "the check did not run" result.

        The line says ``checked=false`` so a log reader, and any artifact built
        from this decision, cannot mistake the failure for an allow.
        """
        if once is not None and self.__dict__.get(once):
            return PrecommitNotChecked(mode=mode, reason=reason)
        if once is not None:
            self.__dict__[once] = True
        logger = self.basicComponent.debugLogger
        emit = getattr(logger, logLevel, None)
        if not callable(emit):
            emit = logger.error
        emit(
            'precommit[%s] checked=false verdict=%s allowed=false: the '
            'commit-time check did not run (%s)',
            mode or '?', PRECOMMIT_NOT_CHECKED, reason)
        return PrecommitNotChecked(mode=mode, reason=reason)

    def printDecision(self,
                      decision: Decision):
        evaluationRecord = decision.evaluationRecord
        evaluationRecord = [round(record, 2) for record in evaluationRecord]
        logLevel = self.basicComponent.debugLogger.level
        if logLevel != 20:
            records = '\n    EvaluationRecords:\n' \
                      '        {}'.format(str(evaluationRecord))
        else:
            records = ''
        self.basicComponent.debugLogger.info(
            '\n========== Scheduling Summary ==========\n'
            '    %s Scheduling used time: %f ms\n'
            '    %s Estimated:\n'
            '         ResponseTime for %s: %f ms\n'
            '    Details:\n'
            '%s%s'
            '\n========================================',
            self.scheduler.name,
            decision.schedulingTime,
            self.scheduler.name,
            decision.user.application.nameWithLabel,
            decision.cost,
            prettyDecision(decision, self.registeredManager.actors),
            records)

    @staticmethod
    def findChildrenTaskTokens(taskNameLabeled: str,
                               user: User) \
            -> list[str]:
        application = user.application
        taskName = bareTaskName(taskNameLabeled,
                               getattr(application, 'label', None))
        taskWithDependency = application.tasksWithDependency[taskName]
        childrenTaskTokens = []
        for childTask in taskWithDependency.children:
            if childTask.name == 'Actuator':
                continue
            if user.application.label == '':
                childTaskName = childTask.name
            else:
                childTaskName = '{}-{}'.format(childTask.name, application.label)
            childTaskToken = user.taskNameToToken[childTaskName]
            childrenTaskTokens.append(childTaskToken)
        return childrenTaskTokens

    def resourcePlace(self,
                      user: User):
        # ``with`` rather than acquire/release: a send can raise (an actor
        # deregistered between decision and placement reaches ``actors[hostID]``),
        # and a raise that skipped the release left this user's lock held, so its
        # next claim, count and placement all blocked for ever.
        with user.lock:
            now = monotonic()
            # Snapshot under the lock: iterating the live mapping raises
            # "dictionary changed size during iteration" if a registration lands
            # mid-sweep, which killed the placement thread silently.
            pending = list(user.unclaimedTasks.items())
            for compactedKey, childrenTaskTokens in pending:
                hostID, taskNameLabeled, taskToken = compactedKey
                entry = user.inFlightPlacements.get(compactedKey)
                if entry is not None and now < entry.deadline:
                    # A placement is already in flight for this task. Sending
                    # again starts a second executor for the same task, which is
                    # how a nine-task graph ran twenty-one processes under
                    # injected latency: the registration round trip crossed one
                    # 15 s tick, and nothing recorded that the task had been
                    # placed. The first of the duplicates to register wins the
                    # claim, so the other is neither counted nor terminated.
                    continue
                if entry is not None:
                    self.debugLogger.debug(
                        '%s re-placing %s: no executor registered within %d s',
                        user.nameLogPrinting, taskNameLabeled,
                        TASK_EXECUTOR_IN_FLIGHT_TIMEOUT)
                # An actor that just refused a placement is passed over while it
                # cools down, but only when another actor can take the task.
                if self.actorIsCooling(hostID):
                    substitute = self.substituteActor(
                        user=user, taskNameLabeled=taskNameLabeled,
                        exclude=hostID)
                    if substitute is not None:
                        coolingHost = hostID
                        del user.unclaimedTasks[compactedKey]
                        # The in-flight entry belongs to the task, not to the
                        # host it was first placed on: moving the task without
                        # moving its attempt left an orphan entry under the old
                        # key for ever.
                        user.inFlightPlacements.pop(compactedKey, None)
                        compactedKey = (substitute.hostID, taskNameLabeled,
                                        taskToken)
                        user.unclaimedTasks[compactedKey] = childrenTaskTokens
                        hostID = compactedKey[0]
                        self.debugLogger.debug(
                            '%s is cooling down; %s takes %s',
                            coolingHost, substitute.hostID, taskNameLabeled)
                attempt = PlacementInFlight(
                    deadline=now + TASK_EXECUTOR_IN_FLIGHT_TIMEOUT,
                    placement_id=uuid.uuid4().hex)
                user.inFlightPlacements[compactedKey] = attempt

                bare_task = bareTaskName(
                    taskNameLabeled, getattr(user.application, 'label', None))
                coolTaskExecutors = self.registeredManager.coolTaskExecutors

                if hostID in coolTaskExecutors:
                    if bare_task in coolTaskExecutors[hostID]:
                        if len(coolTaskExecutors[hostID][bare_task]):
                            if self.reserveReuse(
                                    hostID=hostID,
                                    user=user,
                                    taskNameLabeled=taskNameLabeled,
                                    taskToken=taskToken,
                                    childrenTaskTokens=childrenTaskTokens):
                                # The handoff is due within one poll interval;
                                # if no poll comes, place the task again fast.
                                user.inFlightPlacements[compactedKey] = (
                                    PlacementInFlight(
                                        deadline=now + REUSE_IN_FLIGHT_TIMEOUT))
                                continue
                if self.is_container_mode and self.enableOverlay:
                    networkName = self.networkController.generate_network_name(user.nameConsistent)
                else:
                    networkName = None
                self.sendInitTaskExecutorMsg(
                    hostID=hostID,
                    user=user,
                    taskNameLabeled=taskNameLabeled,
                    taskToken=taskToken,
                    childrenTaskTokens=childrenTaskTokens,
                    networkName=networkName,
                    placement_id=attempt.placement_id)

    def actorIsCooling(self, hostID: str) -> bool:
        """Whether this actor refused a placement recently enough to skip."""
        actors = self.registeredManager.actors
        if hostID not in actors:
            return False
        return monotonic() < getattr(actors[hostID], 'busyUntil', 0.0)

    def markActorCooling(self, actor, reason: str = 'busy') -> None:
        """Pass this actor over for a while after a placement refusal.

        Burst-rate and capacity/RAM refusals use short non-escalating cooldowns
        so excess tasks divert immediately while the actor recovers quickly.
        General busy refusals double up to ``ACTOR_BUSY_MAX_COOLDOWN``.
        """
        reason_str = str(reason or 'busy')
        if reason_str == 'actor_spawn_burst_limit':
            cooldown = ACTOR_BURST_COOLDOWN
        elif reason_str in ('actor_executor_capacity_full', 'actor_low_memory'):
            cooldown = ACTOR_CAPACITY_COOLDOWN
        else:
            actor.busyCount = getattr(actor, 'busyCount', 0) + 1
            cooldown = min(
                ACTOR_BUSY_BASE_COOLDOWN * 2 ** (actor.busyCount - 1),
                ACTOR_BUSY_MAX_COOLDOWN,
            )
        actor.busyUntil = monotonic() + cooldown
        self.debugLogger.info(
            '%s refused a placement (%s); passing it over for %d s',
            actor.nameLogPrinting or actor.hostID, reason_str, cooldown)

    def substituteActor(self, user: User, taskNameLabeled: str,
                        exclude: str):
        """Another actor that may run this task and is not cooling down.

        The residency mask is applied here too: a substitute that the mask does
        not admit would trade one silent refusal for another.
        """
        actors = self.registeredManager.actors.copyAll()
        try:
            candidates = placementIndices(
                actors, taskNameLabeled,
                getattr(user.application, 'tierMask', None) or {},
                getattr(user.application, 'stageTaskNames', None) or [])
        except Exception:
            return None
        tier_rank = {'cloud': 0, 'fog': 1, 'edge': 2}
        live_execs: dict[str, int] = {}
        try:
            for te in self.registeredManager.taskExecutors.copyAll():
                if not getattr(te, 'waiting', False):
                    aid = getattr(te, 'actorID', None)
                    if aid is not None:
                        live_execs[aid] = live_execs.get(aid, 0) + 1
        except Exception:
            pass
        best = None
        best_key = None
        for index in candidates:
            try:
                actor = actors[index]
            except (IndexError, KeyError):
                continue
            if actor.hostID == exclude:
                continue
            if self.actorIsCooling(actor.hostID):
                continue
            cpu = getattr(getattr(actor, 'actorResources', None), 'cpu', None)
            try:
                util = float(getattr(cpu, 'utilization', 0.0) or 0.0)
            except (TypeError, ValueError):
                util = 0.0
            try:
                cores = float(getattr(cpu, 'cores', 1) or 1)
                freq = float(getattr(cpu, 'frequency', 1.0) or 1.0)
            except (TypeError, ValueError):
                cores, freq = 1.0, 1.0
            tier = (getattr(actor, 'tier', None) or '').lower()
            key = (
                tier_rank.get(tier, 1),
                live_execs.get(getattr(actor, 'componentID', None), 0),
                util,
                -(cores * freq),
                str(actor.hostID),
            )
            if best_key is None or key < best_key:
                best = actor
                best_key = key
        return best

    def rejectPlacement(self, message) -> bool:
        """An actor refused a placement: release it and place the task again.

        The actor's refusal used to be silence: the master waited out the whole
        in-flight timeout and, on a pinned placement, waited for ever. The
        release is matched to the attempt the actor refused, so a refusal that
        arrives after the retry cannot release the newer attempt and start a
        second executor for the same task.
        """
        data = message.data
        userID = data.get('userID')
        if userID not in self.registeredManager.users:
            return False
        if message.source.componentID not in self.registeredManager.actors:
            return False
        user = self.registeredManager.users[userID]
        actor = self.registeredManager.actors[message.source.componentID]
        taskNameLabeled = data.get('taskName')
        taskToken = data.get('taskToken')
        key = (actor.hostID, taskNameLabeled, taskToken)
        with user.lock:
            entry = user.inFlightPlacements.get(key)
            if entry is None or entry.placement_id != data.get('placementID'):
                return False
            del user.inFlightPlacements[key]
            children = user.unclaimedTasks.pop(key, None)
        reason = str(data.get('reason') or 'busy')
        try:
            self.markActorCooling(actor, reason=reason)
        except TypeError:
            self.markActorCooling(actor)
        TELEMETRY.release_task(user, taskToken, host_id=actor.hostID)
        if children is None:
            # It registered just as the refusal arrived: the task is served.
            return False
        substitute = self.substituteActor(
            user=user, taskNameLabeled=taskNameLabeled, exclude=actor.hostID)
        if substitute is None:
            with user.lock:
                user.unclaimedTasks[key] = children
                user.inFlightPlacements[key] = PlacementInFlight(
                    deadline=monotonic() + REJECTION_RETRY_TIMEOUT)
            self.debugLogger.debug(
                'No substitute for %s; retrying in %d s',
                taskNameLabeled, REJECTION_RETRY_TIMEOUT)
            return True
        user.assignTask(actor=substitute, taskNameLabeled=taskNameLabeled,
                        taskToken=taskToken, childrenTaskTokens=children)
        TELEMETRY.reserve_task(
            actor=substitute,
            user=user,
            task_name=taskNameLabeled,
            task_token=taskToken)
        self.resourcePlace(user=user)
        self.debugLogger.debug('%s refused %s; %s takes it',
                               actor.hostID, taskNameLabeled, substitute.hostID)
        return True

    def reserveReuse(self, hostID: str, user: User, taskNameLabeled: str,
                     taskToken: str, childrenTaskTokens: list[str]) -> bool:
        """Hold a parked executor for this task until it next polls.

        Returns False when no parked executor is usable, so the caller spawns a
        fresh one. The assignment is delivered by :meth:`deliverReuse` in reply
        to the executor's poll; pushing it unsolicited did not reach the process.
        """
        bare_task = bareTaskName(
            taskNameLabeled, getattr(user.application, 'label', None))
        coolingSet = self.registeredManager.coolTaskExecutors.get(
            hostID, {}).get(bare_task, set())
        # Snapshot the pool: a candidate that is skipped must stay in it, or one
        # placement that passes over a busy process silently removes that
        # process from every later chance to be reused.
        for candidate in sorted(coolingSet, key=lambda te: te.componentID):
            if candidate not in self.registeredManager.taskExecutors:
                coolingSet.discard(candidate)
                continue
            if not candidate.waiting:
                # A process that is not parked will never poll, so reserving it
                # costs the reuse deadline and then a fresh spawn.
                continue
            coolingSet.discard(candidate)
            self.pendingReuse[candidate.componentID] = {
                'user': user,
                # The pool is keyed by host, not by actor, so the parked
                # executor may have been serving a different actor on the same
                # host. The handoff has to name the actor this placement was
                # made for: the executor re-registers with it, and a stale one
                # would file the process under another actor's host.
                'hostID': hostID,
                'taskNameLabeled': taskNameLabeled,
                'taskToken': taskToken,
                'childrenTaskTokens': childrenTaskTokens,
            }
            self.debugLogger.debug(
                'Reserved %s for %s', candidate.nameLogPrinting, taskNameLabeled)
            return True
        return False

    def cancelReuseFor(self, user) -> int:
        """Drop reservations held for a request that is over.

        The reservation outlives the request when the executor never polls, and
        a later poll would then hand it an assignment naming a user that no
        longer exists, which ends with the executor being terminated as an
        unknown user.
        """
        stale = [componentID for componentID, pending
                 in self.pendingReuse.items() if pending['user'] is user]
        for componentID in stale:
            del self.pendingReuse[componentID]
        return len(stale)

    def deliverReuse(self, taskExecutor) -> bool:
        """Send the assignment a parked executor polled for, as a reply."""
        pending = self.pendingReuse.pop(taskExecutor.componentID, None)
        if pending is None:
            return False
        user = pending['user']
        if user.componentID not in self.registeredManager.users:
            # The request this was reserved for has finished; the executor is
            # better off staying parked than being told about a dead user.
            self.debugLogger.debug(
                'Dropped a stale reservation for %s',
                taskExecutor.nameLogPrinting)
            return False
        taskNameLabeled = pending['taskNameLabeled']
        actors = self.registeredManager.actors
        if pending['hostID'] not in actors:
            # The actor this placement was made for has left. Handing the
            # parked process to nobody would end with it re-registering under a
            # stale actor; leaving it parked is the cheaper outcome.
            self.debugLogger.debug(
                'Dropped a reservation for %s: host %s has no actor',
                taskNameLabeled, pending['hostID'])
            return False
        actor = actors[pending['hostID']]
        data = {
            'taskName': bareTaskName(
                taskNameLabeled, getattr(user.application, 'label', None)),
            'taskToken': pending['taskToken'],
            'userID': user.componentID,
            'actorID': actor.componentID,
            'childrenTaskTokens': pending['childrenTaskTokens'],
        }
        self.basicComponent.sendMessage(
            messageType=MessageType.PLACEMENT,
            messageSubType=MessageSubType.REUSE,
            data=data,
            destination=taskExecutor)
        self.debugLogger.debug(
            'Handed %s to %s on its poll', taskNameLabeled,
            taskExecutor.nameLogPrinting)
        return True

    def sendReuseTaskExecutorMsg(
            self,
            hostID: str,
            user: User,
            taskNameLabeled: str,
            taskToken: str,
            childrenTaskTokens: list[str]) -> bool:
        """Hand a placement to a parked executor; False if none is usable.

        A parked executor can be gone: its wait expired, or its actor restarted.
        The pool used to hand it the placement anyway, which no process would
        register, so the cell waited out the in-flight deadline. Dead entries
        are dropped here instead, and the caller spawns a fresh one.
        """
        taskName = bareTaskName(taskNameLabeled,
                                getattr(user.application, 'label', None))
        coolTaskExecutors = self.registeredManager.coolTaskExecutors
        coolingSet = coolTaskExecutors.get(hostID, {}).get(taskName, set())
        taskExecutor = None
        while coolingSet:
            candidate = coolingSet.pop()
            if candidate in self.registeredManager.taskExecutors:
                taskExecutor = candidate
                break
            self.debugLogger.debug(
                'Drop parked executor %s: no longer registered',
                candidate.nameLogPrinting)
        if taskExecutor is None:
            return False
        data = {
            'taskName': taskName,
            'taskToken': taskToken,
            'userID': user.componentID,
            'childrenTaskTokens': childrenTaskTokens}
        self.basicComponent.sendMessage(
            messageType=MessageType.PLACEMENT,
            messageSubType=MessageSubType.REUSE,
            data=data,
            destination=taskExecutor)
        self.basicComponent.debugLogger.debug(
            'Reuse %s', taskExecutor.nameLogPrinting)
        return True

    def sendInitTaskExecutorMsg(
            self,
            hostID: str,
            user: User,
            taskNameLabeled: str,
            taskToken: str,
            childrenTaskTokens: list[str],
            networkName: str,
            placement_id: str = ''):
        actor = self.registeredManager.actors[hostID]
        data = {
            # Which attempt this is. The actor echoes it when it refuses, so a
            # late refusal cannot release a newer attempt; it is not signed
            # because the executor has no business with it.
            'placementID': placement_id,
            'userName': user.name,
            'taskName': taskNameLabeled,
            'taskToken': taskToken,
            'label': user.application.label,
            'userID': user.componentID,
            'childrenTaskTokens': childrenTaskTokens,
            'actorID': actor.componentID,
            'signedAttributes': ['taskName', 'taskToken', 'actorID', 'userID', 'childrenTaskTokens']}
        if networkName:
            data['networkName'] = networkName
            data['signedAttributes'].append('networkName')
        signed_data = self.singer.sign_dictionary(data)
        signed_data['taskName'] = taskNameLabeled
        if os.environ.get('FB6_SIGN_DISPATCH_EPOCH', '1') == '1':
            try:
                epsilon_sec = float(os.environ.get('FB6_EPSILON_SEC', '0.25'))
            except ValueError:
                epsilon_sec = 0.25
            actor_tier = getattr(actor, 'tier', None) or ''
            signed_data['dispatchSecurityMeta'] = {
                'issuedAtMs': monotonic() * 1000.0,
                'epsilonSec': epsilon_sec,
                'epsilon_sec': epsilon_sec,
                'actorTier': actor_tier,
                'actor_tier': actor_tier,
            }
        self.basicComponent.sendMessage(
            messageType=MessageType.PLACEMENT,
            messageSubType=MessageSubType.RUN_TASK_EXECUTOR,
            data=signed_data,
            destination=actor)
