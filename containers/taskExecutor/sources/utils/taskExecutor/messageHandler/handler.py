import os
import pickle
from threading import Lock, Thread
from time import sleep, time

try:
    import psutil
except ImportError:
    from types import SimpleNamespace as _SimpleNamespace

    class _PsutilFallback:
        class Error(Exception):
            pass

        class NoSuchProcess(Error):
            pass

        class AccessDenied(Error):
            pass

        @staticmethod
        def cpu_count(logical: bool = True):
            return os.cpu_count() or 1

        @staticmethod
        def cpu_percent(interval=None):
            return 0.0

        @staticmethod
        def virtual_memory():
            total = 4 * 1024 ** 3
            avail = 2 * 1024 ** 3
            try:
                info = {}
                with open('/proc/meminfo', encoding='utf-8') as _f:
                    for _line in _f:
                        if ':' in _line:
                            _k, _v = _line.split(':', 1)
                            info[_k.strip()] = int(_v.strip().split()[0]) * 1024
                total = info.get('MemTotal', total)
                avail = info.get('MemAvailable', info.get('MemFree', avail))
            except OSError:
                pass
            used = max(0, total - avail)
            pct = round((used / total) * 100.0, 1) if total > 0 else 0.0
            return _SimpleNamespace(total=total, available=avail, used=used, percent=pct)

        class Process:
            def __init__(self, pid=None):
                self.pid = os.getpid() if pid is None else pid

            def memory_info(self):
                import resource as _res
                ru = _res.getrusage(_res.RUSAGE_SELF).ru_maxrss
                rss = int(ru) * 1024
                return _SimpleNamespace(rss=rss)

    psutil = _PsutilFallback()  # type: ignore[assignment]
Process = psutil.Process
cpu_count = psutil.cpu_count
cpu_percent = psutil.cpu_percent
virtual_memory = psutil.virtual_memory

from ...component import BasicComponent
from ...connection.message.received import MessageReceived
from ...container.manager import ContainerManager
from ...types import Component, ComponentRole, MessageSubType, MessageType
from ..registration.manager import RegistrationManager
from ..tasks.base import BaseTask

_WIRE_BYTES_KEY = '_fb6_wire_bytes'
_DEFAULT_MAX_WIRE_EDGE_BYTES = 16 * 1024 * 1024
_WIRE_PAD_LOCK = Lock()
_WIRE_PAD_BUF = b''


def _wire_padding_bytes(size: int) -> bytes:
    """Return a deterministic read-only byte slice of ``size`` bytes."""
    global _WIRE_PAD_BUF
    if size <= 0:
        return b''
    with _WIRE_PAD_LOCK:
        if len(_WIRE_PAD_BUF) < size:
            block = (bytes(range(251)) * ((size // 251) + 2))[:size]
            _WIRE_PAD_BUF = block
        return _WIRE_PAD_BUF[:size]


class TaskExecutorMessageHandler:
    def __init__(
            self,
            containerManager: ContainerManager,
            basicComponent: BasicComponent,
            task: BaseTask,
            registrationManager: RegistrationManager):

        self.task = task
        self.registrationManager = registrationManager
        self.containerManager = containerManager
        self.basicComponent = basicComponent
        self.basicComponent.handleMessage = self.handleMessage
        #: The idle deadline of the current park, guarded because a second WAIT
        #: re-arms it while an older watcher may still be sleeping.
        self._idleLock = Lock()
        self._idleDeadline = 0.0
        #: Fan-in join state and per-child edge payload map populated on REGISTERED.
        self._expected_parents = 1
        self._child_edge_bytes: dict[str, int] = {}
        self._join_lock = Lock()
        self._join_buffers: dict[str, dict] = {}

    def handleMessage(self, message: MessageReceived):
        if message.typeIs(
                messageType=MessageType.REGISTRATION,
                messageSubType=MessageSubType.REGISTERED):
            self.handleRegistered(message)
        elif message.typeIs(
                messageType=MessageType.PLACEMENT,
                messageSubType=MessageSubType.LOOKUP):
            self.handleTaskExecutorInfo(message)
        elif message.typeIs(
                messageType=MessageType.DATA,
                messageSubType=MessageSubType.INTERMEDIATE_DATA):
            self.handleData(message)
        elif message.typeIs(
                messageType=MessageType.ACKNOWLEDGEMENT,
                messageSubType=MessageSubType.WAIT):
            self.handleWait(message)
        elif message.typeIs(
                messageType=MessageType.PLACEMENT,
                messageSubType=MessageSubType.REUSE):
            self.reRegister(message)

    def handleRegistered(self, message: MessageReceived):
        source = message.source
        self.basicComponent.master = source
        data = message.data
        componentID = data['taskExecutorID']
        hostID = data['actorHostID']
        name = data['name']
        nameConsistent = data['nameConsistent']
        nameLogPrinting = data['nameLogPrinting']
        raw_parents = data.get('expectedParents', 1)
        try:
            self._expected_parents = max(1, int(raw_parents or 1))
        except (TypeError, ValueError):
            self._expected_parents = 1
        raw_child_bytes = data.get('childEdgeBytes')
        if isinstance(raw_child_bytes, dict):
            self._child_edge_bytes = {
                str(tok): max(0, int(val))
                for tok, val in raw_child_bytes.items()
                if isinstance(val, (int, float)) and not isinstance(val, bool)
            }
        else:
            self._child_edge_bytes = {}
        with self._join_lock:
            self._join_buffers.clear()
        self.basicComponent.setName(
            addr=self.basicComponent.addr,
            name=name,
            nameConsistent=nameConsistent,
            nameLogPrinting=nameLogPrinting,
            componentID=componentID,
            hostID=hostID)
        self.containerManager.tryRenamingContainerName(newName=nameLogPrinting)
        self.task.medianProcessingTime.taskExecutorName = \
            self.basicComponent.name
        if not self.registrationManager.lookupChildren():
            # No child answers: this executor cannot run the request. Saying
            # "ready" would let the user start a chain that cannot finish, so
            # end it here and let the log name the reason.
            self.basicComponent.sendMessage(
                messageType=MessageType.TERMINATION,
                messageSubType=MessageSubType.EXIT,
                data={'reason': 'children did not resolve'},
                destination=self.basicComponent.master)
            return
        self.basicComponent.isRegistered.set()

    def handleTaskExecutorInfo(self, message: MessageReceived):
        data = message.data
        addr = data['taskExecutorAddr']
        taskExecutorAddr = addr[0], addr[1]
        taskToken = data['taskToken']
        if taskToken not in self.registrationManager.childrenTaskTokens:
            return

        self.registrationManager.childrenAddresses[taskToken] = taskExecutorAddr
        event = getattr(self.registrationManager, '_children_ready_event', None)
        if event is not None:
            event.set()
        childrenCount = len(self.registrationManager.childrenTaskTokens)
        gotCount = len(self.registrationManager.childrenAddresses.keys())
        if childrenCount != gotCount:
            return

    def handleData(self, message: MessageReceived):

        data = message.data
        intermediateData = data['intermediateData']
        try:
            inputBytes = len(pickle.dumps(
                intermediateData, protocol=pickle.HIGHEST_PROTOCOL))
        except Exception:
            inputBytes = 0

        # Immediately strip any inter-executor wire payload slice on arrival so
        # multi-parent fan-in buffers never retain megabytes of raw wire bytes
        # and task.exec() always observes a clean, JSON-safe dictionary.
        if isinstance(intermediateData, dict) and _WIRE_BYTES_KEY in intermediateData:
            intermediateData = dict(intermediateData)
            intermediateData.pop(_WIRE_BYTES_KEY, None)

        expected_parents = max(1, int(getattr(self, '_expected_parents', 1) or 1))
        if expected_parents > 1:
            join_lock = getattr(self, '_join_lock', None)
            if join_lock is None:
                join_lock = Lock()
                self._join_lock = join_lock
            join_buffers = getattr(self, '_join_buffers', None)
            if join_buffers is None:
                join_buffers = {}
                self._join_buffers = join_buffers
            req_key = str(
                data.get('requestID')
                or (data.get('_secconec_drl') or {}).get('request_id')
                or '__oneshot__'
            )
            with join_lock:
                entry = join_buffers.get(req_key)
                if entry is None:
                    entry = {
                        'count': 0,
                        'input_bytes': 0,
                        'merged': {},
                        'non_dict': None,
                    }
                    join_buffers[req_key] = entry
                entry['count'] += 1
                entry['input_bytes'] += inputBytes
                if isinstance(intermediateData, dict):
                    entry['merged'].update(intermediateData)
                else:
                    entry['non_dict'] = intermediateData
                if entry['count'] < expected_parents:
                    return
                finished_join = join_buffers.pop(req_key)
            inputBytes = finished_join['input_bytes']
            intermediateData = (
                dict(finished_join['merged'])
                if finished_join['merged'] or isinstance(intermediateData, dict)
                else finished_join['non_dict']
            )

        process = Process()
        cpuTimesBefore = process.cpu_times()
        memoryBefore = process.memory_info().rss
        # Prime psutil's non-blocking system CPU sampler. The second call after
        # task execution reports utilization over the actual execution window.
        cpu_percent(interval=None)
        executionStartedAt = time() * 1000
        queueWaitMs = max(
            0.0, executionStartedAt - message.receivedAtLocalTimestamp
        )
        result = self.task.exec(intermediateData)
        finishedAt = time() * 1000
        executionMs = max(0.0, finishedAt - executionStartedAt)
        processingTime = finishedAt - message.receivedAtLocalTimestamp
        cpuTimesAfter = process.cpu_times()
        processCpuMs = max(
            0.0,
            (cpuTimesAfter.user + cpuTimesAfter.system
             - cpuTimesBefore.user - cpuTimesBefore.system) * 1000,
        )
        logicalCores = max(1, cpu_count(logical=True) or 1)
        processCpuUtilization = min(
            1.0,
            processCpuMs / max(processingTime * logicalCores, 1e-6),
        )
        processMemoryBytes = max(memoryBefore, process.memory_info().rss)
        systemMemory = virtual_memory()
        systemCpuUtilization = cpu_percent(interval=None) / 100.0
        systemMemoryUtilization = systemMemory.percent / 100.0
        self.task.updateProcessingTime(processingTime)
        try:
            baseOutputBytes = len(pickle.dumps(
                result, protocol=pickle.HIGHEST_PROTOCOL))
        except Exception:
            baseOutputBytes = 0
        raw_task_out = getattr(self.task, 'output_bytes', 0)
        default_out_bytes = (
            max(0, int(raw_task_out))
            if isinstance(raw_task_out, int) and not isinstance(raw_task_out, bool)
            else 0
        )
        child_edge_map = getattr(self, '_child_edge_bytes', None) or {}
        if self.registrationManager.childrenAddresses:
            declared_max_out = max(
                [default_out_bytes]
                + [child_edge_map.get(tok, default_out_bytes)
                   for tok in self.registrationManager.childrenAddresses]
            )
            outputBytes = max(baseOutputBytes, declared_max_out)
        else:
            outputBytes = baseOutputBytes
        metadata = data.get('_secconec_drl', {})
        requestID = metadata.get('request_id')
        if requestID:
            metric = {
                'requestID': requestID,
                'episodeID': metadata.get('episode_id'),
                'userID': self.registrationManager.userID,
                'taskName': self.registrationManager.taskName,
                'taskToken': self.registrationManager.taskToken,
                'actorHostID': self.basicComponent.hostID,
                'taskExecutorID': self.basicComponent.componentID,
                'receivedAtMs': message.receivedAtLocalTimestamp,
                'executionStartedAtMs': executionStartedAt,
                'finishedAtMs': finishedAt,
                'queueWaitMs': queueWaitMs,
                'executionMs': executionMs,
                'processingMs': processingTime,
                'processCpuMs': processCpuMs,
                'processCpuUtilization': processCpuUtilization,
                'processMemoryBytes': processMemoryBytes,
                'systemCpuUtilization': systemCpuUtilization,
                'systemMemoryUtilization': systemMemoryUtilization,
                'inputBytes': inputBytes,
                'outputBytes': outputBytes,
                'producedResult': result is not None}
            self.basicComponent.sendMessage(
                messageType=MessageType.DATA,
                messageSubType=MessageSubType.MEDIAN_PROCESSING_TIME,
                data=metric,
                destination=self.basicComponent.master)
        if result is None:
            return
        if len(self.registrationManager.childrenAddresses.keys()):
            wire_enabled = (
                os.environ.get('FB6_WIRE_EDGE_BYTES', '1').strip() != '0'
            )
            try:
                wire_cap = max(
                    0,
                    int(
                        os.environ.get(
                            'FB6_MAX_WIRE_EDGE_BYTES',
                            str(_DEFAULT_MAX_WIRE_EDGE_BYTES),
                        )
                    ),
                )
            except ValueError:
                wire_cap = _DEFAULT_MAX_WIRE_EDGE_BYTES
            for child_token, addr in self.registrationManager.childrenAddresses.items():
                target_edge_bytes = child_edge_map.get(
                    child_token, default_out_bytes
                )
                child_payload = result
                if (
                    wire_enabled
                    and isinstance(result, dict)
                    and target_edge_bytes > baseOutputBytes
                    and wire_cap > 0
                ):
                    pad_len = min(wire_cap, target_edge_bytes) - baseOutputBytes
                    if pad_len > 0:
                        child_payload = dict(result)
                        child_payload[_WIRE_BYTES_KEY] = _wire_padding_bytes(pad_len)
                out_msg = dict(data)
                out_msg['intermediateData'] = child_payload
                child = Component(addr=addr)
                self.basicComponent.sendMessage(
                    messageType=MessageType.DATA,
                    messageSubType=MessageSubType.INTERMEDIATE_DATA,
                    data=out_msg,
                    destination=child)
            return
        out_final = dict(data)
        out_final.pop('intermediateData', None)
        if isinstance(result, dict) and _WIRE_BYTES_KEY in result:
            clean_res = dict(result)
            clean_res.pop(_WIRE_BYTES_KEY, None)
            out_final['finalResult'] = clean_res
        else:
            out_final['finalResult'] = result
        self.basicComponent.sendMessage(
            messageType=MessageType.DATA,
            messageSubType=MessageSubType.FINAL_RESULT,
            data=out_final,
            destination=self.basicComponent.master)
        return

    #: Minimum available host RAM (MiB) required before parking idle for reuse.
    #: Below this floor, the executor exits immediately instead of holding RSS.
    DEFAULT_MIN_PARK_AVAIL_MB = 256
    #: Duration (seconds) at the start of an idle park using fast polling.
    FAST_POLL_WINDOW_S = 3.0
    #: Backoff poll interval (seconds) after ``FAST_POLL_WINDOW_S`` elapses.
    SLOW_POLL_INTERVAL_S = 1.0

    def handleWait(self, message: MessageReceived):
        """Park this executor without blocking the thread that reads messages.

        The wait used to run inline in the handler, so a parked executor could
        not process the very REUSE message the pool exists to send it: the
        master's reuse went unread until the wait expired, the placement was
        re-issued after its in-flight deadline, and warm reuse never happened.
        The handler now acknowledges at once and a watcher decides when the idle
        park has outlived its deadline.
        """
        waitTimeout = int(message.data['waitTimeout'])
        self.basicComponent.isRegistered.clear()
        try:
            raw_min_mb = os.environ.get(
                'FB6_MIN_PARK_AVAIL_MB', str(self.DEFAULT_MIN_PARK_AVAIL_MB)
            ).strip()
            min_mb = (
                int(raw_min_mb)
                if raw_min_mb
                else self.DEFAULT_MIN_PARK_AVAIL_MB
            )
        except ValueError:
            min_mb = self.DEFAULT_MIN_PARK_AVAIL_MB
        if min_mb > 0:
            try:
                avail_bytes = virtual_memory().available
            except Exception:
                avail_bytes = None
            if (
                isinstance(avail_bytes, (int, float))
                and not isinstance(avail_bytes, bool)
                and avail_bytes < min_mb * 1024 * 1024
            ):
                with self._idleLock:
                    self._idleDeadline = 0.0
                self.basicComponent.debugLogger.info(
                    'Available host memory %.1f MiB < %d MiB; skipping idle park',
                    avail_bytes / (1024.0 * 1024.0),
                    min_mb,
                )
                self.basicComponent.sendMessage(
                    messageType=MessageType.TERMINATION,
                    messageSubType=MessageSubType.EXIT,
                    data={
                        'reason': 'Low host memory available; skipping idle park'
                    },
                    destination=self.basicComponent.master)
                return
        self.basicComponent.sendMessage(
            messageType=MessageType.ACKNOWLEDGEMENT,
            messageSubType=MessageSubType.WAITING,
            data={},
            destination=self.basicComponent.master)
        deadline = time() + max(1, waitTimeout)
        with self._idleLock:
            self._idleDeadline = deadline
        self.basicComponent.debugLogger.debug(
            'Parked for reuse, idle deadline in %d s', waitTimeout)
        Thread(target=self._pollAndExitWhenIdle,
               args=(deadline, waitTimeout), daemon=True).start()

    #: How often a parked executor asks the master whether it has work. The
    #: poll is what delivers a reuse: the master answers the poll, and a reply
    #: is the only direction that reliably reaches a process.
    POLL_INTERVAL_S = 0.2

    def _pollAndExitWhenIdle(self, deadline: float, waitTimeout: int) -> None:
        """Ask the master for work while parked, and end the park when it expires.

        Returns early when a REUSE re-registers this executor or when a newer
        park re-armed the deadline, so exactly one watcher ends the idle life.
        """
        parkStartedAt = time()
        slowInterval = max(self.POLL_INTERVAL_S, self.SLOW_POLL_INTERVAL_S)
        while True:
            now = time()
            if now >= deadline:
                break
            if self.basicComponent.isRegistered.is_set():
                return
            with self._idleLock:
                if self._idleDeadline != deadline:
                    return
            self.basicComponent.sendMessage(
                messageType=MessageType.ACKNOWLEDGEMENT,
                messageSubType=MessageSubType.WAITING,
                data={},
                destination=self.basicComponent.master)
            elapsed = now - parkStartedAt
            interval = (
                self.POLL_INTERVAL_S
                if elapsed < self.FAST_POLL_WINDOW_S
                else slowInterval
            )
            remaining = deadline - time()
            if remaining <= 0:
                break
            sleep(min(interval, remaining))
        if self.basicComponent.isRegistered.is_set():
            return
        with self._idleLock:
            if self._idleDeadline != deadline:
                return
        self.basicComponent.debugLogger.info(
            'Idle park expired; telling the master this executor is done')
        self.basicComponent.sendMessage(
            messageType=MessageType.TERMINATION,
            messageSubType=MessageSubType.EXIT,
            data={'reason': 'Be idle more than {} seconds'.format(waitTimeout)},
            destination=self.basicComponent.master)

    def reRegister(self, message: MessageReceived):
        data = message.data
        # A park from the previous request may still be watching this executor:
        # it would send the master an EXIT while the new request is running.
        with self._idleLock:
            self._idleDeadline = 0.0
        # The task body can hold per-request state (NaiveFormula3 accumulates
        # partial results); a reused process must not add this request's parts
        # to the previous request's.
        self.task.resetPerRequest()
        self._expected_parents = 1
        self._child_edge_bytes = {}
        join_lock = getattr(self, '_join_lock', None)
        join_buffers = getattr(self, '_join_buffers', None)
        if join_lock is not None and join_buffers is not None:
            with join_lock:
                join_buffers.clear()
        userID = data['userID']
        taskName = data['taskName']
        taskToken = data['taskToken']
        childrenTaskTokens = data['childrenTaskTokens']
        self.registrationManager.setCredentials(
            userID=userID,
            taskName=taskName,
            taskToken=taskToken,
            childrenTaskTokens=childrenTaskTokens,
            actorID=data.get('actorID'))
        self.registrationManager.registerAt(
            userID=userID,
            taskName=taskName,
            taskToken=taskToken,
            masterAddr=self.basicComponent.master.addr,
            isReRegister=True)
        self.basicComponent.debugLogger.info(
            'Re-registering for %s-%s', ComponentRole.USER.value, userID)
