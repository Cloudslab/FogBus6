import json
import os
import sys
from json import dump
from pprint import pformat
from queue import Queue
from threading import Lock, Thread
from time import sleep, time

from ...component import BasicComponent
from ...connection.message.received import MessageReceived
from ...container.manager import ContainerManager
from ...resourceDiscovery.resourceDiscovery import ResourcesDiscovery
from ...tools.terminate import terminate
from ...types import ComponentRole, MessageSubType, MessageType
from ..applications.base import ApplicationUserSide
from ..registration.manager import RegistrationManager


def _parse_session_payload(raw_line: str, app_name: str, default_seed: int):
    """Parse one request specification line for persistent/batch session mode.

    Accepts JSON objects (``{"seed": 42}``, ``{"a": 2, "b": 3, "c": 1}``,
    optionally carrying ``requestID`` and ``keepSessionOpen``), whitespace-
    separated integers for NaiveFormula applications, or a single integer seed.
    """
    text = str(raw_line).strip()
    request_id = None
    keep_open = None
    if not text:
        return {'seed': default_seed}, request_id, keep_open
    if text.startswith('{'):
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            return {'seed': default_seed}, request_id, keep_open
        request_id = parsed.pop('requestID', parsed.pop('request_id', None))
        if 'keepSessionOpen' in parsed:
            keep_open = bool(parsed.pop('keepSessionOpen'))
        if 'sensoryData' in parsed and isinstance(parsed['sensoryData'], dict):
            payload = dict(parsed['sensoryData'])
        else:
            payload = parsed or {'seed': default_seed}
        return payload, request_id, keep_open
    parts = text.split()
    if 'NaiveFormula' in app_name and len(parts) >= 3:
        return {
            'a': int(parts[0]),
            'b': int(parts[1]),
            'c': int(parts[2]),
        }, request_id, keep_open
    try:
        seed = int(parts[0])
    except ValueError:
        seed = default_seed
    if 'NaiveFormula' in app_name:
        return {'a': seed, 'b': seed + 1, 'c': 1}, request_id, keep_open
    return {'seed': seed}, request_id, keep_open


def _summarize_result(result) -> dict:
    if not isinstance(result, dict):
        return {'value': result}
    keys = (
        'detect', 'score', 'trace', 'kept', 'tracks', 'alert', 'sha256',
        'records', 'top_class', 'detections', 'beats', 'ectopic',
        'finalResult', 'sum', 'count', 'copied', 'checksum', 'digest',
        'bytes', 'json_bytes', 'sink_count',
    )
    summary = {k: result.get(k) for k in keys if k in result}
    if summary:
        return summary
    return {k: v for k, v in result.items() if k != 'sink_results'}


class UserMessageHandler:
    def __init__(
            self,
            resourcesDiscovery: ResourcesDiscovery,
            containerManager: ContainerManager,
            basicComponent: BasicComponent,
            actuator: ApplicationUserSide,
            registrationManager: RegistrationManager,
            batch_requests: int = 1,
            persistent_session: bool = False,
            session_requests_file: str = ''):

        self.resourcesDiscovery = resourcesDiscovery
        self.registrationManager = registrationManager
        self.actuator = actuator
        self.containerManager = containerManager
        self.basicComponent = basicComponent
        self.basicComponent.handleMessage = self.handleMessage
        self.lastDataSentTime = 0
        self.registerTime = 0
        self.batch_requests = max(1, int(batch_requests or 1))
        self.session_requests_file = str(session_requests_file or '').strip()
        self.persistent_session = (
            bool(persistent_session)
            or self.batch_requests > 1
            or bool(self.session_requests_file)
        )
        self._pending_lock = Lock()
        self._pending_requests: dict[str, Queue] = {}
        self._sink_buffers: dict[str, dict] = {}

    def handleMessage(self, message: MessageReceived):
        if message.typeIs(
                messageType=MessageType.REGISTRATION,
                messageSubType=MessageSubType.REGISTERED):
            self.handleRegistered(message=message)
        elif message.typeIs(
                messageType=MessageType.ACKNOWLEDGEMENT,
                messageSubType=MessageSubType.SERVICE_READY):
            self.handleReady()
        elif message.typeIs(
                messageType=MessageType.DATA,
                messageSubType=MessageSubType.FINAL_RESULT):
            self.handleResult(message=message)
        elif message.typeIs(
                messageType=MessageType.EXPERIMENTAL,
                messageSubType=MessageSubType.ACTORS_COUNT):
            self.handleActorsCount(message=message)
        elif message.typeIs(
                messageType=MessageType.SCALING,
                messageSubType=MessageSubType.CONNECT_TO_NEW_MASTER):
            self.handleForward(message=message)
        elif message.typeIs(
                messageType=MessageType.ACKNOWLEDGEMENT,
                messageSubType=MessageSubType.NO_ACTOR):
            self.handleNoActor(message=message)
        elif message.typeIs(
                messageType=MessageType.ACKNOWLEDGEMENT,
                messageSubType=MessageSubType.SECURITY_DENIED):
            self.handleSecurityDenied(message=message)
        elif message.typeIs(
                messageType=MessageType.TERMINATION,
                messageSubType=MessageSubType.STOP):
            self.handleStop(message=message)

    def handleStop(self, message: MessageReceived):
        reason = message.data['reason']

        if reason != 'No Reason':
            self.basicComponent.debugLogger.error(reason)
            terminate()

        data = message.data
        durationTime = time() * 1000 - self.actuator.startTime
        hours, remainder = divmod(durationTime / 1000, 3600)
        minutes, seconds = divmod(remainder, 60)
        packetSize = data['packetSize']
        info = {
            'ApplicationName': self.actuator.appName,
            'ResponseTime': '{:.2f} ms'.format(self.actuator.responseTime.median()),
            'RanTime': '%d hours, %d mins, %.1f secs' % (
                hours, minutes, seconds),
            'PacketSize': int(packetSize)}
        self.basicComponent.debugLogger.info(
            '\n========== Application Summary ==========\n'
            '%s'
            '\n=========================================',
            pformat(info, indent=4))
        self.basicComponent.debugLogger.debug('Bye')
        terminate()

    def handleRegistered(self, message: MessageReceived):
        source = message.source
        self.basicComponent.master = source
        data = message.data
        componentID = data['userID']
        name = data['name']
        nameLogPrinting = data['nameLogPrinting']
        nameConsistent = data['nameConsistent']
        self.basicComponent.setName(
            addr=self.basicComponent.addr,
            name=name,
            componentID=componentID,
            nameLogPrinting=nameLogPrinting,
            nameConsistent=nameConsistent,
            setIsRegistered=True)
        self.basicComponent.debugLogger.info(
            "Registered at {}. Waiting for resources to be ready ...".format(str(source.addr)))

    def saveRequestTime(self):
        currTime = time() * 1000
        timeCost = currTime - self.registrationManager.requestSentTime
        filename = '{}@{}@{:f}.json'.format(
            self.registrationManager.appName,
            self.basicComponent.nameLogPrinting,
            currTime)
        f = open(filename, 'w+')
        f.write(str(timeCost))
        f.close()
        terminate()

    def handleReady(self):
        # self.basicComponent.debugLogger.info(
        #     'RRT: %f', time() * 1000 - self.registerTime)
        # import os
        # sleep(5)
        # self.basicComponent.sendMessage(
        #     messageType=MessageType.TERMINATION,
        #     messageSubType=MessageSubType.EXIT,
        #     data={'reason': 'Manually interrupted.'},
        #     destination=self.basicComponent.master)
        # sleep(5)
        # os._exit(0)
        Thread(target=self.ready, name='Actuator').start()

    def handleResult(self, message: MessageReceived):
        result = message.data['finalResult']
        request_id = message.data.get('requestID')
        raw_expected = message.data.get('expectedSinks', 1)
        try:
            expected_sinks = max(1, int(raw_expected or 1))
        except (TypeError, ValueError):
            expected_sinks = 1
        already_merged = (
            isinstance(result, dict)
            and result.get('sink_count') == expected_sinks
        )
        if expected_sinks > 1 and not already_merged:
            lock = getattr(self, '_pending_lock', None)
            if lock is None:
                lock = Lock()
                self._pending_lock = lock
            sink_buffers = getattr(self, '_sink_buffers', None)
            if sink_buffers is None:
                sink_buffers = {}
                self._sink_buffers = sink_buffers
            sink_key = str(request_id) if request_id is not None else '__oneshot__'
            sink_name = str(
                message.data.get('sinkTask')
                or getattr(getattr(message, 'source', None), 'name', '')
                or ''
            )
            with lock:
                buf = sink_buffers.setdefault(
                    sink_key,
                    {'count': 0, 'merged': {}, 'sink_results': {}},
                )
                buf['count'] += 1
                tag = sink_name or f'sink_{buf["count"]}'
                buf['sink_results'][tag] = result
                if isinstance(result, dict):
                    buf['merged'].update(result)
                if buf['count'] < expected_sinks:
                    return
                done_buf = sink_buffers.pop(sink_key)
            merged_result = dict(done_buf['merged'])
            merged_result['sink_results'] = dict(done_buf['sink_results'])
            merged_result['sink_count'] = expected_sinks
            result = merged_result

        pending = getattr(self, '_pending_requests', None)
        if request_id is not None and pending is not None:
            lock = getattr(self, '_pending_lock', None)
            if lock is not None:
                with lock:
                    target_queue = pending.pop(request_id, None)
            else:
                target_queue = pending.pop(request_id, None)
            if target_queue is not None:
                target_queue.put(result)
                return
        self.actuator.resultForActuator.put(result)
        # self.saveResponseTime()

    def handleActorsCount(self, message: MessageReceived):
        data = message.data
        self.registrationManager.actorsCount = data['actorsCount']
        if 'liveQueuesMs' in data and isinstance(data['liveQueuesMs'], dict):
            self.registrationManager.liveQueuesMs = dict(data['liveQueuesMs'])
        event = getattr(self.registrationManager, '_actors_ready_event', None)
        if event is not None:
            event.set()

    def handleForward(self, message: MessageReceived):
        data = message.data
        addr = data['masterAddr']
        masterAddr = (addr[0], addr[1])
        # give the new Master some time to rise
        self.basicComponent.debugLogger.info(
            'Request is forwarding to {}'.format(str(masterAddr)))
        self.basicComponent.debugLogger.info(
            'Lookup %s at %s', ComponentRole.MASTER.value, str(masterAddr))
        while not self.registrationManager.testConnectivity(addr=masterAddr):
            sleep(1)
        self.basicComponent.debugLogger.info(
            'Found %s at %s', ComponentRole.MASTER.value, str(masterAddr))
        self.registrationManager.registerAt(masterAddr)

    def handleNoActor(self, message: MessageReceived):
        self.basicComponent.debugLogger.warning(
            'There is no %s at %s in domain %s, would you like to discover available %s? '
            'Otherwise exit. (y/N): ',
            ComponentRole.ACTOR.value,
            message.source.nameLogPrinting,
            self.basicComponent.domainName,
            ComponentRole.MASTER.value)
        userInput = input()
        if userInput not in {'y', 'Y', 'yes', 'Yes'}:
            self.basicComponent.debugLogger.info('Bye!')
            terminate()
        self.resourcesDiscovery.discoverAndCommunicate(
            targetRole=ComponentRole.MASTER)
        self.registrationManager.registerAt(self.basicComponent.master.addr)

    def handleSecurityDenied(self, message: MessageReceived):
        """The commit-time check refused the placement; the request ends."""
        data = message.data or {}
        self.basicComponent.debugLogger.error(
            'Master refused the placement: %s %s (check took %s ms)',
            data.get('verdict', 'deny'),
            data.get('reasons', []),
            data.get('elapsedMs'))
        terminate()

    def ready(self):
        self.basicComponent.debugLogger.info('Resources is ready.')
        if getattr(self, 'persistent_session', False):
            self._runPersistentSession()
            return
        self.actuator.start()

        while True:
            data = {
                'userID': self.basicComponent.componentID,
                'sensoryData': self.actuator.dataToSubmit.get()}
            self.basicComponent.sendMessage(
                messageType=MessageType.DATA,
                messageSubType=MessageSubType.SENSORY_DATA,
                data=data,
                destination=self.basicComponent.master)
            self.lastDataSentTime = time() * 1000

    def _iterSessionRequests(self):
        """Yield ``(seq, raw_line, is_last)`` entries for persistent session mode."""
        req_file = getattr(self, 'session_requests_file', '')
        batch = max(1, int(getattr(self, 'batch_requests', 1) or 1))
        if req_file:
            with open(req_file, 'r', encoding='utf-8') as f:
                lines = [ln.strip() for ln in f if ln.strip()]
            if not lines:
                lines = [str(i + 1) for i in range(batch)]
            total = batch if batch > 1 else len(lines)
            for seq in range(total):
                yield seq, lines[seq % len(lines)], (seq == total - 1)
            return

        if batch > 1:
            stdin_eof = False
            for seq in range(batch):
                raw_line = ''
                if not stdin_eof:
                    try:
                        line = sys.stdin.readline()
                        if line == '':
                            stdin_eof = True
                        else:
                            raw_line = line.strip()
                    except Exception:
                        stdin_eof = True
                if not raw_line:
                    raw_line = str(seq + 1)
                yield seq, raw_line, (seq == batch - 1)
            return

        # Line-driven --persistentSession mode: read stdin until EOF or QUIT/EXIT.
        seq = 0
        for line in sys.stdin:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.upper() in ('QUIT', 'EXIT'):
                break
            yield seq, stripped, False
            seq += 1

    def _runPersistentSession(self):
        """Submit multiple requests over one registered persistent User session."""
        app_name = getattr(self.registrationManager, 'appName', '')
        self.basicComponent.debugLogger.info(
            'Persistent session active for %s (batch=%d)',
            app_name, getattr(self, 'batch_requests', 1))
        last_kept_open = True
        completed = 0
        for seq, raw_line, is_last in self._iterSessionRequests():
            payload, explicit_req_id, explicit_keep = _parse_session_payload(
                raw_line, app_name, seq + 1)
            request_id = (
                str(explicit_req_id)
                if explicit_req_id is not None
                else f'{self.basicComponent.componentID}-{seq}'
            )
            keep_open = (
                bool(explicit_keep)
                if explicit_keep is not None
                else (not is_last)
            )
            reply_queue: Queue = Queue()
            with self._pending_lock:
                self._pending_requests[request_id] = reply_queue

            t0 = time()
            self.basicComponent.debugLogger.info(
                'Data has sent (req=%d, requestID=%s)', seq, request_id)
            data = {
                'userID': self.basicComponent.componentID,
                'requestID': request_id,
                'keepSessionOpen': keep_open,
                'sensoryData': payload,
            }
            self.basicComponent.sendMessage(
                messageType=MessageType.DATA,
                messageSubType=MessageSubType.SENSORY_DATA,
                data=data,
                destination=self.basicComponent.master)
            self.lastDataSentTime = t0 * 1000.0

            timeout_raw = os.environ.get('FB6_SESSION_REPLY_TIMEOUT_S', '').strip()
            reply_timeout = float(timeout_raw) if timeout_raw else None
            result = (
                reply_queue.get(timeout=reply_timeout)
                if reply_timeout and reply_timeout > 0
                else reply_queue.get()
            )
            elapsed_ms = (time() - t0) * 1000.0
            self.actuator.responseTime.update(elapsed_ms)
            self.actuator.responseTimeCount += 1
            summary = _summarize_result(result)
            self.basicComponent.debugLogger.info(
                'The result is (req=%d, elapsed_ms=%.3f):\r\n%s',
                seq, elapsed_ms, pformat(summary))
            print(
                json.dumps({
                    'event': 'session_result',
                    'seq': seq,
                    'request_id': request_id,
                    'application': app_name,
                    'elapsed_ms': round(elapsed_ms, 3),
                    'ok': True,
                }),
                flush=True,
            )
            completed += 1
            last_kept_open = keep_open
            if not keep_open:
                break

        if last_kept_open:
            try:
                self.basicComponent.sendMessage(
                    messageType=MessageType.TERMINATION,
                    messageSubType=MessageSubType.EXIT,
                    data={'reason': 'Session finished'},
                    destination=self.basicComponent.master)
                sleep(0.05)
            except Exception:
                pass
        self.basicComponent.debugLogger.info(
            'Persistent session finished (%d requests completed).', completed)
        terminate()

    def saveResponseTime(self):
        if self.actuator.responseTimeCount < 7:
            return
        logFilename = 'log/responseTime.json'
        if os.path.exists(logFilename):
            return
        self.basicComponent.debugLogger.info(self.actuator.responseTimeCount)
        if not os.path.exists('log'):
            os.mkdir('log')
        with open(logFilename, 'w+') as f:
            nameLogPrinting = self.basicComponent.nameLogPrinting
            content = {
                nameLogPrinting: self.actuator.responseTime.median()}
            dump(content, f)
            f.close()
            self.basicComponent.debugLogger.info(content)
