from threading import Lock

from ...component import BasicComponent
from ...connection import HandlerReturn, MessageReceived
from ...types import MessageSubType, MessageType
from ..registry.base import Registry, bareTaskName
from ..registry.roles import User
from ..telemetry import TELEMETRY
from .tools.waitMessage import waitMessage


def _expected_sink_count(user: User) -> int:
    """Number of terminal (childless) tasks that report ``FINAL_RESULT`` per request."""
    app = getattr(user, 'application', None)
    app_name = str(getattr(app, 'name', '') or '')
    if app_name.startswith('ObjectDetection') or app_name == 'NaiveFormulaParallelized':
        return 1
    twd_map = getattr(app, 'tasksWithDependency', None)
    if not isinstance(twd_map, dict) or not twd_map:
        return 1
    if not all(hasattr(twd, 'children') for twd in twd_map.values()):
        return 1
    sinks = [
        name for name, twd in twd_map.items()
        if not twd.children
    ]
    return max(1, len(sinks))


class DataHandler:

    def __init__(
            self,
            basicComponent: BasicComponent,
            registry: Registry, ):
        self.basicComponent = basicComponent
        self.registry = registry
        self._sink_lock = Lock()
        self._sink_buffers: dict[tuple[str, str], dict] = {}
        self._install_master_hooks()

    def _install_master_hooks(self) -> None:
        """Attach queue-telemetry hooks onto MasterMessageHandler.

        Hooks ``handleExperimental`` (so ``ACTORS_COUNT`` replies include
        ``liveQueuesMs`` and ``actorCgroupV2``) and ``handleLog`` (so Actor
        ``HOST_RESOURCES`` heartbeats reconcile Master's ``q_j(t)`` estimator).
        """
        handle_msg = getattr(self.basicComponent, 'handleMessage', None)
        owner = getattr(handle_msg, '__self__', None)
        if owner is None or type(owner).__name__ != 'MasterMessageHandler':
            return
        if owner.__dict__.get('_fb6_queue_hooks_installed'):
            return
        orig_exp = getattr(owner, 'handleExperimental', None)
        orig_log = getattr(owner, 'handleLog', None)
        if not callable(orig_exp) or not callable(orig_log):
            return

        def _wrapped_experimental(message: MessageReceived) -> HandlerReturn:
            response = orig_exp(message)
            if (
                response is not None
                and message.typeIs(messageSubType=MessageSubType.ACTORS_COUNT)
                and isinstance(getattr(response, 'data', None), dict)
            ):
                response.data['liveQueuesMs'] = TELEMETRY.snapshot_queues()
                response.data['actorCgroupV2'] = TELEMETRY.snapshot_cgroup()
            return response

        def _wrapped_log(message: MessageReceived) -> HandlerReturn:
            if message.typeIs(messageSubType=MessageSubType.HOST_RESOURCES):
                self._handle_host_resources_heartbeat(message)
                return None
            return orig_log(message)

        owner.handleExperimental = _wrapped_experimental
        owner.handleLog = _wrapped_log
        owner._fb6_queue_hooks_installed = True

    def _handle_host_resources_heartbeat(
            self, message: MessageReceived) -> None:
        source = getattr(message, 'source', None)
        payload = getattr(message, 'data', None) or {}
        if source is None:
            return
        actors = getattr(
            getattr(self.registry, 'registeredManager', None), 'actors', None
        )
        actor = None
        if actors is not None:
            for key in (
                getattr(source, 'componentID', None),
                getattr(source, 'hostID', None),
                getattr(source, 'addr', None),
            ):
                if key is not None and key in actors:
                    try:
                        actor = actors[key]
                        break
                    except KeyError:
                        pass
        host_id = str(
            getattr(actor, 'hostID', None)
            or getattr(source, 'hostID', '')
            or ''
        ).strip()
        addr = getattr(actor, 'addr', None) or getattr(source, 'addr', None)
        ip = (
            str(addr[0] or '').strip()
            if isinstance(addr, (tuple, list)) and addr
            else ''
        )
        tier = str(getattr(actor, 'tier', '') or '').strip().lower()
        parked_count = 0
        cool_map = getattr(
            getattr(self.registry, 'registeredManager', None),
            'coolTaskExecutors',
            None,
        )
        if isinstance(cool_map, dict) and host_id in cool_map:
            host_pool = cool_map.get(host_id) or {}
            parked_count = sum(len(s) for s in host_pool.values())
        TELEMETRY.reconcile_heartbeat(
            host_id=host_id or ip,
            ip=ip,
            tier=tier,
            local_active_executors=payload.get('localActiveExecutors'),
            cgroup_v2=payload.get('cgroupV2'),
            parked_executors=parked_count,
        )

    def handleSensoryData(self,
                          message: MessageReceived) -> HandlerReturn:
        data = message.data
        userID = data['userID']
        if userID not in self.registry.registeredManager.users:
            return

        user: User = self.registry.registeredManager.users[userID]
        request_id = data.get('requestID')
        if 'keepSessionOpen' in data:
            user.keepSessionOpen = bool(data['keepSessionOpen'])
        # The request's start, on the monotonic clock, so the interval to the
        # final result is measurable for every scheduler rather than only for a
        # learner that records it for training.
        TELEMETRY.started(user, request_id=request_id)
        TELEMETRY.reserve_user_executors(user, request_id=request_id)
        scheduler = getattr(self.registry, 'scheduler', None)
        callback = getattr(scheduler, 'on_request_started', None)
        if callback is not None:
            callback(user, data)
        data['intermediateData'] = data['sensoryData']
        del data['sensoryData']
        if user.application.name.startswith('ObjectDetection'):
            max_index = len(user.application.entryTaskNameList)
            index = user.application.sendDataToIndex
            taskName = user.application.entryTaskNameList[index]
            index = (index + 1) % max_index
            user.application.sendDataToIndex = index
            taskExecutor = user.taskNameToExecutor[taskName]
            self.basicComponent.sendMessage(
                messageType=MessageType.DATA,
                messageSubType=MessageSubType.INTERMEDIATE_DATA,
                data=data,
                destination=taskExecutor)
        else:
            entry_names = list(user.application.entryTaskNameList)
            for taskName in entry_names:
                taskExecutor = user.taskNameToExecutor[taskName]
                entry_data = dict(data)
                if len(entry_names) > 1 and isinstance(
                    entry_data.get('intermediateData'), dict
                ):
                    entry_data['intermediateData'] = dict(
                        entry_data['intermediateData']
                    )
                self.basicComponent.sendMessage(
                    messageType=MessageType.DATA,
                    messageSubType=MessageSubType.INTERMEDIATE_DATA,
                    data=entry_data,
                    destination=taskExecutor)

    def handleResult(self,
                     message: MessageReceived) -> HandlerReturn:
        source = message.source
        data = message.data
        componentID = source.componentID
        if componentID not in self.registry.registeredManager.taskExecutors:
            return
        taskExecutor = self.registry.registeredManager.taskExecutors[
            componentID]
        userID = taskExecutor.userID
        if userID not in self.registry.registeredManager.users:
            if taskExecutor.waitTimeout <= 0:
                return
            self.registry.registeredManager.taskExecutors.coolOff(taskExecutor)
            responseMessage = waitMessage(taskExecutor)
            self.basicComponent.sendMessage(messageToSend=responseMessage)
            return
        user = self.registry.registeredManager.users[userID]
        request_id = data.get('requestID')
        expected_sinks = _expected_sink_count(user)
        if (
            expected_sinks > 1
            and isinstance(data, dict)
            and 'finalResult' in data
        ):
            sink_lock = getattr(self, '_sink_lock', None)
            if sink_lock is None:
                sink_lock = Lock()
                self._sink_lock = sink_lock
            sink_buffers = getattr(self, '_sink_buffers', None)
            if sink_buffers is None:
                sink_buffers = {}
                self._sink_buffers = sink_buffers
            req_key = (
                str(userID),
                str(request_id) if request_id is not None else '__oneshot__',
            )
            task_obj = getattr(taskExecutor, 'task', None)
            labeled_name = str(getattr(task_obj, 'nameLabeled', '') or '')
            bare_sink = (
                bareTaskName(
                    labeled_name,
                    getattr(user.application, 'label', None),
                )
                if labeled_name
                else str(componentID)
            )
            sink_token = (
                str(getattr(task_obj, 'token', '') or '')
                or bare_sink
                or str(componentID)
            )
            with sink_lock:
                buf = sink_buffers.setdefault(
                    req_key,
                    {'seen': set(), 'merged': {}, 'sink_results': {}},
                )
                buf['seen'].add(sink_token)
                sink_res = data.get('finalResult')
                buf['sink_results'][bare_sink] = sink_res
                if isinstance(sink_res, dict):
                    buf['merged'].update(sink_res)
                if len(buf['seen']) < expected_sinks:
                    return
                done_buf = sink_buffers.pop(req_key)
            merged_final = dict(done_buf['merged'])
            merged_final['sink_results'] = dict(done_buf['sink_results'])
            merged_final['sink_count'] = expected_sinks
            data = dict(data)
            data['finalResult'] = merged_final
            data['expectedSinks'] = expected_sinks

        TELEMETRY.finished(user, success=True, request_id=request_id)
        TELEMETRY.release_user(user, request_id=request_id)
        scheduler = getattr(self.registry, 'scheduler', None)
        callback = getattr(scheduler, 'on_request_finished', None)
        if callback is not None:
            callback(user=user, data=data, success=True)
        self.basicComponent.sendMessage(
            messageType=MessageType.DATA,
            messageSubType=MessageSubType.FINAL_RESULT,
            data=data,
            destination=user)
        # The request is over: park its executors so the next request can reuse
        # them instead of paying one interpreter per task, and forget the user,
        # whose process is already gone. Waiting for that client to deregister
        # never fires, which is how the pool stayed empty and the registry grew.
        # A streaming application or persistent session (keepSessionOpen=True)
        # keeps its user and assigned executors alive across frames until the
        # final batch request carries keepSessionOpen=False or the client exits.
        explicit_keep = data.get('keepSessionOpen')
        if explicit_keep is False:
            self.registry.finishRequest(user)
        elif explicit_keep is True:
            pass
        elif (
            not getattr(user.application, 'streaming', False)
            and not getattr(user, 'keepSessionOpen', False)
        ):
            self.registry.finishRequest(user)

    def handleTaskMetric(self,
                         message: MessageReceived) -> HandlerReturn:
        scheduler = getattr(self.registry, 'scheduler', None)
        callback = getattr(scheduler, 'on_task_metric', None)
        if callback is not None:
            callback(message.data)
